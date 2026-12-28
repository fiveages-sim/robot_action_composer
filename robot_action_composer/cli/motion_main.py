#!/usr/bin/env python3
"""Motion-generation CLI (robot_action_composer)."""

from __future__ import annotations

import argparse
from dataclasses import fields
from datetime import datetime
import json
import re
import sys
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence, TypedDict

from robot_action_composer.cli.i18n import Lang, get_language, normalize_lang, resolve_language, set_language, t
from robot_action_composer.cli.interactive import (
    prompt_positive_int,
    select_from_list,
    select_option,
    select_robot_from_registry,
    select_yes_no,
)
from robot_action_composer.discovery.registry_loader import load_motion_entries, resolve_robot_profile_dir
from robot_action_composer.task_chain import (
    build_chain_task_yaml_dict,
    is_chain_task,
    resolve_chain_segments,
    save_chain_task_yaml,
)
from robot_action_composer.task_runtime.judge import resolve_task_judge_spec


def _section_header(title: str) -> str:
    return f"\n{'=' * 70}\n{title}\n{'=' * 70}"


def _select_yes_no(*, title: str, default_yes: bool = True) -> bool:
    """Compat wrapper — prefer :func:`select_yes_no` from interactive."""
    return select_yes_no(title=title, default_yes=default_yes)


def _select_option(
    *,
    title: str,
    options: list[str],
    default_value: str,
    allow_back: bool = False,
) -> str:
    """Compat wrapper — prefer :func:`select_from_list` from interactive."""
    return select_from_list(
        title=title,
        options=options,
        default_value=default_value,
        allow_back=allow_back,
    )

class _ChainSegmentDict(TypedDict):
    task_key: str
    scene: str


class _MotionLastDict(TypedDict, total=False):
    """One run-configuration snapshot (history entry or legacy flat file)."""

    robot_key: str
    """Single-task mode (default when ``mode`` is absent or ``single``)."""
    task_key: str
    scene: str
    """``chain``: multi-segment run; ``single`` or omitted: one task + scene."""
    mode: Literal["single", "chain"]
    chain_segments: list[_ChainSegmentDict]
    num_runs: int
    reset_env: bool
    max_jobs: int | None


_LAUNCHABLE_SIM_MODES: tuple[str, ...] = (
    "motrix",
    "motrix-headless",
    "isaac",
    "isaac-headless",
    "isaac-newton",
    "isaac-newton-headless",
)

_SIM_LABEL_KEYS: dict[str, str] = {
    "motrix": "motion.sim.motrix",
    "motrix-headless": "motion.sim.motrix_headless",
    "isaac": "motion.sim.isaac",
    "isaac-headless": "motion.sim.isaac_headless",
    "isaac-newton": "motion.sim.isaac_newton",
    "isaac-newton-headless": "motion.sim.isaac_newton_headless",
}


def _is_stream_task(task_entry: Mapping[str, Any] | None) -> bool:
    """Return True if ``task_entry`` defines a streaming orchestration config."""
    return isinstance(task_entry, Mapping) and isinstance(task_entry.get("stream"), Mapping)


def _is_orchestrated_task(task_entry: Mapping[str, Any] | None) -> bool:
    """Return True if ``task_entry`` is a high-level orchestrated task (``stream`` or ``chain``)."""
    return _is_stream_task(task_entry) or is_chain_task(task_entry)


def _orchestrated_task_label(key: str, meta: Mapping[str, Any]) -> str:
    if _is_stream_task(meta):
        return f"{meta.get('label', key)} {t('motion.stream.badge')}"
    if is_chain_task(meta):
        return f"{meta.get('label', key)} {t('motion.chain_task.badge')}"
    return str(meta.get("label", key))


def _prompt_preset_for_task(
    task_entry: Mapping[str, Any],
    *,
    tasks_map: Mapping[str, Mapping[str, Any]],
) -> str:
    """Prompt preset/scene selection for a stream, chain, or atomic task."""
    scene_presets = task_entry["scene_presets"]
    scene_names = list(scene_presets.keys())
    default_scene = task_entry["default_scene"]
    if default_scene not in scene_names and scene_names:
        default_scene = scene_names[0]
    if _is_stream_task(task_entry):
        preset_options = {
            sc: {"label": _stream_preset_info(task_entry, sc)[1] or sc}
            for sc in scene_names
        }
        return select_option(
            title=t("motion.stream.select_preset"),
            options=preset_options,
            default_key=default_scene,
            allow_back=True,
        )
    if is_chain_task(task_entry):
        preset_options = {
            sc: {"label": _chain_preset_info(task_entry, sc, tasks=tasks_map)}
            for sc in scene_names
        }
        return select_option(
            title=t("motion.chain_task.select_preset"),
            options=preset_options,
            default_key=default_scene,
            allow_back=True,
        )
    return _select_option(
        title=t("motion.select_scene_config"),
        options=(scene_names + ["__all__"]),
        default_value=default_scene,
        allow_back=True,
    )


def _prompt_run_params_for_task_entry(
    task_entry: Mapping[str, Any],
    *,
    scene: str,
    cli_max_jobs: int | None,
) -> tuple[int, int | None, bool]:
    """Prompt ``(num_runs, effective_max_jobs, reset_env)`` for a selected task entry."""
    if _is_stream_task(task_entry):
        effective_max_jobs = (
            cli_max_jobs
            if cli_max_jobs is not None
            else _prompt_stream_max_jobs(task_entry, scene)
        )
        reset_env = _select_yes_no(
            title=t("motion.stream.reset_env"),
            default_yes=True,
        )
        return 1, effective_max_jobs, reset_env

    num_runs = prompt_positive_int(
        t("motion.motion_runs"),
        default=1,
        min_value=1,
    )
    if num_runs > 1:
        print(t("motion.multi_run_reset"))
        return num_runs, None, True
    reset_env = _select_yes_no(
        title=t("motion.reset_randomize"),
        default_yes=True,
    )
    return num_runs, None, reset_env


def _chain_preset_info(
    task_entry: Mapping[str, Any],
    scene_name: str,
    *,
    tasks: Mapping[str, Mapping[str, Any]],
) -> str:
    """Return brief summary for a declarative chain preset."""
    try:
        segs = resolve_chain_segments(task_entry, scene=scene_name, tasks=tasks)
    except Exception:
        return scene_name
    return t("motion.chain_task.steps_short", n=len(segs))


def _stream_preset_info(task_entry: Mapping[str, Any], scene_name: str) -> tuple[int | None, str]:
    """Return ``(preset_max_jobs, brief_summary)`` for a stream preset scene."""
    try:
        from robot_action_composer.task_runtime.stream.models import parse_stream_config

        cfg = parse_stream_config(task_entry, scene=scene_name)
    except Exception:
        return None, ""
    jobs_str = (
        t("motion.stream.unlimited")
        if cfg.policy.max_jobs is None
        else t("motion.stream.max_jobs_short", n=cfg.policy.max_jobs)
    )
    recycle_str = t("motion.stream.no_recycle_short")
    if cfg.world_flow.enabled and cfg.sinks:
        clear_sink = next((s for s in cfg.sinks if s.recycle_at_count is not None), cfg.sinks[0])
        recycle_str = t("motion.stream.recycle_short", cap=clear_sink.effective_recycle_at)
    return cfg.policy.max_jobs, f"{jobs_str} · {recycle_str}"


def _prompt_stream_max_jobs(task_entry: Mapping[str, Any], scene_name: str) -> int | None:
    """Prompt optional max_jobs override for a stream task (None = keep preset default, 0 = unlimited)."""
    preset_max_jobs, _ = _stream_preset_info(task_entry, scene_name)
    default_desc = (
        t("motion.stream.unlimited_ctrl_c")
        if preset_max_jobs is None
        else str(preset_max_jobs)
    )
    raw = input(t("motion.stream.max_jobs_prompt", default=default_desc)).strip().lower()
    if raw == "":
        return None
    if raw in ("0", "inf", "infinite", "unlimited"):
        return 0
    try:
        val = int(raw)
    except ValueError:
        print(t("motion.stream.max_jobs_invalid", default=default_desc))
        return None
    if val <= 0:
        return 0
    return val


def _probe_robot_description_present(*, timeout_sec: float = 0.25) -> bool:
    """Return True if a ``/robot_description`` publisher is already discoverable on ROS 2."""
    import time

    try:
        import rclpy

        if not rclpy.ok():
            rclpy.init()
        node = rclpy.create_node("rac_robot_desc_probe")
    except Exception:
        return False

    try:
        deadline = time.monotonic() + max(0.05, float(timeout_sec))
        while True:
            rclpy.spin_once(node, timeout_sec=0.02)
            if node.get_publishers_info_by_topic("/robot_description"):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
    except Exception:
        return False
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass


def _has_running_simulator(socket_path: Path) -> bool:
    """Return True if a running simulator or ROS 2 robot stack is already active."""
    from robot_action_composer.sim_backend import probe_isaac_sim, probe_motrix_socket

    if probe_motrix_socket(socket_path) is not None:
        return True
    try:
        if probe_isaac_sim(timeout_sec=0.3):
            return True
    except Exception:
        pass
    return _probe_robot_description_present(timeout_sec=0.25)


def _prompt_sim_backend(*, default_sim: str = "motrix") -> str:
    """Interactive picker for simulation backend to launch."""
    default_key = default_sim if default_sim in _LAUNCHABLE_SIM_MODES else "motrix"
    options = {mode: {"label": t(_SIM_LABEL_KEYS[mode])} for mode in _LAUNCHABLE_SIM_MODES}
    return select_option(
        title=t("motion.sim.select"),
        options=options,
        default_key=default_key,
    )


_MOTION_LAST_FILENAME = ".motion_last.json"
_MOTION_HISTORY_MAX = 3
_MOTION_PREF_KEYS = frozenset({"lang", "record_object_resolution_json", "ensure_ros2_stack"})


def _motion_last_file(workspace_dir: Path) -> Path:
    return workspace_dir / _MOTION_LAST_FILENAME


def _read_motion_last_raw(workspace_dir: Path) -> dict[str, Any]:
    path = _motion_last_file(workspace_dir)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return dict(raw)


def _write_motion_last_raw(workspace_dir: Path, data: Mapping[str, Any]) -> None:
    path = _motion_last_file(workspace_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(data), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError:
        pass


def _is_legacy_flat_motion_last(raw: Mapping[str, Any]) -> bool:
    if "history_by_robot" in raw:
        return False
    return isinstance(raw.get("robot_key"), str) and (
        "task_key" in raw or "chain_segments" in raw or raw.get("mode") == "chain"
    )


def _run_config_from_mapping(raw: Mapping[str, Any]) -> _MotionLastDict | None:
    rk = raw.get("robot_key")
    if not isinstance(rk, str) or not rk:
        return None
    entry: _MotionLastDict = {"robot_key": rk}
    mode = raw.get("mode", "single")
    if mode == "chain":
        entry["mode"] = "chain"
        segs = raw.get("chain_segments")
        if isinstance(segs, list):
            cleaned: list[_ChainSegmentDict] = []
            for item in segs:
                if not isinstance(item, dict):
                    continue
                tk = item.get("task_key")
                sc = item.get("scene")
                if isinstance(tk, str) and isinstance(sc, str):
                    cleaned.append({"task_key": tk, "scene": sc})
            entry["chain_segments"] = cleaned
    else:
        entry["mode"] = "single"
        tk = raw.get("task_key")
        sc = raw.get("scene")
        if isinstance(tk, str):
            entry["task_key"] = tk
        if isinstance(sc, str):
            entry["scene"] = sc
    n = raw.get("num_runs", 1)
    entry["num_runs"] = int(n) if isinstance(n, int) and not isinstance(n, bool) else 1
    entry["reset_env"] = bool(raw.get("reset_env", True))
    if mode != "chain":
        mj = raw.get("max_jobs")
        if isinstance(mj, int) and not isinstance(mj, bool) and mj >= 0:
            entry["max_jobs"] = int(mj)
    return entry


def _normalize_motion_last_file(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Return prefs + ``history_by_robot`` / ``last_robot_key`` (migrate legacy flat files)."""
    out: dict[str, Any] = {k: raw[k] for k in _MOTION_PREF_KEYS if k in raw}
    history: dict[str, list[_MotionLastDict]] = {}
    last_robot: str | None = None

    if _is_legacy_flat_motion_last(raw):
        entry = _run_config_from_mapping(raw)
        if entry is not None:
            rk = str(entry["robot_key"])
            history[rk] = [entry]
            last_robot = rk
    else:
        raw_hist = raw.get("history_by_robot")
        if isinstance(raw_hist, dict):
            for rk, items in raw_hist.items():
                if not isinstance(rk, str) or not isinstance(items, list):
                    continue
                cleaned: list[_MotionLastDict] = []
                seen_ids: set[tuple[Any, ...]] = set()
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    entry = _run_config_from_mapping({**item, "robot_key": item.get("robot_key", rk)})
                    if entry is not None:
                        ident = _run_config_identity(entry)
                        if ident not in seen_ids:
                            seen_ids.add(ident)
                            cleaned.append(entry)
                if cleaned:
                    history[rk] = cleaned[:_MOTION_HISTORY_MAX]
        lr = raw.get("last_robot_key")
        if isinstance(lr, str) and lr:
            last_robot = lr
        elif history:
            # Prefer the robot whose first entry is "newest" when last_robot missing:
            # keep insertion order of history_by_robot keys as fallback.
            last_robot = next(iter(history))

    out["history_by_robot"] = history
    if last_robot:
        out["last_robot_key"] = last_robot
    return out


def _load_motion_last(workspace_dir: Path) -> dict[str, Any]:
    """Load normalized ``.motion_last.json`` (prefs + history). Empty dict if missing."""
    return _normalize_motion_last_file(_read_motion_last_raw(workspace_dir))


def _merge_motion_prefs(workspace_dir: Path, **updates: Any) -> None:
    data = _load_motion_last(workspace_dir)
    for key, value in updates.items():
        if key in _MOTION_PREF_KEYS:
            data[key] = value
    _write_motion_last_raw(workspace_dir, data)


def _load_cached_lang(workspace_dir: Path) -> Lang | None:
    last = _load_motion_last(workspace_dir)
    raw = last.get("lang")
    if not isinstance(raw, str):
        return None
    try:
        return normalize_lang(raw)
    except ValueError:
        return None


def _load_record_object_resolution_pref(workspace_dir: Path) -> bool:
    last = _load_motion_last(workspace_dir)
    return last.get("record_object_resolution_json") is True


def _load_ensure_ros2_stack_pref(workspace_dir: Path) -> bool:
    last = _load_motion_last(workspace_dir)
    return last.get("ensure_ros2_stack") is True


def _save_motion_lang(workspace_dir: Path, lang: Lang) -> None:
    _merge_motion_prefs(workspace_dir, lang=lang)


def _save_record_object_resolution_pref(workspace_dir: Path, enabled: bool) -> None:
    _merge_motion_prefs(workspace_dir, record_object_resolution_json=bool(enabled))


def _save_ensure_ros2_stack_pref(workspace_dir: Path, enabled: bool) -> None:
    _merge_motion_prefs(workspace_dir, ensure_ros2_stack=bool(enabled))


def _run_config_identity(entry: Mapping[str, Any]) -> tuple[Any, ...]:
    """Equality key for deduping history entries (full run config)."""
    mode = entry.get("mode", "single")
    n = int(entry.get("num_runs", 1) or 1)
    reset = bool(entry.get("reset_env", True))
    if mode == "chain":
        segs = entry.get("chain_segments") or []
        norm = tuple(
            (str(s.get("task_key")), str(s.get("scene")))
            for s in segs
            if isinstance(s, dict)
        )
        return ("chain", norm, n, reset)
    return (
        "single",
        str(entry.get("task_key")),
        str(entry.get("scene")),
        n,
        reset,
        entry.get("max_jobs"),
    )


def _list_valid_history_for_robot(
    *,
    workspace_dir: Path,
    robot_key: str,
    registry: dict[str, dict[str, Any]],
) -> list[_MotionLastDict]:
    data = _load_motion_last(workspace_dir)
    history = data.get("history_by_robot") or {}
    if not isinstance(history, dict):
        return []
    items = history.get(robot_key) or []
    if not isinstance(items, list):
        return []
    out: list[_MotionLastDict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        entry = _run_config_from_mapping(item)
        if entry is None:
            continue
        if _motion_last_applies(entry, registry=registry):
            out.append(entry)
        if len(out) >= _MOTION_HISTORY_MAX:
            break
    return out


def _is_multi_robot_scene_project(registry: Mapping[str, Mapping[str, Any]]) -> bool:
    """True when running inside a USD scene project that defines multiple robots."""
    return len(registry) > 1 and any(bool(entry.get("scene_project")) for entry in registry.values())


def _has_stream_tasks(
    registry: Mapping[str, Mapping[str, Any]],
    *,
    robot_key: str | None = None,
) -> bool:
    """True when ``robot_key`` (or any robot in ``registry``) defines at least one streaming task."""
    if robot_key is not None:
        tasks = (registry.get(robot_key) or {}).get("tasks") or {}
        return any(_is_stream_task(m) for m in tasks.values())
    return any(
        _is_stream_task(m)
        for entry in registry.values()
        for m in ((entry.get("tasks") or {}).values())
    )


def _recent_robot_history(
    *,
    workspace_dir: Path,
    registry: dict[str, dict[str, Any]],
    robot_key: str | None = None,
) -> list[_MotionLastDict]:
    """Valid history entries for ``robot_key`` (or ``last_robot_key`` when omitted), MRU max 3."""
    if robot_key is not None:
        rk: Any = robot_key
    else:
        data = _load_motion_last(workspace_dir)
        rk = data.get("last_robot_key")
    if not isinstance(rk, str) or rk not in registry:
        return []
    return _list_valid_history_for_robot(
        workspace_dir=workspace_dir,
        robot_key=rk,
        registry=registry,
    )


def _language_display_name(lang: Lang) -> str:
    return t("motion.language_name_zh") if lang == "zh" else t("motion.language_name_en")


def _prompt_language(*, workspace_dir: Path) -> None:
    zh_label = t("motion.lang_option_zh")
    en_label = t("motion.lang_option_en")
    current = get_language()
    default = zh_label if current == "zh" else en_label
    picked = _select_option(
        title=t("motion.select_language"),
        options=[zh_label, en_label],
        default_value=default,
    )
    new_lang: Lang = "zh" if picked == zh_label else "en"
    set_language(new_lang)
    _save_motion_lang(workspace_dir, new_lang)
    print(t("motion.language_saved", lang=_language_display_name(new_lang)))


def _prompt_record_object_resolution_pref(*, workspace_dir: Path) -> None:
    current = _load_record_object_resolution_pref(workspace_dir)
    enabled = _select_yes_no(title=t("motion.record_object_resolution"), default_yes=current)
    _save_record_object_resolution_pref(workspace_dir, enabled)
    value = t("motion.reset.yes") if enabled else t("motion.reset.no")
    print(t("motion.record_object_resolution_saved", value=value))


def _prompt_ensure_ros2_stack_pref(*, workspace_dir: Path) -> None:
    current = _load_ensure_ros2_stack_pref(workspace_dir)
    enabled = _select_yes_no(title=t("motion.ensure_ros2_stack"), default_yes=current)
    _save_ensure_ros2_stack_pref(workspace_dir, enabled)
    value = t("motion.reset.yes") if enabled else t("motion.reset.no")
    print(t("motion.ensure_ros2_stack_saved", value=value))


def _print_menu_divider() -> None:
    print(t("motion.menu_divider"))


def _task_brief_value(*, robot_entry: dict[str, Any] | None, task_key: str) -> str:
    if robot_entry is None:
        return task_key
    task_entry = (robot_entry.get("tasks") or {}).get(task_key)
    if not isinstance(task_entry, dict):
        return task_key
    label = str(task_entry.get("label") or "").strip()
    base = t("motion.brief.task_with_label", task_key=task_key, label=label) if (label and label != task_key) else task_key
    if _is_stream_task(task_entry):
        return f"{base} {t('motion.stream.badge')}"
    if is_chain_task(task_entry):
        return f"{base} {t('motion.chain_task.badge')}"
    return base


def _format_motion_last_brief(
    last: _MotionLastDict,
    *,
    registry: dict[str, dict[str, Any]],
) -> list[str]:
    lines: list[str] = []
    rk = last.get("robot_key", "?")
    robot_entry = registry.get(rk) if isinstance(rk, str) else None
    lines.append(t("motion.brief.robot", value=rk))
    n = last.get("num_runs", 1)
    re_ = last.get("reset_env", True)
    reset_s = t("motion.reset.yes") if re_ else t("motion.reset.no")
    mode = last.get("mode", "single")
    is_stream_single = False
    if mode == "chain":
        lines.append(t("motion.brief.mode", value=t("motion.brief.mode_chain")))
        segs = last.get("chain_segments") or []
        seg_idx = 0
        for s in segs:
            if not isinstance(s, dict):
                continue
            seg_idx += 1
            tk = str(s.get("task_key", "?"))
            sc = s.get("scene", "?")
            sc_display = t("motion.all_scenes") if sc == "__all__" else str(sc)
            task_display = _task_brief_value(robot_entry=robot_entry, task_key=tk)
            lines.append(
                t("motion.brief.segment_item", index=seg_idx, task=task_display, scene=sc_display)
            )
    else:
        tk = str(last.get("task_key", "?"))
        sc = last.get("scene", "?")
        scene_s = t("motion.all_scenes") if sc == "__all__" else str(sc)
        lines.append(t("motion.brief.task", value=_task_brief_value(robot_entry=robot_entry, task_key=tk)))
        lines.append(t("motion.brief.scene", value=scene_s))
        task_entry = (robot_entry.get("tasks") or {}).get(tk) if robot_entry is not None else None
        if _is_stream_task(task_entry):
            is_stream_single = True
            assert isinstance(task_entry, Mapping)
            mj = last.get("max_jobs")
            if mj is not None:
                mj_val = t("motion.stream.unlimited") if int(mj) <= 0 else str(int(mj))
            else:
                preset_mj, _ = _stream_preset_info(task_entry, str(sc))
                preset_str = t("motion.stream.unlimited") if preset_mj is None else str(preset_mj)
                mj_val = t("motion.stream.preset_default", value=preset_str)
            lines.append(t("motion.brief.max_jobs", value=mj_val))
    if not is_stream_single:
        lines.append(t("motion.brief.runs", value=n))
    lines.append(t("motion.brief.reset_env", value=reset_s))
    return lines


def _print_recent_history_menu_options(
    history: Sequence[_MotionLastDict],
    *,
    registry: dict[str, dict[str, Any]],
) -> None:
    for idx, entry in enumerate(history, start=1):
        print(t("motion.recent_selection_header", index=idx))
        for line in _format_motion_last_brief(entry, registry=registry):
            print(line)


def _print_using_last_summary(
    last: _MotionLastDict,
    *,
    registry: dict[str, dict[str, Any]],
) -> None:
    print(t("motion.using_last"))
    for line in _format_motion_last_brief(last, registry=registry):
        print(line)


def _print_how_to_run_menu(
    *,
    history: Sequence[_MotionLastDict],
    registry: dict[str, dict[str, Any]],
    robot_key: str | None = None,
    allow_back: bool = False,
    has_stream: bool = False,
) -> tuple[int, int, int | None, int]:
    """Print history + new/settings options. Returns (single_idx, chain_idx, stream_idx, settings_idx)."""
    k = len(history)
    if robot_key is not None:
        print(t("motion.how_to_run_for_robot", robot=robot_key))
    else:
        print(t("motion.how_to_run"))
    if allow_back:
        print(t("option.back"))
    _print_recent_history_menu_options(history, registry=registry)
    single_idx = k + 1
    chain_idx = k + 2
    print(t("motion.interactive_single_n", index=single_idx))
    print(t("motion.interactive_chain_n", index=chain_idx))
    if has_stream:
        stream_idx: int | None = k + 3
        settings_idx = k + 4
        print(t("motion.interactive_stream_n", index=stream_idx))
    else:
        stream_idx = None
        settings_idx = k + 3
    print()
    _print_menu_divider()
    print(t("motion.preferences_n", index=settings_idx))
    return single_idx, chain_idx, stream_idx, settings_idx


def _print_configure_menu(
    *,
    robot_key: str | None = None,
    allow_back: bool = False,
    has_stream: bool = False,
) -> tuple[int, int, int | None, int]:
    """Print initial configuration menu. Returns (single_idx, chain_idx, stream_idx, settings_idx)."""
    if robot_key is not None:
        print(t("motion.configure_for_robot", robot=robot_key))
    else:
        print(t("motion.configure"))
    if allow_back:
        print(t("option.back"))
    print(t("motion.single_task"))
    print(t("motion.multi_chain"))
    if has_stream:
        stream_idx: int | None = 3
        settings_idx = 4
        print(t("motion.stream_task"))
    else:
        stream_idx = None
        settings_idx = 3
    print()
    _print_menu_divider()
    print(t("motion.preferences_n", index=settings_idx))
    return 1, 2, stream_idx, settings_idx


def _prompt_settings(*, workspace_dir: Path) -> None:
    while True:
        record_current = t("motion.reset.yes") if _load_record_object_resolution_pref(workspace_dir) else t(
            "motion.reset.no"
        )
        ensure_current = t("motion.reset.yes") if _load_ensure_ros2_stack_pref(workspace_dir) else t(
            "motion.reset.no"
        )
        print(t("motion.settings_menu"))
        print(t("motion.settings_language"))
        print(t("motion.settings_object_resolution", current=record_current))
        print(t("motion.settings_ensure_ros2_stack", current=ensure_current))
        print(t("motion.settings_back"))
        raw = input(t("motion.settings_select")).strip().lower()
        if raw in ("", "0", "b", "back"):
            return
        if raw == "1":
            _prompt_language(workspace_dir=workspace_dir)
            continue
        if raw == "2":
            _prompt_record_object_resolution_pref(workspace_dir=workspace_dir)
            continue
        if raw == "3":
            _prompt_ensure_ros2_stack_pref(workspace_dir=workspace_dir)
            continue


def _prompt_interactive_entry_kind(
    *,
    workspace_dir: Path,
    registry: dict[str, dict[str, Any]],
    robot_key: str | None = None,
    allow_back: bool = False,
) -> tuple[
    Literal[
        "last_single",
        "last_chain",
        "interactive_single",
        "interactive_chain",
        "interactive_stream",
        "back",
    ],
    _MotionLastDict | None,
]:
    has_stream = _has_stream_tasks(registry, robot_key=robot_key)
    while True:
        history = _recent_robot_history(
            workspace_dir=workspace_dir,
            registry=registry,
            robot_key=robot_key,
        )
        if history:
            single_idx, chain_idx, stream_idx, settings_idx = _print_how_to_run_menu(
                history=history,
                registry=registry,
                robot_key=robot_key,
                allow_back=allow_back,
                has_stream=has_stream,
            )
            max_n = settings_idx
            prompt = (
                t("motion.select_mode_n_with_back", max_n=max_n)
                if allow_back
                else t("motion.select_mode_n", max_n=max_n)
            )
            raw = input(prompt).strip().lower()
            if allow_back and raw in ("0", "b", "back"):
                return "back", None
            if raw == "":
                raw = "1"
            if raw.isdigit():
                choice = int(raw)
                if 1 <= choice <= len(history):
                    selected = history[choice - 1]
                    lm = selected.get("mode", "single")
                    kind: Literal["last_single", "last_chain"] = (
                        "last_chain" if lm == "chain" else "last_single"
                    )
                    return kind, selected
                if choice == single_idx:
                    return "interactive_single", None
                if choice == chain_idx:
                    return "interactive_chain", None
                if stream_idx is not None and choice == stream_idx:
                    return "interactive_stream", None
                if choice == settings_idx:
                    _prompt_settings(workspace_dir=workspace_dir)
                    continue
            return "interactive_single", None

        single_idx, chain_idx, stream_idx, settings_idx = _print_configure_menu(
            robot_key=robot_key,
            allow_back=allow_back,
            has_stream=has_stream,
        )
        if has_stream:
            prompt = (
                t("motion.select_mode_n_with_back", max_n=settings_idx)
                if allow_back
                else t("motion.select_mode_n", max_n=settings_idx)
            )
        else:
            prompt = t("motion.select_config_with_back") if allow_back else t("motion.select_config")
        raw = input(prompt).strip().lower()
        if allow_back and raw in ("0", "b", "back"):
            return "back", None
        if raw in ("", str(single_idx)):
            return "interactive_single", None
        if raw == str(chain_idx):
            return "interactive_chain", None
        if stream_idx is not None and raw == str(stream_idx):
            return "interactive_stream", None
        if raw == str(settings_idx):
            _prompt_settings(workspace_dir=workspace_dir)
            continue
        return "interactive_single", None


def _save_motion_last(
    *,
    workspace_dir: Path,
    robot_key: str,
    num_runs: int,
    reset_env: bool,
    task_key: str | None = None,
    scene: str | None = None,
    mode: Literal["single", "chain"] = "single",
    chain_segments: list[_ChainSegmentDict] | None = None,
    max_jobs: int | None = None,
) -> None:
    data = _load_motion_last(workspace_dir)
    # Refresh prefs from current session
    data["lang"] = get_language()
    data["record_object_resolution_json"] = bool(data.get("record_object_resolution_json", False))
    data["ensure_ros2_stack"] = bool(data.get("ensure_ros2_stack", False))

    entry: _MotionLastDict = {
        "robot_key": robot_key,
        "num_runs": int(num_runs),
        "reset_env": bool(reset_env),
        "mode": mode,
    }
    if mode == "chain" and chain_segments:
        entry["chain_segments"] = list(chain_segments)
    else:
        if task_key is not None:
            entry["task_key"] = task_key
        if scene is not None:
            entry["scene"] = scene
        if max_jobs is not None:
            entry["max_jobs"] = int(max_jobs)

    history_raw = data.get("history_by_robot")
    history: dict[str, list[_MotionLastDict]] = {}
    if isinstance(history_raw, dict):
        for rk, items in history_raw.items():
            if isinstance(rk, str) and isinstance(items, list):
                history[rk] = [x for x in items if isinstance(x, dict)]  # type: ignore[misc]

    existing = list(history.get(robot_key) or [])
    new_id = _run_config_identity(entry)
    existing = [e for e in existing if _run_config_identity(e) != new_id]
    history[robot_key] = [entry, *existing][:_MOTION_HISTORY_MAX]
    data["history_by_robot"] = history
    data["last_robot_key"] = robot_key
    _write_motion_last_raw(workspace_dir, data)


def _segment_valid_for_robot(
    robot_entry: dict[str, Any],
    *,
    task_key: str,
    scene: str,
    allow_stream: bool = True,
) -> bool:
    tasks_map = robot_entry.get("tasks") or {}
    if task_key not in tasks_map:
        return False
    task_entry = tasks_map[task_key]
    if _is_stream_task(task_entry):
        if not allow_stream:
            return False
        if scene == "__all__":
            return False
    if is_chain_task(task_entry):
        if not allow_stream:
            return False
        if scene == "__all__":
            return False
    scene_presets = task_entry.get("scene_presets") or {}
    if scene == "__all__":
        return bool(scene_presets)
    return scene in scene_presets


def _motion_last_applies(
    last: _MotionLastDict,
    *,
    registry: dict[str, dict[str, Any]],
) -> bool:
    rk = last.get("robot_key")
    if not isinstance(rk, str):
        return False
    robot_entry = registry.get(rk)
    if not robot_entry:
        return False

    mode = last.get("mode", "single")
    if mode == "chain":
        segs = last.get("chain_segments")
        if not isinstance(segs, list) or len(segs) < 1:
            return False
        for item in segs:
            if not isinstance(item, dict):
                return False
            tk = item.get("task_key")
            sc = item.get("scene")
            if not isinstance(tk, str) or not isinstance(sc, str):
                return False
            if not _segment_valid_for_robot(robot_entry, task_key=tk, scene=sc, allow_stream=False):
                return False
    else:
        tk = last.get("task_key")
        sc = last.get("scene")
        if not isinstance(tk, str) or not isinstance(sc, str):
            return False
        if not _segment_valid_for_robot(robot_entry, task_key=tk, scene=sc, allow_stream=True):
            return False
        if "max_jobs" in last and last["max_jobs"] is not None:
            mj = last["max_jobs"]
            if isinstance(mj, bool) or not isinstance(mj, int) or mj < 0:
                return False

    n = last.get("num_runs", 1)
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        return False
    return True


def _robot_records_dir(*, workspace_dir: Path, robot_entry: dict[str, Any]) -> Path:
    return resolve_robot_profile_dir(workspace_dir, robot_entry) / "records"


def _default_object_resolution_json_output(
    *,
    workspace_dir: Path,
    robot_entry: dict[str, Any],
    robot_key: str,
    task_key: str,
    scene: str,
    run_idx: int,
) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_scene = scene.replace("/", "_")
    filename = f"{robot_key}_{task_key}_{safe_scene}_run{run_idx + 1:02d}_{ts}.object_resolution.json"
    return _robot_records_dir(workspace_dir=workspace_dir, robot_entry=robot_entry) / filename


def _resolve_record_object_resolution_json(
    *,
    workspace_dir: Path,
    object_resolution_json: Path | None,
) -> bool:
    if object_resolution_json is not None:
        return True
    return _load_record_object_resolution_pref(workspace_dir)


def _discover_object_resolution_jsons(*, workspace_dir: Path, robot_entry: dict[str, Any]) -> list[Path]:
    records_dir = _robot_records_dir(workspace_dir=workspace_dir, robot_entry=robot_entry)
    if not records_dir.is_dir():
        return []
    files: list[Path] = []
    for pattern in ("*.object_resolution.json",):
        files.extend(records_dir.glob(pattern))
    return sorted({p.resolve() for p in files}, key=lambda p: p.stat().st_mtime, reverse=True)


def _filter_object_resolution_jsons(
    jsons: list[Path],
    *,
    robot_key: str,
    task_key: str,
    scene: str,
) -> list[Path]:
    robot_token = str(robot_key).strip()
    task_token = str(task_key).strip()
    scene_token = str(scene).strip()
    if not robot_token or not task_token:
        return jsons

    def _matches(path: Path) -> bool:
        stem = path.stem
        if robot_token not in stem or task_token not in stem:
            return False
        if scene_token == "__all__":
            return "__all__" in stem
        return scene_token in stem or "__all__" in stem

    filtered = [path for path in jsons if _matches(path)]
    return filtered if filtered else jsons


def _read_object_resolution_json_manual() -> Path:
    raw = input(t("motion.object_resolution_manual")).strip()
    if not raw:
        raise ValueError("object resolution JSON path is required for real robot replay")
    json_path = Path(raw).expanduser()
    if not json_path.is_file():
        raise FileNotFoundError(f"object resolution JSON not found: {json_path}")
    return json_path


def _prompt_object_resolution_json_path(
    *,
    workspace_dir: Path,
    robot_entry: dict[str, Any],
    robot_key: str,
    task_key: str,
    scene: str,
    override_path: Path | None = None,
) -> Path:
    if override_path is not None:
        if not override_path.is_file():
            raise FileNotFoundError(f"object resolution JSON not found: {override_path}")
        return override_path

    records_dir = _robot_records_dir(workspace_dir=workspace_dir, robot_entry=robot_entry)
    all_jsons = _discover_object_resolution_jsons(workspace_dir=workspace_dir, robot_entry=robot_entry)
    jsons = _filter_object_resolution_jsons(
        all_jsons,
        robot_key=robot_key,
        task_key=task_key,
        scene=scene,
    )
    if not jsons:
        if not records_dir.is_dir():
            print(t("motion.records_dir_missing", path=records_dir))
        else:
            print(t("motion.no_object_resolution_json", path=records_dir))
        return _read_object_resolution_json_manual()

    default_path = jsons[0]
    print(t("motion.available_object_resolution_json"))
    for idx, path in enumerate(jsons, start=1):
        suffix = t("motion.json_default_newest") if path == default_path else ""
        try:
            display = path.relative_to(workspace_dir.resolve())
        except ValueError:
            display = path
        print(f"  {idx}. {path.name}  [{display}]{suffix}")

    raw = input(t("motion.select_json")).strip()
    if raw == "":
        selected = default_path
    elif raw.isdigit():
        index = int(raw) - 1
        if 0 <= index < len(jsons):
            selected = jsons[index]
        else:
            selected = default_path
    else:
        selected = default_path

    if not selected.is_file():
        raise FileNotFoundError(f"object resolution JSON not found: {selected}")
    return selected


def _build_runtime_for_scene(
    *,
    task_entry: dict[str, Any],
    scene: str,
    allowed: frozenset[str],
) -> tuple[Any, list[Any]]:
    from robot_action_composer.task_config_io import queue_root_overrides, validate_runtime_defaults_keys
    from robot_action_composer.task_runtime.merge import (  # pyright: ignore[reportMissingImports]
        merge_task_queue_skill_params,
    )
    from robot_action_composer.task_runtime.config.merged import (  # pyright: ignore[reportMissingImports]
        build_merged_queue_config,
    )
    from robot_action_composer.task_runtime.object_binding import (  # pyright: ignore[reportMissingImports]
        build_objects_for_task_entry,
    )

    scene_presets: dict[str, dict[str, object]] = task_entry["scene_presets"]
    scene_sd = scene_presets.get(scene, {})

    base_root = validate_runtime_defaults_keys(
        task_entry["runtime_defaults"],
        context="task.runtime_defaults",
    )
    scene_root = validate_runtime_defaults_keys(
        scene_sd,
        context=f"scene_presets.{scene}",
    )
    unknown_scene = [k for k in scene_root if k not in allowed]
    if unknown_scene:
        raise ValueError(f"Unknown scene preset keys for queue task: {unknown_scene}")

    skill_defaults = dict(task_entry.get("skill_defaults") or {})
    scene_skill_params = dict(scene_sd.get("skill_params") or {})
    objects_reg, active_object = build_objects_for_task_entry(task_entry, scene=scene)
    runtime = build_merged_queue_config(
        runtime_defaults=base_root,
        skill_defaults=skill_defaults,
        scene_preset=scene_sd,
        objects=objects_reg or None,
        active_object=active_object,
    )

    task_queue = task_entry.get("task_queue")
    if not task_queue:
        raise ValueError("Motion generation: task queue is empty.")
    merged_queue = merge_task_queue_skill_params(list(task_queue), skill_defaults, scene_skill_params)
    return runtime, merged_queue


def _merged_queue_allowed_keys() -> frozenset[str]:
    from robot_action_composer.motion_generation.tasks.bimanual_carry import BimanualCarryTaskConfig  # pyright: ignore[reportMissingImports]
    from robot_action_composer.motion_generation.tasks.bimanual_place import BimanualPlaceTaskConfig  # pyright: ignore[reportMissingImports]
    from robot_action_composer.motion_generation.tasks.drawer import DrawerGeometryConfig  # pyright: ignore[reportMissingImports]
    from robot_action_composer.motion_generation.tasks.handover import HandoverSyncConfig  # pyright: ignore[reportMissingImports]
    from robot_action_composer.task_runtime.config import QUEUE_SINGLE_ARM_KEYS  # pyright: ignore[reportMissingImports]

    names: set[str] = set(QUEUE_SINGLE_ARM_KEYS)
    names.add("base_link_entity_path")
    names.add("place_offset")  # 简化 dual_arm.place（YAML-only，非 dataclass 字段）
    names.update(
        {
            "motion_frame_id",
            "relative_frame_id",
            "tf_lookup_timeout",
            "translation_xyz",
            "spread_half",
            "spread_y_half",
            "stage_prefix",
        }
    )
    for cls in (BimanualCarryTaskConfig, BimanualPlaceTaskConfig, HandoverSyncConfig, DrawerGeometryConfig):
        names |= {f.name for f in fields(cls)}
    return frozenset(names)


def _group_display_name(group_key: str) -> str:
    return t("group.top_level") if group_key == "" else group_key


def _group_task_keys(robot_entry: dict[str, Any], group_key: str) -> list[str]:
    task_groups: dict[str, list[str]] = robot_entry.get("task_groups") or {}
    return list(task_groups.get(group_key, []))


def _prompt_chain_group(*, robot_entry: dict[str, Any]) -> str:
    """Pick one leaf task folder (``task_groups`` key) for the entire chain."""
    from robot_action_composer.cli.interactive import (  # pyright: ignore[reportMissingImports]
        select_task_group_drill_down,
    )

    task_groups: dict[str, list[str]] = robot_entry.get("task_groups") or {}
    group_keys = sorted((gk for gk, keys in task_groups.items() if keys), key=lambda gk: (gk == "", gk))
    if not group_keys:
        raise ValueError("Robot has no task_groups with tasks")
    if len(group_keys) == 1:
        only = group_keys[0]
        print(t("motion.chain_locked_folder", folder=_group_display_name(only)))
        return only

    preferred = ""
    for gk in group_keys:
        if gk == "Factory Poc" or gk.startswith("Factory Poc/"):
            preferred = gk
            break
    if not preferred:
        preferred = group_keys[0]

    chosen = select_task_group_drill_down(
        task_groups=task_groups,
        title=t("motion.select_chain_folder"),
        default_group=preferred,
    )
    print(t("motion.chain_locked_folder", folder=_group_display_name(chosen)))
    return chosen


def _scenes_for_chain_segment(
    *,
    task_key: str,
    task_entry: dict[str, Any],
    used_pairs: set[tuple[str, str]],
) -> list[str]:
    """Pick one scene or ``__all__`` (expands to unused task+scene pairs)."""
    scene_presets: dict[str, dict[str, object]] = task_entry["scene_presets"]
    scene_names = list(scene_presets.keys())
    if not scene_names:
        raise ValueError(f"Task {task_key!r} has no scene_presets")

    preferred = str(task_entry.get("default_scene") or scene_names[0])
    default_scene = preferred if preferred in scene_names else scene_names[0]
    unused_for_all = [sn for sn in scene_names if (task_key, sn) not in used_pairs]

    scene_options: list[str] = list(scene_names)
    if len(unused_for_all) > 1:
        scene_options.append("__all__")

    scene = _select_option(
        title=t("motion.select_scene_for_task", task=task_key),
        options=scene_options,
        default_value=default_scene,
        allow_back=True,
    )
    if scene == "__back__":
        return []
    if scene == "__all__":
        if not unused_for_all:
            print(t("motion.all_scenes_in_chain", task=task_key))
            return []
        print(
            t(
                "motion.expand_all_scenes",
                count=len(unused_for_all),
                scenes=", ".join(unused_for_all),
            )
        )
        return unused_for_all
    return [scene]


def _prompt_chain_segments(*, robot_entry: dict[str, Any]) -> list[_ChainSegmentDict]:
    """Interactive: one folder for the chain; per segment pick task + scene (or ``__all__``)."""
    from robot_action_composer.cli.interactive import (  # pyright: ignore[reportMissingImports]
        select_task_with_optional_group,
    )

    raw_tasks: dict[str, Any] = robot_entry["tasks"]
    non_stream_tasks = {
        tk: meta for tk, meta in raw_tasks.items() if not _is_stream_task(meta) and not is_chain_task(meta)
    }
    raw_groups: dict[str, list[str]] = robot_entry.get("task_groups") or {}
    non_stream_groups: dict[str, list[str]] = {}
    for gk, keys in raw_groups.items():
        kept = [tk for tk in keys if tk in non_stream_tasks]
        if kept:
            non_stream_groups[gk] = kept
    if not non_stream_tasks or not non_stream_groups:
        raise ValueError(t("motion.stream.chain_no_tasks"))

    filtered_robot_entry = {
        **robot_entry,
        "tasks": non_stream_tasks,
        "task_groups": non_stream_groups,
    }
    chain_group = _prompt_chain_group(robot_entry=filtered_robot_entry)
    tasks_map = non_stream_tasks
    group_keys = _group_task_keys(filtered_robot_entry, chain_group)
    if not group_keys:
        raise ValueError(f"Folder {_group_display_name(chain_group)!r} has no non-streaming tasks")

    folder = _group_display_name(chain_group)
    filtered_tasks = {tk: tasks_map[tk] for tk in group_keys if tk in tasks_map}
    filtered_groups = {chain_group: list(filtered_tasks.keys())}
    task_options = {key: {"label": str(meta.get("label", key))} for key, meta in filtered_tasks.items()}
    default_task_key = (
        "siemens_box_carry"
        if "siemens_box_carry" in task_options
        else ("black_box_pick" if "black_box_pick" in task_options else next(iter(task_options)))
    )

    segments: list[_ChainSegmentDict] = []
    used_pairs: set[tuple[str, str]] = set()
    while True:
        while True:
            task_key = select_task_with_optional_group(
                title_group=t("motion.select_task_locked_folder", folder=folder),
                title_task=t("motion.select_task_segment"),
                tasks=task_options,
                task_groups=filtered_groups,
                default_task_key=default_task_key,
            )
            if task_key not in filtered_tasks:
                print(t("motion.task_not_in_folder", task=task_key, folder=folder))
                continue
            scene_names = _scenes_for_chain_segment(
                task_key=task_key,
                task_entry=filtered_tasks[task_key],
                used_pairs=used_pairs,
            )
            if not scene_names:
                continue
            break
        for sn in scene_names:
            segments.append({"task_key": task_key, "scene": sn})
            used_pairs.add((task_key, sn))
        default_task_key = task_key
        if len(segments) >= 30:
            print(t("motion.chain_max_segments"))
            break
        more = input(t("motion.add_chain_segment")).strip().lower()
        if more not in {"y", "yes"}:
            break
    if not segments:
        raise ValueError("Chain has no segments")
    return segments


def _maybe_save_chain_task_interactive(
    *,
    robot_entry: dict[str, Any],
    chain_segments: list[_ChainSegmentDict],
) -> tuple[str, dict[str, Any]] | None:
    """Optionally save an interactively assembled chain as a reusable YAML task before running."""
    if not chain_segments:
        return None
    if not _select_yes_no(title=t("motion.chain_save.prompt"), default_yes=False):
        return None

    tasks: dict[str, dict[str, Any]] = robot_entry["tasks"]
    first_key = chain_segments[0]["task_key"]
    first_entry = tasks.get(first_key) or {}

    save_dir: Path | None = None
    raw_dir = first_entry.get("_config_dir")
    if raw_dir:
        save_dir = Path(str(raw_dir))
    else:
        group_dirs = robot_entry.get("task_group_dirs") or {}
        for gk, keys in (robot_entry.get("task_groups") or {}).items():
            if first_key in keys and group_dirs.get(gk):
                save_dir = Path(str(group_dirs[gk]))
                break
    if save_dir is None:
        print(t("motion.chain_save.no_dir"))
        return None

    base_key = f"chain_{first_key}"
    default_key = base_key
    suffix_idx = 2
    while (
        default_key in tasks
        or (save_dir / f"{default_key}.yaml").exists()
        or (save_dir / f"{default_key}.yml").exists()
    ):
        default_key = f"{base_key}_{suffix_idx}"
        suffix_idx += 1

    while True:
        raw_key = input(t("motion.chain_save.task_key_prompt", default=default_key)).strip()
        chosen_key = raw_key or default_key
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", chosen_key):
            print(t("motion.chain_save.task_key_invalid", value=chosen_key))
            continue
        if chosen_key in tasks:
            print(t("motion.chain_save.task_key_exists", value=chosen_key))
            continue
        target_yaml = save_dir / f"{chosen_key}.yaml"
        target_yml = save_dir / f"{chosen_key}.yml"
        if target_yaml.exists() or target_yml.exists():
            existing = target_yaml if target_yaml.exists() else target_yml
            print(t("motion.chain_save.file_exists", path=existing))
            continue
        break

    seen_keys: list[str] = []
    for seg in chain_segments:
        tk = seg["task_key"]
        if tk not in seen_keys:
            seen_keys.append(tk)
    label_parts = [str((tasks.get(tk) or {}).get("label") or tk).strip() for tk in seen_keys]
    default_label = " -> ".join(label_parts)
    raw_label = input(t("motion.chain_save.label_prompt", default=default_label)).strip()
    chosen_label = raw_label or default_label

    raw_env = first_entry.get("env_scene")
    env_scene = str(raw_env).strip() if raw_env not in (None, "") else None
    yaml_data = build_chain_task_yaml_dict(
        task_key=chosen_key,
        label=chosen_label,
        segments=chain_segments,
        tasks=tasks,
        env_scene=env_scene,
    )
    save_chain_task_yaml(target_yaml, yaml_data)

    saved_entry: dict[str, Any] = {
        **yaml_data,
        "_config_path": str(target_yaml),
        "_config_dir": str(save_dir),
    }
    tasks[chosen_key] = saved_entry

    target_group = ""
    for gk, keys in (robot_entry.get("task_groups") or {}).items():
        if first_key in keys:
            target_group = gk
            break
    task_groups = robot_entry.setdefault("task_groups", {})
    group_keys = task_groups.setdefault(target_group, [])
    if chosen_key not in group_keys:
        group_keys.append(chosen_key)
        group_keys.sort()

    print(t("motion.chain_save.saved", task_key=chosen_key, path=target_yaml))
    return chosen_key, saved_entry


def run_motion_generation(
    *,
    workspace_dir: Path,
    robot_key: str | None = None,
    task_key: str | None = None,
    scene: str | None = None,
    object_resolution_json: Path | None = None,
    no_reset: bool = False,
    lang: str | None = None,
    ensure_ros2_stack: bool | None = None,
    motion_preset: str | None = None,
    nav_profile: str | None = None,
    new_terminal: bool = False,
    robots_root: Path | str | None = None,
    sim: str | None = None,
    motrix_socket: str | None = None,
    max_jobs: int | None = None,
    keep_sim: bool = False,
    isaac_physics: str | None = None,
    diag_dir: Path | str | None = None,
    no_diag: bool = False,
    restore_state_json: Path | str | None = None,
    save_state_json: Path | str | None = None,
    perturb_xy_m: float = 0.0,
    perturb_yaw_deg: float = 0.0,
    perturb_seed: int | None = None,
    runs: int | None = None,
    cinema_options: Any | None = None,
) -> None:
    set_language(resolve_language(cli_lang=lang, cached_lang=_load_cached_lang(workspace_dir)))
    from robot_action_composer.task_runtime.config.merged import (  # pyright: ignore[reportMissingImports]
        format_merged_queue_summary,
    )
    from robot_action_composer.cli.interactive import (  # pyright: ignore[reportMissingImports]
        prompt_positive_int,
        select_task_with_optional_group,
    )
    from robot_action_composer.ros_interface_utils import build_ros2_interface_from_robot_cfg  # pyright: ignore[reportMissingImports]
    from robot_action_composer.isaac_sim import SimTimeHelper  # pyright: ignore[reportMissingImports]
    from robot_action_composer.sim_backend import default_motrix_scene_socket

    socket_path = (
        Path(motrix_socket).expanduser() if motrix_socket else default_motrix_scene_socket()
    )

    registry = load_motion_entries(
        workspace_dir,
        robots_root=robots_root,
        default_robot_key=robot_key,
    )
    if not registry:
        raise RuntimeError(
            f"No motion-generation capable robot configs found from workspace {workspace_dir}.\n"
            "Run from examples/IsaacSim (contains robots/), or from a fa-project-usd project "
            "folder (contains env/ + robot.yaml + task_configs/). "
            "Pass --robots-root to point at the shared robot profiles."
        )

    cli_robot_key = robot_key
    if cli_robot_key is None and len(registry) == 1:
        cli_robot_key = next(iter(registry))
    cli_task_key = task_key
    cli_scene = scene
    cli_sim = str(sim).strip().lower() if sim is not None else None
    cli_max_jobs = max_jobs
    effective_max_jobs: int | None = cli_max_jobs

    if cli_robot_key is not None and cli_task_key is not None:
        if cli_robot_key not in registry:
            raise ValueError(f"Unknown robot key: {cli_robot_key!r}")
        robot_entry = registry[cli_robot_key]
        if cli_task_key not in robot_entry["tasks"]:
            raise ValueError(f"Unknown task key {cli_task_key!r} for robot {cli_robot_key!r}")
        task_entry = robot_entry["tasks"][cli_task_key]
        scene_presets_cli = task_entry["scene_presets"]
        if cli_scene is None:
            scene = str(task_entry.get("default_scene") or next(iter(scene_presets_cli)))
        else:
            scene = cli_scene
        if scene == "__all__" and _is_stream_task(task_entry):
            raise ValueError(f"Streaming task {cli_task_key!r} does not support scene '__all__'")
        if scene == "__all__" and is_chain_task(task_entry):
            raise ValueError(f"Chain task {cli_task_key!r} does not support scene '__all__'")
        if scene != "__all__" and scene not in scene_presets_cli:
            raise ValueError(f"Unknown scene {scene!r} for task {cli_task_key!r}")
        robot_key = cli_robot_key
        task_key = cli_task_key
        num_runs = max(1, int(runs)) if runs is not None else 1
        reset_env = not no_reset
        sim = cli_sim or "auto"
        entry_kind: Literal[
            "last_single",
            "last_chain",
            "interactive_single",
            "interactive_chain",
            "interactive_stream",
        ] = "interactive_single"
        chain_segments: list[_ChainSegmentDict] = []
        print(t("motion.title"))
        print("=" * 70)
        print(
            t(
                "motion.cli_selection",
                robot=robot_key,
                task=task_key,
                scene=scene,
                reset=t("motion.reset.yes") if reset_env else t("motion.reset.no"),
            )
        )
        if _is_stream_task(task_entry) and effective_max_jobs is not None:
            mj_display = (
                t("motion.stream.unlimited")
                if effective_max_jobs <= 0
                else str(effective_max_jobs)
            )
            print(f"[stream] max_jobs={mj_display}")
    else:
        print(t("motion.title"))
        print(t("motion.current_language", lang=_language_display_name(get_language())))
        record_on = _load_record_object_resolution_pref(workspace_dir)
        print(
            t(
                "motion.current_record_object_resolution",
                value=t("motion.reset.yes") if record_on else t("motion.reset.no"),
            )
        )
        ensure_on = _load_ensure_ros2_stack_pref(workspace_dir)
        print(
            t(
                "motion.current_ensure_ros2_stack",
                value=t("motion.reset.yes") if ensure_on else t("motion.reset.no"),
            )
        )
        print("=" * 70)

        if cli_robot_key is not None:
            if cli_robot_key not in registry:
                raise ValueError(f"Unknown robot key: {cli_robot_key!r}")
            preselected_robot_key: str | None = cli_robot_key
            pick_robot_first = False
        elif _is_multi_robot_scene_project(registry):
            preselected_robot_key = None
            pick_robot_first = True
        else:
            preselected_robot_key = None
            pick_robot_first = False

        if pick_robot_first:
            cached_last_robot = _load_motion_last(workspace_dir).get("last_robot_key")
            robot_keys = list(registry.keys())
            default_project_robot = (
                cached_last_robot
                if isinstance(cached_last_robot, str) and cached_last_robot in registry
                else robot_keys[0]
            )
        else:
            default_project_robot = ""

        while True:
            if pick_robot_first:
                preselected_robot_key = select_robot_from_registry(
                    title=t("motion.select_robot"),
                    registry=registry,
                    default_key=default_project_robot,
                    show_label=True,
                )
                default_project_robot = preselected_robot_key
            entry_kind, selected_last = _prompt_interactive_entry_kind(
                workspace_dir=workspace_dir,
                registry=registry,
                robot_key=preselected_robot_key,
                allow_back=pick_robot_first,
            )
            if entry_kind == "back":
                continue
            break

        robot_key_sel: str
        num_runs: int
        reset_env: bool
        robot_entry: dict[str, Any]
        task_key = ""
        scene = ""
        task_entry: dict[str, Any] | None = None
        chain_segments = []

        if entry_kind == "last_single" and selected_last:
            last = selected_last
            robot_key_sel = str(last["robot_key"])
            task_key = str(last["task_key"])
            scene = str(last["scene"])
            num_runs = int(last.get("num_runs", 1))
            reset_env = bool(last.get("reset_env", True))
            robot_entry = registry[robot_key_sel]
            task_entry = robot_entry["tasks"][task_key]
            robot_key = robot_key_sel
            if _is_stream_task(task_entry):
                num_runs = max(1, int(runs)) if runs is not None else 1
                effective_max_jobs = cli_max_jobs if cli_max_jobs is not None else last.get("max_jobs")
            else:
                effective_max_jobs = None
            _print_using_last_summary(last, registry=registry)
        elif entry_kind == "last_chain" and selected_last:
            last = selected_last
            robot_key_sel = str(last["robot_key"])
            num_runs = int(last.get("num_runs", 1))
            reset_env = bool(last.get("reset_env", True))
            robot_entry = registry[robot_key_sel]
            robot_key = robot_key_sel
            effective_max_jobs = None
            raw_segs = last.get("chain_segments")
            if not isinstance(raw_segs, list):
                raise RuntimeError("Last chain selection is invalid (missing chain_segments)")
            chain_segments = [
                {"task_key": str(s["task_key"]), "scene": str(s["scene"])}
                for s in raw_segs
                if isinstance(s, dict) and "task_key" in s and "scene" in s
            ]
            if not chain_segments:
                raise RuntimeError("Last chain selection is empty")
            _print_using_last_summary(last, registry=registry)
        else:
            if preselected_robot_key is not None:
                robot_key_sel = preselected_robot_key
            else:
                pick_registry = registry
                if entry_kind == "interactive_stream":
                    stream_registry = {
                        rk: rv
                        for rk, rv in registry.items()
                        if any(_is_stream_task(m) for m in (rv.get("tasks") or {}).values())
                    }
                    if stream_registry:
                        pick_registry = stream_registry
                robot_keys = list(pick_registry.keys())
                default_robot = "dobot_cr5" if "dobot_cr5" in pick_registry else robot_keys[0]
                robot_key_sel = select_robot_from_registry(
                    title=t("motion.select_robot"),
                    registry=pick_registry,
                    default_key=default_robot,
                )
            robot_entry = registry[robot_key_sel]
            robot_key = robot_key_sel

            if entry_kind == "interactive_chain":
                tasks_map = robot_entry["tasks"]
                chain_map = {k: m for k, m in tasks_map.items() if is_chain_task(m)}
                build_custom_chain = True
                if chain_map:
                    while True:
                        choice_options: dict[str, dict[str, Any]] = {
                            k: {
                                "label": str(m.get("label") or k).strip(),
                                "section": t("motion.task_section.existing_chain"),
                            }
                            for k, m in chain_map.items()
                        }
                        choice_options["__custom_chain__"] = {
                            "label": t("motion.custom_chain_option"),
                            "section": t("motion.task_section.custom_chain"),
                            "hide_key": True,
                        }
                        picked = select_option(
                            title=t("motion.select_chain_or_custom"),
                            options=choice_options,
                            default_key=next(iter(choice_options)),
                            allow_back=False,
                        )
                        if picked == "__custom_chain__":
                            break
                        chosen_entry = tasks_map[picked]
                        scene = _prompt_preset_for_task(chosen_entry, tasks_map=tasks_map)
                        if scene == "__back__":
                            continue
                        task_key = picked
                        task_entry = chosen_entry
                        entry_kind = "interactive_single"
                        chain_segments = []
                        num_runs, effective_max_jobs, reset_env = _prompt_run_params_for_task_entry(
                            chosen_entry,
                            scene=scene,
                            cli_max_jobs=cli_max_jobs,
                        )
                        build_custom_chain = False
                        break

                if build_custom_chain:
                    chain_segments = _prompt_chain_segments(robot_entry=robot_entry)
                    saved_chain = _maybe_save_chain_task_interactive(
                        robot_entry=robot_entry,
                        chain_segments=chain_segments,
                    )
                    if saved_chain is not None:
                        task_key, task_entry = saved_chain
                        scene = "default"
                        entry_kind = "interactive_single"
                        chain_segments = []
                    effective_max_jobs = None
                    num_runs = prompt_positive_int(
                        t("motion.chain_runs"),
                        default=1,
                        min_value=1,
                    )
                    if num_runs > 1:
                        reset_env = True
                        print(t("motion.chain_multi_reset"))
                    else:
                        reset_env = _select_yes_no(
                            title=t("motion.reset_first_segment"),
                            default_yes=True,
                        )
            elif entry_kind == "interactive_stream":
                tasks_map = robot_entry["tasks"]
                stream_map = {k: m for k, m in tasks_map.items() if _is_stream_task(m)}
                stream_options = {
                    key: {"label": str(meta.get("label") or key).strip()}
                    for key, meta in stream_map.items()
                }
                default_stream_key = next(iter(stream_options))
                while True:
                    task_key = select_task_with_optional_group(
                        title_group=t("motion.select_task_folder"),
                        title_task=t("motion.select_stream_task"),
                        tasks=stream_options,
                        task_groups=robot_entry.get("task_groups", {}),
                        default_task_key=default_stream_key,
                    )
                    task_entry = robot_entry["tasks"][task_key]
                    scene = _prompt_preset_for_task(task_entry, tasks_map=tasks_map)
                    if scene == "__back__":
                        continue
                    break

                entry_kind = "interactive_single"
                chain_segments = []
                num_runs, effective_max_jobs, reset_env = _prompt_run_params_for_task_entry(
                    task_entry,
                    scene=scene,
                    cli_max_jobs=cli_max_jobs,
                )
            else:
                tasks_map = robot_entry["tasks"]
                atomic_map = {
                    k: m for k, m in tasks_map.items() if not _is_orchestrated_task(m)
                }
                display_map = atomic_map if atomic_map else tasks_map
                task_options = {
                    key: {"label": _orchestrated_task_label(key, meta)}
                    for key, meta in display_map.items()
                }
                default_task_key = "pick_place" if "pick_place" in task_options else next(iter(task_options))
                while True:
                    task_key = select_task_with_optional_group(
                        title_group=t("motion.select_task_folder"),
                        title_task=t("motion.select_task"),
                        tasks=task_options,
                        task_groups=robot_entry.get("task_groups", {}),
                        default_task_key=default_task_key,
                    )
                    task_entry = robot_entry["tasks"][task_key]
                    scene = _prompt_preset_for_task(task_entry, tasks_map=tasks_map)
                    if scene == "__back__":
                        continue
                    break

                num_runs, effective_max_jobs, reset_env = _prompt_run_params_for_task_entry(
                    task_entry,
                    scene=scene,
                    cli_max_jobs=cli_max_jobs,
                )

        if cli_sim is not None:
            sim = cli_sim
        elif _has_running_simulator(socket_path):
            sim = "auto"
        else:
            sim = _prompt_sim_backend(default_sim="motrix")

    if entry_kind in ("last_chain", "interactive_chain"):
        _save_motion_last(
            workspace_dir=workspace_dir,
            robot_key=robot_key,
            num_runs=num_runs,
            reset_env=reset_env,
            mode="chain",
            chain_segments=chain_segments,
        )
    else:
        assert task_entry is not None
        if _is_stream_task(task_entry) and scene == "__all__":
            raise ValueError(f"Streaming task {task_key!r} does not support scene '__all__'")
        if is_chain_task(task_entry) and scene == "__all__":
            raise ValueError(f"Chain task {task_key!r} does not support scene '__all__'")
        _save_motion_last(
            workspace_dir=workspace_dir,
            robot_key=robot_key,
            task_key=task_key,
            scene=scene,
            num_runs=num_runs,
            reset_env=reset_env,
            mode="single",
            max_jobs=effective_max_jobs if _is_stream_task(task_entry) else None,
        )

    execution_chain_segments: list[_ChainSegmentDict]
    if entry_kind in ("last_chain", "interactive_chain"):
        execution_chain_segments = list(chain_segments)
    elif task_entry is not None and is_chain_task(task_entry):
        execution_chain_segments = [
            {"task_key": seg["task_key"], "scene": seg["scene"]}
            for seg in resolve_chain_segments(task_entry, scene=scene, tasks=robot_entry["tasks"])
        ]
    else:
        execution_chain_segments = []

    allowed = _merged_queue_allowed_keys()
    env_scene_path = _preflight_env_scene(
        robot_entry=robot_entry,
        task_entry=task_entry,
        entry_kind=entry_kind,
        chain_segments=execution_chain_segments,
        sim=sim,
    )
    import robot_action_composer.task_runtime.skills  # noqa: F401 - register built-in skills

    from robot_action_composer.hardware_detection import (
        detect_motion_environment_from_ros,
        detect_sim_backend_from_ros,
    )
    from robot_action_composer.sim_backend import (
        IsaacSimBackend,
        ManagedIsaacProcess,
        ManagedMotrixProcess,
        MotrixSocketBackend,
        default_motrix_scene_socket,
        probe_isaac_sim,
        probe_motrix_socket,
        use_sim_backend,
    )
    from robot_action_composer.task_runtime.context import SegmentContext  # pyright: ignore[reportMissingImports]
    from robot_action_composer.task_runtime.object_resolution_replay import build_object_resolution_session
    from robot_action_composer.task_runtime.runner import (  # pyright: ignore[reportMissingImports]
        run_task_queue,
        run_task_queue_on_connected_interface,
        run_task_queue_interactive_on_connected_interface,
        wait_background_judge_finalizers,
    )
    from robot_action_composer.record.time_helpers import WallTimeHelper
    from robot_action_composer.ros2_stack.ensure import ensure_ros2_stack_for_motion

    def _maybe_ensure_ros2_stack() -> None:
        ensure_task_key = task_key
        ensure_task_cfg: dict[str, Any] | None = task_entry
        if execution_chain_segments:
            ensure_task_key = execution_chain_segments[0]["task_key"]
            combined_blocks: list[Any] = []
            for seg in execution_chain_segments:
                seg_cfg = robot_entry["tasks"].get(seg["task_key"]) or {}
                combined_blocks.extend(seg_cfg.get("task_queue") or ())
            first_cfg = robot_entry["tasks"].get(ensure_task_key) or {}
            ensure_task_cfg = {**first_cfg, "task_queue": combined_blocks}
        if ensure_task_key and ensure_task_cfg is not None:
            # CLI --ensure / --no-ensure wins; otherwise preference (default: off).
            ensure_flag = (
                ensure_ros2_stack
                if ensure_ros2_stack is not None
                else _load_ensure_ros2_stack_pref(workspace_dir)
            )
            if ensure_flag:
                interactive_ensure = cli_robot_key is None or cli_task_key is None
                try:
                    ensure_ros2_stack_for_motion(
                        workspace_dir=workspace_dir,
                        robot_dir=resolve_robot_profile_dir(workspace_dir, robot_entry),
                        robot_key=robot_key,
                        task_groups=robot_entry.get("task_groups") or {},
                        task_key=ensure_task_key,
                        task_cfg=ensure_task_cfg,
                        task_group_dirs=robot_entry.get("task_group_dirs") or {},
                        scene_robot_yaml=robot_entry.get("project_robot_yaml"),
                        interactive=interactive_ensure,
                        ensure=True,
                        motion_preset=motion_preset,
                        nav_profile=nav_profile,
                        new_terminal=new_terminal,
                    )
                except Exception as exc:
                    print(f"[ros2-stack] ensure failed: {exc}")
                    raise

    sim_mode = str(sim or "auto").strip().lower()
    managed_motrix: ManagedMotrixProcess | None = None
    managed_isaac: ManagedIsaacProcess | None = None
    active_backend: Any = None
    cinema_sessions: list[Any] = []
    run_failed = False

    def _start_cinema_if_enabled(
        *,
        runtime_for_cinema: Any,
        task_key_for_cinema: str,
        scene_for_cinema: str,
        task_entry_for_cinema: Mapping[str, Any] | None,
    ) -> Any | None:
        if cinema_options is None or not getattr(cinema_options, "enabled", False):
            return None
        from robot_action_composer.task_runtime.cinematography import CinematographySession

        project_root = Path(str(robot_entry.get("scene_project") or workspace_dir))
        sdg_sock = getattr(managed_isaac, "sdg_socket_path", None) if managed_isaac is not None else None
        sess = CinematographySession(
            options=cinema_options,
            project_root=project_root,
            robot_key=robot_key,
            task_key=task_key_for_cinema,
            scene_name=scene_for_cinema,
            task_entry=task_entry_for_cinema,
            scene_usd=env_scene_path,
            sdg_socket_path=sdg_sock,
        )
        sess.prepare(runtime=runtime_for_cinema)
        cinema_sessions.append(sess)
        return sess

    try:
        if sim_mode in ("motrix", "motrix-headless"):
            if probe_motrix_socket(socket_path) is not None:
                print(f"[Motrix] attached to running SceneBridge at {socket_path}")
            else:
                if env_scene_path is None:
                    raise SystemExit(
                        "[Motrix] --sim motrix requires `env_scene` in task YAML "
                        f"(or a running fasim-motrix at {socket_path})."
                    )
                managed_motrix = ManagedMotrixProcess(
                    usd_path=env_scene_path,
                    socket_path=socket_path,
                    headless=(sim_mode == "motrix-headless"),
                    robot_key=robot_key,
                    no_atm=True,
                )
            active_backend = MotrixSocketBackend(socket_path)
            motion_environment: Literal["sim", "real"] = "sim"
        elif sim_mode in ("isaac", "isaac-headless", "isaac-newton", "isaac-newton-headless"):
            if probe_isaac_sim(timeout_sec=0.8):
                print("[Isaac] attached to running Isaac Sim")
                _maybe_ensure_ros2_stack()
            else:
                if env_scene_path is None:
                    raise SystemExit(
                        f"[Isaac] --sim {sim_mode} requires `env_scene` in task YAML "
                        "(or a running Isaac Sim with sim_control)."
                    )
                resolved_isaac_physics = (
                    isaac_physics
                    if isaac_physics is not None
                    else ("newton" if sim_mode.startswith("isaac-newton") else "physx")
                )
                managed_isaac = ManagedIsaacProcess(
                    usd_path=env_scene_path,
                    headless=sim_mode.endswith("-headless"),
                    physics=resolved_isaac_physics,
                    no_atm=True,
                    keep_alive=keep_sim,
                )
            active_backend = IsaacSimBackend()
            motion_environment = "sim"
        else:
            motrix_alive = sim_mode == "auto" and probe_motrix_socket(socket_path) is not None
            if motrix_alive:
                print(f"[Motrix] SceneBridge active at {socket_path}; skipping external ros2_stack ensure")
            else:
                _maybe_ensure_ros2_stack()

            if sim_mode == "auto":
                backend_kind = detect_sim_backend_from_ros()
                if backend_kind == "motrix":
                    if probe_motrix_socket(socket_path) is None:
                        raise RuntimeError(
                            "Detected motrix_ros2_control/MotrixSystem on ROS, but Motrix "
                            f"SceneBridge socket is unavailable at {socket_path}. Start "
                            "fasim-motrix with SceneBridge enabled or pass --motrix-socket."
                        )
                    active_backend = MotrixSocketBackend(socket_path)
                    motion_environment = "sim"
                elif backend_kind == "real":
                    motion_environment = "real"
                else:
                    active_backend = IsaacSimBackend()
                    motion_environment = "sim"
            else:
                motion_environment = detect_motion_environment_from_ros()
                active_backend = IsaacSimBackend() if motion_environment == "sim" else None

        if motion_environment == "real":
            if execution_chain_segments:
                raise ValueError("real object-resolution replay supports single task mode only")
            assert task_entry is not None
            if _is_stream_task(task_entry):
                raise ValueError("real object-resolution replay does not support streaming tasks")
            scene_presets: dict[str, dict[str, object]] = task_entry["scene_presets"]
            scenes_to_run = list(scene_presets.keys()) if scene == "__all__" else [scene]
            json_path = _prompt_object_resolution_json_path(
                workspace_dir=workspace_dir,
                robot_entry=robot_entry,
                robot_key=robot_key,
                task_key=task_key,
                scene=scene,
                override_path=object_resolution_json,
            )
            object_resolution = build_object_resolution_session(
                mode="replay",
                replay_json_path=str(json_path),
            )
            print(t("motion.real_replay", path=json_path))
            use_stamped = task_entry.get("use_stamped", True)
            interface = build_ros2_interface_from_robot_cfg(robot_entry["robot_cfg"])
            sim_time = WallTimeHelper()
            connected = False
            try:
                interface.connect()
                connected = True
                label = t("motion.real_replay_label")
                if scene == "__all__":
                    label += " (__all__)"
                print(t("motion.robot_connected", label=label))
                for scene_idx, scene_name in enumerate(scenes_to_run):
                    runtime, merged_queue = _build_runtime_for_scene(
                        task_entry=task_entry,
                        scene=scene_name,
                        allowed=allowed,
                    )
                    print(format_merged_queue_summary(scene_name, runtime))
                    print(
                        _section_header(
                            t(
                                "motion.real_replay_header",
                                index=scene_idx + 1,
                                total=len(scenes_to_run),
                                scene=scene_name,
                            )
                        )
                    )
                    if scene_idx > 0:
                        print(t("motion.real_all_no_reset"))
                    run_task_queue_interactive_on_connected_interface(
                        interface=interface,
                        sim_time=sim_time,
                        robot_cfg=robot_entry["robot_cfg"],
                        runtime=runtime,
                        blocks=merged_queue,
                        reset_env=False,
                        use_stamped=use_stamped,
                        use_isaac_base_pose=False,
                        not_first_scene_in_batch=(scene_idx > 0),
                        segment=SegmentContext(
                            index=scene_idx,
                            total=len(scenes_to_run),
                            same_task_as_prev=(scene_idx > 0),
                            same_task_as_next=(scene_idx + 1 < len(scenes_to_run)),
                            mode="batch",
                        ),
                        task_key=task_key,
                        scene=scene_name,
                        object_resolution=object_resolution,
                    )
            finally:
                sim_time.shutdown()
                if connected:
                    interface.disconnect()
                    print(t("motion.robot_disconnected"))
            return

        record_object_resolution_json = _resolve_record_object_resolution_json(
            workspace_dir=workspace_dir,
            object_resolution_json=object_resolution_json,
        )

        effective_diag_dir: Path | None = None
        if not no_diag:
            if diag_dir:
                effective_diag_dir = Path(diag_dir).expanduser()
            else:
                project_root = Path(str(robot_entry.get("scene_project") or workspace_dir))
                effective_diag_dir = project_root / ".diag" / "runs"

        loaded_restore_state: dict[str, Any] | None = None
        if restore_state_json:
            from robot_action_composer.task_runtime.world_state import load_world_state

            loaded_restore_state = load_world_state(restore_state_json)

        assert active_backend is not None
        with use_sim_backend(active_backend):
            if execution_chain_segments:
                for run_idx in range(num_runs):
                    interface = build_ros2_interface_from_robot_cfg(robot_entry["robot_cfg"])
                    sim_time = SimTimeHelper()
                    connected = False
                    try:
                        interface.connect()
                        connected = True
                        print(t("motion.chain_connected"))
                        prev_chain_task_key: str | None = None
                        grasp_offset_cache: dict[tuple[str, str], tuple[float, float, float]] = {}
                        chain_cinema: Any | None = None
                        for seg_idx, seg in enumerate(execution_chain_segments):
                            tk = seg["task_key"]
                            task_entry_seg = robot_entry["tasks"][tk]
                            use_stamped_seg = task_entry_seg.get("use_stamped", True)
                            scene_name = seg["scene"]
                            object_resolution = None
                            if record_object_resolution_json:
                                record_json_path = object_resolution_json or _default_object_resolution_json_output(
                                    workspace_dir=workspace_dir,
                                    robot_entry=robot_entry,
                                    robot_key=robot_key,
                                    task_key=tk,
                                    scene=scene_name,
                                    run_idx=run_idx,
                                )
                                object_resolution = build_object_resolution_session(
                                    mode="live",
                                    record_json_path=str(record_json_path),
                                )
                                print(t("motion.sim_recording", path=record_json_path))
                            consecutive_same_task_in_chain = (
                                prev_chain_task_key is not None and tk == prev_chain_task_key
                            )
                            runtime, merged_queue = _build_runtime_for_scene(
                                task_entry=task_entry_seg,
                                scene=scene_name,
                                allowed=allowed,
                            )
                            if seg_idx == 0:
                                chain_cinema = _start_cinema_if_enabled(
                                    runtime_for_cinema=runtime,
                                    task_key_for_cinema=task_key or tk,
                                    scene_for_cinema=scene_name,
                                    task_entry_for_cinema=task_entry or task_entry_seg,
                                )
                            print(format_merged_queue_summary(scene_name, runtime))
                            should_reset_env = reset_env and (seg_idx == 0)
                            print(
                                _section_header(
                                    t(
                                        "motion.chain_run_title",
                                        run=run_idx + 1,
                                        total_runs=num_runs,
                                        seg=seg_idx + 1,
                                        total_seg=len(execution_chain_segments),
                                        task=tk,
                                        scene=scene_name,
                                    )
                                )
                            )
                            if seg_idx > 0 and reset_env:
                                print(t("motion.chain_skip_reset_detail"))
                            if consecutive_same_task_in_chain:
                                print(
                                    t(
                                        "motion.chain_skip_blocks_detail",
                                        task=tk,
                                        scene=scene_name,
                                    )
                                )
                            seg_judge = resolve_task_judge_spec(task_entry_seg, scene=scene_name)
                            seg_kw: dict[str, Any] = {}
                            if seg_judge.enabled:
                                seg_kw["judge_spec"] = seg_judge
                                if effective_diag_dir is not None:
                                    seg_kw["diag_dir"] = effective_diag_dir
                                if env_scene_path is not None:
                                    seg_kw["scene_usd"] = env_scene_path
                            if loaded_restore_state is not None and seg_idx == 0:
                                seg_kw["restore_state"] = loaded_restore_state
                                seg_kw["perturb_xy_m"] = float(perturb_xy_m)
                                seg_kw["perturb_yaw_deg"] = float(perturb_yaw_deg)
                                if perturb_seed is not None:
                                    seg_kw["perturb_seed"] = int(perturb_seed) + run_idx
                            if save_state_json and seg_idx == len(execution_chain_segments) - 1:
                                seg_kw["save_state_path"] = save_state_json
                            if chain_cinema is not None:
                                seg_kw["pre_block_hook"] = chain_cinema.pre_block_hook
                                seg_kw["post_block_hook"] = chain_cinema.post_block_hook
                            same_task_as_next_in_chain = (
                                seg_idx + 1 < len(execution_chain_segments)
                                and execution_chain_segments[seg_idx + 1]["task_key"] == tk
                            )
                            run_task_queue_on_connected_interface(
                                interface=interface,
                                sim_time=sim_time,
                                robot_cfg=robot_entry["robot_cfg"],
                                runtime=runtime,
                                blocks=merged_queue,
                                reset_env=should_reset_env,
                                use_stamped=use_stamped_seg,
                                consecutive_same_task_in_chain=consecutive_same_task_in_chain,
                                segment=SegmentContext(
                                    index=seg_idx,
                                    total=len(execution_chain_segments),
                                    same_task_as_prev=consecutive_same_task_in_chain,
                                    same_task_as_next=same_task_as_next_in_chain,
                                    mode="chain",
                                ),
                                task_key=tk,
                                scene=scene_name,
                                object_resolution=object_resolution,
                                grasp_offset_cache=grasp_offset_cache,
                                **seg_kw,
                            )
                            prev_chain_task_key = tk
                    finally:
                        # Let async judges finish their observation windows while the take is still recording.
                        wait_background_judge_finalizers()
                        if chain_cinema is not None:
                            chain_cinema.stop()
                        sim_time.shutdown()
                        if connected:
                            interface.disconnect()
                            print(t("motion.robot_disconnected"))
            else:
                assert task_entry is not None
                scene_presets = task_entry["scene_presets"]
                use_stamped = task_entry.get("use_stamped", True)
                if _is_stream_task(task_entry):
                    from robot_action_composer.task_runtime.stream import run_stream_task

                    run_stream_task(
                        robot_cfg=robot_entry["robot_cfg"],
                        task_entry=task_entry,
                        scene=scene,
                        allowed=allowed,
                        reset_env=reset_env,
                        use_stamped=use_stamped,
                        task_key=task_key,
                        robot_key=robot_key,
                        max_jobs_override=effective_max_jobs,
                    )
                else:
                    scenes_to_run = list(scene_presets.keys()) if scene == "__all__" else [scene]

                    run_all_scenes = len(scenes_to_run) > 1
                    for run_idx in range(num_runs):
                        object_resolution = None
                        if record_object_resolution_json:
                            record_json_path = object_resolution_json or _default_object_resolution_json_output(
                                workspace_dir=workspace_dir,
                                robot_entry=robot_entry,
                                robot_key=robot_key,
                                task_key=task_key,
                                scene=scenes_to_run[0] if not run_all_scenes else "__all__",
                                run_idx=run_idx,
                            )
                            object_resolution = build_object_resolution_session(
                                mode="live",
                                record_json_path=str(record_json_path),
                            )
                            print(t("motion.sim_recording", path=record_json_path))

                        if run_all_scenes:
                            interface = build_ros2_interface_from_robot_cfg(robot_entry["robot_cfg"])
                            sim_time = SimTimeHelper()
                            connected = False
                            batch_cinema: Any | None = None
                            try:
                                interface.connect()
                                connected = True
                                print(t("motion.all_scenes_connected"))
                                grasp_offset_cache = {}
                                for scene_idx, scene_name in enumerate(scenes_to_run):
                                    runtime, merged_queue = _build_runtime_for_scene(
                                        task_entry=task_entry, scene=scene_name, allowed=allowed
                                    )
                                    if scene_idx == 0:
                                        batch_cinema = _start_cinema_if_enabled(
                                            runtime_for_cinema=runtime,
                                            task_key_for_cinema=task_key,
                                            scene_for_cinema="all",
                                            task_entry_for_cinema=task_entry,
                                        )
                                    print(format_merged_queue_summary(scene_name, runtime))
                                    should_reset_env = reset_env and (scene_idx == 0)
                                    not_first_scene_in_batch = scene_idx > 0
                                    print(
                                        _section_header(
                                            t(
                                                "motion.all_scenes_header",
                                                run=run_idx + 1,
                                                total=num_runs,
                                                index=scene_idx + 1,
                                                total_scenes=len(scenes_to_run),
                                                scene=scene_name,
                                            )
                                        )
                                    )
                                    if scene_idx > 0 and reset_env:
                                        print(t("motion.all_scenes_skip_reset"))
                                    if not_first_scene_in_batch:
                                        print(t("motion.all_scenes_skip_blocks"))
                                    seg_judge = resolve_task_judge_spec(task_entry, scene=scene_name)
                                    seg_kw: dict[str, Any] = {}
                                    if seg_judge.enabled:
                                        seg_kw["judge_spec"] = seg_judge
                                        if effective_diag_dir is not None:
                                            seg_kw["diag_dir"] = effective_diag_dir
                                        if env_scene_path is not None:
                                            seg_kw["scene_usd"] = env_scene_path
                                    if loaded_restore_state is not None and scene_idx == 0:
                                        seg_kw["restore_state"] = loaded_restore_state
                                        seg_kw["perturb_xy_m"] = float(perturb_xy_m)
                                        seg_kw["perturb_yaw_deg"] = float(perturb_yaw_deg)
                                        if perturb_seed is not None:
                                            seg_kw["perturb_seed"] = int(perturb_seed) + run_idx
                                    if save_state_json and scene_idx == len(scenes_to_run) - 1:
                                        seg_kw["save_state_path"] = save_state_json
                                    if batch_cinema is not None:
                                        seg_kw["pre_block_hook"] = batch_cinema.pre_block_hook
                                        seg_kw["post_block_hook"] = batch_cinema.post_block_hook
                                    run_task_queue_on_connected_interface(
                                        interface=interface,
                                        sim_time=sim_time,
                                        robot_cfg=robot_entry["robot_cfg"],
                                        runtime=runtime,
                                        blocks=merged_queue,
                                        reset_env=should_reset_env,
                                        use_stamped=use_stamped,
                                        not_first_scene_in_batch=not_first_scene_in_batch,
                                        segment=SegmentContext(
                                            index=scene_idx,
                                            total=len(scenes_to_run),
                                            same_task_as_prev=(scene_idx > 0),
                                            same_task_as_next=(scene_idx + 1 < len(scenes_to_run)),
                                            mode="batch",
                                        ),
                                        task_key=task_key,
                                        scene=scene_name,
                                        object_resolution=object_resolution,
                                        grasp_offset_cache=grasp_offset_cache,
                                        **seg_kw,
                                    )
                            finally:
                                wait_background_judge_finalizers()
                                if batch_cinema is not None:
                                    batch_cinema.stop()
                                sim_time.shutdown()
                                if connected:
                                    interface.disconnect()
                                    print(t("motion.robot_disconnected"))
                        else:
                            scene_name = scenes_to_run[0]
                            runtime, merged_queue = _build_runtime_for_scene(
                                task_entry=task_entry, scene=scene_name, allowed=allowed
                            )
                            print(format_merged_queue_summary(scene_name, runtime))
                            print(
                                _section_header(
                                    t(
                                        "motion.single_scene_header",
                                        run=run_idx + 1,
                                        total=num_runs,
                                        scene=scene_name,
                                    )
                                )
                            )
                            single_judge = resolve_task_judge_spec(task_entry, scene=scene_name)
                            single_kw: dict[str, Any] = {}
                            if single_judge.enabled:
                                single_kw["judge_spec"] = single_judge
                                if effective_diag_dir is not None:
                                    single_kw["diag_dir"] = effective_diag_dir
                                if env_scene_path is not None:
                                    single_kw["scene_usd"] = env_scene_path
                            if loaded_restore_state is not None:
                                single_kw["restore_state"] = loaded_restore_state
                                single_kw["perturb_xy_m"] = float(perturb_xy_m)
                                single_kw["perturb_yaw_deg"] = float(perturb_yaw_deg)
                                if perturb_seed is not None:
                                    single_kw["perturb_seed"] = int(perturb_seed) + run_idx
                            if save_state_json:
                                single_kw["save_state_path"] = save_state_json
                            single_cinema = _start_cinema_if_enabled(
                                runtime_for_cinema=runtime,
                                task_key_for_cinema=task_key,
                                scene_for_cinema=scene_name,
                                task_entry_for_cinema=task_entry,
                            )
                            if single_cinema is not None:
                                single_kw["pre_block_hook"] = single_cinema.pre_block_hook
                                single_kw["post_block_hook"] = single_cinema.post_block_hook
                            try:
                                run_task_queue(
                                    robot_cfg=robot_entry["robot_cfg"],
                                    runtime=runtime,
                                    blocks=merged_queue,
                                    reset_env=reset_env,
                                    use_stamped=use_stamped,
                                    task_key=task_key,
                                    scene=scene_name,
                                    object_resolution=object_resolution,
                                    **single_kw,
                                )
                            finally:
                                if single_cinema is not None:
                                    single_cinema.stop()
    except BaseException:
        run_failed = True
        raise
    finally:
        for sess in cinema_sessions:
            try:
                sess.stop()
            except Exception as exc:  # noqa: BLE001
                print(f"[Cinema] WARN stop during cleanup failed: {exc}", flush=True)
        if isinstance(active_backend, IsaacSimBackend):
            active_backend.close()
        if managed_motrix is not None:
            if keep_sim:
                print(
                    f"[Motrix] --keep-sim enabled; leaving fasim-motrix running "
                    f"(socket={socket_path}, log={managed_motrix.log_path})",
                    flush=True,
                )
            else:
                managed_motrix.close()
        if managed_isaac is not None:
            managed_isaac.close()
        if cinema_sessions and run_failed:
            import shlex

            for sess in cinema_sessions:
                if getattr(sess, "pass1_result", None) and sess.pass1_result.get("ok"):
                    try:
                        pretty = " ".join(shlex.quote(c) for c in sess.build_render_command())
                        print(f"[Cinema] Pass 1 take preserved despite task error; render with:\n  {pretty}", flush=True)
                    except Exception:  # noqa: BLE001
                        pass

    if cinema_sessions and not run_failed:
        for sess in cinema_sessions:
            rc = sess.render_offline()
            if rc != 0:
                raise SystemExit(f"[Cinema] Pass 2 offline render failed (exit code {rc})")


def resolve_workspace_dir(path: Path | None) -> Path:
    if path is None:
        return Path.cwd()
    return path.expanduser().resolve()


def _preflight_env_scene(
    *,
    robot_entry: dict[str, Any],
    task_entry: dict[str, Any] | None,
    entry_kind: str,
    chain_segments: list[Any],
    sim: str = "auto",
) -> Path | None:
    """Print (and validate) which USD scene the selected task expects and return it.

    Only USD project workspaces declare ``env_scene``; legacy ``examples/IsaacSim``
    workspaces keep the manual workflow and print nothing.
    """
    from robot_action_composer.task_config_io import resolve_env_scene

    scene_project = robot_entry.get("scene_project")
    if not scene_project:
        return None
    project_root = Path(str(scene_project))

    cfg = task_entry
    if (cfg is None or not cfg.get("env_scene")) and chain_segments:
        first = chain_segments[0]
        first_key = str(first.get("task_key") if isinstance(first, dict) else "")
        fallback_cfg = (robot_entry.get("tasks") or {}).get(first_key)
        if fallback_cfg is not None:
            cfg = fallback_cfg
    if cfg is None:
        return None

    try:
        resolved = resolve_env_scene(
            cfg,
            project_root=project_root,
            default_env_scene=robot_entry.get("default_env_scene"),
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"[scene] {exc}") from None
    if resolved is None:
        print(f"[scene] task has no env_scene; open a USD under {project_root / 'env'} manually")
        return None
    try:
        display = resolved.relative_to(project_root)
    except ValueError:
        display = resolved
    if str(sim or "auto").strip().lower() in _LAUNCHABLE_SIM_MODES:
        print(f"[scene] USD scene: {display}")
    else:
        print(f"[scene] open in simulator (Isaac Sim Play / fasim-motrix --usd): {display}")
    return resolved


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Motion generation launcher")
    parser.add_argument(
        "--workspace",
        type=str,
        default=None,
        help="Workspace root: legacy dir containing robots/, or a fa-project-usd project dir (env/)",
    )
    parser.add_argument(
        "--robots-root",
        type=str,
        default=None,
        help="Shared robot profile root (default: <workspace>/robots or the scene robot.yaml robots_root)",
    )
    parser.add_argument("--robot", type=str, default=None, help="Robot key (e.g. dobot_cr5)")
    parser.add_argument("--task-key", type=str, default=None, help="Task key (e.g. pick_place)")
    parser.add_argument(
        "--scene",
        type=str,
        default=None,
        help="Scene preset name (defaults to task default_scene)",
    )
    parser.add_argument(
        "--object-resolution-json",
        dest="object_resolution_json",
        type=str,
        default=None,
        help="Optional override path for object-resolution JSON (sim: write; real: read)",
    )
    parser.add_argument("--no-reset", action="store_true", help="Skip environment reset (CLI mode only)")
    parser.add_argument(
        "--lang",
        type=str,
        default=None,
        choices=("zh", "en"),
        help="UI language: zh (Chinese) or en (English); default from MOTION_GENERATION_LANG or LANG",
    )
    parser.set_defaults(ensure_ros2_stack=None)
    ensure_group = parser.add_mutually_exclusive_group()
    ensure_group.add_argument(
        "--ensure-ros2-stack",
        dest="ensure_ros2_stack",
        action="store_const",
        const=True,
        help="Ensure motion/navigation ROS2 launches before connecting",
    )
    ensure_group.add_argument(
        "--no-ensure-ros2-stack",
        dest="ensure_ros2_stack",
        action="store_const",
        const=False,
        help="Do not auto-start motion/navigation ROS2 launches",
    )
    parser.add_argument(
        "--motion-preset",
        type=str,
        default=None,
        choices=("ocs2-fullbody", "ocs2-split-body", "ocs2-demo"),
        help="Override motion.preset when ensuring ros2_stack",
    )
    parser.add_argument(
        "--nav-profile",
        type=str,
        default=None,
        choices=("default", "map_only"),
        help="Override navigation.profile when ensuring ros2_stack",
    )
    parser.add_argument(
        "--new-terminal",
        action="store_true",
        help="Try spawning ros2_stack launches in a GUI terminal",
    )
    parser.add_argument(
        "--sim",
        type=str,
        default=None,
        choices=("auto", *_LAUNCHABLE_SIM_MODES),
        help="Simulation backend: auto-detect from ROS/socket, or attach/launch motrix, isaac (PhysX), or isaac-newton (interactive prompt if omitted)",
    )
    parser.add_argument(
        "--motrix-socket",
        type=str,
        default=None,
        help="Override Motrix SceneBridge Unix socket path",
    )
    parser.add_argument(
        "--keep-sim",
        action="store_true",
        default=False,
        help="Keep auto-launched simulator running after task completion",
    )
    parser.add_argument(
        "--isaac-physics",
        type=str,
        default=None,
        choices=("physx", "newton"),
        help="Override Isaac Sim physics engine when auto-launching",
    )
    parser.add_argument(
        "--max-jobs",
        type=int,
        default=None,
        help="Override stream.policy.max_jobs for streaming tasks (0 = unlimited)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=None,
        help="Number of runs in non-interactive CLI mode (default: 1)",
    )
    parser.add_argument(
        "--diag-dir",
        type=str,
        default=None,
        help="Directory for automatic judge diagnostic report.json output (default: <project>/.diag/runs)",
    )
    parser.add_argument(
        "--no-diag",
        action="store_true",
        default=False,
        help="Disable automatic judge diagnostic report.json output",
    )
    parser.add_argument(
        "--judge-mode",
        dest="judge_mode",
        choices=("async", "blocking", "off"),
        default=None,
        help="Override task judge mode: async (non-blocking observer, default), blocking (legacy settle wait), off",
    )
    parser.add_argument(
        "--no-judge",
        dest="no_judge",
        action="store_true",
        default=False,
        help="Disable the task judge entirely (same as --judge-mode off)",
    )
    parser.add_argument(
        "--restore-state",
        dest="restore_state",
        type=str,
        default=None,
        help="Teleport scene objects from a rac.world_state.v1 JSON (e.g. from motion-preflight --emit-states)",
    )
    parser.add_argument(
        "--save-state",
        dest="save_state",
        type=str,
        default=None,
        help="Save live object poses + robot base to a rac.world_state.v1 JSON at the end of execution",
    )
    parser.add_argument(
        "--perturb-xy",
        dest="perturb_xy",
        type=float,
        default=0.0,
        help="Random uniform XY perturbation (m) applied to restored bodies per run (default: 0.0)",
    )
    parser.add_argument(
        "--perturb-yaw",
        dest="perturb_yaw",
        type=float,
        default=0.0,
        help="Random uniform yaw perturbation (deg) applied to restored bodies per run (default: 0.0)",
    )
    parser.add_argument(
        "--perturb-seed",
        dest="perturb_seed",
        type=int,
        default=None,
        help="Optional RNG seed for reproducible --perturb-xy/--perturb-yaw stress tests",
    )
    parser.add_argument(
        "--record-video",
        dest="record_video",
        nargs="?",
        const="__AUTO__",
        default=None,
        help="Record cinematography demo video (optional MP4 or directory path; default under <project>/.diag/cinema/)",
    )
    parser.add_argument(
        "--cinema-mode",
        dest="cinema_mode",
        type=str,
        default="two-stage",
        choices=("two-stage", "record-only", "live"),
        help="Cinematography mode: two-stage (Pass 1 pose capture + Pass 2 offline RTX/PT render), record-only, or live",
    )
    parser.add_argument(
        "--camera-script",
        dest="camera_script",
        type=str,
        default=None,
        help="Optional declarative cinematography YAML (defaults to task inline cinematography or <task>.camera.yaml)",
    )
    parser.add_argument(
        "--cinema-quality",
        dest="cinema_quality",
        type=str,
        default=None,
        choices=("fast", "hd", "balanced", "high", "ultra"),
        help="Pass 2 render quality preset: fast (RTPT DLSS), hd (RTPT native DLAA), balanced (PT 8spp), high (PT 16spp), ultra (PT 32spp)",
    )
    parser.add_argument(
        "--cinema-rendermode",
        dest="cinema_rendermode",
        type=str,
        default=None,
        choices=("RealTimePathTracing", "RaytracedLighting", "PathTracing"),
        help="Override Pass 2 RTX render mode",
    )
    parser.add_argument(
        "--cinema-subframes",
        dest="cinema_subframes",
        type=int,
        default=None,
        help="Override Pass 2 rt_subframes per rendered frame",
    )
    parser.add_argument(
        "--cinema-fps",
        dest="cinema_fps",
        type=int,
        default=None,
        help="Constant simulation-time video FPS (default: camera script fps or 30)",
    )
    parser.add_argument(
        "--cinema-res",
        dest="cinema_res",
        type=str,
        default=None,
        help="Output video resolution WxH (e.g. 1280x720 or 1920x1080)",
    )
    parser.add_argument(
        "--cinema-take-dir",
        dest="cinema_take_dir",
        type=str,
        default=None,
        help="Explicit directory to store Pass 1 stage_track.npz & cues.json",
    )
    parser.add_argument(
        "--cinema-no-pip",
        dest="cinema_no_pip",
        action="store_true",
        default=False,
        help="Disable Picture-in-Picture robot view overlay during Pass 2 render",
    )
    parser.add_argument(
        "--cinema-no-subtitles",
        dest="cinema_no_subtitles",
        action="store_true",
        default=False,
        help="Disable stage title & simulation-time HUD during Pass 2 render",
    )
    parser.add_argument(
        "--cinema-no-post",
        dest="cinema_no_post",
        action="store_true",
        default=False,
        help="Disable cinematic optical post-processing (DoF/Bloom/Vignette) during Pass 2 render",
    )
    parser.add_argument(
        "--cinema-variant",
        dest="cinema_variants",
        action="append",
        default=None,
        help="Override USD variant in Pass 2: /Prim/Path:VariantSet=Selection (repeatable, e.g. /World/scene:background=warehouse)",
    )
    parser.add_argument(
        "--cinema-preview-keyframes",
        dest="cinema_preview_keyframes",
        action="store_true",
        default=False,
        help="In Pass 2, render 1 keyframe PNG per shot + contact_sheet.png instead of full MP4",
    )
    parser.add_argument(
        "--cinema-socket",
        dest="cinema_socket",
        type=str,
        default=None,
        help="Override fasim.replicator.sdg Unix socket path (capture.sock)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Enable verbose debug logs (or set RAC_VERBOSE=1)",
    )
    return parser.parse_args()


def main() -> None:
    from robot_action_composer.discovery.workspace_layout import WorkspaceLayoutError
    from robot_action_composer.grasp_generation.preflight import warn_motion_environment
    from robot_action_composer.task_runtime.log_utils import set_verbose

    warn_motion_environment()
    args = _parse_args()
    if getattr(args, "verbose", False):
        set_verbose(True)
    judge_mode = "off" if getattr(args, "no_judge", False) else getattr(args, "judge_mode", None)
    if judge_mode:
        import os

        os.environ["RAC_JUDGE_MODE"] = str(judge_mode)
        print(f"[Judge] mode override: {judge_mode}")
    workspace_dir = resolve_workspace_dir(Path(args.workspace) if args.workspace else None)
    json_path = (
        Path(args.object_resolution_json).expanduser() if args.object_resolution_json else None
    )
    from robot_action_composer.task_runtime.cinematography import CinemaOptions

    cinema_options = CinemaOptions.from_cli(
        record_video=args.record_video,
        cinema_mode=args.cinema_mode,
        camera_script=args.camera_script,
        cinema_quality=args.cinema_quality,
        cinema_rendermode=args.cinema_rendermode,
        cinema_subframes=args.cinema_subframes,
        cinema_fps=args.cinema_fps,
        cinema_res=args.cinema_res,
        cinema_take_dir=args.cinema_take_dir,
        cinema_no_pip=args.cinema_no_pip,
        cinema_no_subtitles=args.cinema_no_subtitles,
        cinema_no_post=args.cinema_no_post,
        cinema_variants=args.cinema_variants,
        cinema_preview_keyframes=args.cinema_preview_keyframes,
        cinema_socket=args.cinema_socket,
    )
    try:
        run_motion_generation(
            workspace_dir=workspace_dir,
            robot_key=args.robot,
            task_key=args.task_key,
            scene=args.scene,
            object_resolution_json=json_path,
            no_reset=args.no_reset,
            lang=args.lang,
            ensure_ros2_stack=args.ensure_ros2_stack,
            motion_preset=args.motion_preset,
            nav_profile=args.nav_profile,
            new_terminal=args.new_terminal,
            robots_root=args.robots_root,
            sim=args.sim,
            motrix_socket=args.motrix_socket,
            max_jobs=args.max_jobs,
            keep_sim=args.keep_sim,
            isaac_physics=args.isaac_physics,
            diag_dir=args.diag_dir,
            no_diag=args.no_diag,
            restore_state_json=args.restore_state,
            save_state_json=args.save_state,
            perturb_xy_m=args.perturb_xy,
            perturb_yaw_deg=args.perturb_yaw,
            perturb_seed=args.perturb_seed,
            runs=args.runs,
            cinema_options=cinema_options,
        )
    except WorkspaceLayoutError as exc:
        raise SystemExit(f"[workspace] {exc}") from None


if __name__ == "__main__":
    main()
