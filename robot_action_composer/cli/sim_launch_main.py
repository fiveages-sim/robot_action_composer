#!/usr/bin/env python3
"""Interactive project-level simulator launcher (``fasim-launch``)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from typing import Any, Mapping, Sequence

from robot_action_composer.cli.i18n import (
    Lang,
    normalize_lang,
    resolve_language,
    set_language,
    t,
)
from robot_action_composer.cli.interactive import select_from_list, select_option
from robot_action_composer.sim_backend import (
    default_motrix_scene_socket,
    find_fasim_isaac_full_runner,
    find_fasim_motrix_bin,
    probe_motrix_socket,
)
from robot_action_composer.task_config_io import iter_env_scenes

_SIM_LAST_FILENAME = ".sim_last.json"
_SIM_HISTORY_MAX = 3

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


def _split_passthrough(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split CLI args on the first ``--`` into launcher args and backend passthrough args."""
    items = list(argv)
    if "--" not in items:
        return items, []
    idx = items.index("--")
    return items[:idx], items[idx + 1 :]


def _has_flag(args: Sequence[str], *flags: str) -> bool:
    for token in args:
        for flag in flags:
            if token == flag or token.startswith(f"{flag}="):
                return True
    return False


def _load_cached_lang(workspace_dir: Path) -> Lang | None:
    """Reuse language preference from ``motion-generation`` (``.motion_last.json``)."""
    path = workspace_dir / ".motion_last.json"
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    if not isinstance(raw, dict):
        return None
    lang = raw.get("lang")
    if not isinstance(lang, str):
        return None
    try:
        return normalize_lang(lang)
    except ValueError:
        return None


def _sim_last_file(workspace_dir: Path) -> Path:
    return workspace_dir / _SIM_LAST_FILENAME


def _display_scene_path(usd_path: Path, *, workspace_dir: Path) -> str:
    try:
        return usd_path.resolve().relative_to(workspace_dir.resolve()).as_posix()
    except ValueError:
        return str(usd_path.resolve())


def _resolve_usd_candidate(raw_usd: str, *, workspace_dir: Path) -> Path:
    cand = Path(raw_usd).expanduser()
    if not cand.is_absolute():
        cand = workspace_dir / cand
    return cand.resolve()


def _entry_identity(entry: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        str(entry.get("usd") or ""),
        str(entry.get("sim") or ""),
        bool(entry.get("ros2_control", True)),
        str(entry.get("robot") or ""),
        tuple(str(x) for x in (entry.get("extra_args") or ())),
    )


def _load_sim_history(workspace_dir: Path) -> list[dict[str, Any]]:
    path = _sim_last_file(workspace_dir)
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return []
    if not isinstance(raw, dict):
        return []
    items = raw.get("history")
    if not isinstance(items, list):
        return []

    valid: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_usd = item.get("usd")
        sim = item.get("sim")
        if not isinstance(raw_usd, str) or not raw_usd.strip():
            continue
        if not isinstance(sim, str) or sim not in _LAUNCHABLE_SIM_MODES:
            continue
        resolved = _resolve_usd_candidate(raw_usd.strip(), workspace_dir=workspace_dir)
        if not resolved.is_file():
            continue
        raw_robot = item.get("robot")
        robot_str = str(raw_robot).strip() if isinstance(raw_robot, str) and raw_robot.strip() else None
        raw_extra = item.get("extra_args")
        extra_list = (
            [str(x) for x in raw_extra if isinstance(x, (str, int, float))]
            if isinstance(raw_extra, list)
            else []
        )
        cleaned: dict[str, Any] = {
            "usd": _display_scene_path(resolved, workspace_dir=workspace_dir),
            "resolved_usd": str(resolved),
            "sim": sim,
            "ros2_control": bool(item.get("ros2_control", True)),
            "robot": robot_str,
            "extra_args": extra_list,
        }
        ident = _entry_identity(cleaned)
        if ident in seen:
            continue
        seen.add(ident)
        valid.append(cleaned)
        if len(valid) >= _SIM_HISTORY_MAX:
            break
    return valid


def _save_sim_history(
    workspace_dir: Path,
    *,
    usd_path: Path,
    sim: str,
    ros2_control: bool,
    robot: str | None,
    extra_args: Sequence[str],
) -> None:
    existing = _load_sim_history(workspace_dir)
    stored: dict[str, Any] = {
        "usd": _display_scene_path(usd_path, workspace_dir=workspace_dir),
        "sim": str(sim),
        "ros2_control": bool(ros2_control),
        "robot": str(robot).strip() if robot and str(robot).strip() else None,
        "extra_args": [str(x) for x in extra_args],
    }
    new_ident = _entry_identity(stored)
    merged: list[dict[str, Any]] = [stored]
    for prev in existing:
        cleaned_prev = {
            "usd": prev["usd"],
            "sim": prev["sim"],
            "ros2_control": prev["ros2_control"],
            "robot": prev.get("robot"),
            "extra_args": list(prev.get("extra_args") or ()),
        }
        if _entry_identity(cleaned_prev) != new_ident:
            merged.append(cleaned_prev)
        if len(merged) >= _SIM_HISTORY_MAX:
            break

    path = _sim_last_file(workspace_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"history": merged}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except OSError:
        pass


def build_sim_launch_command(
    *,
    usd_path: Path,
    sim: str,
    socket_path: Path,
    ros2_control: bool = True,
    robot_key: str | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Build the underlying ``fasim-motrix`` or ``FaSim-Isaac/tools/launch_scene.sh`` CLI command."""
    resolved_usd = Path(usd_path).expanduser().resolve()
    sim_mode = str(sim).strip().lower()
    passthrough = [str(x) for x in extra_args]

    if sim_mode in ("motrix", "motrix-headless"):
        cmd = [
            str(find_fasim_motrix_bin()),
            "run",
            "--usd",
            str(resolved_usd),
        ]
        if ros2_control:
            if not _has_flag(passthrough, "--ros2-control"):
                cmd.append("--ros2-control")
            if not _has_flag(passthrough, "--scene-socket", "--no-scene-socket"):
                cmd.extend(["--scene-socket", str(socket_path)])
        if robot_key and not _has_flag(passthrough, "--robot"):
            cmd.extend(["--robot", str(robot_key).strip()])
        if sim_mode == "motrix-headless" and not _has_flag(passthrough, "--headless"):
            cmd.append("--headless")
        cmd.extend(passthrough)
        return cmd

    if sim_mode in ("isaac", "isaac-headless", "isaac-newton", "isaac-newton-headless"):
        cmd = [
            str(find_fasim_isaac_full_runner()),
            "-y",
            "--usd",
            str(resolved_usd),
        ]
        if sim_mode.endswith("-headless") and not _has_flag(passthrough, "--headless"):
            cmd.append("--headless")
        physics = "newton" if sim_mode.startswith("isaac-newton") else "physx"
        if not _has_flag(passthrough, "--physics"):
            cmd.extend(["--physics", physics])
        asset_region = os.environ.get("FASIM_ISAAC_ASSET_REGION", "").strip().lower()
        if asset_region and not _has_flag(passthrough, "--asset-region"):
            cmd.extend(["--asset-region", asset_region])
        cmd.extend(passthrough)
        return cmd

    raise ValueError(f"Unsupported simulation backend: {sim!r}")


def _prompt_recent_or_new(
    history: Sequence[Mapping[str, Any]],
    *,
    has_cli_extra: bool,
) -> dict[str, Any] | None:
    """Return a chosen history entry, or ``None`` for a new scene/backend selection."""
    print(f"\n{t('sim_launch.select_mode')}")
    for idx, entry in enumerate(history, start=1):
        sim = str(entry["sim"])
        sim_label = t(_SIM_LABEL_KEYS[sim]) if sim in _SIM_LABEL_KEYS else sim
        extras: list[str] = []
        if sim.startswith("motrix") and not entry.get("ros2_control", True):
            extras.append("no-ros2-control")
        if entry.get("robot"):
            extras.append(f"robot={entry['robot']}")
        saved_extra = entry.get("extra_args") or []
        if saved_extra and not has_cli_extra:
            extras.append(" ".join(str(x) for x in saved_extra))
        extra_str = f" ({', '.join(extras)})" if extras else ""
        print(t("sim_launch.recent_item", index=idx, scene=entry["usd"], sim=sim_label, extra=extra_str))

    new_idx = len(history) + 1
    print(t("sim_launch.new_launch", index=new_idx))
    raw = input(t("sim_launch.select_prompt", max_n=new_idx)).strip()
    if raw == "":
        return dict(history[0])
    if raw.isdigit():
        num = int(raw)
        if 1 <= num <= len(history):
            return dict(history[num - 1])
        if num == new_idx:
            return None
    print(t("option.invalid", raw=raw, default=f"1 ({history[0]['usd']})"))
    return dict(history[0])


def _prompt_scene(*, workspace_dir: Path, default_rel: str | None) -> Path:
    scenes = list(iter_env_scenes(workspace_dir))
    if not scenes:
        raise SystemExit(t("sim_launch.no_scenes", env_dir=(workspace_dir / "env")))
    rel_map = {_display_scene_path(p, workspace_dir=workspace_dir): p for p in scenes}
    rel_names = list(rel_map.keys())
    if len(rel_names) == 1:
        only = rel_names[0]
        print(t("sim_launch.only_scene", scene=only))
        return rel_map[only]
    default_choice = default_rel if default_rel in rel_map else rel_names[0]
    picked = select_from_list(
        title=t("sim_launch.select_scene"),
        options=rel_names,
        default_value=default_choice,
        allow_back=False,
    )
    return rel_map[picked]


def _prompt_sim_backend(*, default_sim: str = "motrix") -> str:
    options = {key: {"label": t(label_key)} for key, label_key in _SIM_LABEL_KEYS.items()}
    default_key = default_sim if default_sim in options else "motrix"
    return select_option(
        title=t("motion.sim.select"),
        options=options,
        default_key=default_key,
    )


def _run_foreground_process(cmd: list[str], *, cwd: Path) -> int:
    """Run ``cmd`` in foreground with terminal stdio and clean process-group Ctrl+C handling."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        start_new_session=True,
    )
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    interrupt_count = 0

    def _forward_signal(signum: int, _frame: Any) -> None:
        nonlocal interrupt_count
        interrupt_count += 1
        if interrupt_count == 1:
            print(t("sim_launch.stopping"), flush=True)
        if proc.poll() is not None:
            return
        sig_to_send = signal.SIGINT if (signum == signal.SIGINT and interrupt_count == 1) else signal.SIGTERM
        if interrupt_count >= 3:
            sig_to_send = signal.SIGKILL
        try:
            os.killpg(proc.pid, sig_to_send)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.send_signal(sig_to_send)
            except Exception:
                pass

    signal.signal(signal.SIGINT, _forward_signal)
    signal.signal(signal.SIGTERM, _forward_signal)
    try:
        while True:
            try:
                return int(proc.wait())
            except KeyboardInterrupt:
                _forward_signal(signal.SIGINT, None)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)


def run_sim_launch(
    *,
    workspace_dir: Path,
    usd: str | None = None,
    sim: str | None = None,
    robot: str | None = None,
    motrix_socket: str | None = None,
    ros2_control: bool | None = None,
    lang: str | None = None,
    extra_args: Sequence[str] = (),
) -> int:
    """Resolve USD scene + simulator backend interactively or via CLI and run in foreground."""
    ws = workspace_dir.expanduser().resolve()
    set_language(resolve_language(cli_lang=lang, cached_lang=_load_cached_lang(ws)))

    print(t("sim_launch.title"))
    print("=" * 70)

    history = _load_sim_history(ws)
    cli_extra = [str(x) for x in extra_args]
    cli_sim = str(sim).strip().lower() if sim is not None else None
    cli_robot = str(robot).strip() if robot and str(robot).strip() else None

    chosen_history: dict[str, Any] | None = None
    if usd is None and cli_sim is None and history:
        chosen_history = _prompt_recent_or_new(history, has_cli_extra=bool(cli_extra))

    if chosen_history is not None:
        usd_path = Path(str(chosen_history["resolved_usd"])).resolve()
        sim_mode = str(chosen_history["sim"])
        effective_ros2_control = (
            bool(chosen_history.get("ros2_control", True))
            if ros2_control is None
            else bool(ros2_control)
        )
        effective_robot = cli_robot if cli_robot is not None else chosen_history.get("robot")
        effective_extra = cli_extra if cli_extra else list(chosen_history.get("extra_args") or ())
    else:
        if usd is not None:
            usd_path = _resolve_usd_candidate(usd, workspace_dir=ws)
            if not usd_path.is_file():
                raise FileNotFoundError(f"USD scene not found: {usd_path}")
        else:
            default_rel = history[0]["usd"] if history else None
            usd_path = _prompt_scene(workspace_dir=ws, default_rel=default_rel)

        if cli_sim is not None:
            if cli_sim not in _LAUNCHABLE_SIM_MODES:
                raise ValueError(f"Unsupported simulation backend: {cli_sim!r}")
            sim_mode = cli_sim
        else:
            default_sim = history[0]["sim"] if history else "motrix"
            sim_mode = _prompt_sim_backend(default_sim=default_sim)

        effective_ros2_control = True if ros2_control is None else bool(ros2_control)
        effective_robot = cli_robot
        effective_extra = cli_extra

    socket_path = (
        Path(motrix_socket).expanduser() if motrix_socket else default_motrix_scene_socket()
    )

    _save_sim_history(
        ws,
        usd_path=usd_path,
        sim=sim_mode,
        ros2_control=effective_ros2_control,
        robot=effective_robot,
        extra_args=effective_extra,
    )

    if sim_mode.startswith("motrix") and effective_ros2_control and probe_motrix_socket(socket_path) is not None:
        print(t("sim_launch.motrix_socket_warn", socket=socket_path))

    cmd = build_sim_launch_command(
        usd_path=usd_path,
        sim=sim_mode,
        socket_path=socket_path,
        ros2_control=effective_ros2_control,
        robot_key=effective_robot,
        extra_args=effective_extra,
    )

    print(f"[scene] USD: {_display_scene_path(usd_path, workspace_dir=ws)}")
    print(f"[fasim-launch] {' '.join(cmd)}", flush=True)
    if effective_ros2_control or sim_mode.startswith("isaac"):
        print(t("sim_launch.attach_hint"), flush=True)

    return _run_foreground_process(cmd, cwd=usd_path.parent)


def _parse_args(argv: Sequence[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    own_argv, extra_args = _split_passthrough(raw_argv)
    parser = argparse.ArgumentParser(
        prog="fasim-launch",
        description=(
            "Interactive project-level simulator launcher for Motrix & full FaSim-Isaac. "
            "Pass `-- <backend flags>` to forward extra flags directly to fasim-motrix or FaSim-Isaac/run.sh."
        ),
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default=None,
        help="Project root containing env/ (default: current working directory)",
    )
    parser.add_argument(
        "--usd",
        type=str,
        default=None,
        help="USD/USDA scene path (relative to workspace or absolute); skips scene menu if set",
    )
    parser.add_argument(
        "--sim",
        type=str,
        default=None,
        choices=_LAUNCHABLE_SIM_MODES,
        help="Simulation backend: motrix[-headless] or isaac[-newton][-headless]",
    )
    parser.add_argument(
        "--robot",
        type=str,
        default=None,
        help="Optional robot profile key forwarded to fasim-motrix (--robot)",
    )
    parser.add_argument(
        "--motrix-socket",
        type=str,
        default=None,
        help="Override Motrix SceneBridge Unix socket path",
    )
    parser.add_argument(
        "--no-ros2-control",
        dest="ros2_control",
        action="store_false",
        default=None,
        help="Do not add --ros2-control / --scene-socket when launching Motrix",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default=None,
        choices=("zh", "en"),
        help="UI language: zh or en (default from .motion_last.json / MOTION_GENERATION_LANG / LANG)",
    )
    args = parser.parse_args(own_argv)
    return args, extra_args


def main(argv: Sequence[str] | None = None) -> None:
    args, extra_args = _parse_args(argv)
    workspace_dir = Path(args.workspace).expanduser().resolve() if args.workspace else Path.cwd()
    code = run_sim_launch(
        workspace_dir=workspace_dir,
        usd=args.usd,
        sim=args.sim,
        robot=args.robot,
        motrix_socket=args.motrix_socket,
        ros2_control=args.ros2_control,
        lang=args.lang,
        extra_args=extra_args,
    )
    if code != 0:
        sys.exit(code)


if __name__ == "__main__":
    main()
