"""Declarative multi-segment chain task schema, expansion, validation, and YAML export."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def is_chain_task(task_entry: Mapping[str, Any] | None) -> bool:
    """Return True if ``task_entry`` defines a declarative ``chain`` orchestration config."""
    return isinstance(task_entry, Mapping) and isinstance(task_entry.get("chain"), Mapping)


def _is_stream_entry(task_entry: Mapping[str, Any] | None) -> bool:
    return isinstance(task_entry, Mapping) and isinstance(task_entry.get("stream"), Mapping)


def _validate_steps_list(steps: Any, *, context: str) -> None:
    if not isinstance(steps, list) or len(steps) == 0:
        raise ValueError(f"{context}: 'steps' must be a non-empty list.")
    for idx, step in enumerate(steps):
        if not isinstance(step, Mapping):
            raise ValueError(f"{context}: step[{idx}] must be a mapping.")


def validate_chain_task_structure(raw: Mapping[str, Any], *, context: str) -> None:
    """Validate structural constraints of a declarative ``chain`` task config."""
    chain = raw.get("chain")
    if not isinstance(chain, Mapping):
        raise ValueError(f"{context}: 'chain' must be a mapping.")
    if "task_queue" in raw and raw["task_queue"] is not None:
        raise ValueError(f"{context}: declarative 'chain' task cannot also define 'task_queue'.")
    if "stream" in raw and raw["stream"] is not None:
        raise ValueError(f"{context}: declarative 'chain' task cannot also define 'stream'.")

    top_steps = chain.get("steps")
    if top_steps is not None:
        _validate_steps_list(top_steps, context=f"{context}.chain")

    raw_presets = raw.get("scene_presets")
    if raw_presets is not None:
        if not isinstance(raw_presets, Mapping):
            raise ValueError(f"{context}: 'scene_presets' must be a mapping.")
        presets: Mapping[str, Any] = raw_presets
    else:
        presets = {"default": {}}

    if not presets:
        raise ValueError(f"{context}: 'scene_presets' must not be empty.")

    for preset_name, preset_val in presets.items():
        preset_ctx = f"{context}.scene_presets[{preset_name!r}]"
        if preset_val is not None and not isinstance(preset_val, Mapping):
            raise ValueError(f"{preset_ctx} must be a mapping.")
        preset_chain = (preset_val or {}).get("chain") if isinstance(preset_val, Mapping) else None
        if preset_chain is not None:
            if not isinstance(preset_chain, Mapping):
                raise ValueError(f"{preset_ctx}.chain must be a mapping.")
            preset_steps = preset_chain.get("steps")
            if preset_steps is not None:
                _validate_steps_list(preset_steps, context=f"{preset_ctx}.chain")
                continue
        if top_steps is None:
            raise ValueError(
                f"{preset_ctx}: requires 'chain.steps' either at top-level or inside the preset."
            )


def _step_target_scenes(
    step: Mapping[str, Any],
    *,
    target_key: str,
    target_entry: Mapping[str, Any],
    step_ctx: str,
) -> list[str]:
    has_scene = "scene" in step and step["scene"] is not None
    has_scenes = "scenes" in step and step["scenes"] is not None
    if has_scene and has_scenes:
        raise ValueError(f"{step_ctx}: cannot specify both 'scene' and 'scenes'.")

    target_presets = target_entry.get("scene_presets") or {}
    if not isinstance(target_presets, Mapping) or not target_presets:
        raise ValueError(f"{step_ctx}: referenced task {target_key!r} has no scene_presets.")

    if is_chain_task(target_entry):
        if has_scene:
            sc = str(step["scene"])
            if sc == "__all__":
                raise ValueError(
                    f"{step_ctx}: nested chain task {target_key!r} does not support scene '__all__'."
                )
            if sc not in target_presets:
                raise ValueError(
                    f"{step_ctx}: unknown scene {sc!r} for task {target_key!r}. "
                    f"Available: {list(target_presets.keys())}"
                )
            return [sc]
        if has_scenes:
            raw_scenes = step["scenes"]
            if raw_scenes == "__all__":
                raise ValueError(
                    f"{step_ctx}: nested chain task {target_key!r} does not support scenes '__all__'."
                )
            if isinstance(raw_scenes, str) or not isinstance(raw_scenes, Sequence) or len(raw_scenes) == 0:
                raise ValueError(f"{step_ctx}: 'scenes' must be '__all__' or a non-empty list.")
            out: list[str] = []
            for item in raw_scenes:
                if not isinstance(item, str):
                    raise ValueError(f"{step_ctx}: scene entries must be strings, got {item!r}.")
                if item == "__all__":
                    raise ValueError(
                        f"{step_ctx}: nested chain task {target_key!r} does not support '__all__'."
                    )
                if item not in target_presets:
                    raise ValueError(
                        f"{step_ctx}: unknown scene {item!r} for task {target_key!r}. "
                        f"Available: {list(target_presets.keys())}"
                    )
                out.append(item)
            return out
        default_sc = str(target_entry.get("default_scene") or next(iter(target_presets)))
        if default_sc not in target_presets:
            default_sc = str(next(iter(target_presets)))
        return [default_sc]

    if not has_scene and not has_scenes:
        default_sc = str(target_entry.get("default_scene") or next(iter(target_presets)))
        if default_sc not in target_presets:
            default_sc = str(next(iter(target_presets)))
        return [default_sc]

    if has_scene:
        sc_raw = step["scene"]
        if not isinstance(sc_raw, str) or not sc_raw:
            raise ValueError(f"{step_ctx}: 'scene' must be a non-empty string, got {sc_raw!r}.")
        if sc_raw == "__all__":
            return [str(k) for k in target_presets.keys()]
        if sc_raw not in target_presets:
            raise ValueError(
                f"{step_ctx}: unknown scene {sc_raw!r} for task {target_key!r}. "
                f"Available: {list(target_presets.keys())}"
            )
        return [sc_raw]

    raw_scenes = step["scenes"]
    if raw_scenes == "__all__":
        return [str(k) for k in target_presets.keys()]
    if isinstance(raw_scenes, str) or not isinstance(raw_scenes, Sequence) or len(raw_scenes) == 0:
        raise ValueError(f"{step_ctx}: 'scenes' must be '__all__' or a non-empty list.")
    resolved_scenes: list[str] = []
    for item in raw_scenes:
        if not isinstance(item, str) or not item:
            raise ValueError(f"{step_ctx}: each entry in 'scenes' must be a non-empty string, got {item!r}.")
        if item == "__all__":
            raise ValueError(
                f"{step_ctx}: use `scenes: \"__all__\"` instead of putting '__all__' inside a list."
            )
        if item not in target_presets:
            raise ValueError(
                f"{step_ctx}: unknown scene {item!r} for task {target_key!r}. "
                f"Available: {list(target_presets.keys())}"
            )
        resolved_scenes.append(item)
    return resolved_scenes


def resolve_chain_segments(
    task_entry: Mapping[str, Any],
    *,
    scene: str | None,
    tasks: Mapping[str, Mapping[str, Any]],
    _seen: frozenset[str] = frozenset(),
) -> list[dict[str, str]]:
    """Expand a declarative ``chain`` task into flat ``[{'task_key': ..., 'scene': ...}]`` segments."""
    if not is_chain_task(task_entry):
        raise ValueError("Task entry is not a declarative chain task.")

    current_key = str(task_entry.get("task_key") or "").strip()
    if current_key:
        if current_key in _seen:
            cycle = " -> ".join([*sorted(_seen), current_key])
            raise ValueError(f"Cycle detected in chain task definitions: {cycle}")
        next_seen = _seen | {current_key}
    else:
        next_seen = _seen

    presets = task_entry.get("scene_presets") or {"default": {}}
    if not isinstance(presets, Mapping) or not presets:
        raise ValueError(f"Chain task {current_key or '<unknown>'!r} has no scene_presets.")

    scene_name = scene if scene is not None else str(task_entry.get("default_scene") or next(iter(presets)))
    if scene_name == "__all__":
        raise ValueError(f"Chain task {current_key or '<unknown>'!r} does not support scene '__all__'.")
    if scene_name not in presets:
        raise ValueError(
            f"Unknown scene {scene_name!r} for chain task {current_key or '<unknown>'!r}. "
            f"Available: {list(presets.keys())}"
        )

    top_chain = task_entry.get("chain") or {}
    preset_val = presets[scene_name]
    preset_chain = preset_val.get("chain") if isinstance(preset_val, Mapping) else None
    merged_chain = deep_merge_chain(top_chain, preset_chain)
    steps = merged_chain.get("steps")
    ctx = f"Chain task {current_key or '<unknown>'!r} (scene={scene_name!r})"
    _validate_steps_list(steps, context=ctx)

    segments: list[dict[str, str]] = []
    for idx, step in enumerate(steps):
        step_ctx = f"{ctx} step[{idx}]"
        tk = step.get("task_key")
        if not isinstance(tk, str) or not tk.strip():
            raise ValueError(f"{step_ctx}: requires non-empty string 'task_key'.")
        tk = tk.strip()
        if tk not in tasks:
            raise ValueError(f"{step_ctx}: unknown task_key {tk!r}.")
        target_entry = tasks[tk]
        if _is_stream_entry(target_entry):
            raise ValueError(f"{step_ctx}: stream task {tk!r} cannot be referenced inside a chain.")

        repeat = step.get("repeat", 1)
        if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
            raise ValueError(f"{step_ctx}: 'repeat' must be an integer >= 1, got {repeat!r}.")

        target_scenes = _step_target_scenes(
            step,
            target_key=tk,
            target_entry=target_entry,
            step_ctx=step_ctx,
        )

        expanded_for_step: list[dict[str, str]] = []
        if is_chain_task(target_entry):
            if tk in next_seen:
                raise ValueError(f"{step_ctx}: cycle detected referencing chain task {tk!r}.")
            for target_sc in target_scenes:
                expanded_for_step.extend(
                    resolve_chain_segments(
                        target_entry,
                        scene=target_sc,
                        tasks=tasks,
                        _seen=next_seen,
                    )
                )
        else:
            for target_sc in target_scenes:
                expanded_for_step.append({"task_key": tk, "scene": target_sc})

        for _ in range(repeat):
            segments.extend({"task_key": seg["task_key"], "scene": seg["scene"]} for seg in expanded_for_step)

    if not segments:
        raise ValueError(f"{ctx}: resolved to 0 segments.")
    return segments


def deep_merge_chain(
    base: Mapping[str, Any],
    override: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Merge top-level ``chain`` mapping with preset-level ``chain`` overrides."""
    merged = dict(base)
    if isinstance(override, Mapping):
        for k, v in override.items():
            merged[k] = v
    return merged


def validate_discovered_chains(
    tasks: Mapping[str, Mapping[str, Any]],
    *,
    robot_dir_name: str = "",
) -> None:
    """Validate all declarative chain tasks after the full task map has been loaded."""
    for task_key, entry in tasks.items():
        if not is_chain_task(entry):
            continue
        ctx = f"Robot {robot_dir_name!r} task {task_key!r}" if robot_dir_name else f"Task {task_key!r}"
        validate_chain_task_structure(entry, context=ctx)
        presets = entry.get("scene_presets") or {"default": {}}
        for scene_name in presets.keys():
            resolve_chain_segments(entry, scene=str(scene_name), tasks=tasks)


def compact_chain_segments_to_steps(
    segments: Sequence[Mapping[str, str]],
    *,
    tasks: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Collapse consecutive same-``task_key`` segments into concise YAML ``chain.steps``."""
    if not segments:
        raise ValueError("segments must be non-empty")

    runs: list[tuple[str, list[str]]] = []
    for seg in segments:
        tk = str(seg["task_key"])
        sc = str(seg["scene"])
        if runs and runs[-1][0] == tk:
            runs[-1][1].append(sc)
        else:
            runs.append((tk, [sc]))

    steps: list[dict[str, Any]] = []
    for tk, scenes in runs:
        if len(scenes) == 1:
            steps.append({"task_key": tk, "scene": scenes[0]})
            continue
        target = tasks.get(tk) or {}
        preset_keys = [str(k) for k in (target.get("scene_presets") or {}).keys()]
        if len(preset_keys) > 1 and scenes == preset_keys:
            steps.append({"task_key": tk, "scenes": "__all__"})
        else:
            steps.append({"task_key": tk, "scenes": scenes})
    return steps


def build_chain_task_yaml_dict(
    *,
    task_key: str,
    label: str,
    segments: Sequence[Mapping[str, str]],
    tasks: Mapping[str, Mapping[str, Any]],
    env_scene: str | None = None,
) -> dict[str, Any]:
    """Build a clean, version-controllable YAML dictionary for a declarative chain task."""
    data: dict[str, Any] = {
        "task_key": str(task_key),
        "label": str(label),
    }
    if env_scene:
        data["env_scene"] = str(env_scene)
    data["default_scene"] = "default"
    data["chain"] = {
        "steps": compact_chain_segments_to_steps(segments, tasks=tasks),
    }
    data["scene_presets"] = {"default": {}}
    return data


def save_chain_task_yaml(path: Path, data: Mapping[str, Any]) -> Path:
    """Write a declarative chain task YAML dictionary to ``path``."""
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError as err:
        raise ImportError(
            "Saving chain task config to YAML requires PyYAML. Install with: pip install pyyaml"
        ) from err

    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = yaml.safe_dump(
        dict(data),
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )
    path.write_text(rendered, encoding="utf-8")
    return path


__all__ = [
    "build_chain_task_yaml_dict",
    "compact_chain_segments_to_steps",
    "is_chain_task",
    "resolve_chain_segments",
    "save_chain_task_yaml",
    "validate_chain_task_structure",
    "validate_discovered_chains",
]
