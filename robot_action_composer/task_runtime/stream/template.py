"""Template parameter substitution and job runtime materialization."""

from __future__ import annotations

from collections.abc import Mapping
import copy
import re
from typing import Any

from robot_action_composer.task_config_io import validate_runtime_defaults_keys
from robot_action_composer.task_runtime.config.merged import MergedQueueConfig, build_merged_queue_config
from robot_action_composer.task_runtime.merge import merge_task_queue_skill_params
from robot_action_composer.task_runtime.object_binding import load_leaf_meta_objects, merge_objects_registry
from robot_action_composer.task_runtime.stream.models import ItemPoolSpec, StreamJob

_EXACT_PLACEHOLDER_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
_INLINE_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def render_template_value(value: Any, bindings: Mapping[str, Any]) -> Any:
    """Recursively substitute ``${var}`` placeholders inside YAML-loaded structures.

    Exact placeholder strings (``"${var}"``) preserve their bound Python type (list,
    int, float, bool, dict), while embedded placeholders use string formatting.
    """
    if isinstance(value, str):
        exact = _EXACT_PLACEHOLDER_RE.match(value)
        if exact is not None:
            key = exact.group(1)
            if key not in bindings:
                raise KeyError(f"Missing template binding for ${{{key}}}")
            return copy.deepcopy(bindings[key])

        def _repl(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in bindings:
                raise KeyError(f"Missing template binding for ${{{key}}}")
            return str(bindings[key])

        return _INLINE_PLACEHOLDER_RE.sub(_repl, value)

    if isinstance(value, Mapping):
        return {k: render_template_value(v, bindings) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(render_template_value(v, bindings) for v in value)
    if isinstance(value, list):
        return [render_template_value(v, bindings) for v in value]
    return copy.deepcopy(value)


def _is_truthy_condition(value: Any) -> bool:
    """Evaluate a resolved ``when`` condition consistently for bools, numbers, and strings."""
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "off")
    return bool(value)


def _filter_conditional_blocks(blocks: list[Any]) -> list[Any]:
    """Drop blocks whose resolved ``when`` condition is false and strip the ``when`` key."""
    out: list[Any] = []
    for block in blocks:
        if not isinstance(block, Mapping):
            out.append(block)
            continue
        if "when" in block:
            if not _is_truthy_condition(block["when"]):
                continue
            cleaned = {k: v for k, v in block.items() if k != "when"}
        else:
            cleaned = dict(block)
        if "parallel" in cleaned and isinstance(cleaned["parallel"], list):
            subs = _filter_conditional_blocks(cleaned["parallel"])
            if not subs:
                continue
            if len(subs) == 1:
                out.append(subs[0])
            else:
                cleaned["parallel"] = subs
                out.append(cleaned)
        else:
            out.append(cleaned)
    return out


def build_job_runtime(
    task_entry: Mapping[str, Any],
    *,
    scene: str,
    job: StreamJob,
    item_pool: ItemPoolSpec,
    allowed: frozenset[str] | None = None,
) -> tuple[MergedQueueConfig, list[Any]]:
    """Materialize ``(MergedQueueConfig, merged_queue)`` for one concrete :class:`StreamJob`."""
    scene_presets: Mapping[str, Mapping[str, Any]] = task_entry.get("scene_presets") or {}
    scene_sd = dict(scene_presets.get(scene) or {})

    base_root = validate_runtime_defaults_keys(
        task_entry["runtime_defaults"],
        context="task.runtime_defaults",
    )
    scene_root = validate_runtime_defaults_keys(
        scene_sd,
        context=f"scene_presets.{scene}",
    )
    if allowed is not None:
        unknown_scene = [k for k in scene_root if k not in allowed]
        if unknown_scene:
            raise ValueError(f"Unknown scene preset keys for queue task: {unknown_scene}")

    rendered_defaults = render_template_value(dict(task_entry.get("skill_defaults") or {}), job.bindings)
    rendered_scene_sp = render_template_value(dict(scene_sd.get("skill_params") or {}), job.bindings)
    rendered_queue = render_template_value(list(task_entry.get("task_queue") or []), job.bindings)
    rendered_queue = _filter_conditional_blocks(rendered_queue)
    if not rendered_queue:
        raise ValueError("Stream task: task_queue is empty after template expansion")

    config_dir = task_entry.get("_config_dir")
    meta_objects = load_leaf_meta_objects(config_dir) if config_dir else {}
    task_objects = dict(task_entry.get("objects") or {})
    scene_objects = dict(scene_sd.get("objects") or {})
    item_entry: dict[str, Any] = {
        **copy.deepcopy(item_pool.object_defaults),
        "object_prim_path": job.item.prim_path,
    }
    if item_pool.grasps:
        item_entry["grasps"] = dict(item_pool.grasps)
    task_objects[job.item.key] = item_entry
    objects_reg = merge_objects_registry(
        meta_objects=meta_objects,
        task_objects=task_objects,
        scene_objects=scene_objects,
    )

    runtime = build_merged_queue_config(
        runtime_defaults=base_root,
        skill_defaults=rendered_defaults,
        scene_preset=scene_sd,
        objects=objects_reg or None,
        active_object=job.item.key,
    )
    merged_queue = merge_task_queue_skill_params(rendered_queue, rendered_defaults, rendered_scene_sp)
    return runtime, merged_queue
