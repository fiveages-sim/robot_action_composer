"""Shared types for IsaacSim task queue runtime."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from numbers import Real
from typing import Any, Mapping, Union

from robot_action_composer.motion_generation.sequence.cartesian_stages import (  # pyright: ignore[reportMissingImports]
    SendMode,
    StageTarget,
)


@dataclass(frozen=True)
class ExecutionMeta:
    """Per-block execution options for :func:`execute_stage_sequence`."""

    send_mode: SendMode
    frame_id: str
    warn_prefix: str = "TaskQueue"
    left_arrival_guard_stage: str | None = None
    # Optional motion-only arrival barrier for a single phase (seconds, metres).
    required_arrival: tuple[float, float] | None = None
    # Optional EE settle check after entering arrival tolerance: (window_s, drift_tol_m).
    settle_check: tuple[float, float] | None = None


@dataclass
class SkillPlan:
    """Skill output that may be split into execute → re-plan → execute.

    ``stages`` run first (e.g. approach + coarse align). If ``replan`` is set,
    the runner calls it after those stages complete and executes the returned
    stages with the same ``meta``, or a new SkillPlan for another feedback phase.
    The runner bounds chained phases. This keeps measurement-dependent planning
    (precise insert) inside the runner instead of letting skills execute
    motions while planning.
    """

    stages: list[StageTarget]
    meta: ExecutionMeta
    replan: Callable[[], list[StageTarget] | SkillPlan] | None = None


VALID_RUN_ON_CONDITIONS: frozenset[str] = frozenset(
    {
        "always",
        "first",
        "last",
        "not_first",
        "not_last",
        "middle",
        "first_of_task",
        "last_of_task",
    }
)


def _parse_run_on(raw: Mapping[str, Any]) -> tuple[str, ...]:
    has_run_on = "run_on" in raw
    has_legacy = "skip_when_not_first_scene" in raw
    if has_run_on and has_legacy:
        raise ValueError('Cannot specify both "run_on" and "skip_when_not_first_scene"')
    if has_run_on:
        spec = raw["run_on"]
        if isinstance(spec, str):
            items: list[str] = [spec]
        elif isinstance(spec, (list, tuple)):
            if not spec:
                raise ValueError('"run_on" list cannot be empty')
            items = []
            for item in spec:
                if not isinstance(item, str):
                    raise TypeError(f'"run_on" entries must be strings, got {type(item).__name__}')
                items.append(item)
        else:
            raise TypeError(f'"run_on" must be a string or list of strings, got {type(spec).__name__}')
        normalized: list[str] = []
        seen: set[str] = set()
        for item in items:
            tok = item.strip().lower()
            if tok not in VALID_RUN_ON_CONDITIONS:
                valid = ", ".join(sorted(VALID_RUN_ON_CONDITIONS))
                raise ValueError(f'Unknown "run_on" condition {item!r}; valid: {valid}')
            if tok not in seen:
                seen.add(tok)
                normalized.append(tok)
        return tuple(normalized)
    skip_nf = raw.get("skip_when_not_first_scene", False)
    if not isinstance(skip_nf, bool):
        raise TypeError('"skip_when_not_first_scene" must be a boolean when present')
    return ("first_of_task",) if skip_nf else ("always",)


@dataclass(frozen=True)
class BlockSpec:
    """One executable step in a task queue.

    ``skill`` is the registered skill name to execute.

    ``id`` is an optional logical name used as the parameter lookup key in
    ``skill_defaults`` and ``scene_presets.skill_params``.  This allows the
    same skill to appear multiple times in the queue with different
    configurations — e.g. two ``nav.navigate_to_object`` steps where one
    navigates to the pick location and another to the place location::

        task_queue:
          - skill: nav.navigate_to_object
            id: nav_to_pick
          - skill: nav.navigate_to_object
            id: nav_to_place

        skill_defaults:
          nav_to_pick:
            approach_offset_x: -0.5
            yaw: 0.0
          nav_to_place:
            approach_offset_x: 0.3
            yaw: 1.5708

    When ``id`` is absent the skill name is used as the lookup key (backward
    compatible).
    """

    skill: str
    params: Mapping[str, Any] = field(default_factory=dict)
    id: str | None = None
    start_delay_s: float = 0.0
    run_on: tuple[str, ...] = ("always",)
    #: 兼容旧字段；True 且未显式设 run_on 时等价于 ``("first_of_task",)``。
    skip_when_not_first_scene: bool = False

    @property
    def param_key(self) -> str:
        """Key used to look up defaults/scene overrides: ``id`` if set, else ``skill``."""
        return self.id if self.id else self.skill

    @property
    def effective_run_on(self) -> tuple[str, ...]:
        """Normalized ``run_on`` conditions honoring legacy ``skip_when_not_first_scene``."""
        if self.run_on == ("always",) and self.skip_when_not_first_scene:
            return ("first_of_task",)
        return self.run_on


@dataclass(frozen=True)
class ParallelSpec:
    """一组并行执行的 skill 步骤。

    所有子步骤同时派发，整个并行块在**所有**子步骤完成后才继续执行下一个块。
    若任意子步骤抛出异常，第一个异常将被重新抛出。

    YAML 语法示例::

        task_queue:
          - parallel:
              - skill: nav.navigate_to_object
                id: nav_to_pick
              - skill: joint.movej_to_config   # 导航期间同步运动到预抓取位置
                id: move_to_pre_grasp
          - skill: single_arm.pick

    子步骤中只允许 :class:`BlockSpec`（不支持嵌套 ``parallel:``）。
    """

    skills: tuple[BlockSpec, ...]
    run_on: tuple[str, ...] = ("always",)

    @property
    def effective_run_on(self) -> tuple[str, ...]:
        """Normalized ``run_on`` conditions for this parallel block."""
        return self.run_on


# 队列中合法的 block 类型
QueueBlock = Union[BlockSpec, ParallelSpec]


def block_spec_from_mapping(raw: Mapping[str, Any]) -> QueueBlock:
    if not isinstance(raw, Mapping):
        raise TypeError(f"block spec must be a mapping, got {type(raw).__name__}")

    run_on = _parse_run_on(raw)

    # parallel 块：{parallel: [block, block, ...]}
    if "parallel" in raw:
        sub_raw = raw["parallel"]
        if not isinstance(sub_raw, (list, tuple)):
            raise TypeError('"parallel" value must be a list of block specs')
        skills: list[BlockSpec] = []
        for item in sub_raw:
            parsed = block_spec_from_mapping(item)
            if isinstance(parsed, ParallelSpec):
                raise ValueError("Nested parallel blocks are not supported")
            skills.append(parsed)
        return ParallelSpec(skills=tuple(skills), run_on=run_on)

    sk = raw.get("skill")
    if not isinstance(sk, str) or not sk.strip():
        raise ValueError('block spec requires non-empty string "skill"')
    params = raw.get("params", {})
    if params is not None and not isinstance(params, Mapping):
        raise TypeError('"params" must be a mapping when present')
    raw_id = raw.get("id")
    block_id = str(raw_id).strip() if raw_id is not None else None
    if block_id == "":
        block_id = None
    raw_delay = raw.get("start_delay_s", 0.0)
    if not isinstance(raw_delay, Real):
        raise TypeError('"start_delay_s" must be a number when present')
    start_delay_s = float(raw_delay)
    if start_delay_s < 0.0:
        raise ValueError('"start_delay_s" must be >= 0')
    skip_nf = bool(raw.get("skip_when_not_first_scene", False))
    return BlockSpec(
        skill=sk.strip(),
        params=dict(params or {}),
        id=block_id,
        start_delay_s=start_delay_s,
        run_on=run_on,
        skip_when_not_first_scene=skip_nf,
    )


def is_navigation_skill(spec: BlockSpec) -> bool:
    return spec.skill.startswith("nav.")


def block_requires_nav2(spec: BlockSpec) -> bool:
    """Return False for pure direct-approach / direct-relative / mode=direct cmd_vel blocks."""
    if not is_navigation_skill(spec):
        return False
    p = spec.params
    mode = str(p.get("mode", "nav2") or "nav2").strip().lower()
    if mode == "direct" and spec.skill in {
        "nav.navigate_to_object",
        "nav.navigate_to_pose",
        "nav.navigate_to_pallet",
        "nav.navigate_relative",
    }:
        return False
    if spec.skill == "nav.navigate_to_object":
        direct_dist = float(p.get("direct_approach_max_dist_m", 0.0) or 0.0)
        has_via = bool(p.get("via_offsets")) or bool(p.get("via_world_waypoints"))
        if direct_dist > 0.0 and not has_via:
            return False
    return True


def queue_has_navigation(blocks: Iterable[QueueBlock | Mapping[str, Any]]) -> bool:
    """Check parsed blocks or a rendered stream queue, stopping at the first nav skill."""
    def has_nav(block: QueueBlock | Mapping[str, Any]) -> bool:
        spec = block_spec_from_mapping(block) if isinstance(block, Mapping) else block
        if isinstance(spec, ParallelSpec):
            return any(is_navigation_skill(child) for child in spec.skills)
        return is_navigation_skill(spec)

    return any(has_nav(block) for block in blocks)


def queue_requires_nav2(blocks: Iterable[QueueBlock | Mapping[str, Any]]) -> bool:
    """Return True only when at least one nav block relies on the Nav2 stack/map TF."""
    def needs_nav2(block: QueueBlock | Mapping[str, Any]) -> bool:
        spec = block_spec_from_mapping(block) if isinstance(block, Mapping) else block
        if isinstance(spec, ParallelSpec):
            return any(block_requires_nav2(child) for child in spec.skills)
        return block_requires_nav2(spec)

    return any(needs_nav2(block) for block in blocks)
