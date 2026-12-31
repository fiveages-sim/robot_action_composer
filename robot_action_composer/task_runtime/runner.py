"""Unified task queue runner: connect → FSM → ``task_queue`` (blocks + parallel)."""

from __future__ import annotations

import random
import signal
import sys
import termios
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any, Sequence, TextIO

from ros2_robot_interface import FSM_HOLD  # pyright: ignore[reportMissingImports]

from robot_action_composer.motion_generation.sequence.cartesian_stages import execute_stage_sequence  # pyright: ignore[reportMissingImports]

from robot_action_composer.isaac_sim import (  # pyright: ignore[reportMissingImports]
    SimTimeHelper,
    get_entity_pose_world_service,
    reset_simulation_state,
)

from robot_action_composer.ros_interface_utils import build_ros2_interface_from_robot_cfg  # pyright: ignore[reportMissingImports]
from robot_action_composer.motion_generation.tasks.bimanual_parallel_pick import (  # pyright: ignore[reportMissingImports]
    BimanualParallelPickTaskConfig,
    parallel_pick_cfg_from_params,
)
from robot_action_composer.task_runtime.context import (
    CurrentBlockMeta,
    QueueRuntimeContext,
    SegmentContext,
    set_thread_block_meta,
)
from robot_action_composer.task_runtime.log_utils import (
    compact_idx_label,
    log_block_header,
    log_detail,
    log_sub,
    log_warn,
)
from robot_action_composer.record import cinema
from robot_action_composer.task_runtime.merge.utils import reset_settle_entity_path_from_queue
from robot_action_composer.task_runtime.registry import get_skill
from robot_action_composer.task_runtime.config.merged import MergedQueueConfig
from robot_action_composer.task_runtime.types import (
    BlockSpec,
    ParallelSpec,
    QueueBlock,
    is_navigation_skill,
    queue_has_navigation,
    queue_requires_nav2,
    SkillPlan,
    block_spec_from_mapping,
)


def _resolve_segment_context(
    *,
    segment: SegmentContext | None,
    not_first_scene_in_batch: bool,
    consecutive_same_task_in_chain: bool,
) -> SegmentContext:
    if segment is not None:
        return segment
    if not_first_scene_in_batch or consecutive_same_task_in_chain:
        return SegmentContext(
            index=1,
            total=2,
            same_task_as_prev=True,
            same_task_as_next=False,
            mode="chain" if consecutive_same_task_in_chain else "batch",
        )
    return SegmentContext()


def _matches_run_on_token(seg: SegmentContext, token: str) -> bool:
    if token == "always":
        return True
    if token == "first":
        return seg.is_first
    if token == "last":
        return seg.is_last
    if token == "not_first":
        return not seg.is_first
    if token == "not_last":
        return not seg.is_last
    if token == "middle":
        return seg.is_middle
    if token == "first_of_task":
        return seg.is_first_of_task
    if token == "last_of_task":
        return seg.is_last_of_task
    return False


def _block_skip_reason(ctx: Any, spec: BlockSpec | ParallelSpec) -> str | None:
    """Return skip reason when ``spec.effective_run_on`` does not match ``ctx.segment``."""
    conds = getattr(spec, "effective_run_on", None)
    if conds is None:
        conds = ("first_of_task",) if getattr(spec, "skip_when_not_first_scene", False) else ("always",)
    if "always" in conds:
        return None
    seg = getattr(ctx, "segment", None)
    if seg is None:
        seg = _resolve_segment_context(
            segment=None,
            not_first_scene_in_batch=bool(getattr(ctx, "not_first_scene_in_batch", False)),
            consecutive_same_task_in_chain=bool(getattr(ctx, "consecutive_same_task_in_chain", False)),
        )
    if any(_matches_run_on_token(seg, tok) for tok in conds):
        return None
    cond_str = conds[0] if len(conds) == 1 else f"[{', '.join(conds)}]"
    return f"run_on={cond_str}, segment {seg.index + 1}/{seg.total} ({seg.mode})"


def _block_label(spec: BlockSpec) -> str:
    return f"{spec.skill!r}" if spec.id is None else f"{spec.skill!r} (id={spec.id!r})"


def _block_param_key(spec: BlockSpec) -> str:
    return spec.id if spec.id else spec.skill


def _set_current_block(
    ctx: Any,
    spec: BlockSpec,
    *,
    task_key: str,
    scene: str,
    block_index: int,
    parallel_index: int | None,
) -> None:
    meta = CurrentBlockMeta(
        task_key=task_key,
        scene=scene,
        skill=spec.skill,
        block_key=_block_param_key(spec),
        block_index=block_index,
        parallel_index=parallel_index,
    )
    ctx.current_block = meta
    set_thread_block_meta(meta)


def _execute_block(
    ctx: Any,
    spec: BlockSpec,
    *,
    runner_prefix: str,
    idx_label: str,
    execute_stage_kwargs: Mapping[str, Any] | None = None,
    task_key: str = "",
    scene: str = "",
    block_index: int = 0,
    parallel_index: int | None = None,
    pre_block_hook: Callable[[Any, BlockSpec], None] | None = None,
    post_block_hook: Callable[[Any, BlockSpec], None] | None = None,
) -> None:
    if task_key:
        _set_current_block(
            ctx,
            spec,
            task_key=task_key,
            scene=scene,
            block_index=block_index,
            parallel_index=parallel_index,
        )
    label = _block_label(spec)
    skip_reason = _block_skip_reason(ctx, spec)
    if skip_reason is not None:
        log_block_header(
            runner_prefix,
            idx_label,
            block_id=spec.id,
            skill=spec.skill,
            extra=f"-> skipped ({skip_reason})",
        )
        return
    log_block_header(runner_prefix, idx_label, block_id=spec.id, skill=spec.skill)
    _rid = str(getattr(ctx, "robot_id", "") or "").strip()
    _cue_id = (
        f"{_rid}.{spec.id}"
        if (_rid and spec.id)
        else (f"{_rid}.{spec.skill}" if _rid else spec.id)
    )
    _seg_idx = getattr(getattr(ctx, "segment", None), "index", None) if _rid else None
    cinema.emit_cue(_cue_id, spec.skill, "pre", segment=_seg_idx)
    if spec.start_delay_s > 0.0:
        log_detail(f"delaying {spec.start_delay_s:.3f}s before dispatch")
        ctx.sim_time.sleep(spec.start_delay_s)
    if pre_block_hook is not None:
        from robot_action_composer.task_runtime.stream.judge import JudgeAbortError

        try:
            pre_block_hook(ctx, spec)
        except JudgeAbortError:
            # Deferred async fail_fast verdicts are raised at block boundaries.
            raise
        except Exception as exc:  # noqa: BLE001
            log_warn(f"pre_block_hook failed on {label}: {exc}")
    skill_fn = get_skill(spec.skill)
    # 单块覆盖的到位容差/超时只对本块有效：skill_pick 等会把块参数写回 ctx.task_cfg.common，
    # 不还原的话后面没写容差的块会继承（例如 groove_pick 的 pose_tol_pos 0.004 让放置后的外张判超时）。
    _tol_before = _arrival_policy_snapshot(ctx)
    try:
        _run_skill_block(ctx, spec, skill_fn, label=label, post_block_hook=post_block_hook,
                         execute_stage_kwargs=execute_stage_kwargs)
    finally:
        _arrival_policy_restore(ctx, _tol_before)
    cinema.emit_cue(_cue_id, spec.skill, "post", segment=_seg_idx)


_ARRIVAL_POLICY_FIELDS = ("max_stage_duration", "pose_tol_pos", "pose_tol_ori", "on_arrival_timeout")


def _arrival_policy_snapshot(ctx: Any) -> dict[str, Any] | None:
    common = getattr(getattr(ctx, "task_cfg", None), "common", None)
    if common is None:
        return None
    return {k: getattr(common, k) for k in _ARRIVAL_POLICY_FIELDS if hasattr(common, k)}


def _arrival_policy_restore(ctx: Any, snapshot: dict[str, Any] | None) -> None:
    if not snapshot:
        return
    from dataclasses import replace as _replace

    task_cfg = getattr(ctx, "task_cfg", None)
    common = getattr(task_cfg, "common", None)
    if common is None or all(getattr(common, k, None) == v for k, v in snapshot.items()):
        return
    ctx.task_cfg = _replace(task_cfg, common=_replace(common, **snapshot))


def _run_skill_block(
    ctx: Any,
    spec: BlockSpec,
    skill_fn: Any,
    *,
    label: str,
    post_block_hook: Callable[[Any, BlockSpec], None] | None,
    execute_stage_kwargs: Mapping[str, Any] | None,
) -> None:
    result = skill_fn(ctx, spec.params)
    if isinstance(result, SkillPlan):
        plan = result
    else:
        stages, meta = result
        plan = SkillPlan(stages=stages, meta=meta)

    def _run_stages(stages: list[Any], meta: Any, *, phase: str = "") -> None:
        if not stages:
            log_detail(f"{label} -> inline-only{phase}")
            return
        if len(stages) > 1:
            log_sub(f"running {len(stages)} stages{phase}")
        else:
            log_detail(f"executing 1 stage{phase}")
        exec_kw: dict[str, Any] = dict(
            interface=ctx.interface,
            sequence=stages,
            send_mode=meta.send_mode,
            frame_id=meta.frame_id,
            arrival_timeout=ctx.robot_cfg.arrival_timeout,
            arrival_poll=ctx.robot_cfg.arrival_poll,
            time_now_fn=ctx.sim_time.now_seconds,
            sleep_fn=ctx.sim_time.sleep,
            gripper_action_wait=ctx.robot_cfg.gripper_action_wait,
            left_arrival_guard_stage=meta.left_arrival_guard_stage,
            warn_prefix=meta.warn_prefix,
        )
        task_slice = getattr(ctx, "task_cfg", None)
        common = getattr(task_slice, "common", None) if task_slice is not None else None
        if common is not None:
            # runtime_defaults.max_stage_duration 覆盖机器人默认 arrival_timeout
            # （否则 arm_movel_duration=4 时仍会在默认 3s 就判超时）
            msd = getattr(common, "max_stage_duration", None)
            if msd is not None:
                try:
                    exec_kw["arrival_timeout"] = float(msd)
                except (TypeError, ValueError):
                    pass
            exec_kw["pose_tol_pos"] = common.pose_tol_pos
            exec_kw["pose_tol_ori"] = common.pose_tol_ori
            exec_kw["on_arrival_timeout"] = common.on_arrival_timeout
        if spec.params.get("use_stamped") is not None:
            from robot_action_composer.motion_generation.sequence.cartesian_stages import SendMode

            exec_kw["send_mode"] = (
                SendMode.STAMPED if bool(spec.params["use_stamped"]) else SendMode.UNSTAMPED
            )
        if spec.params.get("max_stage_duration") is not None:
            exec_kw["arrival_timeout"] = float(spec.params["max_stage_duration"])
        if spec.params.get("pose_tol_pos") is not None:
            exec_kw["pose_tol_pos"] = float(spec.params["pose_tol_pos"])
        if spec.params.get("pose_tol_ori") is not None:
            exec_kw["pose_tol_ori"] = float(spec.params["pose_tol_ori"])
        if spec.params.get("on_arrival_timeout") is not None:
            exec_kw["on_arrival_timeout"] = str(spec.params["on_arrival_timeout"])
        required = getattr(meta, 'required_arrival', None)
        if required is not None:
            timeout, tolerance = required
            exec_kw.update(arrival_timeout=timeout, pose_tol_pos=tolerance)
            exec_kw.setdefault('on_arrival_timeout', 'abort')
        settle = getattr(meta, 'settle_check', None)
        if settle is not None:
            s_win, s_tol = settle
            exec_kw.update(settle_window=float(s_win), settle_pos_tol=float(s_tol))
        if spec.params.get("settle_window") is not None:
            exec_kw["settle_window"] = float(spec.params["settle_window"])
        if spec.params.get("settle_pos_tol") is not None:
            exec_kw["settle_pos_tol"] = float(spec.params["settle_pos_tol"])
        if spec.params.get("use_cartesian_trajectory") is not None:
            exec_kw["cartesian_trajectory"] = bool(spec.params["use_cartesian_trajectory"])
        if spec.params.get("trajectory_blend_ratio") is not None:
            exec_kw["trajectory_blend_ratio"] = float(spec.params["trajectory_blend_ratio"])
        if spec.params.get("trajectory_max_linear_velocity") is not None:
            exec_kw["trajectory_max_linear_velocity"] = float(spec.params["trajectory_max_linear_velocity"])
        if spec.params.get("trajectory_max_angular_velocity") is not None:
            exec_kw["trajectory_max_angular_velocity"] = float(spec.params["trajectory_max_angular_velocity"])
        if execute_stage_kwargs:
            exec_kw.update(dict(execute_stage_kwargs))
        execute_stage_sequence(**exec_kw)

    execute_skill_plan(plan, _run_stages)
    if post_block_hook is not None:
        from robot_action_composer.task_runtime.stream.judge import JudgeAbortError

        try:
            post_block_hook(ctx, spec)
        except JudgeAbortError:
            raise
        except Exception as exc:  # noqa: BLE001
            log_warn(f"post_block_hook failed on {label}: {exc}")


def execute_skill_plan(plan: SkillPlan, run_stages: Any, *, max_phases: int = 128) -> None:
    """Execute bounded measurement/command phases; a failed replan sends nothing."""
    for phase in range(max_phases):
        run_stages(plan.stages, plan.meta, phase=" (replanned)" if phase else "")
        if plan.replan is None:
            return
        result = plan.replan()
        plan = result if isinstance(result, SkillPlan) else SkillPlan(result, plan.meta)
    raise RuntimeError(f"Skill exceeded {max_phases} feedback phases; stopped before next command")


def _execute_parallel(
    ctx: Any,
    par_spec: ParallelSpec,
    *,
    runner_prefix: str,
    idx_label: str,
    execute_stage_kwargs: Mapping[str, Any] | None = None,
    task_key: str = "",
    scene: str = "",
    block_index: int = 0,
    pre_block_hook: Callable[[Any, BlockSpec], None] | None = None,
    post_block_hook: Callable[[Any, BlockSpec], None] | None = None,
) -> None:
    par_skip_reason = _block_skip_reason(ctx, par_spec)
    if par_skip_reason is not None:
        print(
            f"[{runner_prefix} {compact_idx_label(idx_label)}] "
            f"parallel({len(par_spec.skills)}) -> skipped ({par_skip_reason})"
        )
        return
    active: list[tuple[int, BlockSpec]] = []
    for i, sub in enumerate(par_spec.skills):
        skip_reason = _block_skip_reason(ctx, sub)
        if skip_reason is not None:
            log_block_header(
                runner_prefix,
                f"{idx_label}[{i}]",
                block_id=sub.id,
                skill=sub.skill,
                extra=f"-> skipped ({skip_reason})",
            )
            continue
        active.append((i, sub))
    if not active:
        print(f"[{runner_prefix} {compact_idx_label(idx_label)}] parallel({len(par_spec.skills)}) -> all skipped")
        return
    _execute_parallel_active_subset(
        ctx,
        par_spec,
        active,
        runner_prefix=runner_prefix,
        idx_label=idx_label,
        execute_stage_kwargs=execute_stage_kwargs,
        task_key=task_key,
        scene=scene,
        block_index=block_index,
        pre_block_hook=pre_block_hook,
        post_block_hook=post_block_hook,
    )


def _execute_parallel_active_subset(
    ctx: Any,
    par_spec: ParallelSpec,
    active_specs: Sequence[tuple[int, BlockSpec]],
    *,
    runner_prefix: str,
    idx_label: str,
    execute_stage_kwargs: Mapping[str, Any] | None = None,
    task_key: str = "",
    scene: str = "",
    block_index: int = 0,
    pre_block_hook: Callable[[Any, BlockSpec], None] | None = None,
    post_block_hook: Callable[[Any, BlockSpec], None] | None = None,
) -> None:
    if not active_specs:
        print(f"[{runner_prefix} {compact_idx_label(idx_label)}] parallel({len(par_spec.skills)}) -> all skipped")
        return

    n = len(active_specs)
    print(f"[{runner_prefix} {compact_idx_label(idx_label)}] parallel({n})")
    errors: list[BaseException] = []
    lock = threading.Lock()

    def worker(sub_spec: BlockSpec, sub_label: str, parallel_index: int) -> None:
        try:
            _execute_block(
                ctx,
                sub_spec,
                runner_prefix=runner_prefix,
                idx_label=sub_label,
                execute_stage_kwargs=execute_stage_kwargs,
                task_key=task_key,
                scene=scene,
                block_index=block_index,
                parallel_index=parallel_index,
                pre_block_hook=pre_block_hook,
                post_block_hook=post_block_hook,
            )
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors.append(exc)
        finally:
            set_thread_block_meta(None)

    threads = [
        threading.Thread(
            target=worker,
            args=(sub_spec, f"{idx_label}[{orig_i}]", orig_i),
            daemon=True,
        )
        for orig_i, sub_spec in active_specs
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if errors:
        raise errors[0]
    log_detail(f"{idx_label} parallel({n}) done")


def _make_interface(robot_cfg: Any) -> Any:
    return build_ros2_interface_from_robot_cfg(robot_cfg)


def effective_base_link_entity_path(*, robot_cfg: Any, runtime: MergedQueueConfig) -> str:
    """任务 :class:`MergedQueueConfig` 中的 ``base_link_entity_path`` 优先于 ``robot_cfg``。"""
    override = runtime.base_link_entity_path
    if isinstance(override, str):
        s = override.strip()
        if s:
            return s
    path = getattr(robot_cfg, "base_link_entity_path", None)
    if isinstance(path, str):
        ps = path.strip()
        if ps:
            return ps
    raise ValueError(
        "Isaac base prim path is required: set robot_cfg.base_link_entity_path "
        "or task runtime_defaults.base_link_entity_path"
    )


def _resolve_gripper_open_close(mode: str) -> tuple[float, float]:
    if mode == "target_command":
        return 1.0, 0.0
    raise ValueError(
        "task queue only supports gripper_control_mode='target_command' "
        "without explicit gripper values"
    )


def _is_parallel_pick_skill(skill: str) -> bool:
    return skill == "dual_arm.parallel_pick" or skill.startswith("dual_arm.parallel_pick_")


def _extract_parallel_pick_cfg_from_specs(specs: Sequence[QueueBlock]) -> BimanualParallelPickTaskConfig | None:
    def _try_from_block(block: BlockSpec) -> BimanualParallelPickTaskConfig | None:
        if not _is_parallel_pick_skill(block.skill):
            return None
        try:
            return parallel_pick_cfg_from_params(block.params)
        except Exception:
            return None

    for s in specs:
        if isinstance(s, ParallelSpec):
            for sub in s.skills:
                cfg = _try_from_block(sub)
                if cfg is not None:
                    return cfg
            continue
        if isinstance(s, BlockSpec):
            cfg = _try_from_block(s)
            if cfg is not None:
                return cfg
    return None


def build_queue_runtime_context(
    *,
    interface: Any,
    robot_cfg: Any,
    sim_time: Any,
    runtime: MergedQueueConfig,
    use_stamped: bool,
    not_first_scene_in_batch: bool = False,
    consecutive_same_task_in_chain: bool = False,
    segment: SegmentContext | None = None,
    use_isaac_base_pose: bool = True,
    task_key: str = "",
    scene: str = "",
    object_resolution: Any | None = None,
    grasp_offset_cache: dict[tuple[str, str], tuple[float, float, float]] | None = None,
    ee_tip_pose_cache: dict[tuple[str, str], Any] | None = None,
    fleet: Any | None = None,
    robot_id: str = "",
) -> QueueRuntimeContext:
    """FSM / connect 之后构造 :class:`QueueRuntimeContext`。"""
    queue_task = runtime.single_arm
    base_open, base_closed = _resolve_gripper_open_close(robot_cfg.gripper_control_mode)
    common = queue_task.common
    gripper_open = (
        float(common.gripper_open) if common.gripper_open is not None else base_open
    )
    gripper_closed = (
        float(common.gripper_closed) if common.gripper_closed is not None else base_closed
    )
    base_path = effective_base_link_entity_path(robot_cfg=robot_cfg, runtime=runtime)
    # Default stamped frame = Isaac base prim leaf name. Override via runtime_defaults.frame_id
    # when that leaf is not the TF frame that shares the prim's world pose (G1D: USD
    # /World/G1D/base_link ≡ TF base_footprint; TF base_link is +0.1114 m).
    # ``world``: object poses stay in Isaac/world; no frozen-base subtraction (WBC-safe).
    override_fid = str(getattr(runtime, "frame_id", None) or "").strip()
    if use_stamped:
        frame_id = override_fid or base_path.rsplit("/", 1)[-1]
    else:
        frame_id = override_fid or "arm_base"
    frame_is_world = frame_id.lower() == "world"
    if frame_is_world or not use_isaac_base_pose:
        # Identity "base" ⇒ get_object_pose_from_service returns world coordinates.
        base_world_pos = (0.0, 0.0, 0.0)
        base_world_quat = (0.0, 0.0, 0.0, 1.0)
    else:
        base_world_pos, base_world_quat = get_entity_pose_world_service(base_path)

    initial_arm = queue_task.common.arm.strip().lower()
    if initial_arm not in {"left", "right"}:
        raise ValueError("arm must be 'left' or 'right'")

    resolved_segment = _resolve_segment_context(
        segment=segment,
        not_first_scene_in_batch=not_first_scene_in_batch,
        consecutive_same_task_in_chain=consecutive_same_task_in_chain,
    )
    objs = dict(runtime.objects) if runtime.objects else None
    return QueueRuntimeContext(
        interface=interface,
        robot_cfg=robot_cfg,
        sim_time=sim_time,
        task_cfg=queue_task,
        base_link_entity_path=base_path,
        gripper_open=gripper_open,
        gripper_closed=gripper_closed,
        use_stamped=use_stamped,
        frame_id=frame_id,
        base_world_pos=base_world_pos,
        base_world_quat=base_world_quat,
        gripper_for_return_home=gripper_closed,
        carry_task_cfg=runtime.carry,
        place_task_cfg=runtime.place,
        handover_sync=runtime.handover,
        drawer_geometry=runtime.drawer,
        segment=resolved_segment,
        not_first_scene_in_batch=not_first_scene_in_batch,
        consecutive_same_task_in_chain=consecutive_same_task_in_chain,
        task_key=task_key,
        scene=scene,
        object_resolution=object_resolution,
        objects=objs,
        active_object=runtime.active_object,
        grasp_offset_cache=grasp_offset_cache if grasp_offset_cache is not None else {},
        ee_tip_pose_cache=ee_tip_pose_cache if ee_tip_pose_cache is not None else {},
        fleet=fleet,
        robot_id=str(robot_id or ""),
    )


def _also_settle_base_path(robot_cfg: Any) -> str:
    """Robot base prim to wait on after Isaac reset (PhysX + authored spawn)."""
    return str(getattr(robot_cfg, "base_link_entity_path", "") or "").strip()


def _wait_nav_tf_ready(
    interface: Any,
    *,
    sim_time: SimTimeHelper | None = None,
    max_wait: float = 8.0,
    poll_s: float = 0.25,
) -> bool:
    """Block until ``map←base_footprint|base_link`` TF exists (Isaac GT after reset)."""
    lookup = getattr(interface, "lookup_transform", None)
    if not callable(lookup):
        return False
    sleep = sim_time.sleep if sim_time is not None else time.sleep
    deadline = time.monotonic() + max(0.0, float(max_wait))
    while time.monotonic() < deadline:
        for base_frame in ("base_footprint", "base_link"):
            try:
                tf = lookup("map", base_frame, timeout=min(1.0, poll_s * 4.0))
            except Exception:
                tf = None
            if tf is not None:
                print(f"[OK] Nav TF ready after reset: map←{base_frame}")
                return True
        sleep(max(0.05, float(poll_s)))
    print(
        f"[WARN] map←base TF not ready within {max_wait:.1f}s after reset "
        "(nav may fall back to body-delta map goal)"
    )
    return False


def reset_queue_task_environment(
    *,
    specs: Sequence[QueueBlock],
    runtime: MergedQueueConfig,
    robot_cfg: Any,
    sim_time: SimTimeHelper,
) -> None:
    """Isaac：仅 reset/play + settle，**不**在 reset 内随机物体平移。

    需要扰动 prim 时，把 ``env.randomize_object_local_xyz`` 放在 ``task_queue`` **第一个**顺序块
    （若首块为 ``parallel``，则作为其子步骤之一，在并行开始前单独一步更稳妥）。

    Also waits until ``base_link_entity_path`` answers ``/get_entity_state`` so
    nav / dex that rely on Isaac GT odom after PLAY do not race re-init.
    """
    also_base = _also_settle_base_path(robot_cfg)
    reset_kw = dict(
        post_reset_wait=robot_cfg.post_reset_wait,
        sleep_fn=sim_time.sleep,
        also_settle_entity_path=also_base,
    )
    if runtime.drawer is not None:
        dcfg = runtime.drawer
        reset_source_path = reset_settle_entity_path_from_queue(
            specs,
            runtime.single_arm,
            objects=runtime.objects,
            active_object=runtime.active_object,
        )
        apple_path = reset_source_path
        drawer_prim = dcfg.object_prim_path
        if not apple_path or not drawer_prim:
            raise ValueError(
                "drawer task queue requires object_prim_path or object_key "
                "(task_cfg / single_arm.pick), and single_arm.drawer "
                "object_prim_path or object_key (drawer layer prim)"
            )
        reset_simulation_state(apple_path, **reset_kw)
        sim_time.sleep(1)
        return
    if runtime.carry is not None:
        reset_simulation_state(runtime.carry.object_prim_path, **reset_kw)
        return
    if runtime.handover is not None:
        pk = runtime.single_arm.pick
        if not pk.object_prim_path:
            raise ValueError(
                "handover task env reset requires object_prim_path on single_arm.pick "
                "(skill_defaults.single_arm.pick or skill_params for pick block)"
            )
        reset_simulation_state(pk.object_prim_path, **reset_kw)
        return
    parallel_pick_cfg = _extract_parallel_pick_cfg_from_specs(specs)
    if parallel_pick_cfg is not None:
        reset_simulation_state(
            parallel_pick_cfg.left_pick.object_prim_path, **reset_kw
        )
        reset_simulation_state(
            parallel_pick_cfg.right_pick.object_prim_path, **reset_kw
        )
        return
    reset_source_path = reset_settle_entity_path_from_queue(
        specs,
        runtime.single_arm,
        objects=runtime.objects,
        active_object=runtime.active_object,
    )
    if not reset_source_path:
        raise ValueError(
            "object_prim_path or object_key is required for env reset "
            "(single_arm.pick skill_defaults/skill_params, or nav.navigate_to_object "
            "object_prim_path / object_key on a queue block)"
        )
    reset_simulation_state(reset_source_path, **reset_kw)


def _prepare_task_judge_hooks(
    *,
    judge_spec: Any | None,
    task_key: str,
    scene: str,
    interface: Any,
    pre_block_hook: Callable[[Any, BlockSpec], None] | None,
    post_block_hook: Callable[[Any, BlockSpec], None] | None,
    scene_usd: Path | str | None = None,
) -> tuple[
    Any | None,
    Callable[[Any, BlockSpec], None] | None,
    Callable[[Any, BlockSpec], None] | None,
]:
    if judge_spec is None or not getattr(judge_spec, "enabled", False):
        return None, pre_block_hook, post_block_hook
    from robot_action_composer.task_runtime.judge import TaskQueueJudge

    judge = TaskQueueJudge(
        judge_spec,
        task_key=task_key,
        scene=scene,
        interface=interface,
        scene_usd=scene_usd,
    )

    def _composed_pre(ctx: Any, spec: BlockSpec) -> None:
        if pre_block_hook is not None:
            pre_block_hook(ctx, spec)
        judge.pre_block_hook(ctx, spec)

    def _composed_post(ctx: Any, spec: BlockSpec) -> None:
        if post_block_hook is not None:
            post_block_hook(ctx, spec)
        judge.post_block_hook(ctx, spec)

    return judge, _composed_pre, _composed_post


_BACKGROUND_JUDGE_FINALIZERS: list[threading.Thread] = []
_BACKGROUND_JUDGE_LOCK = threading.Lock()


def wait_background_judge_finalizers(timeout: float | None = 60.0) -> None:
    """Join async judges still observing windows from earlier chain segments.

    Call before an environment reset or process shutdown (never mid-queue), so the
    pending observation windows see the same world the queue left behind.
    """
    with _BACKGROUND_JUDGE_LOCK:
        threads = list(_BACKGROUND_JUDGE_FINALIZERS)
        _BACKGROUND_JUDGE_FINALIZERS.clear()
    for th in threads:
        th.join(timeout=timeout)
        if th.is_alive():
            log_warn(f"[Judge] background finalizer {th.name} still running after {timeout}s")


def _finalize_task_judge(
    judge: Any | None,
    judge_spec: Any | None,
    *,
    diag_dir: Path | str | None = None,
    background: bool = False,
) -> None:
    if judge is None:
        return
    if background and getattr(judge, "_async", False):
        th = threading.Thread(
            target=_finalize_task_judge,
            args=(judge, judge_spec),
            kwargs={"diag_dir": diag_dir, "background": False},
            name=f"rac-judge-finalize-{getattr(judge, '_task_key', '')[:20]}",
            daemon=True,
        )
        th.start()
        with _BACKGROUND_JUDGE_LOCK:
            _BACKGROUND_JUDGE_FINALIZERS.append(th)
        return
    from robot_action_composer.task_runtime.judge import default_diag_report_path

    report = judge.finalize()
    print(report.format_summary())
    report_path = getattr(judge_spec, "report_path", None)
    if not report_path and bool(getattr(judge_spec, "auto_diag_report", True)):
        eff_diag = getattr(judge_spec, "diag_dir", None) or diag_dir
        if eff_diag:
            report_path = str(
                default_diag_report_path(
                    eff_diag,
                    task_key=report.task_key,
                    scene=report.scene,
                )
            )
    if report_path:
        try:
            report.write_json(report_path)
            print(f"[Judge] Report written: {report_path}")
        except Exception as exc:  # noqa: BLE001
            log_warn(f"[Judge] Failed to write report {report_path}: {exc}")


def _apply_restore_state_if_needed(
    restore_state: Mapping[str, Any] | None,
    *,
    runtime: MergedQueueConfig | None = None,
    perturb_xy_m: float = 0.0,
    perturb_yaw_deg: float = 0.0,
    perturb_seed: int | None = None,
    only_prims: Sequence[str] | None = None,
) -> dict[str, Any] | None:
    if not restore_state:
        return None
    from robot_action_composer.sim_backend.base import get_sim_backend
    from robot_action_composer.task_runtime.world_state import apply_world_state

    eff_only = list(only_prims) if only_prims else None
    if eff_only is None and runtime is not None:
        src = str(restore_state.get("source") or "").strip().lower()
        # Live snapshots capture all task objects (including static reference tables/cubes);
        # restrict restore/perturbation to the active movable object when present in the snapshot.
        if src == "live" or src.startswith("report:"):
            active_key = str(getattr(runtime, "active_object", None) or "").strip()
            objs = getattr(runtime, "objects", None) or {}
            entry = objs.get(active_key) if isinstance(objs, Mapping) and active_key else None
            active_prim = (
                str(entry.get("object_prim_path") or "").strip()
                if isinstance(entry, Mapping)
                else ""
            )
            if active_prim and any(
                str(b.get("prim") or "").strip() == active_prim
                for b in (restore_state.get("bodies") or ())
                if isinstance(b, Mapping)
            ):
                eff_only = [active_prim]

    res = apply_world_state(
        get_sim_backend(),
        restore_state,
        perturb_xy_m=perturb_xy_m,
        perturb_yaw_deg=perturb_yaw_deg,
        perturb_seed=perturb_seed,
        only_prims=eff_only,
    )
    parts = []
    for p in res.get("perturbations") or ():
        short = str(p.get("prim") or "").rsplit("/", 1)[-1]
        parts.append(
            f"{short}(dx={p.get('dx_m', 0.0):+.3f}m,dy={p.get('dy_m', 0.0):+.3f}m,dyaw={p.get('dyaw_deg', 0.0):+.1f}deg)"
        )
    print(f"[WorldState] Restored {res.get('updated', 0)} body pose(s): {', '.join(parts) or 'none'}")
    return res


def _capture_runtime_world_state(
    *,
    runtime: MergedQueueConfig,
    robot_cfg: Any,
    task_key: str,
    scene: str,
) -> dict[str, Any] | None:
    try:
        from robot_action_composer.sim_backend.base import get_sim_backend
        from robot_action_composer.task_runtime.world_state import (
            capture_world_state,
            collect_task_body_prims,
        )

        prims = collect_task_body_prims(
            objects=getattr(runtime, "objects", None),
            active_object=getattr(runtime, "active_object", None),
        )
        base_prim = effective_base_link_entity_path(robot_cfg=robot_cfg, runtime=runtime)
        if not prims and not base_prim:
            return None
        return capture_world_state(
            get_sim_backend(),
            body_prims=prims,
            base_prim=base_prim,
            task_key=task_key,
            scene=scene,
        )
    except Exception:
        return None


def _save_world_state_if_needed(
    save_state_path: Path | str | None,
    state: Mapping[str, Any] | None,
) -> None:
    if not save_state_path or not state:
        return
    try:
        from robot_action_composer.task_runtime.world_state import save_world_state

        out = save_world_state(save_state_path, state)
        print(f"[WorldState] Saved: {out}")
    except Exception as exc:  # noqa: BLE001
        log_warn(f"[WorldState] Failed to save {save_state_path}: {exc}")


def run_task_queue(
    *,
    robot_cfg: Any,
    runtime: MergedQueueConfig,
    blocks: Sequence[BlockSpec | ParallelSpec | dict[str, Any]],
    reset_env: bool = True,
    use_stamped: bool = True,
    execute_stage_kwargs: Mapping[str, Any] | None = None,
    not_first_scene_in_batch: bool = False,
    consecutive_same_task_in_chain: bool = False,
    segment: SegmentContext | None = None,
    task_key: str = "",
    scene: str = "",
    object_resolution: Any | None = None,
    use_isaac_base_pose: bool = True,
    grasp_offset_cache: dict[tuple[str, str], tuple[float, float, float]] | None = None,
    ee_tip_pose_cache: dict[tuple[str, str], Any] | None = None,
    judge_spec: Any | None = None,
    diag_dir: Path | str | None = None,
    scene_usd: Path | str | None = None,
    restore_state: Mapping[str, Any] | None = None,
    save_state_path: Path | str | None = None,
    perturb_xy_m: float = 0.0,
    perturb_yaw_deg: float = 0.0,
    perturb_seed: int | None = None,
    pre_block_hook: Callable[[Any, BlockSpec], None] | None = None,
    post_block_hook: Callable[[Any, BlockSpec], None] | None = None,
) -> None:
    """Single entry: connect → FSM → execute ``task_queue`` blocks (and parallel groups)."""
    queue_tc = runtime.single_arm

    specs: list[QueueBlock] = [
        b if isinstance(b, (BlockSpec, ParallelSpec)) else block_spec_from_mapping(b) for b in blocks
    ]
    if not specs:
        raise ValueError("task queue blocks list is empty")

    interface = _make_interface(robot_cfg)
    sim_time = SimTimeHelper()
    robot_connected = False
    task_judge: Any | None = None

    def shutdown_handler(sig, frame) -> None:  # noqa: ARG001
        try:
            if robot_connected:
                interface.disconnect()
        finally:
            sim_time.shutdown()
        sys.exit(130)

    signal.signal(signal.SIGINT, shutdown_handler)

    try:
        interface.connect()
        robot_connected = True
        print("[OK] Robot connected (unified task queue)")

        if reset_env:
            reset_queue_task_environment(specs=specs, runtime=runtime, robot_cfg=robot_cfg, sim_time=sim_time)
            # Isaac GT odom TF can lag PhysX after STOP→PLAY; nav goals need map←base.
            if queue_requires_nav2(specs):
                _wait_nav_tf_ready(interface, sim_time=sim_time)

        _apply_restore_state_if_needed(
            restore_state,
            runtime=runtime,
            perturb_xy_m=perturb_xy_m,
            perturb_yaw_deg=perturb_yaw_deg,
            perturb_seed=perturb_seed,
        )

        ctx = build_queue_runtime_context(
            interface=interface,
            robot_cfg=robot_cfg,
            sim_time=sim_time,
            runtime=runtime,
            use_stamped=use_stamped,
            not_first_scene_in_batch=not_first_scene_in_batch,
            consecutive_same_task_in_chain=consecutive_same_task_in_chain,
            segment=segment,
            use_isaac_base_pose=use_isaac_base_pose,
            task_key=task_key,
            scene=scene,
            object_resolution=object_resolution,
            grasp_offset_cache=grasp_offset_cache,
            ee_tip_pose_cache=ee_tip_pose_cache,
        )

        task_judge, eff_pre_hook, eff_post_hook = _prepare_task_judge_hooks(
            judge_spec=judge_spec,
            task_key=task_key,
            scene=scene,
            interface=interface,
            pre_block_hook=pre_block_hook,
            post_block_hook=post_block_hook,
            scene_usd=scene_usd,
        )
        if task_judge is not None:
            task_judge.set_world_state_start(
                _capture_runtime_world_state(
                    runtime=runtime, robot_cfg=robot_cfg, task_key=task_key, scene=scene
                )
            )

        for idx, spec in enumerate(specs):
            lbl = f"block {idx + 1}/{len(specs)}"
            if isinstance(spec, ParallelSpec):
                _execute_parallel(
                    ctx,
                    spec,
                    runner_prefix="TaskQ",
                    idx_label=lbl,
                    execute_stage_kwargs=execute_stage_kwargs,
                    task_key=task_key,
                    scene=scene,
                    block_index=idx,
                    pre_block_hook=eff_pre_hook,
                    post_block_hook=eff_post_hook,
                )
            else:
                _execute_block(
                    ctx,
                    spec,
                    runner_prefix="TaskQ",
                    idx_label=lbl,
                    execute_stage_kwargs=execute_stage_kwargs,
                    task_key=task_key,
                    scene=scene,
                    block_index=idx,
                    pre_block_hook=eff_pre_hook,
                    post_block_hook=eff_post_hook,
                )

        interface.send_fsm_command(FSM_HOLD)
        print("[OK] Task queue completed")
    except Exception as err:
        if task_judge is not None:
            task_judge.record_execution_error(err)
        import traceback

        traceback.print_exc()
        print(f"[ERROR] Task queue failed: {err}")
        raise
    finally:
        end_state = (
            _capture_runtime_world_state(
                runtime=runtime, robot_cfg=robot_cfg, task_key=task_key, scene=scene
            )
            if (task_judge is not None or save_state_path)
            else None
        )
        if task_judge is not None and end_state is not None:
            task_judge.set_world_state_end(end_state)
        _save_world_state_if_needed(save_state_path, end_state)
        _finalize_task_judge(task_judge, judge_spec, diag_dir=diag_dir)
        sim_time.shutdown()
        if robot_connected:
            interface.disconnect()
            print("[OK] Robot disconnected")



def run_task_queue_on_connected_interface(
    *,
    interface: Any,
    sim_time: SimTimeHelper,
    robot_cfg: Any,
    runtime: MergedQueueConfig,
    blocks: Sequence[BlockSpec | ParallelSpec | dict[str, Any]],
    reset_env: bool = True,
    use_stamped: bool = True,
    execute_stage_kwargs: Mapping[str, Any] | None = None,
    not_first_scene_in_batch: bool = False,
    consecutive_same_task_in_chain: bool = False,
    segment: SegmentContext | None = None,
    use_isaac_base_pose: bool = True,
    task_key: str = "",
    scene: str = "",
    object_resolution: Any | None = None,
    grasp_offset_cache: dict[tuple[str, str], tuple[float, float, float]] | None = None,
    ee_tip_pose_cache: dict[tuple[str, str], Any] | None = None,
    hold_on_finish: bool = True,
    judge_spec: Any | None = None,
    diag_dir: Path | str | None = None,
    scene_usd: Path | str | None = None,
    restore_state: Mapping[str, Any] | None = None,
    save_state_path: Path | str | None = None,
    perturb_xy_m: float = 0.0,
    perturb_yaw_deg: float = 0.0,
    perturb_seed: int | None = None,
    pre_block_hook: Callable[[Any, BlockSpec], None] | None = None,
    post_block_hook: Callable[[Any, BlockSpec], None] | None = None,
    fleet: Any | None = None,
    robot_id: str = "",
) -> None:
    """Execute one task_queue on an already-connected interface (no connect/disconnect)."""
    specs: list[QueueBlock] = [
        b if isinstance(b, (BlockSpec, ParallelSpec)) else block_spec_from_mapping(b) for b in blocks
    ]
    if not specs:
        raise ValueError("task queue blocks list is empty")

    if reset_env:
        # Earlier segments' async judges must finish observing before the world is reset.
        wait_background_judge_finalizers()
        reset_queue_task_environment(specs=specs, runtime=runtime, robot_cfg=robot_cfg, sim_time=sim_time)
        if queue_requires_nav2(specs):
            _wait_nav_tf_ready(interface, sim_time=sim_time)

    _apply_restore_state_if_needed(
        restore_state,
        runtime=runtime,
        perturb_xy_m=perturb_xy_m,
        perturb_yaw_deg=perturb_yaw_deg,
        perturb_seed=perturb_seed,
    )

    ctx = build_queue_runtime_context(
        interface=interface,
        robot_cfg=robot_cfg,
        sim_time=sim_time,
        runtime=runtime,
        use_stamped=use_stamped,
        not_first_scene_in_batch=not_first_scene_in_batch,
        consecutive_same_task_in_chain=consecutive_same_task_in_chain,
        segment=segment,
        use_isaac_base_pose=use_isaac_base_pose,
        task_key=task_key,
        scene=scene,
        object_resolution=object_resolution,
        grasp_offset_cache=grasp_offset_cache,
        ee_tip_pose_cache=ee_tip_pose_cache,
        fleet=fleet,
        robot_id=robot_id,
    )

    task_judge, eff_pre_hook, eff_post_hook = _prepare_task_judge_hooks(
        judge_spec=judge_spec,
        task_key=task_key,
        scene=scene,
        interface=interface,
        pre_block_hook=pre_block_hook,
        post_block_hook=post_block_hook,
        scene_usd=scene_usd,
    )
    if task_judge is not None:
        task_judge.set_world_state_start(
            _capture_runtime_world_state(
                runtime=runtime, robot_cfg=robot_cfg, task_key=task_key, scene=scene
            )
        )

    _rprefix = f"TaskQ:{robot_id}" if robot_id else "TaskQ"
    try:
        for idx, spec in enumerate(specs):
            lbl = f"block {idx + 1}/{len(specs)}"
            if isinstance(spec, ParallelSpec):
                _execute_parallel(
                    ctx,
                    spec,
                    runner_prefix=_rprefix,
                    idx_label=lbl,
                    execute_stage_kwargs=execute_stage_kwargs,
                    task_key=task_key,
                    scene=scene,
                    block_index=idx,
                    pre_block_hook=eff_pre_hook,
                    post_block_hook=eff_post_hook,
                )
            else:
                _execute_block(
                    ctx,
                    spec,
                    runner_prefix=_rprefix,
                    idx_label=lbl,
                    execute_stage_kwargs=execute_stage_kwargs,
                    task_key=task_key,
                    scene=scene,
                    block_index=idx,
                    pre_block_hook=eff_pre_hook,
                    post_block_hook=eff_post_hook,
                )

        if hold_on_finish:
            interface.send_fsm_command(FSM_HOLD)
        print("[OK] Task queue completed")
    except Exception as err:
        if task_judge is not None:
            task_judge.record_execution_error(err)
        raise
    finally:
        end_state = (
            _capture_runtime_world_state(
                runtime=runtime, robot_cfg=robot_cfg, task_key=task_key, scene=scene
            )
            if (task_judge is not None or save_state_path)
            else None
        )
        if task_judge is not None and end_state is not None:
            task_judge.set_world_state_end(end_state)
        _save_world_state_if_needed(save_state_path, end_state)
        # Async judges keep observing pending windows while the next chain segment runs.
        _finalize_task_judge(task_judge, judge_spec, diag_dir=diag_dir, background=True)


def _format_interactive_block_prompt(spec: QueueBlock, lbl: str) -> str:
    if isinstance(spec, ParallelSpec):
        skill_part = f"parallel({len(spec.skills)})"
        id_part = ""
    else:
        skill_part = spec.skill
        id_part = f", id={spec.id!r}" if spec.id else ""
    return f"[{lbl}] Next block: skill={skill_part}{id_part}"


def _drain_stdin_buffer(stream: TextIO | None = None) -> None:
    try:
        target = stream if stream is not None else sys.stdin
        if target.isatty():
            termios.tcflush(target.fileno(), termios.TCIFLUSH)
    except (AttributeError, OSError, termios.error):
        return


def _prompt_nav_block_action(spec: BlockSpec, lbl: str) -> str:
    """Return 'run', 'skip', or 'quit' for an interactive navigation block."""
    label = _block_label(spec)
    while True:
        _drain_stdin_buffer()
        print(f"\n[{lbl}] Navigation block: {label}")
        print("  Press Enter/r to run, s to skip this navigation skill, or q to stop.")
        raw = input("> ").strip().lower()
        if raw in {"", "r", "run", "y", "yes"}:
            return "run"
        if raw in {"s", "skip"}:
            return "skip"
        if raw in {"q", "quit"}:
            return "quit"
        print("  Please enter Enter/r, s, or q.")


def _filter_interactive_parallel_navigation(
    ctx: Any,
    par_spec: ParallelSpec,
    lbl: str,
) -> tuple[str, list[tuple[int, BlockSpec]]]:
    """Return ('run'|'quit', active sub-steps) after prompting for nav sub-steps."""
    active: list[tuple[int, BlockSpec]] = []
    for sub_idx, sub in enumerate(par_spec.skills):
        sub_lbl = f"{lbl}[{sub_idx}]"
        skip_reason = _block_skip_reason(ctx, sub)
        if skip_reason is not None:
            print(f"[TaskQ] {sub_lbl} {_block_label(sub)} -> skipped ({skip_reason})")
            continue
        if is_navigation_skill(sub):
            action = _prompt_nav_block_action(sub, sub_lbl)
            if action == "quit":
                return "quit", active
            if action == "skip":
                print(f"[TaskQ] {sub_lbl} {_block_label(sub)} -> skipped (user skipped navigation)")
                continue
        active.append((sub_idx, sub))
    return "run", active


def _wait_interactive_block_confirm(spec: QueueBlock, lbl: str) -> bool:
    _drain_stdin_buffer()
    print(f"\n{_format_interactive_block_prompt(spec, lbl)}")
    print("  Press Enter to run this block, or 'q' to stop (FSM_HOLD + exit).")
    raw = input("> ").strip().lower()
    return raw != "q"


def run_task_queue_interactive_on_connected_interface(
    *,
    interface: Any,
    sim_time: SimTimeHelper,
    robot_cfg: Any,
    runtime: MergedQueueConfig,
    blocks: Sequence[BlockSpec | ParallelSpec | dict[str, Any]],
    reset_env: bool = False,
    use_stamped: bool = True,
    use_isaac_base_pose: bool = True,
    execute_stage_kwargs: Mapping[str, Any] | None = None,
    not_first_scene_in_batch: bool = False,
    consecutive_same_task_in_chain: bool = False,
    segment: SegmentContext | None = None,
    task_key: str = "",
    scene: str = "",
    object_resolution: Any | None = None,
    grasp_offset_cache: dict[tuple[str, str], tuple[float, float, float]] | None = None,
    ee_tip_pose_cache: dict[tuple[str, str], Any] | None = None,
    hold_on_finish: bool = True,
    post_block_hook: Callable[[Any, BlockSpec], None] | None = None,
) -> None:
    """逐 block 等待 Enter 后执行；输入 ``q`` 则 ``FSM_HOLD`` 并提前退出。"""
    specs: list[QueueBlock] = [
        b if isinstance(b, (BlockSpec, ParallelSpec)) else block_spec_from_mapping(b) for b in blocks
    ]
    if not specs:
        raise ValueError("task queue blocks list is empty")

    if reset_env:
        reset_queue_task_environment(specs=specs, runtime=runtime, robot_cfg=robot_cfg, sim_time=sim_time)
        if queue_requires_nav2(specs):
            _wait_nav_tf_ready(interface, sim_time=sim_time)

    ctx = build_queue_runtime_context(
        interface=interface,
        robot_cfg=robot_cfg,
        sim_time=sim_time,
        runtime=runtime,
        use_stamped=use_stamped,
        not_first_scene_in_batch=not_first_scene_in_batch,
        consecutive_same_task_in_chain=consecutive_same_task_in_chain,
        segment=segment,
        use_isaac_base_pose=use_isaac_base_pose,
        task_key=task_key,
        scene=scene,
        object_resolution=object_resolution,
        grasp_offset_cache=grasp_offset_cache,
        ee_tip_pose_cache=ee_tip_pose_cache,
    )

    total = len(specs)
    for idx, spec in enumerate(specs):
        lbl = f"block {idx + 1}/{total}"

        if isinstance(spec, ParallelSpec):
            par_skip_reason = _block_skip_reason(ctx, spec)
            if par_skip_reason is not None:
                print(f"[TaskQ] {lbl} parallel({len(spec.skills)}) -> skipped ({par_skip_reason})")
                continue
            if not _wait_interactive_block_confirm(spec, lbl):
                print(f"[info] Stopped before {lbl} (user quit)")
                interface.send_fsm_command(FSM_HOLD)
                return
            action, active = _filter_interactive_parallel_navigation(ctx, spec, lbl)
            if action == "quit":
                print(f"[info] Stopped before {lbl} (user quit)")
                interface.send_fsm_command(FSM_HOLD)
                return
            _execute_parallel_active_subset(
                ctx,
                spec,
                active,
                runner_prefix="TaskQ",
                idx_label=lbl,
                execute_stage_kwargs=execute_stage_kwargs,
                task_key=task_key,
                scene=scene,
                block_index=idx,
            )
            continue

        if _block_skip_reason(ctx, spec) is not None:
            _execute_block(
                ctx,
                spec,
                runner_prefix="TaskQ",
                idx_label=lbl,
                execute_stage_kwargs=execute_stage_kwargs,
                task_key=task_key,
                scene=scene,
                block_index=idx,
            )
            continue

        if is_navigation_skill(spec):
            action = _prompt_nav_block_action(spec, lbl)
            if action == "quit":
                print(f"[info] Stopped before {lbl} (user quit)")
                interface.send_fsm_command(FSM_HOLD)
                return
            if action == "skip":
                print(f"[TaskQ] {lbl} {_block_label(spec)} -> skipped (user skipped navigation)")
                continue
        elif not _wait_interactive_block_confirm(spec, lbl):
            print(f"[info] Stopped before {lbl} (user quit)")
            interface.send_fsm_command(FSM_HOLD)
            return

        _execute_block(
            ctx,
            spec,
            runner_prefix="TaskQ",
            idx_label=lbl,
            execute_stage_kwargs=execute_stage_kwargs,
            task_key=task_key,
            scene=scene,
            block_index=idx,
        )

    interface.send_fsm_command(FSM_HOLD)
    print("[OK] Interactive task queue completed")
