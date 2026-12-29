"""Dual-arm queue skills (``dual_arm.*``): carry + handover sync + cache goto."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from typing import Any

from geometry_msgs.msg import Pose

from ros2_robot_interface.utils.quat_pose import (  # pyright: ignore[reportMissingImports]
    euler_rpy_to_quat_xyzw,
    quat_multiply,
    quat_normalize,
    rotate_vector_by_quat,
)

from robot_action_composer.motion_generation.sequence.cartesian_stages import (  # pyright: ignore[reportMissingImports]
    ArmSide,
    ArmTarget,
    SendMode,
    StageTarget,
    build_bimanual_place_relative_sequence,
)

from robot_action_composer.isaac_sim import (  # pyright: ignore[reportMissingImports]
    SERVICE_CALL_RETRIES,
    SERVICE_CALL_TIMEOUT,
    SERVICE_RETRY_DELAY,
    get_object_pose_from_service,
)
from robot_action_composer.task_runtime.log_utils import (
    fmt_xyz,
    log_detail,
    log_sub,
    log_warn,
    short_prim,
)
from robot_action_composer.task_runtime.object_binding import (
    object_dimension,
    resolve_object_prim_path,
    resolve_pick_object_binding,
)
from robot_action_composer.task_runtime.object_resolution_replay import resolve_object_pose_for_task

from robot_action_composer.motion_generation.tasks.bimanual_carry import (  # pyright: ignore[reportMissingImports]
    BimanualCarryTaskConfig,
    build_bimanual_carry_record_sequence,
)
from robot_action_composer.motion_generation.tasks.bimanual_parallel_pick import (  # pyright: ignore[reportMissingImports]
    BimanualParallelPickTaskConfig,
    build_bimanual_parallel_pick_record_sequence,
    parallel_pick_cfg_from_params,
)
from robot_action_composer.motion_generation.tasks.handover import (  # pyright: ignore[reportMissingImports]
    HandoverSyncConfig,
    build_handover_sync_sequence,
)
from robot_action_composer.motion_generation.tasks.pick_place import (  # pyright: ignore[reportMissingImports]
    apply_object_local_offset_to_pose,
)

from robot_action_composer.task_runtime.context import QueueRuntimeContext
from robot_action_composer.task_runtime.ee_motion_frame import (
    bimanual_pose_source_frame,
    bimanual_poses_in_motion_frame,
    clone_pose,
    param_vec3,
    pose_quat_xyzw,
    set_pose_quat_xyzw,
    tf_lookup_timeout_from_params,
)
from robot_action_composer.task_runtime.pallet_grid import (
    cell_center,
    edge_prim_path,
    pallet_frame_from_edges,
    parent_xy,
    parse_layout,
    parse_slot,
)
from robot_action_composer.task_runtime.placement.frames import resolve_ee_tip_pair
from robot_action_composer.task_runtime.registry import register_skill
from robot_action_composer.task_runtime.skills.single_arm import (
    _is_bimanual_ee_cache,
    _pick_execution_frame_id,
    _pick_tf_timeout,
    _refresh_live_base_pose_if_available,
    _resolve_ee_tip_handle_target,
    _scratch_pose_entry_to_geometry_pose,
    _stages_in_command_ee_frame,
)
from robot_action_composer.task_runtime.types import ExecutionMeta


def _dual_mode(ctx: QueueRuntimeContext) -> SendMode:
    return SendMode.DUAL_ARM_STAMPED if ctx.use_stamped else SendMode.UNSTAMPED


def _require_carry(ctx: QueueRuntimeContext) -> BimanualCarryTaskConfig:
    c = ctx.carry_task_cfg
    if c is None:
        raise TypeError("dual_arm.carry* skills require carry_task_cfg (bimanual / carry fields in YAML)")
    return c


# 与运控约定一致（ROS 动态参数名）
_ROS_ARM_MOVEL_DURATION_PARAM = "movel_duration"


def _apply_arm_movel_duration(
    ctx: QueueRuntimeContext,
    *,
    duration: Any,
    label: str,
) -> None:
    """在双臂笛卡尔段执行前写 ``arm_controller`` 的 ``movel_duration``（类比 ``body_movej_duration``）。"""
    if duration is None:
        return
    try:
        d = float(duration)
    except (TypeError, ValueError):
        log_warn(f"[{label}] arm_movel_duration must be numeric, got {duration!r}")
        return
    iface = ctx.interface
    node = str(getattr(iface, "arm_controller", "") or "").strip()
    if not node:
        log_warn(
            f"[{label}] arm_movel_duration={d} but arm_controller is empty; "
            "configure unified_arm_joint_controller_topic / left_arm_joint_controller_topic on ROS2RobotInterface.",
        )
        return
    p = _ROS_ARM_MOVEL_DURATION_PARAM
    ok = iface.set_node_parameters(full_node_name=node, parameters={p: d})
    if ok:
        log_detail(f"[{label}] Set {node}.{p} = {d}")
    else:
        log_warn(f"[{label}] failed to set {node}.{p} = {d}")


def _apply_arm_movel_duration_from_carry_cfg(
    ctx: QueueRuntimeContext, cfg: BimanualCarryTaskConfig, *, label: str,
) -> None:
    _apply_arm_movel_duration(ctx, duration=cfg.arm_movel_duration, label=label)


def _reference_target_xyz_from_params(
    ctx: QueueRuntimeContext,
    params: Mapping[str, Any],
    *,
    motion_frame: str,
    label: str,
    object_role: str,
) -> tuple[float, float, float] | None:
    ref_path = resolve_object_prim_path(
        params,
        objects=ctx.objects,
        prim_param="reference_object_prim_path",
        key_params=("reference_object_key", "object_key"),
        required=False,
        label=label,
    )
    if not ref_path:
        return None

    ref_off_obj = param_vec3(params, "object_position_offset", (0.0, 0.0, 0.0))
    if ctx.object_resolution is not None:
        ref_pose = resolve_object_pose_for_task(
            ctx,
            object_prim_path=ref_path,
            include_orientation=True,
            arm_side="none",
            object_role=object_role,
            entity_state_timeout=SERVICE_CALL_TIMEOUT,
            retries=SERVICE_CALL_RETRIES,
            retry_delay=SERVICE_RETRY_DELAY,
        )
    else:
        ref_pose = get_object_pose_from_service(
            ctx.base_world_pos,
            ctx.base_world_quat,
            ref_path,
            include_orientation=True,
        )

    source_frame = str(ctx.frame_id).strip() or "base_link"
    ref_motion = ref_pose
    if motion_frame != source_frame:
        iface = ctx.interface
        if not hasattr(iface, "transform_pose"):
            raise TypeError(
                f"{label}: reference object with motion_frame_id "
                "requires ROS2RobotInterface.transform_pose",
            )
        try:
            tft = float(params.get("tf_lookup_timeout", 2.0))
        except (TypeError, ValueError):
            tft = 2.0
        ref_motion = iface.transform_pose(ref_pose, source_frame, motion_frame, timeout=tft)
        if ref_motion is None:
            raise RuntimeError(
                f"{label}: TF {source_frame!r} -> {motion_frame!r} failed "
                f"for reference object prim={ref_path!r}",
            )

    ref_q = quat_normalize(
        (
            float(ref_motion.orientation.x),
            float(ref_motion.orientation.y),
            float(ref_motion.orientation.z),
            float(ref_motion.orientation.w),
        ),
    )
    ref_off_motion = rotate_vector_by_quat(ref_off_obj, ref_q)
    return (
        float(ref_motion.position.x) + ref_off_motion[0],
        float(ref_motion.position.y) + ref_off_motion[1],
        float(ref_motion.position.z) + ref_off_motion[2],
    )


def _carry_base_frame_id(ctx: QueueRuntimeContext) -> str:
    """物体解算 ``get_object_pose_from_service`` 所用系，与 ``ctx.frame_id`` 一致。"""
    s = str(ctx.frame_id).strip()
    return s or "base_link"


def _carry_execution_frame_id(cfg: BimanualCarryTaskConfig, ctx: QueueRuntimeContext) -> str:
    raw = getattr(cfg, "motion_frame_id", None)
    if raw is None or (isinstance(raw, str) and not str(raw).strip()):
        return _carry_base_frame_id(ctx)
    return str(raw).strip()


def _carry_tf_timeout(cfg: BimanualCarryTaskConfig) -> float:
    t = getattr(cfg, "tf_lookup_timeout", None)
    if t is None:
        return 2.0
    try:
        return float(t)
    except (TypeError, ValueError):
        return 2.0


def _carry_needs_object_orientation(cfg: BimanualCarryTaskConfig) -> bool:
    if bool(getattr(cfg, "use_object_orientation", False)):
        return True
    mode = str(getattr(cfg, "object_orientation_mode", "full") or "full").strip().lower()
    if mode not in ("", "full", "none", "identity", "motion"):
        return True
    span_frame = str(getattr(cfg, "object_span_frame", "motion") or "motion").strip().lower()
    ee_frame = str(getattr(cfg, "ee_orientation_frame", "motion") or "motion").strip().lower()
    return span_frame in ("object", "object_body", "body", "local") or ee_frame in ("object", "object_body", "body", "local")


def _object_position_in_carry_execution_frame(
    ctx: QueueRuntimeContext,
    cfg: BimanualCarryTaskConfig,
    object_position_base: Pose,
) -> Pose:
    """Isaac 物体位姿在 ``ctx.frame_id`` 下；若 ``motion_frame_id`` 不同则 TF 到目标系（与 ``place_relative`` 语义一致）。"""
    base_f = _carry_base_frame_id(ctx)
    exec_f = _carry_execution_frame_id(cfg, ctx)
    if exec_f == base_f:
        return object_position_base
    iface = ctx.interface
    if not hasattr(iface, "transform_pose"):
        raise TypeError("dual_arm.carry: motion_frame_id requires ROS2RobotInterface.transform_pose (TF)")
    out = iface.transform_pose(
        object_position_base,
        base_f,
        exec_f,
        timeout=_carry_tf_timeout(cfg),
    )
    if out is None:
        raise RuntimeError(
            f"dual_arm.carry: TF {base_f!r} -> {exec_f!r} failed for object pose; check motion_frame_id and TF.",
        )
    return out


def _carry_full_stages(
    ctx: QueueRuntimeContext,
    cfg: BimanualCarryTaskConfig,
    object_position: Any,
    *,
    output_frame_id: str,
) -> list[StageTarget]:
    return build_bimanual_carry_record_sequence(
        carry_task_cfg=cfg,
        object_position=object_position,
        gripper_open=ctx.gripper_open,
        gripper_closed=ctx.gripper_closed,
        output_frame_id=output_frame_id,
    )


def _vec3_param(raw: Any, name: str) -> tuple[float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(f"dual_arm.handover: {name} must be [x, y, z], got {raw!r}")
    return (float(raw[0]), float(raw[1]), float(raw[2]))


def _quat4_param(raw: Any, name: str) -> tuple[float, float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError(f"dual_arm.handover: {name} must be [x, y, z, w], got {raw!r}")
    return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))


def _handover_sync_from_params(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> HandoverSyncConfig:
    """队列参数覆盖 ``skill_defaults.dual_arm.handover``。缺字段时沿用已合并配置。"""
    base = ctx.handover_sync

    def _take(name: str) -> Any:
        if name in params and params[name] is not None:
            return params[name]
        if base is not None:
            return getattr(base, name)
        return None

    pos = _take("handover_position")
    left = _take("left_handover_orientation")
    right = _take("right_handover_orientation")
    if pos is None or left is None or right is None:
        raise TypeError(
            "dual_arm.handover requires handover_position and both orientations "
            "(task_queue params or skill_defaults.dual_arm.handover). "
            "Pick side arm comes from common.arm / single_arm.pick."
        )
    offset = _take("receiver_handover_offset")
    if offset is None:
        offset = (0.0, 0.0, 0.0)
    return HandoverSyncConfig(
        handover_position=_vec3_param(pos, "handover_position"),
        left_handover_orientation=_quat4_param(left, "left_handover_orientation"),
        right_handover_orientation=_quat4_param(right, "right_handover_orientation"),
        receiver_handover_offset=_vec3_param(offset, "receiver_handover_offset"),
    )


def _require_parallel_pick_cfg(params: Mapping[str, Any]) -> BimanualParallelPickTaskConfig:
    return parallel_pick_cfg_from_params(params)


def _copy_pose(pose: Pose) -> Pose:
    out = Pose()
    out.position.x = float(pose.position.x)
    out.position.y = float(pose.position.y)
    out.position.z = float(pose.position.z)
    out.orientation.x = float(pose.orientation.x)
    out.orientation.y = float(pose.orientation.y)
    out.orientation.z = float(pose.orientation.z)
    out.orientation.w = float(pose.orientation.w)
    return out


def _resolve_parallel_pick_target_poses(
    ctx: QueueRuntimeContext,
    cfg: BimanualParallelPickTaskConfig,
    *,
    execution_frame_id: str,
    tf_timeout: float,
    left_prim: str,
    left_offset: tuple[float, float, float],
    right_prim: str,
    right_offset: tuple[float, float, float],
) -> dict[str, Any]:
    """Resolve grasp targets + object orientations from ``object_prim_path``.

    Orientation for ``yaw`` / ``yaw_roll`` alignment **must** come from the rigid-body
    ``object_prim_path`` entity state (after optional TF into the execution frame),
    not from a grasp-offset position pose.
    """
    src = str(ctx.frame_id).strip() or "base_link"
    exec_f = str(execution_frame_id).strip() or src

    def _one(side: str, prim: str, off: tuple[float, float, float]) -> tuple[Pose, Pose]:
        if ctx.object_resolution is not None:
            obj_pose = resolve_object_pose_for_task(
                ctx,
                object_prim_path=prim,
                include_orientation=True,
                arm_side=side,
                object_role=f"{side}_pick",
                entity_state_timeout=SERVICE_CALL_TIMEOUT,
                retries=SERVICE_CALL_RETRIES,
                retry_delay=SERVICE_RETRY_DELAY,
            )
        else:
            obj_pose = get_object_pose_from_service(
                ctx.base_world_pos,
                ctx.base_world_quat,
                prim,
                include_orientation=True,
            )
        if exec_f != src:
            iface = ctx.interface
            if not hasattr(iface, "transform_pose"):
                raise TypeError(
                    "dual_arm.parallel_pick: motion_frame_id requires ROS2RobotInterface.transform_pose (TF)"
                )
            transformed = iface.transform_pose(obj_pose, src, exec_f, timeout=tf_timeout)
            if transformed is None:
                raise RuntimeError(
                    f"dual_arm.parallel_pick: TF {src!r} -> {exec_f!r} failed for {side} "
                    f"object_prim_path={prim!r}; check motion_frame_id and TF."
                )
            obj_pose = transformed
        # Keep a pristine copy for orientation alignment (object_prim_path only).
        orient_pose = _copy_pose(obj_pose)
        grasp_pose = apply_object_local_offset_to_pose(_copy_pose(obj_pose), off)
        return grasp_pose, orient_pose

    left_grasp, left_orient = _one("left", left_prim, left_offset)
    right_grasp, right_orient = _one("right", right_prim, right_offset)
    return {
        "left": left_grasp,
        "right": right_grasp,
        "left_orient": left_orient,
        "right_orient": right_orient,
        "left_prim": left_prim,
        "right_prim": right_prim,
    }


def _parallel_pick_full_stages(
    ctx: QueueRuntimeContext,
    cfg: BimanualParallelPickTaskConfig,
    target_poses: Mapping[str, Any],
    *,
    left_ee_orientation_override: tuple[float, float, float, float] | None = None,
    right_ee_orientation_override: tuple[float, float, float, float] | None = None,
    stagger_gripper_close: bool = False,
) -> list[StageTarget]:
    left_pose = target_poses.get("left")
    right_pose = target_poses.get("right")
    left_orient = target_poses.get("left_orient", left_pose)
    right_orient = target_poses.get("right_orient", right_pose)
    if left_pose is None or right_pose is None:
        raise ValueError("parallel pick requires both left and right target poses")
    return build_bimanual_parallel_pick_record_sequence(
        task_cfg=cfg,
        left_target_pose=left_pose,
        right_target_pose=right_pose,
        left_object_pose=left_orient,
        right_object_pose=right_orient,
        left_object_prim=str(target_poses.get("left_prim") or ""),
        right_object_prim=str(target_poses.get("right_prim") or ""),
        gripper_open=ctx.gripper_open,
        gripper_closed=ctx.gripper_closed,
        left_ee_orientation_override=left_ee_orientation_override,
        right_ee_orientation_override=right_ee_orientation_override,
        stagger_gripper_close=stagger_gripper_close,
    )


_REMOVED_PLACE_PARAMS = {
    "release": "松爪已在本技能内；删掉该参数（dual_arm.release_unclamp / retreat_open 已移除）",
    "slide_in_until": "推入拆成独立技能：place_on_pallet 之后接 dual_arm.slide_in（push: arm|base）",
    "slide_in_margin": "改写到 dual_arm.slide_in",
    "slide_in_inner_clear": "改写到 dual_arm.slide_in",
    "slide_in_bumper_z_drop": "改写到 dual_arm.slide_in",
}


def _bimanual_place_stages(
    ctx: QueueRuntimeContext,
    params: Mapping[str, Any],
    *,
    label: str,
    resolve_target: Callable[[str, Pose, Pose], tuple[float, float, float]] | None = None,
    warn_prefix: str = "TaskQ dual_arm place timeout",
    body_pose: Pose | None = None,
    body_frame_id: str | None = None,
) -> tuple[list[StageTarget], ExecutionMeta]:
    """读当前左右末端，平移到目标后松爪、外张、后撤。

    ``resolve_target(motion_frame, left, right)`` 若给出，返回双手中点目标，不再读参考物体。
    ``body_pose`` 写入每一段，发送时切到 ``BODY_TRACKING``。
    """
    for removed, hint in _REMOVED_PLACE_PARAMS.items():
        if removed in params:
            raise ValueError(f"{label}: param {removed!r} was removed; {hint}")
    carry = ctx.carry_task_cfg
    _apply_arm_movel_duration(
        ctx,
        duration=params.get("arm_movel_duration", getattr(carry, "arm_movel_duration", None) if carry else None),
        label=label,
    )
    iface = ctx.interface
    lh, rh = iface.left_arm_handler, iface.right_arm_handler
    if lh is None or rh is None:
        raise TypeError(f"{label} requires left and right arm handlers")
    l0_raw = lh.get_pose()
    r0_raw = rh.get_pose()
    if l0_raw is None or r0_raw is None:
        raise RuntimeError(f"{label}: could not read current left/right EE poses")

    pose_frame = bimanual_pose_source_frame(lh, rh, ctx.frame_id, label=label)
    l0, r0, motion_frame = bimanual_poses_in_motion_frame(
        iface, l0_raw, r0_raw, pose_frame, params, label=label,
    )

    default_spread = 0.0
    default_retreat: tuple[float, float, float] = (-0.2, 0.0, 0.0)
    if carry is not None:
        if carry.arm_merge_distance_y:
            default_spread = float(carry.arm_merge_distance_y)
        if carry.ee_retreat_offset is not None:
            default_retreat = tuple(float(x) for x in carry.ee_retreat_offset)
        else:
            default_retreat = (-0.2, 0.0, 0.0)

    tr = param_vec3(params, "translation_xyz", (0.0, 0.0, 0.0))
    if resolve_target is not None:
        l0 = clone_pose(l0)
        r0 = clone_pose(r0)
        target_xyz = resolve_target(motion_frame, l0, r0)
    else:
        target_xyz = _reference_target_xyz_from_params(
            ctx,
            params,
            motion_frame=motion_frame,
            label=label,
            object_role="place_reference",
        )
    if target_xyz is not None:
        mid_x = (l0.position.x + r0.position.x) * 0.5
        mid_y = (l0.position.y + r0.position.y) * 0.5
        mid_z = (l0.position.z + r0.position.z) * 0.5
        tx, ty, tz = target_xyz
        tr = (tx - mid_x, ty - mid_y, tz - mid_z)

    spread_half = float(params.get("spread_half", params.get("spread_y_half", default_spread)))
    ret = param_vec3(params, "retreat_xyz", default_retreat)
    post_release_lower = None
    if "post_release_lower_xyz" in params:
        post_release_lower = param_vec3(params, "post_release_lower_xyz", (0.0, 0.0, 0.0))
    elif carry is not None and getattr(carry, "ee_pregrasp_lift_offset", None) is not None:
        pr = tuple(float(x) for x in carry.ee_pregrasp_lift_offset)
        # 对称于 carry 的 pregrasp-lift：place 在开爪后默认下移同等位移。
        post_release_lower = (-pr[0], -pr[1], -pr[2])
    # place 未显式配置下降分段时，优先将 carry.ee_lift_offset 映射到闭爪下降段。
    # 当前序列的闭爪段位移 = translation_xyz - post_release_lower_xyz，
    # 因此这里把开爪段改成剩余量，确保闭爪段等于 -carry.ee_lift_offset，
    # 同时两段合计仍精确到 reference offset。
    if (
        post_release_lower is not None
        and "post_release_lower_xyz" not in params
        and carry is not None
        and getattr(carry, "ee_lift_offset", None) is not None
    ):
        cl = tuple(float(x) for x in carry.ee_lift_offset)
        closed_lower = (-cl[0], -cl[1], -cl[2])
        post_release_lower = (
            tr[0] - closed_lower[0],
            tr[1] - closed_lower[1],
            tr[2] - closed_lower[2],
        )
    if post_release_lower is not None and max(abs(post_release_lower[0]), abs(post_release_lower[1]), abs(post_release_lower[2])) < 1e-12:
        post_release_lower = None
    orientation_delta = None
    if "orientation_delta_rpy" in params:
        orientation_delta = param_vec3(params, "orientation_delta_rpy", (0.0, 0.0, 0.0))
        if max(abs(orientation_delta[0]), abs(orientation_delta[1]), abs(orientation_delta[2])) < 1e-12:
            orientation_delta = None
    post_release_right_delta = None
    if "post_release_right_delta_xyz" in params:
        post_release_right_delta = param_vec3(
            params,
            "post_release_right_delta_xyz",
            (0.0, 0.0, 0.0),
        )
        if max(
            abs(post_release_right_delta[0]),
            abs(post_release_right_delta[1]),
            abs(post_release_right_delta[2]),
        ) < 1e-12:
            post_release_right_delta = None
    post_release_right_orientation_delta = None
    if "post_release_right_orientation_delta_rpy" in params:
        post_release_right_orientation_delta = param_vec3(
            params,
            "post_release_right_orientation_delta_rpy",
            (0.0, 0.0, 0.0),
        )
        if max(
            abs(post_release_right_orientation_delta[0]),
            abs(post_release_right_orientation_delta[1]),
            abs(post_release_right_orientation_delta[2]),
        ) < 1e-12:
            post_release_right_orientation_delta = None

    prepare_offset = None
    if "prepare_offset" in params and params.get("prepare_offset") is not None:
        prepare_offset = param_vec3(params, "prepare_offset", (0.0, 0.0, 0.0))
        if max(abs(prepare_offset[0]), abs(prepare_offset[1]), abs(prepare_offset[2])) < 1e-12:
            prepare_offset = None
    release_unclamp_half = float(params.get("release_unclamp_half", 0.0))
    release_unhook_drop_z = float(params.get("release_unhook_drop_z", 0.0) or 0.0)
    raw_slide_arm = params.get("slide_in_arm")
    slide_in_arm = str(raw_slide_arm).strip().lower() if raw_slide_arm else None
    slide_in_offset = float(params.get("slide_in_offset", 0.0) or 0.0)
    if slide_in_arm and abs(slide_in_offset) >= 1e-6 and slide_in_arm not in ("left", "right"):
        raise ValueError(f"{label}: slide_in_arm must be 'left' or 'right', got {raw_slide_arm!r}")

    stages = build_bimanual_place_relative_sequence(
        left_current=l0,
        right_current=r0,
        translation_xyz=tr,
        spread_half=spread_half,
        post_release_lower_xyz=post_release_lower,
        retreat_xyz=ret,
        gripper_open=ctx.gripper_open,
        gripper_closed=ctx.gripper_closed,
        orientation_delta_rpy=orientation_delta,
        post_release_right_delta_xyz=post_release_right_delta,
        post_release_right_orientation_delta_rpy=post_release_right_orientation_delta,
        prepare_offset_xyz=prepare_offset,
        release_unclamp_half=release_unclamp_half,
        release_unhook_drop_z=release_unhook_drop_z,
        slide_in_arm=slide_in_arm,
        slide_in_offset=slide_in_offset,
        stage_prefix="PlaceRel",
        output_frame_id=motion_frame,
        body_pose=body_pose,
        body_frame_id=body_frame_id,
    )
    if slide_in_arm and abs(slide_in_offset) >= 1e-6:
        log_sub(
            f"place: crate offset {slide_in_offset:.3f}m outside the slot ({slide_in_arm} side); "
            "follow with dual_arm.slide_in"
        )
    return stages, ExecutionMeta(
        send_mode=_dual_mode(ctx),
        frame_id=motion_frame,
        warn_prefix=warn_prefix,
    )


def skill_place(
    ctx: QueueRuntimeContext, params: Mapping[str, Any],
) -> tuple[list[StageTarget], ExecutionMeta]:
    """双臂相对放置：读当前左右末端位姿 → 同向平移(持箱) → 松爪 → 沿双手连线外张 → 后撤。

    不依赖货架 prim 与 ``MergedQueueConfig.place``。可选从 ``ctx.carry_task_cfg`` 取
    ``spread_half`` / ``retreat_xyz`` 的默认（与搬运几何一致）。

    params:
        translation_xyz: 平移 [x,y,z]（米），在 **motion 坐标系** 下同加；默认 [0,0,0]。
        post_release_lower_xyz: 可选。在松爪后、外张前对左右同加的位移 [x,y,z]（motion 系）。
            未显式给出时，若 ``carry.ee_pregrasp_lift_offset`` 存在，则默认取其相反数（用于先抬后抓的对称放置下降）。
            且在 place 未显式配置下降分段时，若 ``carry.ee_lift_offset`` 存在，闭爪段优先映射为其相反数，
            开爪段自动改为“到目标平移的剩余量”（保证两段合计仍到参考 offset）。
        orientation_delta_rpy: 可选。松爪前，对左右末端同时左乘的姿态增量 [roll,pitch,yaw]（rad）。
        post_release_right_delta_xyz: 可选。松爪后、外张前，只对右臂同加的位移 [x,y,z]（motion 系）。
        post_release_right_orientation_delta_rpy: 可选。松爪后、外张前，只对右臂左乘的姿态增量 [roll,pitch,yaw]（rad）。
        spread_half: 单侧沿「右→左」在 motion 系 XY 平面的外张距离（米）；
            默认取前序 ``dual_arm.carry.arm_merge_distance_y``；无 carry 时为 ``0``（不外张、不生成该段）。
        retreat_xyz: 外张后左右再同加的位移 [x,y,z]（motion 系）；默认取 carry 的 ``ee_retreat_offset`` 或 [-0.2,0,0]。
        reference_object_prim_path: 可选。若提供，则以该 prim 在 ``motion_frame_id`` 下的位置作为放置参考点。
        reference_object_key / object_key: 可选。从任务 ``objects`` / ``.meta/objects`` 解析
            ``object_prim_path``（显式 ``reference_object_prim_path`` 优先）。
        object_position_offset: 可选。与参考物体联用，按参考物体自身坐标系
            的偏移（米）补偿，再转换到 motion 系叠加到参考点（即偏移方向随参考物体姿态变化）。
            最终会自动换算为本次的 ``translation_xyz``（即参考点目标 - 当前双手中点）。
        motion_frame_id / relative_frame_id: 可选。当前末端数值的**源系**优先取左右臂订阅到的 ``frame_id``，
            若无则退回 ``ctx.frame_id``（Isaac 下常为 base prim 名如 ``base_link``）。与 ``motion_frame_id`` 不同时
            用 ``ROS2RobotInterface.transform_pose`` 变到 motion 系再算几何；``ExecutionMeta.frame_id`` 为 motion 系。
        tf_lookup_timeout: TF 查询超时（秒），默认 2.0。
        arm_movel_duration: 可选；本块优先，否则沿用 ``dual_arm.carry`` 的 ``arm_movel_duration``。
    """
    return _bimanual_place_stages(ctx, params, label="dual_arm.place")


_PLACE_EDGE_ROLE = {
    "+x": "place_edge_pos_x",
    "-x": "place_edge_neg_x",
    "+y": "place_edge_pos_y",
    "-y": "place_edge_neg_y",
}


def _pose_in_motion_frame(
    ctx: QueueRuntimeContext,
    *,
    prim_path: str,
    motion_frame: str,
    object_role: str,
    label: str,
    params: Mapping[str, Any],
) -> Pose:
    """物体位姿转到 ``motion_frame``。无录制会话时直接查 Isaac，与放置参考点同一路径。"""
    source_frame = str(ctx.frame_id).strip() or "base_link"
    if ctx.object_resolution is not None:
        pose = resolve_object_pose_for_task(
            ctx,
            object_prim_path=prim_path,
            include_orientation=True,
            arm_side="none",
            object_role=object_role,
            entity_state_timeout=SERVICE_CALL_TIMEOUT,
            retries=SERVICE_CALL_RETRIES,
            retry_delay=SERVICE_RETRY_DELAY,
        )
    else:
        pose = get_object_pose_from_service(
            ctx.base_world_pos,
            ctx.base_world_quat,
            prim_path,
            include_orientation=True,
        )
    if motion_frame == source_frame:
        return pose
    iface = ctx.interface
    if not hasattr(iface, "transform_pose"):
        raise TypeError(
            f"{label}: motion_frame_id requires ROS2RobotInterface.transform_pose",
        )
    timeout = tf_lookup_timeout_from_params(params)
    moved = iface.transform_pose(pose, source_frame, motion_frame, timeout=timeout)
    if moved is None:
        raise RuntimeError(
            f"{label}: TF {source_frame!r} -> {motion_frame!r} failed for prim={prim_path!r}",
        )
    return moved


def _surface_child(prim_path: str, child: str) -> str:
    return f"{str(prim_path).strip().rstrip('/')}/{child}"


def _hold_body_tracking_pose(
    ctx: QueueRuntimeContext, *, label: str,
) -> tuple[Pose, str]:
    """当前身体位姿，用于切 ``BODY_TRACKING`` 并保持收腰高度。"""
    current = ctx.interface.get_body_current_pose()
    if current is None:
        raise RuntimeError(
            f"{label}: body_tracking requires the current body pose (/body_current_pose)"
        )
    frame = str(getattr(ctx.interface, "body_current_pose_frame_id", "") or "").strip()
    frame = frame or "base_footprint"
    pose = clone_pose(current)
    log_detail(
        f"[{label}] BODY_TRACKING hold "
        f"pos=({pose.position.x:.3f},{pose.position.y:.3f},{pose.position.z:.3f}) "
        f"frame={frame}"
    )
    return pose, frame


def _level_pitch_quaternion_around_axis(
    n_from: tuple[float, float, float],
    n_to: tuple[float, float, float],
    axis: tuple[float, float, float],
    *,
    min_angle_rad: float = 0.008,
    max_angle_rad: float = 0.52,
) -> tuple[float, float, float, float] | None:
    """Return pitch-only quaternion around ``axis`` aligning projected normals."""
    u_sq = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]
    if u_sq < 1e-18:
        return None
    inv_u = 1.0 / math.sqrt(u_sq)
    u = (axis[0] * inv_u, axis[1] * inv_u, axis[2] * inv_u)

    def _project(v: tuple[float, float, float]) -> tuple[float, float, float] | None:
        d = v[0] * u[0] + v[1] * u[1] + v[2] * u[2]
        p = (v[0] - d * u[0], v[1] - d * u[1], v[2] - d * u[2])
        p_sq = p[0] * p[0] + p[1] * p[1] + p[2] * p[2]
        if p_sq < 1e-12:
            return None
        inv_p = 1.0 / math.sqrt(p_sq)
        return (p[0] * inv_p, p[1] * inv_p, p[2] * inv_p)

    a = _project(n_from)
    b = _project(n_to)
    if a is None or b is None:
        return None
    cos_t = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
    cr = (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )
    sin_t = u[0] * cr[0] + u[1] * cr[1] + u[2] * cr[2]
    angle = math.atan2(sin_t, cos_t)
    if abs(angle) <= min_angle_rad or abs(angle) >= max_angle_rad:
        return None
    half = 0.5 * angle
    s = math.sin(half)
    c = math.cos(half)
    return quat_normalize((u[0] * s, u[1] * s, u[2] * s, c))


def _layer_pitch(
    ctx: QueueRuntimeContext,
    params: Mapping[str, Any],
    crate_key: str,
    layer: int,
    label: str,
) -> float:
    """每层堆叠间距（米）：``stack_pitch`` 参数 > 物体 ``stack_pitch`` > 物体 ``height``。

    ``crate_height`` 是旧参数名，等同显式 ``stack_pitch``。第 0 层不需要间距，缺省返回 0。
    """
    for key in ("stack_pitch", "crate_height"):
        if params.get(key) is not None:
            value = float(params[key])
            if not (value > 0.0):
                raise ValueError(f"{label}: {key} must be positive, got {value}")
            return value
    objects = getattr(ctx, "objects", None)
    for field in ("stack_pitch", "height"):
        value = object_dimension(objects, crate_key or None, field)
        if value is not None:
            return value
    if layer > 0:
        raise ValueError(
            f"{label}: layer={layer} needs a layer pitch; set stack_pitch on the block, or "
            f"stack_pitch / height in .meta/objects for crate {crate_key!r}"
        )
    return 0.0


def _pallet_hand_mid_target(
    ctx: QueueRuntimeContext,
    params: Mapping[str, Any],
    motion_frame: str,
    left: Pose,
    right: Pose,
) -> tuple[float, float, float]:
    """把料箱 ``bottom`` 贴到托盘 ``top`` 上该格的落点，双手中点跟随同一位移。"""
    label = "dual_arm.place_on_pallet"
    pallet_path = resolve_object_prim_path(
        params,
        objects=ctx.objects,
        prim_param="object_prim_path",
        key_params=("object_key", "reference_object_key"),
        required=True,
        label=label,
    )
    assert pallet_path
    if "layout" not in params:
        raise ValueError(f"{label} requires layout, e.g. 2x2 or 3x3")
    layout = parse_layout(str(params["layout"]))
    slot = parse_slot(params.get("slot"))
    if slot is None:
        raise ValueError(f"{label} requires slot: [col, row] (col 0 is -X, row 0 is -Y)")
    try:
        layer = int(params.get("layer", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: layer must be an int, got {params.get('layer')!r}") from exc
    if layer < 0:
        raise ValueError(f"{label}: layer must be >= 0, got {layer}")
    place_clearance = float(params.get("place_clearance", 0.0))
    crate_key = str(params.get("crate_object_key") or "").strip()
    if not crate_key:
        crate_key = str(getattr(ctx, "active_object", "") or "").strip()
    layer_pitch = _layer_pitch(ctx, params, crate_key, layer, label)

    _refresh_live_base_pose_if_available(ctx)
    edge_pose: dict[str, Pose] = {}
    for side, role in _PLACE_EDGE_ROLE.items():
        edge_pose[side] = _pose_in_motion_frame(
            ctx,
            prim_path=edge_prim_path(pallet_path, side),
            motion_frame=motion_frame,
            object_role=role,
            label=label,
            params=params,
        )
    frame = pallet_frame_from_edges(
        (float(edge_pose["+x"].position.x), float(edge_pose["+x"].position.y)),
        (float(edge_pose["-x"].position.x), float(edge_pose["-x"].position.y)),
        (float(edge_pose["+y"].position.x), float(edge_pose["+y"].position.y)),
        (float(edge_pose["-y"].position.x), float(edge_pose["-y"].position.y)),
    )
    local = cell_center(frame, layout, slot)
    cx, cy = parent_xy(frame, local)
    top_pose = _pose_in_motion_frame(
        ctx,
        prim_path=_surface_child(pallet_path, "top"),
        motion_frame=motion_frame,
        object_role="place_pallet_top",
        label=label,
        params=params,
    )
    top_q = quat_normalize(
        (
            float(top_pose.orientation.x),
            float(top_pose.orientation.y),
            float(top_pose.orientation.z),
            float(top_pose.orientation.w),
        ),
    )
    lift = rotate_vector_by_quat((0.0, 0.0, layer * layer_pitch + place_clearance), top_q)
    seat = (
        cx + lift[0],
        cy + lift[1],
        float(top_pose.position.z) + lift[2],
    )
    if not crate_key and not str(params.get("crate_object_prim_path") or "").strip():
        raise ValueError(
            f"{label} requires crate_object_key or crate_object_prim_path "
            "(the held crate, whose bottom frame is mated to the pallet top)"
        )
    crate_params: dict[str, Any] = {}
    if params.get("crate_object_prim_path"):
        crate_params["object_prim_path"] = params.get("crate_object_prim_path")
    if crate_key:
        crate_params["object_key"] = crate_key
    crate_path = resolve_object_prim_path(
        crate_params,
        objects=ctx.objects,
        prim_param="object_prim_path",
        key_params="object_key",
        required=True,
        label=f"{label} crate",
    )
    assert crate_path
    bottom_pose = _pose_in_motion_frame(
        ctx,
        prim_path=_surface_child(crate_path, "bottom"),
        motion_frame=motion_frame,
        object_role="place_crate_bottom",
        label=label,
        params=params,
    )
    mid_x = (left.position.x + right.position.x) * 0.5
    mid_y = (left.position.y + right.position.y) * 0.5
    mid_z = (left.position.z + right.position.z) * 0.5
    bot_x = float(bottom_pose.position.x)
    bot_y = float(bottom_pose.position.y)
    bot_z = float(bottom_pose.position.z)
    max_held_dist = params.get("max_held_crate_distance")
    if max_held_dist is not None:
        limit = float(max_held_dist)
        held_dist = math.hypot(mid_x - bot_x, mid_y - bot_y)
        if held_dist > limit:
            raise RuntimeError(
                f"{label}: held crate {crate_path!r} is {held_dist:.2f}m from hand midpoint "
                f"(>{limit:.2f}m); aborting place"
            )
    if bool(params.get("level_crate", False)):
        n_target = rotate_vector_by_quat((0.0, 0.0, 1.0), top_q)
        bot_q = pose_quat_xyzw(bottom_pose)
        n_crate = rotate_vector_by_quat((0.0, 0.0, 1.0), bot_q)
        hand_axis = (left.position.x - right.position.x, left.position.y - right.position.y, 0.0)
        q_level = _level_pitch_quaternion_around_axis(n_crate, n_target, hand_axis)
        if q_level is not None:
            for p in (left, right):
                rx, ry, rz = rotate_vector_by_quat(
                    (p.position.x - mid_x, p.position.y - mid_y, p.position.z - mid_z),
                    q_level,
                )
                p.position.x = mid_x + rx
                p.position.y = mid_y + ry
                p.position.z = mid_z + rz
                set_pose_quat_xyzw(p, quat_normalize(quat_multiply(q_level, pose_quat_xyzw(p))))
            brx, bry, brz = rotate_vector_by_quat(
                (bot_x - mid_x, bot_y - mid_y, bot_z - mid_z),
                q_level,
            )
            bot_x = mid_x + brx
            bot_y = mid_y + bry
            bot_z = mid_z + brz
            tilt_deg = math.degrees(2.0 * math.acos(max(-1.0, min(1.0, abs(q_level[3])))))
            log_detail(
                f"[{label}] level_crate pitch={tilt_deg:.1f}deg "
                f"leveled_bottom=({bot_x:.3f},{bot_y:.3f},{bot_z:.3f})"
            )
    dx = seat[0] - bot_x
    dy = seat[1] - bot_y
    dz = seat[2] - bot_z
    clearance_log = f" clearance={place_clearance:.3f}" if abs(place_clearance) >= 1e-6 else ""
    log_detail(
        f"[{label}] {layout[0]}x{layout[1]} slot=[{slot[0]}, {slot[1]}] layer={layer} "
        f"top_z={float(top_pose.position.z):.3f}{clearance_log} "
        f"bottom=({bottom_pose.position.x:.3f},{bottom_pose.position.y:.3f},{bottom_pose.position.z:.3f}) "
        f"seat=({seat[0]:.3f},{seat[1]:.3f},{seat[2]:.3f}) "
        f"delta=({dx:.3f},{dy:.3f},{dz:.3f}) frame={motion_frame}"
    )
    log_sub(
        f"place: slot=[{slot[0]}, {slot[1]}] L{layer} "
        f"seat={fmt_xyz(seat)} delta={fmt_xyz((dx, dy, dz))} ({motion_frame})"
    )
    return mid_x + dx, mid_y + dy, mid_z + dz


def skill_place_on_pallet(
    ctx: QueueRuntimeContext, params: Mapping[str, Any],
) -> tuple[list[StageTarget], ExecutionMeta]:
    """把料箱底面贴到托盘顶面的一格上并松爪；无推入时再外张、后撤。

    格子与 ``nav.navigate_to_pallet`` 相同：四条 ``edge_mid_*`` 等分，列 0 在 -X，行 0 在 -Y。
    高度不用固定抓点：托盘 ``top``（顶面中心）加 ``layer * 层间距`` 是落点，
    料箱 ``bottom``（底面中心）平移到该点，双手跟随当前抓持偏移。

    默认 ``body_tracking``：每一段带上当前身体位姿，发送时切 ``BODY_TRACKING``，腰保持现状。

    **两种用法**

    - 普通放置：序列 = Prepare → 落箱 → 松爪 → 微外张 → 外张 ``spread_half`` → 后撤 ``retreat_xyz``。
    - 推入放置（给了 ``slide_in_arm`` + ``slide_in_offset``，邻格已有箱子）：箱子先偏出格外侧
      ``slide_in_offset`` 双手落稳，只松开内侧手，外侧手继续抓住，**到此为止**；
      然后接 ``dual_arm.slide_in``：内侧手收起，外侧手抓着把箱子推进槽位。

    params:
        object_prim_path / object_key: 托盘根 prim（其下要有 ``top`` 与四条边中线）。
        crate_object_prim_path / crate_object_key: 正在抱的料箱（其下要有 ``bottom``）。
            缺省用任务 ``active_object``。
        layout / slot: 与导航相同，``slot`` 必填 ``[col, row]``。
        layer: 从 0 起的层号，默认 0。沿 ``top`` 的 +Z 堆叠。
        stack_pitch: 可选。层间距（米）；缺省取该箱 ``.meta/objects`` 的 ``stack_pitch``，再退到 ``height``；
            第 1 层及以上都没有则报错。旧名 ``crate_height`` 等同显式 ``stack_pitch``。
        place_clearance: 落点在 ``top + layer * 层间距`` 之上的释放余量（米），默认 0.0。
        prepare_offset: 可选 ``[x, y, z]``（米，``motion_frame_id`` 系）。给出时先闭爪平移到
            落点叠加该偏移的预放置点，再垂直下放到最终落点。
        body_tracking: 默认 true。为 false 时不发身体目标。
        release_unclamp_half / release_unhook_drop_z: 松爪后仍夹着时的微外张 / 脱钩下压。
        spread_half / retreat_xyz（仅无推入时有效）/ motion_frame_id / arm_movel_duration: 同 ``dual_arm.place``。
        slide_in_arm / slide_in_offset: 推入放置的外侧手与偏出量；空或 0 表示普通放置。

    已移除的参数：``release``、``slide_in_until``、``slide_in_margin`` / ``slide_in_inner_clear`` /
    ``slide_in_bumper_z_drop``（后三者移到 ``dual_arm.slide_in``）。
    """
    label = "dual_arm.place_on_pallet"
    body_pose: Pose | None = None
    body_frame_id: str | None = None
    if bool(params.get("body_tracking", True)):
        body_pose, body_frame_id = _hold_body_tracking_pose(ctx, label=label)
    return _bimanual_place_stages(
        ctx,
        params,
        label=label,
        resolve_target=lambda motion_frame, left, right: _pallet_hand_mid_target(
            ctx, params, motion_frame, left, right,
        ),
        warn_prefix="TaskQ dual_arm place_on_pallet timeout",
        body_pose=body_pose,
        body_frame_id=body_frame_id,
    )


def _body_tracking_pose_from_params(
    params: Mapping[str, Any],
    ctx: QueueRuntimeContext,
) -> tuple[Pose | None, str | None]:
    """身体目标。``body_upright`` 保留当前 xyz，只把朝向收回竖直朝前。"""
    upright = bool(params.get("body_upright", False))
    raw = params.get("body_position")
    if not upright and raw is None:
        return None, None
    if upright and raw is not None:
        raise ValueError(
            "dual_arm.bimanual_align body_upright keeps the current body position; "
            "do not also set body_position"
        )

    quat = params.get("body_orientation_xyzw", (0.0, 0.0, 0.0, 1.0))
    if not isinstance(quat, (list, tuple)) or len(quat) != 4:
        raise ValueError(
            "dual_arm.bimanual_align body_orientation_xyzw must be [x, y, z, w]"
        )
    pose = Pose()
    pose.orientation.x = float(quat[0])
    pose.orientation.y = float(quat[1])
    pose.orientation.z = float(quat[2])
    pose.orientation.w = float(quat[3])

    requested = str(params.get("body_frame_id") or "").strip()
    if upright:
        current = ctx.interface.get_body_current_pose()
        if current is None:
            raise RuntimeError(
                "dual_arm.bimanual_align body_upright requires the current body pose "
                "(/body_current_pose)"
            )
        reported = str(getattr(ctx.interface, "body_current_pose_frame_id", "") or "").strip()
        if requested and reported and requested != reported:
            raise ValueError(
                "dual_arm.bimanual_align body_frame_id "
                f"{requested!r} does not match current body pose frame {reported!r}"
            )
        pose.position.x = float(current.position.x)
        pose.position.y = float(current.position.y)
        pose.position.z = float(current.position.z)
        frame = requested or reported or "base_footprint"
    else:
        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            raise ValueError(
                "dual_arm.bimanual_align body_position must be [x, y, z] in body_frame_id"
            )
        pose.position.x = float(raw[0])
        pose.position.y = float(raw[1])
        pose.position.z = float(raw[2])
        frame = requested or "base_footprint"
    log_detail(
        f"[dual_arm.bimanual_align] BODY_TRACKING "
        f"{'upright ' if upright else ''}"
        f"pos=({pose.position.x:.3f},{pose.position.y:.3f},{pose.position.z:.3f}) "
        f"frame={frame}"
    )
    return pose, frame


def _optional_mid_axis(raw: Any, *, mid: float, delta: float, axis: str) -> float:
    """``null`` → ``mid + delta``；数值 → 绝对目标。"""
    if raw is None:
        return float(mid) + float(delta)
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"dual_arm.bimanual_align align_position {axis} must be float or null, got {raw!r}"
        ) from exc


def _hands_level_rotation(
    left: Pose,
    right: Pose,
    *,
    min_deg: float,
    max_deg: float,
    label: str,
) -> tuple[tuple[float, float], float] | None:
    """Horizontal axis ``(kx, ky)`` and angle that rotate the left→right hand line level."""
    vx = float(right.position.x) - float(left.position.x)
    vy = float(right.position.y) - float(left.position.y)
    vz = float(right.position.z) - float(left.position.z)
    h = math.hypot(vx, vy)
    if h < 0.2:
        log_detail(f"[{label}] level_hands skipped: hands only {h:.3f} m apart in XY")
        return None
    angle = math.atan2(vz, h)
    deg = math.degrees(angle)
    if abs(deg) < min_deg:
        log_detail(f"[{label}] level_hands: tilt {deg:+.2f}deg (dz={vz * 100:+.1f}cm) within tolerance")
        return None
    if abs(deg) > max_deg:
        log_detail(
            f"[{label}] WARN level_hands skipped: tilt {deg:+.2f}deg (dz={vz * 100:+.1f}cm) "
            f"exceeds level_hands_max_deg={max_deg:.1f}"
        )
        return None
    log_detail(f"[{label}] level_hands: tilt {deg:+.2f}deg (dz={vz * 100:+.1f}cm) -> 0")
    return (-vy / h, vx / h), angle


def skill_bimanual_align(
    ctx: QueueRuntimeContext, params: Mapping[str, Any],
) -> tuple[list[StageTarget], ExecutionMeta]:
    """持箱时双臂对齐：将 **左右末端中点** 移到目标位置（可选姿态增量），``motion_frame_id`` 下计算。

    左右手 **同加** 位置增量，相对几何不变。目标可用 ``align_position: [x,y,z]`` 直接指定，
    或用 ``reference_object_prim_path`` / ``reference_object_key`` + ``object_position_offset``
    从场景 prim 动态解析。

    ``align_position`` 元素可为 ``null``：该轴用「当前中点 + ``position_delta``」。
    例如底盘对称回正并抬退：``align_position: [null, 0.0, null]`` +
    ``position_delta: [-0.10, 0.0, 0.20]`` → 中点 Y→0，同时 −X 10cm、+Z 20cm。

    姿态：可选 ``orientation_delta_rpy``（``[roll, pitch, yaw]`` 弧度），左乘当前左、右末端四元数。

    params:
        align_position: ``[x, y, z]``（米），双臂中心目标；元素 ``null`` = 当前中点 + delta。
        position_delta: 可选 ``[dx, dy, dz]``，与 ``align_position`` 的 ``null`` 轴叠加。
        reference_object_prim_path: 可选。若提供，则以该 prim 在 ``motion_frame_id`` 下的位置作为目标。
        reference_object_key / object_key: 可选。从 ``objects`` 解析参考 prim。
        object_position_offset: 可选。与参考物体联用，按参考物体自身坐标系偏移。
        orientation_delta_rpy, min_abs_orientation_rpy, motion_frame_id,
        min_abs_delta_y / min_abs_delta_x / min_abs_delta_z, arm_movel_duration: 同前。
        body_position: 可选 ``[x, y, z]``（米）。给出后与双臂目标同一条消息发送，
            并切到 ``BODY_TRACKING``。
        body_upright: 可选。为真时位置用当前身体位姿，朝向改成竖直、+X 朝前，
            不把躯干拉到全零关节的固定点。
        body_orientation_xyzw: 可选四元数。``body_position`` 缺省为单位姿态；
            ``body_upright`` 默认也是单位姿态。
        body_frame_id: 身体位姿坐标系。``body_upright`` 缺省沿用当前位姿的 frame。
        level_hands: 可选。为真时把左右手连线绕中点刚性转到水平（两手同高、姿态同转），
            消除单手先抬造成的箱子倾斜；相对位姿不变，可在 ``ARMS_COUPLED`` 下使用。
        level_hands_min_deg / level_hands_max_deg: 倾角小于下限不动（默认 0.3°），
            大于上限只告警不动（默认 10°）。
    """
    label = "dual_arm.bimanual_align"
    iface = ctx.interface
    lh, rh = iface.left_arm_handler, iface.right_arm_handler
    if lh is None or rh is None:
        raise TypeError(f"{label} requires left and right arm handlers")
    l0_raw = lh.get_pose()
    r0_raw = rh.get_pose()
    if l0_raw is None or r0_raw is None:
        raise RuntimeError(f"{label}: could not read current left/right EE poses")

    pose_frame = bimanual_pose_source_frame(lh, rh, ctx.frame_id, label=label)
    l0, r0, motion_frame = bimanual_poses_in_motion_frame(
        iface, l0_raw, r0_raw, pose_frame, params, label=label,
    )

    mid_x = (l0.position.x + r0.position.x) * 0.5
    mid_y = (l0.position.y + r0.position.y) * 0.5
    mid_z = (l0.position.z + r0.position.z) * 0.5
    ddx, ddy, ddz = param_vec3(params, "position_delta", (0.0, 0.0, 0.0))

    ref_target = _reference_target_xyz_from_params(
        ctx,
        params,
        motion_frame=motion_frame,
        label=label,
        object_role="bimanual_align_reference",
    )
    if ref_target is not None:
        target_mid_x = float(ref_target[0]) + ddx
        target_mid_y = float(ref_target[1]) + ddy
        target_mid_z = float(ref_target[2]) + ddz
    else:
        ap = params.get("align_position")
        level_only = bool(params.get("level_hands", False))
        if ap is None and (ddx != 0.0 or ddy != 0.0 or ddz != 0.0 or level_only):
            target_mid_x, target_mid_y, target_mid_z = mid_x + ddx, mid_y + ddy, mid_z + ddz
        elif not isinstance(ap, (list, tuple)) or len(ap) != 3:
            raise ValueError(
                "align_position is required and must be a length-3 list [x, y, z] "
                "(null 元素 = 当前中点+position_delta)，"
                "unless reference_object_*, position_delta or level_hands alone is provided",
            )
        else:
            target_mid_x = _optional_mid_axis(ap[0], mid=mid_x, delta=ddx, axis="x")
            target_mid_y = _optional_mid_axis(ap[1], mid=mid_y, delta=ddy, axis="y")
            target_mid_z = _optional_mid_axis(ap[2], mid=mid_z, delta=ddz, axis="z")

    try:
        min_abs = float(params.get("min_abs_delta_y", 1e-4))
    except (TypeError, ValueError):
        min_abs = 1e-4
    try:
        min_abs_x = float(params.get("min_abs_delta_x", min_abs))
    except (TypeError, ValueError):
        min_abs_x = min_abs
    try:
        min_abs_z = float(params.get("min_abs_delta_z", min_abs))
    except (TypeError, ValueError):
        min_abs_z = min_abs

    delta_x = target_mid_x - mid_x
    delta_y = target_mid_y - mid_y
    delta_z = target_mid_z - mid_z
    log_sub(
        f"align: mid={fmt_xyz((mid_x, mid_y, mid_z))} -> {fmt_xyz((target_mid_x, target_mid_y, target_mid_z))} "
        f"delta={fmt_xyz((delta_x, delta_y, delta_z))} ({motion_frame})"
    )

    dr, dp, dyaw = param_vec3(params, "orientation_delta_rpy", (0.0, 0.0, 0.0))
    try:
        min_abs_ori = float(params.get("min_abs_orientation_rpy", 1e-4))
    except (TypeError, ValueError):
        min_abs_ori = 1e-4
    has_ori = max(abs(dr), abs(dp), abs(dyaw)) >= min_abs_ori
    square_yaw = bool(params.get("square_yaw", False))
    yaw_corr = 0.0
    if square_yaw:
        vx = float(l0.position.x) - float(r0.position.x)
        vy = float(l0.position.y) - float(r0.position.y)
        if vy > 0.2:
            cur_yaw = math.atan2(-vx, vy)
            raw_corr = max(-0.35, min(0.35, -cur_yaw))
            if abs(raw_corr) >= 0.015:
                yaw_corr = raw_corr
    level = None
    if bool(params.get("level_hands", False)):
        level = _hands_level_rotation(
            l0,
            r0,
            min_deg=float(params.get("level_hands_min_deg", 0.3)),
            max_deg=float(params.get("level_hands_max_deg", 10.0)),
            label=label,
        )
    move_x = abs(delta_x) >= min_abs_x
    move_y = abs(delta_y) >= min_abs
    move_z = abs(delta_z) >= min_abs_z
    body_pose, body_frame_id = _body_tracking_pose_from_params(params, ctx)
    if not (
        move_y or move_x or move_z or has_ori or abs(yaw_corr) >= 1e-6
        or level is not None or body_pose is not None
    ):
        return [], ExecutionMeta(
            send_mode=_dual_mode(ctx),
            frame_id=motion_frame,
            warn_prefix=f"TaskQ {label} timeout",
        )

    c_opt = ctx.carry_task_cfg
    _apply_arm_movel_duration(
        ctx,
        duration=params.get("arm_movel_duration", getattr(c_opt, "arm_movel_duration", None) if c_opt else None),
        label=label,
    )

    l1 = clone_pose(l0)
    r1 = clone_pose(r0)
    if move_y:
        l1.position.y += delta_y
        r1.position.y += delta_y
    if move_x:
        l1.position.x += delta_x
        r1.position.x += delta_x
    if move_z:
        l1.position.z += delta_z
        r1.position.z += delta_z
    if level is not None:
        (kx, ky), angle = level
        c = math.cos(angle)
        s = math.sin(angle)
        mx = (l1.position.x + r1.position.x) * 0.5
        my = (l1.position.y + r1.position.y) * 0.5
        mz = (l1.position.z + r1.position.z) * 0.5
        for p in (l1, r1):
            rx, ry, rz = p.position.x - mx, p.position.y - my, p.position.z - mz
            dot = kx * rx + ky * ry
            p.position.x = mx + rx * c + ky * rz * s + kx * dot * (1.0 - c)
            p.position.y = my + ry * c - kx * rz * s + ky * dot * (1.0 - c)
            p.position.z = mz + rz * c + (kx * ry - ky * rx) * s
        half = 0.5 * angle
        q_lvl = (kx * math.sin(half), ky * math.sin(half), 0.0, math.cos(half))
        set_pose_quat_xyzw(l1, quat_normalize(quat_multiply(q_lvl, pose_quat_xyzw(l1))))
        set_pose_quat_xyzw(r1, quat_normalize(quat_multiply(q_lvl, pose_quat_xyzw(r1))))
    if abs(yaw_corr) >= 1e-6:
        c = math.cos(yaw_corr)
        s = math.sin(yaw_corr)
        mx = (l1.position.x + r1.position.x) * 0.5
        my = (l1.position.y + r1.position.y) * 0.5
        for p in (l1, r1):
            rx = p.position.x - mx
            ry = p.position.y - my
            p.position.x = mx + c * rx - s * ry
            p.position.y = my + s * rx + c * ry
        q_yaw = quat_normalize(euler_rpy_to_quat_xyzw(0.0, 0.0, yaw_corr))
        set_pose_quat_xyzw(l1, quat_normalize(quat_multiply(q_yaw, pose_quat_xyzw(l1))))
        set_pose_quat_xyzw(r1, quat_normalize(quat_multiply(q_yaw, pose_quat_xyzw(r1))))
        log_detail(f"[{label}] square_yaw={math.degrees(yaw_corr):+.1f}deg")
    if has_ori:
        qd = quat_normalize(euler_rpy_to_quat_xyzw(dr, dp, dyaw))
        ql = quat_normalize(quat_multiply(qd, pose_quat_xyzw(l1)))
        qr = quat_normalize(quat_multiply(qd, pose_quat_xyzw(r1)))
        set_pose_quat_xyzw(l1, ql)
        set_pose_quat_xyzw(r1, qr)

    g_cmd = float(ctx.gripper_closed)

    fid = str(motion_frame).strip() or None
    stages = [
        StageTarget(
            name="BimanualAlign-1-Move",
            left=ArmTarget(pose=l1, gripper=g_cmd),
            right=ArmTarget(pose=r1, gripper=g_cmd),
            frame_id=fid,
            skip_gripper_command=True,
            body_pose=body_pose,
            body_frame_id=body_frame_id,
        ),
    ]
    return stages, ExecutionMeta(
        send_mode=_dual_mode(ctx),
        frame_id=motion_frame,
        warn_prefix=f"TaskQ {label} timeout",
    )


def skill_carry(ctx: QueueRuntimeContext, _params: Mapping[str, Any]) -> tuple[list[StageTarget], ExecutionMeta]:
    """双臂搬运：一次执行完整搬运序列。"""
    cfg = _require_carry(ctx)
    _apply_arm_movel_duration_from_carry_cfg(ctx, cfg, label="dual_arm.carry")
    include_orientation = _carry_needs_object_orientation(cfg)
    if ctx.object_resolution is not None:
        oc_base = resolve_object_pose_for_task(
            ctx,
            object_prim_path=cfg.object_prim_path,
            include_orientation=include_orientation,
            arm_side="none",
            object_role="carry_object",
            entity_state_timeout=SERVICE_CALL_TIMEOUT,
            retries=SERVICE_CALL_RETRIES,
            retry_delay=SERVICE_RETRY_DELAY,
        )
    else:
        oc_base = get_object_pose_from_service(
            ctx.base_world_pos,
            ctx.base_world_quat,
            cfg.object_prim_path,
            include_orientation=include_orientation,
        )
    oc = _object_position_in_carry_execution_frame(ctx, cfg, oc_base)
    ctx.carry_object_position = oc
    exec_f = _carry_execution_frame_id(cfg, ctx)
    stages = _carry_full_stages(ctx, cfg, oc, output_frame_id=exec_f)
    return stages, ExecutionMeta(
        send_mode=_dual_mode(ctx),
        frame_id=exec_f,
        warn_prefix="TaskQ dual_arm carry timeout",
    )


def _prepare_parallel_pick_binding(
    raw: Mapping[str, Any],
    ctx: QueueRuntimeContext,
) -> tuple[dict[str, Any], str, tuple[float, float, float]]:
    binding = dict(raw)
    if not str(binding.get("object_key") or "").strip() and ctx.active_object:
        binding["object_key"] = str(ctx.active_object).strip()
    prim, off = resolve_pick_object_binding(
        binding,
        objects=ctx.objects,
        active_object=ctx.active_object,
        cache=ctx.grasp_offset_cache,
    )
    return binding, prim, off


def skill_parallel_pick(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[StageTarget], ExecutionMeta]:
    cfg = _require_parallel_pick_cfg(params)
    left_raw = params.get("left_pick")
    right_raw = params.get("right_pick")
    if not isinstance(left_raw, Mapping) or not isinstance(right_raw, Mapping):
        raise ValueError("dual_arm.parallel_pick requires left_pick and right_pick mappings")
    left_binding, left_prim, left_off = _prepare_parallel_pick_binding(left_raw, ctx)
    right_binding, right_prim, right_off = _prepare_parallel_pick_binding(right_raw, ctx)
    exec_l = _pick_execution_frame_id(ctx, cfg.left_pick.motion_frame_id)
    exec_r = _pick_execution_frame_id(ctx, cfg.right_pick.motion_frame_id)
    if exec_l != exec_r:
        raise ValueError(
            "dual_arm.parallel_pick: left_pick.motion_frame_id and right_pick.motion_frame_id must "
            f"resolve to the same frame (got {exec_l!r} vs {exec_r!r})"
        )
    exec_f = exec_l
    tf_timeout = max(
        _pick_tf_timeout(cfg.left_pick.tf_lookup_timeout),
        _pick_tf_timeout(cfg.right_pick.tf_lookup_timeout),
    )
    movel = cfg.left_pick.arm_movel_duration
    if movel is None:
        movel = cfg.right_pick.arm_movel_duration
    _apply_arm_movel_duration(ctx, duration=movel, label="dual_arm.parallel_pick")

    use_left_tip = resolve_ee_tip_pair(ctx, "left") is not None
    use_right_tip = resolve_ee_tip_pair(ctx, "right") is not None
    left_ee_ori_override: tuple[float, float, float, float] | None = None
    right_ee_ori_override: tuple[float, float, float, float] | None = None

    if use_left_tip and use_right_tip:
        target_poses: dict[str, Any] = {"left_prim": left_prim, "right_prim": right_prim}
    else:
        target_poses = _resolve_parallel_pick_target_poses(
            ctx,
            cfg,
            execution_frame_id=exec_f,
            tf_timeout=tf_timeout,
            left_prim=left_prim,
            left_offset=left_off,
            right_prim=right_prim,
            right_offset=right_off,
        )

    for side, use_tip, raw, arm_cfg, binding, prim, off in (
        ("left", use_left_tip, left_raw, cfg.left_pick, left_binding, left_prim, left_off),
        ("right", use_right_tip, right_raw, cfg.right_pick, right_binding, right_prim, right_off),
    ):
        if not use_tip:
            continue
        ee_base = (
            arm_cfg.ee_base_orientation
            if "ee_base_orientation" in raw
            else (0.0, 0.0, 0.0, 1.0)
        )
        tip_pose, tip_q, tip_exec_f, tip_src = _resolve_ee_tip_handle_target(
            ctx=ctx,
            binding_params=binding,
            object_prim_path=prim,
            object_position_offset=off,
            motion_frame_id=arm_cfg.motion_frame_id,
            tf_lookup_timeout=tf_timeout,
            ee_base_orientation=ee_base,
            label="dual_arm.parallel_pick",
        )
        target_poses[side] = tip_pose
        target_poses[f"{side}_orient"] = tip_pose
        if side == "left":
            left_ee_ori_override = tip_q
        else:
            right_ee_ori_override = tip_q
        log_sub(
            f"parallel_pick {side}: {short_prim(tip_src)} @ "
            f"{fmt_xyz((tip_pose.position.x, tip_pose.position.y, tip_pose.position.z))} ({tip_exec_f})"
        )

    ctx.parallel_pick_target_poses = dict(target_poses)
    stages = _parallel_pick_full_stages(
        ctx,
        cfg,
        target_poses,
        left_ee_orientation_override=left_ee_ori_override,
        right_ee_orientation_override=right_ee_ori_override,
        stagger_gripper_close=bool(params.get("stagger_gripper_close", False)),
    )
    if use_left_tip or use_right_tip:
        stages = _stages_in_command_ee_frame(
            ctx,
            stages,
            arm_side=ArmSide.LEFT,
            arm_sides=(ArmSide.LEFT, ArmSide.RIGHT),
            ee_target_frame=None,
            ee_command_frame=None,
            tf_lookup_timeout=tf_timeout,
            label="dual_arm.parallel_pick",
        )
        if ctx.use_stamped:
            for st in stages:
                if st.frame_id is None:
                    st.frame_id = exec_f

    ctx.gripper_for_return_home = ctx.gripper_closed
    return stages, ExecutionMeta(
        send_mode=_dual_mode(ctx),
        frame_id=exec_f,
        warn_prefix="TaskQ dual_arm parallel pick timeout",
    )


def skill_goto_cache_pose(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[StageTarget], ExecutionMeta]:
    """双臂同步笛卡尔运动到 ``robot.cache_ee_pose``（``which: both``）写入的左右缓存位姿。"""
    key = str(params.get("key", "saved_ee_pose")).strip() or "saved_ee_pose"
    raw = ctx.scratch_get(key)
    if not isinstance(raw, Mapping) or not _is_bimanual_ee_cache(raw):
        raise ValueError(
            f"dual_arm.goto_cache_pose: cache[{key!r}] must be bimanual "
            "(use robot.cache_ee_pose with which: both)"
        )
    left_sub = raw.get("left")
    right_sub = raw.get("right")
    if not isinstance(left_sub, Mapping) or not isinstance(right_sub, Mapping):
        raise ValueError(
            f"dual_arm.goto_cache_pose: cache[{key!r}] needs valid left and right entries"
        )

    def _grip(sub: Mapping[str, Any], side_key: str) -> float:
        sk = f"{side_key}_gripper"
        if params.get(sk) is not None:
            return float(params[sk])
        if params.get("gripper") is not None:
            return float(params["gripper"])
        return float(sub.get("gripper", ctx.gripper_for_return_home))

    left_pose = _scratch_pose_entry_to_geometry_pose(left_sub)
    right_pose = _scratch_pose_entry_to_geometry_pose(right_sub)
    gl = _grip(left_sub, "left")
    gr = _grip(right_sub, "right")

    stages = [
        StageTarget(
            name="TaskQ-DualGotoCachePose",
            left=ArmTarget(pose=left_pose, gripper=gl),
            right=ArmTarget(pose=right_pose, gripper=gr),
        )
    ]
    return stages, ExecutionMeta(
        send_mode=_dual_mode(ctx),
        frame_id=ctx.frame_id,
        warn_prefix="TaskQ dual_arm goto cache pose timeout",
    )


def skill_handover_sync(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[StageTarget], ExecutionMeta]:
    """双臂同步交接（``build_handover_sequence``）；抓取 / 放置由 ``single_arm.pick`` / ``place`` 承担。

    交接「给出」侧由 **抓取臂** 决定：与 ``single_arm.pick.arm`` 一致（合并进 ``QueueSingleArmSlice.common.arm``），
    另一侧为接收臂；无需在 ``dual_arm.handover`` 里单独配置 source/receiver。

    位姿按目标末端 link 书写（默认 ``robot.yaml`` 的 ``ee_target_frame``），下发前换成运控跟踪 link。
    ``motion_frame_id`` 是这些位姿的参考系，直接作为 stamped ``frame_id``。
    """
    hcfg = _handover_sync_from_params(ctx, params)
    # 与 pick 块合并后的臂别（来自 single_arm.pick.arm）
    arm = ctx.task_cfg.common.arm.strip().lower()
    if arm not in ("left", "right"):
        raise ValueError(f"common.arm must be 'left' or 'right' for handover pick side, got {arm!r}")
    source_is_right = arm == "right"
    _apply_arm_movel_duration(
        ctx, duration=params.get("arm_movel_duration"), label="dual_arm.handover"
    )
    stages = build_handover_sync_sequence(
        sync_cfg=hcfg,
        source_is_right=source_is_right,
        gripper_open=ctx.gripper_open,
        gripper_closed=ctx.gripper_closed,
        stage_prefix="Handover",
    )
    motion_frame = str(params.get("motion_frame_id") or ctx.frame_id or "").strip() or ctx.frame_id
    ee_target = params.get("ee_target_frame")
    ee_command = params.get("ee_command_frame")
    tf_timeout = params.get("tf_lookup_timeout")
    if str(params.get("motion_frame_id") or "").strip() == "":
        log_warn(
            f"[dual_arm.handover] motion_frame_id not set; using "
            f"ctx.frame_id={ctx.frame_id!r}. Absolute handover positions are "
            "interpreted in this frame — verify they match the calibration frame."
        )
    stages = _stages_in_command_ee_frame(
        ctx,
        stages,
        arm_side=ArmSide.LEFT,
        arm_sides=(ArmSide.LEFT, ArmSide.RIGHT),
        ee_target_frame=ee_target,
        ee_command_frame=ee_command,
        tf_lookup_timeout=tf_timeout,
        label="dual_arm.handover",
    )
    log_sub(
        f"handover: src={'right' if source_is_right else 'left'} "
        f"pos={fmt_xyz(hcfg.handover_position)} ({motion_frame})"
    )
    return stages, ExecutionMeta(
        send_mode=_dual_mode(ctx),
        frame_id=motion_frame,
        left_arrival_guard_stage="Handover-1-SyncMove" if source_is_right else None,
        warn_prefix="TaskQ dual_arm handover sync timeout",
    )


def register_dual_arm_skills() -> None:
    register_skill("dual_arm.carry", skill_carry)
    register_skill("dual_arm.parallel_pick", skill_parallel_pick)
    register_skill("dual_arm.bimanual_align", skill_bimanual_align)
    register_skill("dual_arm.place", skill_place)
    register_skill("dual_arm.place_on_pallet", skill_place_on_pallet)
    register_skill("dual_arm.handover", skill_handover_sync)
    register_skill("dual_arm.goto_cache_pose", skill_goto_cache_pose)


register_dual_arm_skills()
