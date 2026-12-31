"""Generic single-arm queue skills (pick / place / Cartesian cache goto).

单臂段使用 :class:`~robot_action_composer.task_runtime.config.single_arm.QueueSingleArmSlice`（由结构化配置叠层解析）。
笛卡尔回程用 ``robot.cache_ee_pose`` + ``single_arm.goto_cache_pose``。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import math
from typing import Any

from geometry_msgs.msg import Pose
from ros2_robot_interface.utils.quat_pose import (  # pyright: ignore[reportMissingImports]
    check_pose_arrival,
    euler_rpy_to_quat_xyzw,
    pose_from_tuple,
    quat_multiply,
    quat_normalize,
    quat_xyzw_to_yaw,
    rotate_vector_by_quat,
)

from robot_action_composer.motion_generation.sequence.cartesian_stages import (  # pyright: ignore[reportMissingImports]
    ArmSide,
    ArmStage,
    ArmTarget,
    GripperMode,
    SendMode,
    StageTarget,
    _send_one_gripper_command,
    assign_to_arm,
    build_single_arm_pick_sequence,
    build_single_arm_place_sequence,
    build_single_arm_return_home_sequence,
    build_single_arm_slide_in_sequence,
    pose_tol_ori_to_orient_deg,
)

from robot_action_composer.isaac_sim import (  # pyright: ignore[reportMissingImports]
    SERVICE_CALL_RETRIES,
    SERVICE_CALL_TIMEOUT,
    SERVICE_RETRY_DELAY,
    get_entity_pose_world_service,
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
    resolve_grasp_prim_path,
    resolve_object_local_orient_from_grasp_prim,
    resolve_object_prim_path,
    resolve_pick_object_binding,
)
from robot_action_composer.task_runtime.pallet_grid import (
    cell_center,
    edge_prim_path,
    pallet_frame_from_edges,
    parent_xy,
    parse_layout,
    parse_slot,
)
from robot_action_composer.task_runtime.object_resolution_replay import resolve_object_pose_for_task

from robot_action_composer.motion_generation.tasks.pick_place import (  # pyright: ignore[reportMissingImports]
    apply_object_local_offset_to_pose,
    resolve_place_skill_from_entity,
)
from robot_action_composer.motion_generation.tasks.object_orientation import (  # pyright: ignore[reportMissingImports]
    compose_aligned_ee_orientation,
)

from robot_action_composer.task_runtime.context import (
    QueueRuntimeContext,
    queue_primary_ee_frame_id,
)
from robot_action_composer.task_runtime.ee_motion_frame import (
    clone_pose,
    current_ee_orientation_xyzw,
    param_vec3,
    pose_quat_xyzw,
    read_current_ee_pose_in_motion_frame,
    set_pose_quat_xyzw,
)
from robot_action_composer.task_runtime.placement import (
    align_correction,
    align_ee_to_object_axis,
    align_ee_to_object_pose,
    compute_insert_geometry,
    feedback_pose_as_eef,
    object_axis_in_world,
    pick_tf_timeout as _pick_tf_timeout,
    resolve_held_object_pose,
    retreat_point,
    stages_in_command_ee_frame as _stages_in_command_ee_frame,
    vec_add,
    vec_norm,
    vec_scale,
    vec_sub,
    xyz,
)
from robot_action_composer.task_runtime.placement.frames import resolve_ee_tip_pair
from robot_action_composer.task_runtime.placement.feedback import InsertionFeedbackError, InsertionProgress, damped_correction
from robot_action_composer.task_runtime.registry import register_skill
from robot_action_composer.task_runtime.config.single_arm import (
    QueueSingleArmSlice,
    overlay_queue_single_arm_pick_from_params,
    overlay_queue_single_arm_place_from_params,
    overlay_queue_single_arm_from_params,
)
from robot_action_composer.task_runtime.types import ExecutionMeta, SkillPlan


def _arm_side_and_ee_prefix(qt: QueueSingleArmSlice) -> tuple[ArmSide, bool, str]:
    """按 ``qt.common.arm`` 选择工作臂与 EE 前缀。"""
    arm = qt.common.arm.strip().lower()
    if arm not in ("left", "right"):
        raise ValueError(f"arm must be 'left' or 'right', got {qt.common.arm!r}")
    source_is_right = arm == "right"
    arm_side = ArmSide.RIGHT if source_is_right else ArmSide.LEFT
    ee_prefix = "right_ee" if source_is_right else "left_ee"
    return arm_side, source_is_right, ee_prefix


def _stamped_mode(ctx: QueueRuntimeContext) -> SendMode:
    return SendMode.STAMPED if ctx.use_stamped else SendMode.UNSTAMPED


_ROS_ARM_MOVEL_DURATION_PARAM = "movel_duration"


def _apply_arm_movel_duration(ctx: QueueRuntimeContext, *, duration: Any, label: str) -> None:
    """在单臂笛卡尔段执行前写 ``arm_controller.movel_duration``。"""
    if duration is None or not getattr(ctx, "use_stamped", True):
        return
    try:
        d = float(duration)
    except (TypeError, ValueError):
        print(f"[{label}] WARN: arm_movel_duration must be numeric, got {duration!r}")
        return
    iface = ctx.interface
    node = str(getattr(iface, "arm_controller", "") or "").strip()
    if not node:
        print(
            f"[{label}] WARN: arm_movel_duration={d} but arm_controller is empty; "
            "configure unified_arm_joint_controller_topic / left_arm_joint_controller_topic on ROS2RobotInterface."
        )
        return
    ok = iface.set_node_parameters(full_node_name=node, parameters={_ROS_ARM_MOVEL_DURATION_PARAM: d})
    if ok:
        log_detail(f"[{label}] Set {node}.{_ROS_ARM_MOVEL_DURATION_PARAM} = {d}")
    else:
        log_warn(f"[{label}] failed to set {node}.{_ROS_ARM_MOVEL_DURATION_PARAM} = {d}")


def _pick_execution_frame_id(ctx: QueueRuntimeContext, motion_frame_id: Any) -> str:
    base_f = str(ctx.frame_id).strip() or "base_link"
    if motion_frame_id is None:
        return base_f
    raw = str(motion_frame_id).strip()
    return raw or base_f


def _is_bimanual_ee_cache(raw: Mapping[str, Any]) -> bool:
    """双臂缓存：``robot.cache_ee_pose`` + ``which: both`` 写入的 ``{left, right}``（无顶层 ``pose``）。"""
    return "left" in raw and "right" in raw and "pose" not in raw


def _scratch_pose_entry_to_geometry_pose(entry: Mapping[str, Any]) -> Pose:
    """解析 :func:`robot.cache_ee_pose` 写入的 ``{"pose": {...}, "gripper": ...}``。"""
    pose_d = entry.get("pose")
    if not isinstance(pose_d, Mapping):
        raise ValueError("cached entry missing 'pose' object (use robot.cache_ee_pose)")
    pos = pose_d.get("position")
    ori = pose_d.get("orientation")
    if not isinstance(pos, Mapping) or not isinstance(ori, Mapping):
        raise ValueError("scratch pose expects position and orientation mappings")
    pose = Pose()
    pose.position.x = float(pos["x"])
    pose.position.y = float(pos["y"])
    pose.position.z = float(pos["z"])
    pose.orientation.x = float(ori["x"])
    pose.orientation.y = float(ori["y"])
    pose.orientation.z = float(ori["z"])
    pose.orientation.w = float(ori["w"])
    return pose


def _binding_params_for_pick(params: Mapping[str, Any], pk: Any) -> dict[str, Any]:
    """Build resolve_pick_object_binding input; preserve explicit offset key presence from ``params``."""
    out: dict[str, Any] = {}
    for key in ("object_prim_path", "object_position_offset", "object_key", "grasp_id", "grasp_prim_path"):
        if key in params:
            out[key] = params[key]
    for key in ("object_prim_path", "object_key", "grasp_id", "grasp_prim_path"):
        if key in out:
            continue
        val = getattr(pk, key, None)
        if val is None:
            continue
        if isinstance(val, str) and not val.strip():
            continue
        out[key] = val
    return out


def _clone_pose(pose: Pose) -> Pose:
    out = Pose()
    out.position.x = float(pose.position.x)
    out.position.y = float(pose.position.y)
    out.position.z = float(pose.position.z)
    out.orientation.x = float(pose.orientation.x)
    out.orientation.y = float(pose.orientation.y)
    out.orientation.z = float(pose.orientation.z)
    out.orientation.w = float(pose.orientation.w)
    return out


def _transform_pose_to_exec_frame(
    ctx: QueueRuntimeContext,
    pose: Pose,
    *,
    motion_frame_id: Any,
    tf_lookup_timeout: Any,
    label: str,
    prim_label: str,
) -> tuple[Pose, str]:
    """``pose`` is in ``ctx.frame_id`` (robot base); optionally TF into motion frame."""
    exec_f = _pick_execution_frame_id(ctx, motion_frame_id)
    if exec_f == ctx.frame_id:
        return pose, exec_f
    iface = ctx.interface
    if not hasattr(iface, "transform_pose"):
        raise TypeError(f"{label}: motion_frame_id requires ROS2RobotInterface.transform_pose (TF)")
    transformed = iface.transform_pose(
        pose,
        str(ctx.frame_id),
        exec_f,
        timeout=_pick_tf_timeout(tf_lookup_timeout),
    )
    if transformed is None:
        raise RuntimeError(
            f"{label}: TF {ctx.frame_id!r} -> {exec_f!r} failed for {prim_label!r}; "
            "check motion_frame_id and TF."
        )
    return transformed, exec_f


def _resolve_object_target_pose_from_pick_like_params(
    *,
    ctx: QueueRuntimeContext,
    object_prim_path: str,
    object_position_offset: tuple[float, float, float],
    motion_frame_id: Any,
    tf_lookup_timeout: Any,
    label: str,
    object_role: str | None = None,
    arm_side: str | None = None,
) -> tuple[Pose, Pose, str]:
    """Resolve grasp target + object orientation from ``object_prim_path``.

    Returns ``(grasp_pose, object_orient_pose, exec_frame)``. Orientation for
    ``compose_aligned_ee_orientation`` must come from the rigid-body prim pose
    (after TF), not from the grasp-offset position.
    """
    arm_side_resolved = (arm_side or ctx.task_cfg.common.arm).strip().lower()
    if object_role is None:
        object_role = "pick_target" if label == "single_arm.pick" else "move_to_object_target"
    if ctx.object_resolution is not None:
        obj_pose = resolve_object_pose_for_task(
            ctx,
            object_prim_path=object_prim_path,
            include_orientation=True,
            arm_side=arm_side_resolved,
            object_role=object_role,
            entity_state_timeout=SERVICE_CALL_TIMEOUT,
            retries=SERVICE_CALL_RETRIES,
            retry_delay=SERVICE_RETRY_DELAY,
        )
    else:
        obj_pose = get_object_pose_from_service(
            ctx.base_world_pos,
            ctx.base_world_quat,
            object_prim_path,
            include_orientation=True,
        )
    obj_pose, exec_f = _transform_pose_to_exec_frame(
        ctx,
        obj_pose,
        motion_frame_id=motion_frame_id,
        tf_lookup_timeout=tf_lookup_timeout,
        label=label,
        prim_label=object_prim_path,
    )
    orient_pose = _clone_pose(obj_pose)
    grasp_pose = apply_object_local_offset_to_pose(_clone_pose(obj_pose), object_position_offset)
    return grasp_pose, orient_pose, exec_f


def _refresh_live_base_pose_if_available(ctx: QueueRuntimeContext) -> None:
    """Refresh ``ctx.base_world_pos/quat`` from live sim pose unless replaying or in ``world`` frame.

    When ``ctx.frame_id == "world"``, ``ctx.base_world_pos/quat`` is intentionally kept at
    identity ``((0,0,0), (0,0,0,1))`` so ``get_object_pose_from_service`` returns world
    coordinates matching ``runner.build_queue_runtime_context``.
    """
    if str(getattr(ctx, "frame_id", "") or "").strip().lower() == "world":
        return
    obj_res = getattr(ctx, "object_resolution", None)
    if obj_res is not None and getattr(obj_res, "mode", None) == "replay":
        return
    base_path = str(getattr(ctx, "base_link_entity_path", "") or "").strip()
    if not base_path:
        return
    pos, quat = get_entity_pose_world_service(base_path)
    ctx.base_world_pos = pos
    ctx.base_world_quat = quat


def _resolve_ee_tip_handle_target(
    *,
    ctx: QueueRuntimeContext,
    binding_params: Mapping[str, Any],
    object_prim_path: str,
    object_position_offset: tuple[float, float, float],
    motion_frame_id: Any,
    tf_lookup_timeout: Any,
    ee_base_orientation: tuple[float, float, float, float],
    label: str,
) -> tuple[Pose, tuple[float, float, float, float], str, str]:
    """ee_tip pick：沿用物体清单相对 frame，不另开通路。

    1. ``/get_entity_state`` 读刚体根（抽出后的箱子实时位姿）
    2. ``grasp_id`` → USD 局部链（``/get_prim_attribute``）自动得到 handle 相对偏移/朝向
    3. tip orient = R_object ⊗ R_grasp_local ⊗ ee_base（未写 ee_base → tip // handle）

    勿对 handle 子 Xform 直接 entity-state（拉开后常不更新）。
    """
    _refresh_live_base_pose_if_available(ctx)
    grasp_prim = resolve_grasp_prim_path(
        binding_params,
        objects=ctx.objects,
        object_prim_path=object_prim_path,
    )
    src_label = grasp_prim or object_prim_path
    tip_pose = get_object_pose_from_service(
        ctx.base_world_pos,
        ctx.base_world_quat,
        object_prim_path,
        include_orientation=True,
    )
    obj_q = pose_quat_xyzw(tip_pose)
    if object_position_offset != (0.0, 0.0, 0.0):
        tip_pose = apply_object_local_offset_to_pose(tip_pose, object_position_offset)
    tip_pose, exec_f = _transform_pose_to_exec_frame(
        ctx,
        tip_pose,
        motion_frame_id=motion_frame_id,
        tf_lookup_timeout=tf_lookup_timeout,
        label=label,
        prim_label=src_label,
    )
    # offset 不改朝向；再叠 grasps 的 USD 局部 orient（同 drawer orient_from=handle）
    handle_q = pose_quat_xyzw(tip_pose)
    if grasp_prim:
        q_local = resolve_object_local_orient_from_grasp_prim(object_prim_path, grasp_prim)
        handle_q = quat_normalize(quat_multiply(handle_q, q_local))
    tip_q = quat_normalize(quat_multiply(handle_q, quat_normalize(ee_base_orientation)))
    set_pose_quat_xyzw(tip_pose, tip_q)
    log_detail(
        f"[{label}] ee_tip src={src_label} rigid={object_prim_path} "
        f"offset=({object_position_offset[0]:.4f},{object_position_offset[1]:.4f},"
        f"{object_position_offset[2]:.4f}) frame={exec_f} "
        f"obj_xyzw=({obj_q[0]:.4f},{obj_q[1]:.4f},{obj_q[2]:.4f},{obj_q[3]:.4f}) "
        f"handle_xyzw=({handle_q[0]:.4f},{handle_q[1]:.4f},{handle_q[2]:.4f},{handle_q[3]:.4f}) "
        f"tip_xyzw=({tip_q[0]:.4f},{tip_q[1]:.4f},{tip_q[2]:.4f},{tip_q[3]:.4f}) "
        f"pos=({float(tip_pose.position.x):.4f},{float(tip_pose.position.y):.4f},"
        f"{float(tip_pose.position.z):.4f})"
    )
    return tip_pose, tip_q, exec_f, src_label


def _prepend_crate_clearance_stage(
    ctx: QueueRuntimeContext,
    arm_seq: list[ArmStage],
    *,
    params: Mapping[str, Any],
    clearance: float,
    motion_frame_id: Any,
    tf_lookup_timeout: Any,
    arm_label: str,
) -> list[ArmStage]:
    """Prepend an Approach copy at crate top + ``clearance`` so the hand clears neighbors before descending.

    The height comes from the live crate root (origin on its bottom face) plus ``objects[key].height``,
    not from wherever the pre-pick posture left the hand, so every layer gets the same margin.
    Runs on grasp-center targets, before the tip→command conversion.
    """
    if not arm_seq or not str(arm_seq[0].name).endswith("Approach"):
        raise ValueError("single_arm.pick prepare_above_crate_clearance requires a non-zero prepare_offset")
    if not (math.isfinite(clearance) and clearance > 0.0):
        raise ValueError(f"single_arm.pick prepare_above_crate_clearance must be > 0, got {clearance}")
    object_key = str(params.get("object_key") or ctx.active_object or "").strip()
    crate_path = resolve_object_prim_path(
        params, objects=ctx.objects, active_object=ctx.active_object, use_active_object=True,
        required=True, label="single_arm.pick crate",
    )
    height = object_dimension(ctx.objects, object_key, "height")
    if height is None:
        raise ValueError(f"single_arm.pick prepare_above_crate_clearance needs objects[{object_key!r}].height")
    crate_pose = get_object_pose_from_service(
        ctx.base_world_pos, ctx.base_world_quat, crate_path, include_orientation=True,
    )
    top_pose, _top_frame = _transform_pose_to_exec_frame(
        ctx,
        apply_object_local_offset_to_pose(crate_pose, (0.0, 0.0, height)),
        motion_frame_id=motion_frame_id,
        tf_lookup_timeout=tf_lookup_timeout,
        label="single_arm.pick",
        prim_label=crate_path,
    )
    approach = arm_seq[0]
    approach_z = float(approach.target.pose.position.z)
    top_z = float(top_pose.position.z)
    above_pose = _clone_pose(approach.target.pose)
    above_pose.position.z = max(top_z + clearance, approach_z)
    log_sub(
        f"pick {arm_label}: above crate z={above_pose.position.z:.3f} "
        f"(top={top_z:.3f} + {clearance:.3f}, approach={approach_z:.3f}, {_top_frame})"
    )
    above = replace(approach, name=f"{approach.name}-Above", target=replace(approach.target, pose=above_pose))
    return [above, *arm_seq]


def skill_pick(ctx: QueueRuntimeContext, params: Mapping[str, Any]) -> tuple[list[StageTarget], ExecutionMeta]:
    if not isinstance(ctx.task_cfg, QueueSingleArmSlice):
        raise TypeError(f"single_arm.pick expects QueueSingleArmSlice on ctx.task_cfg, got {type(ctx.task_cfg)}")
    qt = overlay_queue_single_arm_pick_from_params(ctx.task_cfg, params)
    arm_side, _source_is_right, _ee_prefix = _arm_side_and_ee_prefix(qt)
    pk = qt.pick
    binding = _binding_params_for_pick(params, pk)
    if not str(binding.get("object_key") or "").strip() and ctx.active_object:
        binding["object_key"] = str(ctx.active_object).strip()
    path, object_position_offset = resolve_pick_object_binding(
        binding,
        objects=ctx.objects,
        active_object=ctx.active_object,
        cache=ctx.grasp_offset_cache,
    )
    prepare_offset = pk.prepare_offset
    pick_clearance = pk.pick_clearance
    ee_base_orientation = pk.ee_base_orientation
    motion_frame_id = pk.motion_frame_id
    tf_lookup_timeout = pk.tf_lookup_timeout
    arm_movel_duration = pk.arm_movel_duration
    # common.use_object_orientation=true 时等价于 ee_orientation_frame=object（兼容旧字段）
    ee_frame = str(pk.ee_orientation_frame or "motion")
    if bool(qt.common.use_object_orientation) and ee_frame in ("", "motion", "base", "world"):
        ee_frame = "object"
    ori_mode = str(pk.object_orientation_mode or "yaw")
    if not path:
        raise ValueError("object_prim_path is required for skill single_arm.pick")
    use_ee_tip = resolve_ee_tip_pair(ctx, arm_side.value) is not None
    # ee_tip：抓取位姿按 tip 解释；未选手写 ee_base 时用 identity，使 tip // handle。
    if use_ee_tip and "ee_base_orientation" not in params:
        ee_base_orientation = (0.0, 0.0, 0.0, 1.0)
    _apply_arm_movel_duration(ctx, duration=arm_movel_duration, label="single_arm.pick")
    gripper_open = (
        float(params["gripper_open"])
        if params.get("gripper_open") is not None
        else float(ctx.gripper_open)
    )
    gripper_closed = (
        float(pk.gripper_closed) if pk.gripper_closed is not None else float(ctx.gripper_closed)
    )
    if use_ee_tip:
        target, ee_orientation, exec_f, tip_src = _resolve_ee_tip_handle_target(
            ctx=ctx,
            binding_params=binding,
            object_prim_path=path,
            object_position_offset=object_position_offset,
            motion_frame_id=motion_frame_id,
            tf_lookup_timeout=tf_lookup_timeout,
            ee_base_orientation=ee_base_orientation,
            label="single_arm.pick",
        )
        log_sub(
            f"pick {arm_side.value}: {short_prim(tip_src)} @ "
            f"{fmt_xyz((target.position.x, target.position.y, target.position.z))} ({exec_f})"
        )
    else:
        target, object_orient, exec_f = _resolve_object_target_pose_from_pick_like_params(
            ctx=ctx,
            object_prim_path=path,
            object_position_offset=object_position_offset,
            motion_frame_id=motion_frame_id,
            tf_lookup_timeout=tf_lookup_timeout,
            label="single_arm.pick",
        )
        log_sub(
            f"pick {arm_side.value}: {short_prim(path)} @ "
            f"{fmt_xyz((target.position.x, target.position.y, target.position.z))} ({exec_f})"
        )
        ee_orientation = compose_aligned_ee_orientation(
            ee_base_orientation,
            object_orient,
            ee_orientation_frame=ee_frame,
            object_orientation_mode=ori_mode,
            aligned_object_yaw=pk.aligned_object_yaw,
            aligned_object_roll=pk.aligned_object_roll,
            object_prim_path=path,
        )
    retreat_offset = (
        rotate_vector_by_quat(pk.ee_lift_offset, ee_orientation)
        if pk.ee_lift_offset is not None
        else None
    )
    retreat_xyz = (
        rotate_vector_by_quat(pk.ee_retreat_offset, ee_orientation)
        if pk.ee_retreat_offset is not None
        else None
    )
    arm_seq = build_single_arm_pick_sequence(
        target_pose=target,
        ee_base_orientation=ee_orientation,
        prepare_offset=prepare_offset,
        pick_clearance=pick_clearance,
        retreat_offset=retreat_offset,
        retreat_xyz=retreat_xyz,
        retreat_open_gripper=pk.retreat_open_gripper,
        gripper_open=gripper_open,
        gripper_closed=gripper_closed,
        stage_prefix="TaskQ-Pick",
        hold_current_pose_on_grasp=pk.hold_current_pose_on_grasp,
        close_gripper=pk.close_gripper,
        skip_gripper_command=bool(params.get("skip_gripper_command", False)),
    )
    if params.get("prepare_above_crate_clearance") is not None:
        arm_seq = _prepend_crate_clearance_stage(
            ctx,
            arm_seq,
            params=params,
            clearance=float(params["prepare_above_crate_clearance"]),
            motion_frame_id=motion_frame_id,
            tf_lookup_timeout=tf_lookup_timeout,
            arm_label=arm_side.value,
        )
    stages = _stages_in_command_ee_frame(
        ctx,
        assign_to_arm(arm_seq, arm_side),
        arm_side=arm_side,
        ee_target_frame=pk.ee_target_frame,
        ee_command_frame=pk.ee_command_frame,
        tf_lookup_timeout=tf_lookup_timeout,
        label="single_arm.pick",
    )
    if params.get("approach_pose_tol_pos") is not None:
        app_tol = float(params["approach_pose_tol_pos"])
        for st in stages:
            if st.name.endswith("-Approach"):
                st.pose_tol_pos = app_tol
    ctx.task_cfg = replace(ctx.task_cfg, common=qt.common, pick=pk)
    ctx.gripper_for_return_home = gripper_open if (pk.retreat_open_gripper or not pk.close_gripper) else gripper_closed
    return stages, ExecutionMeta(
        send_mode=_stamped_mode(ctx),
        frame_id=exec_f,
        warn_prefix="TaskQ pick timeout",
    )


def skill_move_to_object(ctx: QueueRuntimeContext, params: Mapping[str, Any]) -> tuple[list[StageTarget], ExecutionMeta]:
    """Move one arm to an object-relative Cartesian target pose (no grasp sequence)."""
    if not isinstance(ctx.task_cfg, QueueSingleArmSlice):
        raise TypeError(
            f"single_arm.move_to_object expects QueueSingleArmSlice on ctx.task_cfg, got {type(ctx.task_cfg)}"
        )
    qt = overlay_queue_single_arm_pick_from_params(ctx.task_cfg, params)
    arm_side, _source_is_right, _ee_prefix = _arm_side_and_ee_prefix(qt)
    pk = qt.pick
    if not pk.object_prim_path:
        raise ValueError("object_prim_path is required for skill single_arm.move_to_object")

    _apply_arm_movel_duration(ctx, duration=pk.arm_movel_duration, label="single_arm.move_to_object")
    target, object_orient, exec_f = _resolve_object_target_pose_from_pick_like_params(
        ctx=ctx,
        object_prim_path=pk.object_prim_path,
        object_position_offset=pk.object_position_offset,
        motion_frame_id=pk.motion_frame_id,
        tf_lookup_timeout=pk.tf_lookup_timeout,
        label="single_arm.move_to_object",
    )

    # Target orientation: 对齐标定下的 ee_base，可选按物体 yaw/姿态左乘。
    ee_frame = str(pk.ee_orientation_frame or "motion")
    if bool(qt.common.use_object_orientation) and ee_frame in ("", "motion", "base", "world"):
        ee_frame = "object"
    ee_orientation = compose_aligned_ee_orientation(
        pk.ee_base_orientation,
        object_orient,
        ee_orientation_frame=ee_frame,
        object_orientation_mode=str(pk.object_orientation_mode or "yaw"),
        aligned_object_yaw=pk.aligned_object_yaw,
        aligned_object_roll=pk.aligned_object_roll,
        object_prim_path=pk.object_prim_path,
    )
    target.orientation.x = float(ee_orientation[0])
    target.orientation.y = float(ee_orientation[1])
    target.orientation.z = float(ee_orientation[2])
    target.orientation.w = float(ee_orientation[3])

    grip_v = float(params["gripper"]) if params.get("gripper") is not None else ctx.gripper_for_return_home
    arm_seq = build_single_arm_return_home_sequence(
        home_pose=target,
        gripper=grip_v,
        stage_name="TaskQ-MoveToObject",
    )
    stages = _stages_in_command_ee_frame(
        ctx,
        assign_to_arm(arm_seq, arm_side),
        arm_side=arm_side,
        ee_target_frame=pk.ee_target_frame,
        ee_command_frame=pk.ee_command_frame,
        tf_lookup_timeout=pk.tf_lookup_timeout,
        label="single_arm.move_to_object",
    )
    ctx.task_cfg = replace(ctx.task_cfg, common=qt.common, pick=pk)
    return stages, ExecutionMeta(
        send_mode=_stamped_mode(ctx),
        frame_id=exec_f,
        warn_prefix="TaskQ move_to_object timeout",
    )


def skill_place(ctx: QueueRuntimeContext, params: Mapping[str, Any]) -> tuple[list[StageTarget], ExecutionMeta]:
    if not isinstance(ctx.task_cfg, QueueSingleArmSlice):
        raise TypeError(f"single_arm.place expects QueueSingleArmSlice on ctx.task_cfg, got {type(ctx.task_cfg)}")
    qt = overlay_queue_single_arm_place_from_params(ctx.task_cfg, params)
    arm_side, _source_is_right, _ee_prefix = _arm_side_and_ee_prefix(qt)
    pl = qt.place
    explicit_orientation = pl.ee_base_orientation is not None
    pl2 = resolve_place_skill_from_entity(
        pl,
        base_world_pos=ctx.base_world_pos,
        base_world_quat=ctx.base_world_quat,
        ctx=ctx,
    )
    iface = ctx.interface
    handler = iface.left_arm_handler if arm_side == ArmSide.LEFT else iface.right_arm_handler
    if handler is None:
        raise TypeError("single_arm.place requires arm handler")

    exec_f = _pick_execution_frame_id(ctx, pl2.motion_frame_id)
    base_f = str(ctx.frame_id).strip() or "base_link"
    if not explicit_orientation:
        ori, exec_f = current_ee_orientation_xyzw(
            iface, handler, base_f, params, label="single_arm.place"
        )
        pl2 = replace(pl2, ee_base_orientation=ori)

    if pl2.place_position is None:
        raise ValueError(
            "place_position is required for single_arm.place "
            "(set via skill params, object_prim_path / object_key, or skill_defaults.single_arm.place)"
        )
    if pl2.ee_base_orientation is None:
        raise ValueError("ee_base_orientation is required for single_arm.place")

    _apply_arm_movel_duration(ctx, duration=pl2.arm_movel_duration, label="single_arm.place")
    if exec_f != base_f:
        if not hasattr(iface, "transform_pose"):
            raise TypeError("single_arm.place: motion_frame_id requires ROS2RobotInterface.transform_pose (TF)")
        tft = _pick_tf_timeout(pl2.tf_lookup_timeout)
        if explicit_orientation:
            pose_in = pose_from_tuple(pl2.place_position, pl2.ee_base_orientation)
            transformed = iface.transform_pose(pose_in, base_f, exec_f, timeout=tft)
            if transformed is None:
                raise RuntimeError(
                    f"single_arm.place: TF {base_f!r} -> {exec_f!r} failed for place pose; "
                    "check motion_frame_id and TF."
                )
            pl2 = replace(
                pl2,
                place_position=(
                    float(transformed.position.x),
                    float(transformed.position.y),
                    float(transformed.position.z),
                ),
                ee_base_orientation=(
                    float(transformed.orientation.x),
                    float(transformed.orientation.y),
                    float(transformed.orientation.z),
                    float(transformed.orientation.w),
                ),
            )
        else:
            pose_in = Pose()
            pose_in.position.x = float(pl2.place_position[0])
            pose_in.position.y = float(pl2.place_position[1])
            pose_in.position.z = float(pl2.place_position[2])
            pose_in.orientation.w = 1.0
            transformed = iface.transform_pose(pose_in, base_f, exec_f, timeout=tft)
            if transformed is None:
                raise RuntimeError(
                    f"single_arm.place: TF {base_f!r} -> {exec_f!r} failed for place position; "
                    "check motion_frame_id and TF."
                )
            pl2 = replace(
                pl2,
                place_position=(
                    float(transformed.position.x),
                    float(transformed.position.y),
                    float(transformed.position.z),
                ),
            )
    ctx.task_cfg = replace(ctx.task_cfg, common=qt.common, place=pl2)
    gripper_open = (
        float(pl2.gripper_open) if pl2.gripper_open is not None else float(ctx.gripper_open)
    )
    meta = ExecutionMeta(
        send_mode=_stamped_mode(ctx),
        frame_id=exec_f,
        warn_prefix="TaskQ place timeout",
    )
    arm_seq = build_single_arm_place_sequence(
        place_position=pl2.place_position,
        place_orientation=pl2.ee_base_orientation,
        place_axis=(pl2.ee_place_axis if pl2.ee_place_axis is not None else qt.pick.ee_pick_axis),
        prepare_offset=pl2.prepare_offset,
        place_insert_clearance=pl2.place_insert_clearance,
        ee_retreat_offset=pl2.ee_retreat_offset,
        gripper_open=gripper_open,
        stage_prefix="TaskQ-Place",
        start_index=1,
    )
    stages = assign_to_arm(arm_seq, arm_side)
    stages = _stages_in_command_ee_frame(
        ctx,
        stages,
        arm_side=arm_side,
        ee_target_frame=params.get("ee_target_frame"),
        ee_command_frame=params.get("ee_command_frame"),
        tf_lookup_timeout=pl2.tf_lookup_timeout,
        label="single_arm.place",
    )
    if ctx.use_stamped:
        for st in stages:
            st.frame_id = exec_f
    ctx.gripper_for_return_home = gripper_open
    return stages, meta


def skill_insert(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> SkillPlan:
    """持物精确插入：孔口对齐 → 实测补偿 → 沿物体轴下探 → 松爪 → 回撤。

    参数（``skill_defaults.single_arm.insert`` 或块内 ``params``）：
        object_key / grasp_id / object_prim_path / object_position_offset：
            放置参考物（孔口）及其偏移。
        insert_axis：**目标物体局部系**的插入方向，默认 ``-z``。
        insert_depth：孔口 → 落底距离（米，0 < d <= 0.3）。
        approach_distance：孔口前悬停距离（沿插入反方向），默认 0.05。
        held_object_key / held_grasp_id（或 held_object_prim_path）：
            手中物体及其对齐点。
        live_align_compensate：默认 true；对齐后重测并补偿。
        max_align_corr：补偿上限（米），默认 0.03。
        max_tilt_deg：管轴与插入轴允许夹角，默认 15°（超出只告警）。
        retreat_distance：松爪后沿插入轴**反向**退出的距离，默认等于 insert_depth。
        align_orientation：默认 true（等同 ``axis``）；把手中物体 held_axis 用最小旋转对齐到
            -insert_axis（保留绕轴 yaw），并重算 EE 位置使物体底部落在孔口。
            ``full``：把 held 标记点（held_grasp_id）完整 6D 姿态对齐到目标标记点
            （grasp_id），用于箱体等非回转体（yaw 必须正确）。``false``/``none`` 仅平移。
        align_symmetry_deg：仅 ``full`` 生效；目标绕其 +Z 的对称步长（如矩形箱 180），
            自动取旋转最小的等效目标。
        held_axis：手中物体参与对齐的局部轴，默认 ``+z``。
        feedback_step：大于零时启用分段反馈插入（米）；默认关闭。
            要求 stamped + hover_compensate + live_align_compensate，motion_frame_id
            必须是任务的静止参考系。每段用实际物体位置和倾角验收。
        feedback_failure：abort（默认）或 continue_nominal；后者在有限但
            超差／不收敛时继续剩余计划下探、松爪与回撤，不追逐掉落物。
            gripper_action_wait 也是每段反馈前的等待时间，应长于 arm_movel_duration。
    """
    if not isinstance(ctx.task_cfg, QueueSingleArmSlice):
        raise TypeError(
            f"single_arm.insert expects QueueSingleArmSlice on ctx.task_cfg, got {type(ctx.task_cfg)}"
        )
    qt = overlay_queue_single_arm_from_params(ctx.task_cfg, params)
    common = qt.common
    pick = qt.pick
    arm = str(params.get("arm") or common.arm).strip().lower()
    if arm not in ("left", "right"):
        raise ValueError(f"single_arm.insert: 'arm' must be left|right, got {arm!r}")
    arm_side = ArmSide.RIGHT if arm == "right" else ArmSide.LEFT

    label = "single_arm.insert"
    iface = ctx.interface
    handler = iface.right_arm_handler if arm_side == ArmSide.RIGHT else iface.left_arm_handler
    if handler is None:
        raise TypeError("single_arm.insert requires arm handler")

    base_f = str(ctx.frame_id).strip() or "base_link"
    exec_f = _pick_execution_frame_id(ctx, params.get("motion_frame_id"))
    tft = _pick_tf_timeout(params.get("tf_lookup_timeout"))
    _refresh_live_base_pose_if_available(ctx)

    binding = _binding_params_for_pick(params, pick)
    target_path, target_offset = resolve_pick_object_binding(
        binding,
        objects=ctx.objects,
        active_object=None,
        cache=ctx.grasp_offset_cache,
    )
    target_pose, _target_orient, exec_f = _resolve_object_target_pose_from_pick_like_params(
        ctx=ctx,
        object_prim_path=target_path,
        object_position_offset=target_offset,
        motion_frame_id=params.get("motion_frame_id"),
        tf_lookup_timeout=tft,
        label=label,
        object_role="insert_target",
        arm_side=arm,
    )

    held = resolve_held_object_pose(ctx, params)
    if held is None:
        raise ValueError(
            "single_arm.insert requires held_object_key/held_grasp_id "
            "(or held_object_prim_path)"
        )
    held_pose, held_label = held

    insert_depth = params.get("insert_depth")
    if insert_depth is None:
        raise ValueError("single_arm.insert requires insert_depth")
    approach_distance = float(params.get("approach_distance", 0.05))
    insert_axis = str(params.get("insert_axis") or "-z")
    axis_frame = str(params.get("insert_axis_frame") or "object").strip().lower()
    if axis_frame == "grasp":
        axis_pose = _clone_pose(target_pose)
        target_grasp_prim = resolve_grasp_prim_path(
            binding, objects=ctx.objects, object_prim_path=target_path
        )
        if target_grasp_prim:
            q_loc = resolve_object_local_orient_from_grasp_prim(target_path, target_grasp_prim)
            set_pose_quat_xyzw(
                axis_pose,
                quat_normalize(quat_multiply(pose_quat_xyzw(axis_pose), q_loc)),
            )
        insert_dir = object_axis_in_world(axis_pose, insert_axis)
    else:
        insert_dir = object_axis_in_world(target_pose, insert_axis)

    live_compensate = bool(params.get("live_align_compensate", True))
    max_align_corr = float(params.get("max_align_corr", 0.03))
    max_tilt_deg = float(params.get("max_tilt_deg", 15.0))
    failure_mode = str(params.get("feedback_failure", "abort"))
    if failure_mode not in ("abort", "continue_nominal"):
        raise ValueError("feedback_failure must be abort or continue_nominal")
    gripper_open = (
        float(params["gripper_open"])
        if params.get("gripper_open") is not None
        else (
            float(common.gripper_open)
            if common.gripper_open is not None
            else float(ctx.gripper_open)
        )
    )
    # 退出沿插入轴反向（不是工具系）；省略时默认退出到孔口。
    retreat_raw = params.get("retreat_distance")
    retreat_distance = (
        float(retreat_raw) if retreat_raw is not None else float(insert_depth)
    )
    if retreat_distance < 0.0:
        raise ValueError(
            f"single_arm.insert: retreat_distance must be >= 0, got {retreat_distance}"
        )

    _apply_arm_movel_duration(
        ctx, duration=params.get("arm_movel_duration"), label=label
    )

    ee_params = dict(params)
    ee_params["motion_frame_id"] = base_f
    tcp_pose, _tcp_frame = read_current_ee_pose_in_motion_frame(
        iface, handler, base_f, ee_params, label=label
    )
    eef_pose = feedback_pose_as_eef(ctx, tcp_pose, arm_side, tft)
    align_pose = eef_pose if eef_pose is not None else tcp_pose

    if exec_f != base_f:
        if not hasattr(iface, "transform_pose"):
            raise TypeError(f"{label}: motion_frame_id requires transform_pose (TF)")
        align_in_exec = iface.transform_pose(align_pose, base_f, exec_f, timeout=tft)
        if align_in_exec is None:
            raise RuntimeError(
                f"{label}: TF {base_f!r} -> {exec_f!r} failed for current EE pose"
            )
    else:
        align_in_exec = align_pose

    def _held_in_exec(pose: Pose) -> Pose:
        if exec_f == base_f:
            return pose
        out = iface.transform_pose(pose, base_f, exec_f, timeout=tft)
        if out is None:
            raise RuntimeError(
                f"{label}: TF {base_f!r} -> {exec_f!r} failed for held object pose"
            )
        return out

    held_in_exec = _held_in_exec(held_pose)

    ori_raw = params.get("ee_base_orientation")
    explicit_ori = None
    if ori_raw is not None:
        if not isinstance(ori_raw, (list, tuple)) or len(ori_raw) != 4:
            raise ValueError(
                "single_arm.insert: ee_base_orientation must be [x, y, z, w]"
            )
        explicit_ori = quat_normalize(
            (float(ori_raw[0]), float(ori_raw[1]), float(ori_raw[2]), float(ori_raw[3]))
        )

    align_raw = params.get("align_orientation", True)
    if isinstance(align_raw, str):
        align_mode = align_raw.strip().lower()
        if align_mode in ("true", "axis", "yes", "1"):
            align_mode = "axis"
        elif align_mode in ("false", "none", "no", "0", ""):
            align_mode = "none"
        elif align_mode != "full":
            raise ValueError(
                f"{label}: align_orientation must be true/false/'axis'/'full'/'none', got {align_raw!r}"
            )
    else:
        align_mode = "axis" if bool(align_raw) else "none"
    align_orientation = align_mode != "none"
    held_axis_label = str(params.get("held_axis") or "+z")
    if align_mode == "full":
        if explicit_ori is not None:
            raise ValueError(f"{label}: align_orientation=full conflicts with ee_base_orientation")
        target_q = quat_normalize(pose_quat_xyzw(target_pose))
        target_grasp_prim = resolve_grasp_prim_path(
            binding, objects=ctx.objects, object_prim_path=target_path
        )
        if target_grasp_prim:
            q_loc = resolve_object_local_orient_from_grasp_prim(target_path, target_grasp_prim)
            target_q = quat_normalize(quat_multiply(target_q, q_loc))
        held_key = str(params.get("held_object_key") or "").strip()
        held_grasp = str(params.get("held_grasp_id") or "").strip()
        held_full = _clone_pose(held_in_exec)
        if held_key and held_grasp:
            held_binding = {"object_key": held_key, "grasp_id": held_grasp}
            held_obj_path, _ = resolve_pick_object_binding(
                held_binding, objects=ctx.objects, active_object=None, cache=ctx.grasp_offset_cache
            )
            held_grasp_prim = resolve_grasp_prim_path(
                held_binding, objects=ctx.objects, object_prim_path=held_obj_path
            )
            if held_grasp_prim:
                q_hloc = resolve_object_local_orient_from_grasp_prim(held_obj_path, held_grasp_prim)
                set_pose_quat_xyzw(
                    held_full,
                    quat_normalize(quat_multiply(pose_quat_xyzw(held_full), q_hloc)),
                )
        sym_raw = params.get("align_symmetry_deg")
        aligned = align_ee_to_object_pose(
            ee_pose=align_in_exec,
            held_pose=held_full,
            rim_bottom=xyz(target_pose),
            target_object_quat=target_q,
            held_axis_label=held_axis_label,
            symmetry_axis=vec_scale(insert_dir, -1.0),
            symmetry_deg=float(sym_raw) if sym_raw is not None else None,
        )
        rim_ee = aligned.rim
        ori = aligned.orientation
        tube_axis_w = aligned.object_axis_after
        print(
            f"[Insert] full 6D align held marker -> target marker "
            f"(rotation {aligned.correction_deg:.1f}deg)"
        )
    elif align_orientation:
        aligned = align_ee_to_object_axis(
            ee_pose=align_in_exec,
            held_pose=held_in_exec,
            rim_bottom=xyz(target_pose),
            desired_object_axis=vec_scale(insert_dir, -1.0),
            held_axis_label=held_axis_label,
            base_ee_orientation=explicit_ori,
        )
        rim_ee = aligned.rim
        ori = aligned.orientation
        tube_axis_w = aligned.object_axis_after
        print(
            f"[Insert] aligned held axis {held_axis_label} to -insert_axis "
            f"(correction {aligned.correction_deg:.1f}deg)"
        )
        if aligned.correction_deg > max_tilt_deg:
            print(
                f"[Insert] WARN orientation correction {aligned.correction_deg:.1f}deg "
                f"exceeds max_tilt_deg={max_tilt_deg:.1f}; check the grasp/approach."
            )
    else:
        rim_ee = vec_add(
            xyz(target_pose), vec_sub(xyz(align_in_exec), xyz(held_in_exec))
        )
        ori = (
            explicit_ori
            if explicit_ori is not None
            else pose_quat_xyzw(align_in_exec)
        )
        tube_axis_w = object_axis_in_world(held_in_exec, held_axis_label)

    geometry = compute_insert_geometry(
        rim=rim_ee,
        insert_dir=insert_dir,
        insert_depth=float(insert_depth),
        approach_distance=approach_distance,
        tube_axis_w=tube_axis_w,
    )
    print(
        f"[Insert] target={target_path} held={held_label} axis={insert_axis} "
        f"dir=({geometry.insert_dir[0]:.3f},{geometry.insert_dir[1]:.3f},"
        f"{geometry.insert_dir[2]:.3f}) depth={float(insert_depth):.3f}"
    )
    print(
        f"[Insert] approach=({geometry.approach[0]:.3f},{geometry.approach[1]:.3f},"
        f"{geometry.approach[2]:.3f}) rim=({geometry.rim[0]:.3f},"
        f"{geometry.rim[1]:.3f},{geometry.rim[2]:.3f}) deep=("
        f"{geometry.deep[0]:.3f},{geometry.deep[1]:.3f},{geometry.deep[2]:.3f}) "
        f"tube_tilt={geometry.tilt_deg:.1f}deg"
    )
    if geometry.tilt_deg > max_tilt_deg:
        print(
            f"[Insert] WARN tube axis is {geometry.tilt_deg:.1f}deg from the insert "
            f"axis (max_tilt_deg={max_tilt_deg:.1f}); insertion may jam."
        )

    meta = ExecutionMeta(
        send_mode=_stamped_mode(ctx),
        frame_id=exec_f,
        warn_prefix="TaskQ insert timeout",
    )

    def _finalize(stages: list[ArmStage]) -> list[StageTarget]:
        out = _stages_in_command_ee_frame(
            ctx,
            assign_to_arm(stages, arm_side),
            arm_side=arm_side,
            ee_target_frame=params.get("ee_target_frame"),
            ee_command_frame=params.get("ee_command_frame"),
            tf_lookup_timeout=tft,
            label=label,
        )
        if ctx.use_stamped:
            for st in out:
                st.frame_id = exec_f
        return out

    def _stage(
        name: str,
        pos: tuple[float, float, float],
        grip: float,
        *,
        skip_gripper: bool = True,
        settle: bool = False,
        skip_arrival: bool = False,
        hold_current_pose: bool = False,
        movel_duration: float | None = None,
        wait_gripper_open_min: float | None = None,
    ) -> ArmStage:
        return ArmStage(
            name,
            ArmTarget(pose=pose_from_tuple(pos, ori), gripper=grip),
            skip_gripper_command=skip_gripper,
            wait_gripper_settle=settle,
            skip_arrival_check=skip_arrival,
            hold_current_pose=hold_current_pose,
            movel_duration=movel_duration,
            wait_gripper_open_min=wait_gripper_open_min,
        )

    raw_unhook = params.get("release_unhook_offsets")
    release_unhook_offsets: list[tuple[float, float, float]] = []
    if raw_unhook is not None:
        if not isinstance(raw_unhook, (list, tuple)):
            raise ValueError(f"{label}: release_unhook_offsets must be a list of [dx, dy, dz], got {raw_unhook!r}")
        for ui, item in enumerate(raw_unhook):
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                raise ValueError(f"{label}: release_unhook_offsets[{ui}] must be [dx, dy, dz], got {item!r}")
            release_unhook_offsets.append((float(item[0]), float(item[1]), float(item[2])))
    release_unhook_frame = str(params.get("release_unhook_frame") or "ee").strip().lower()
    if release_unhook_frame not in ("ee", "tool", "motion", "world"):
        raise ValueError(
            f"{label}: release_unhook_frame must be 'ee' or 'world'/'motion', got {release_unhook_frame!r}"
        )

    raw_unhook_dur = params.get("release_unhook_movel_duration")
    unhook_movel_dur = float(raw_unhook_dur) if raw_unhook_dur is not None else None
    base_movel_dur = (
        float(params["arm_movel_duration"])
        if params.get("arm_movel_duration") is not None
        else None
    )

    def _post_stages(
        rim: tuple[float, float, float],
        deep: tuple[float, float, float],
        *,
        compensate: bool,
    ) -> list[ArmStage]:
        stages: list[ArmStage] = []
        if compensate:
            stages.append(_stage("TaskQ-Insert-3-FineAlign", rim, 0.0))
        stages.append(_stage("TaskQ-Insert-4-Insert", deep, 0.0))
        raw_open_min = params.get("wait_gripper_open_min")
        if raw_open_min is not None:
            release_open_min: float | None = float(raw_open_min)
        else:
            release_open_min = 0.96 if gripper_open >= 0.5 else None
        stages.append(
            _stage(
                "TaskQ-Insert-5-Release",
                deep,
                gripper_open,
                skip_gripper=False,
                settle=True,
                skip_arrival=True,
                hold_current_pose=True,
                wait_gripper_open_min=release_open_min,
            )
        )
        retreat_origin = deep
        for ui, off_tool in enumerate(release_unhook_offsets):
            off_exec = (
                off_tool
                if release_unhook_frame in ("motion", "world")
                else rotate_vector_by_quat(off_tool, ori)
            )
            unhook_pos = (
                deep[0] + off_exec[0],
                deep[1] + off_exec[1],
                deep[2] + off_exec[2],
            )
            stages.append(
                _stage(
                    f"TaskQ-Insert-5b-Unhook-{ui + 1}",
                    unhook_pos,
                    gripper_open,
                    skip_gripper=False,
                    movel_duration=unhook_movel_dur,
                )
            )
            retreat_origin = unhook_pos
        if retreat_distance > 1e-9:
            retreat = retreat_point(
                deep=retreat_origin,
                insert_dir=geometry.insert_dir,
                distance=retreat_distance,
            )
            stages.append(
                _stage(
                    "TaskQ-Insert-6-Retreat",
                    retreat,
                    gripper_open,
                    skip_gripper=False,
                    movel_duration=(
                        base_movel_dur if (release_unhook_offsets and unhook_movel_dur is not None) else None
                    ),
                )
            )
        return stages

    def _nominal_finish(deep, *, descend=True) -> SkillPlan:
        stages = []
        if descend:
            stages.append(_stage("TaskQ-Insert-NominalDescent", deep, 0.0,
                                 skip_arrival=True, settle=True))
        stages.append(_stage("TaskQ-Insert-NominalRelease", deep, gripper_open,
                             skip_gripper=False, skip_arrival=True, settle=True))
        if retreat_distance > 0:
            retreat = vec_sub(deep, vec_scale(geometry.insert_dir, retreat_distance))
            stages.append(_stage("TaskQ-Insert-NominalRetreat", retreat, gripper_open,
                                 skip_gripper=False, skip_arrival=True, settle=True))
        return SkillPlan(_finalize(stages), meta)

    def _replan() -> list[StageTarget]:
        held_live = resolve_held_object_pose(ctx, params)
        if held_live is None:
            raise RuntimeError(f"{label}: lost held object during re-plan")
        bottom_now = xyz(_held_in_exec(held_live[0]))
        if not all(math.isfinite(v) for v in bottom_now):
            raise RuntimeError("Insertion feedback is nonfinite")
        corr = align_correction(
            target_bottom_rim=xyz(target_pose),
            bottom_now=bottom_now,
            max_corr=max_align_corr,
        )
        print(
            f"[Insert] live compensate {held_live[1]} "
            f"bottom=({bottom_now[0]:.3f},{bottom_now[1]:.3f},{bottom_now[2]:.3f}) "
            f"corr=({corr[0]:.4f},{corr[1]:.4f},{corr[2]:.4f})"
        )
        return _finalize(
            _post_stages(
                vec_add(geometry.rim, corr),
                vec_add(geometry.deep, corr),
                compensate=True,
            )
        )

    def _replan_hover() -> list[StageTarget]:
        """悬空补偿：管子还在孔口上方时把 XY 偏差一次性修正掉，然后直线下探。

        与 ``_replan`` 的区别：这里不先下降到 rim，所以测量管底时管子离架面
        还有 ``approach_distance`` 的间隙，纠偏不会和接触力/摩擦打架。
        补偿后的 ``rim`` 仍作为进入孔口的中间点，但只保留 XY 修正、Z 直接给
        deep —— 避免「先横移再下压」把管子侧向拖过孔沿。
        """
        held_live = resolve_held_object_pose(ctx, params)
        if held_live is None:
            raise RuntimeError(f"{label}: lost held object during re-plan")
        bottom_now = xyz(_held_in_exec(held_live[0]))
        if not all(math.isfinite(v) for v in bottom_now):
            raise RuntimeError("Insertion feedback is nonfinite")
        # 悬停时管底相对孔口的高度（正 = 仍在孔口上方）。仅日志/告警用：
        # 若 <= 0 说明没悬起来，纠偏会贴着孔沿做。
        hover_gap = float(bottom_now[2]) - float(xyz(target_pose)[2])
        # 只纠 XY。管子悬在孔口上方时，Z 差不是定位误差而是「还没下去」；
        # 计入 corr 会被 max_align_corr 按 3D 范数拒绝。
        rim_xy = xyz(target_pose)
        dx = float(rim_xy[0]) - float(bottom_now[0])
        dy = float(rim_xy[1]) - float(bottom_now[1])
        corr_xy_norm = (dx * dx + dy * dy) ** 0.5
        limit = float(max_align_corr)
        if limit > 0.0 and corr_xy_norm > limit:
            raise InsertionFeedbackError(
                "single_arm.insert: hover alignment correction "
                f"{corr_xy_norm:.4f} m exceeds max_align_corr={limit:.4f} m "
                f"(bottom_now=({bottom_now[0]:.4f},{bottom_now[1]:.4f}), "
                f"rim_xy=({rim_xy[0]:.4f},{rim_xy[1]:.4f})); refusing to insert blind."
            )
        corr = (dx, dy, 0.0)
        print(
            f"[Insert] hover compensate {held_live[1]} "
            f"bottom=({bottom_now[0]:.3f},{bottom_now[1]:.3f},{bottom_now[2]:.3f}) "
            f"corr_xy=({dx:.4f},{dy:.4f}) |corr_xy|={corr_xy_norm:.4f}m "
            f"hover_gap={hover_gap:+.4f}m"
        )
        if hover_gap <= 0.005:
            print(
                f"[Insert] WARN 管底未悬在孔口上方 (hover_gap={hover_gap:+.4f}m)；"
                "approach_distance 可能小于夹持点到管底的距离，纠偏将贴着孔沿进行。"
            )
        deep_adj = vec_add(geometry.deep, corr)
        # 空中先在同一悬停高度横移到孔心正上方，再垂直下探：
        #   AlignAbove 的 Z 用原本的 approach 高度（不是 rim），保证横移时仍悬空；
        #   AlignAbove 与 Insert 的 XY 相同 → 下探是纯垂直。
        #
        # 到位检查只在 AlignAbove 上做（唯一真正决定成败的一步：XY 必须对准孔心，
        # 你实测孔心到孔沿只有 2mm 余量）。之后的 Insert / Release / Retreat 一律
        # 跳过到达判定 —— 它们只是沿已对准的竖直轴往下走，再等 3mm 容差收敛会白等
        # 十几秒，而且管子进孔后接触力本来就会顶偏，等不到位还会刷超时告警。
        align_adj = vec_add(geometry.approach, corr)
        stages = [
            # AlignAbove 也跳过「等到 1.5mm」的判定。
            # 实测运控在这一步的稳态误差约 10mm（日志 pos_dist=0.0102，等满 8s 超时），
            # 收紧阈值只会变成固定 8 秒空等，并不能真的把管子挪得更准 ——
            # 真正的精度来自上面的 corr（把偏差算进目标），不是靠等。
            _stage(
                "TaskQ-Insert-2-AlignAbove",
                align_adj,
                0.0,
                skip_arrival=True,
                settle=True,
            ),
            # 下探：沿已对准的竖直轴往下，同样只给固定时间。
            _stage(
                "TaskQ-Insert-3-Insert",
                deep_adj,
                0.0,
                skip_arrival=True,
                settle=True,
            ),
            _stage(
                "TaskQ-Insert-4-Release",
                deep_adj,
                gripper_open,
                skip_gripper=False,
                settle=True,
                skip_arrival=True,
            ),
        ]
        if retreat_distance > 1e-9:
            retreat = retreat_point(
                deep=deep_adj,
                insert_dir=geometry.insert_dir,
                distance=retreat_distance,
            )
            stages.append(
                _stage(
                    "TaskQ-Insert-5-Retreat",
                    retreat,
                    gripper_open,
                    skip_gripper=False,
                    skip_arrival=True,
                )
            )
        # Insert 之后按固定时间补偿：skip_arrival 不再等 MPC 收敛，这里给足
        # 下探与松爪的时间，避免松爪发生在管子还没到底的时候。
        return _finalize(stages)

    ctx.task_cfg = replace(
        ctx.task_cfg, common=qt.common, pick=qt.pick, place=qt.place
    )
    ctx.gripper_for_return_home = gripper_open

    # ``hover_compensate``：把精确对齐提前到「仍悬空」时完成。
    #
    # 默认（False）沿用两段式：先 Approach→AlignHole 下到孔口（管底已压在架面上），
    # 再测管底、算 corr、FineAlign 后下探。撞孔边时管子已经顶着架子，靠接触力
    # 反复纠偏，很慢也不稳。
    #
    # True 时改成三段式：
    #   1) 只飞到 approach（悬停在孔口上方 approach_distance，管底离架面还有距离）
    #   2) 在悬空状态测管底 → 算 XY 偏差 → 直接给带补偿的 deep 目标
    #   3) 一次直线下去，中途不再停顿
    # 这样纠偏发生在空中，管底始终没有接触架面。
    hover_compensate = bool(params.get("hover_compensate", False))

    feedback_step = float(params.get("feedback_step", 0.0))
    if not math.isfinite(feedback_step) or feedback_step < 0:
        raise ValueError("feedback_step must be >= 0")
    if feedback_step > 0:
        feedback_gain = float(params.get("feedback_gain", 1.0))
        damped_correction((0., 0., 0.), (0., 0., 0.), feedback_gain)
        if not (ctx.use_stamped and hover_compensate and live_compensate and align_orientation):
            raise ValueError("feedback insertion requires stamped, hover/live compensation and axis alignment")
        progress = InsertionProgress(
            xyz(target_pose), geometry.insert_dir, approach_distance, float(insert_depth),
            step=feedback_step,
            lateral_tolerance=float(params.get("feedback_lateral_tolerance", 0.002)),
            axial_tolerance=float(params.get("feedback_axial_tolerance", 0.003)),
            tilt_tolerance_deg=float(params.get("feedback_tilt_tolerance_deg", 3.0)),
            max_correction=max_align_corr,
            max_contact_correction=float(params.get("feedback_contact_correction", 0.005)),
            max_attempts=params.get("feedback_max_attempts", 5),
            max_tilt_deg=max_tilt_deg,
        )
        last_command = geometry.approach
        command_index = 0

        def _feedback_phase() -> SkillPlan:
            nonlocal last_command, ori, command_index
            live = resolve_held_object_pose(ctx, params)
            if live is None:
                raise RuntimeError("Insertion lost held-object feedback; no release")
            held_now = _held_in_exec(live[0])
            tcp_now, _ = read_current_ee_pose_in_motion_frame(
                iface, handler, base_f, ee_params, label=label
            )
            eef_now = feedback_pose_as_eef(ctx, tcp_now, arm_side, tft)
            if eef_now is None:
                raise RuntimeError("Insertion requires valid TCP-to-EEF feedback")
            if base_f != exec_f:
                eef_now = iface.transform_pose(eef_now, base_f, exec_f, timeout=tft)
                if eef_now is None:
                    raise RuntimeError("Insertion lost execution-frame TF; no release")
            alignment = align_ee_to_object_axis(
                ee_pose=eef_now, held_pose=held_now, rim_bottom=progress.point(),
                desired_object_axis=vec_scale(geometry.insert_dir, -1.0),
                held_axis_label=held_axis_label,
            )
            measured_index = progress.index
            previous_goal = progress.point()
            goal = progress.observe(xyz(held_now), alignment.correction_deg)
            print(f"[InsertFeedback] measured={measured_index} next={progress.index}/{len(progress.offsets)-1} "
                  f"attempt={progress.attempts} lateral={progress.last_errors[0]*1000:.2f}mm "
                  f"axial={progress.last_errors[1]*1000:.2f}mm bottom={xyz(held_now)} "
                  f"tilt={alignment.correction_deg:.2f}deg verified={goal is None}")
            if goal is None:
                stages = [_stage("TaskQ-Insert-VerifiedRelease", last_command, gripper_open,
                                 skip_gripper=False, skip_arrival=True, settle=True)]
                if retreat_distance > 0:
                    retreat = vec_sub(last_command, vec_scale(geometry.insert_dir, retreat_distance))
                    stages.append(_stage("TaskQ-Insert-VerifiedRetreat", retreat, gripper_open,
                                         skip_gripper=False, skip_arrival=True, settle=True))
                return SkillPlan(_finalize(stages), meta)
            aligned_goal = align_ee_to_object_axis(
                ee_pose=eef_now, held_pose=held_now, rim_bottom=goal,
                desired_object_axis=vec_scale(geometry.insert_dir, -1.0),
                held_axis_label=held_axis_label,
            )
            # Accumulate measured residual in command space, rather than replacing
            # the command by measured EE (which would retain drive tracking error).
            correction = vec_sub(aligned_goal.rim, xyz(eef_now))
            if vec_norm(correction) > feedback_step + max_align_corr:
                raise InsertionFeedbackError("Insertion command correction too large; no descent/release")
            correction = damped_correction(correction, vec_sub(goal, previous_goal), feedback_gain)
            last_command = vec_add(last_command, correction)
            command_index = progress.index
            ori = aligned_goal.orientation
            stages = [_stage(f"TaskQ-Insert-Feedback-{progress.index}", last_command, 0.0,
                             skip_arrival=True, settle=True)]
            return SkillPlan(_finalize(stages), meta, _next_feedback_phase)

        def _next_feedback_phase() -> SkillPlan:
            try:
                return _feedback_phase()
            except InsertionFeedbackError as exc:
                if failure_mode == "abort":
                    raise
                # Finish the configured insertion, release and retreat. Never
                # chase the measured pose of a dropped tube with a large correction.
                print(f"[InsertFeedback] WARN {exc}; continuing nominal sequence")
                remaining = progress.offsets[-1] - progress.offsets[command_index]
                deep = vec_add(last_command, vec_scale(geometry.insert_dir, remaining))
                return _nominal_finish(deep, descend=remaining > 1e-9)

        return SkillPlan(
            _finalize([_stage("TaskQ-Insert-FeedbackHover", geometry.approach, 0.0,
                              skip_arrival=True, settle=True)]), meta, _next_feedback_phase
        )

    if not hover_compensate:
        pre_arm = [
            _stage("TaskQ-Insert-1-Approach", geometry.approach, 0.0),
            _stage("TaskQ-Insert-2-AlignHole", geometry.rim, 0.0),
        ]
    else:
        # Hover 同样跳过「等到位」判定：运控稳态误差约 10mm，
        # 等 1.5mm 只会固定卡满 arrival_timeout（日志实测 8.02s）。
        # 悬停只是把管子送到空中位置，精度由随后的空中补偿负责。
        pre_arm = [_stage("TaskQ-Insert-1-Hover", geometry.approach, 0.0, skip_arrival=True, settle=True)]

    def _next_alignment_phase():
        try:
            return (_replan_hover if hover_compensate else _replan)()
        except InsertionFeedbackError as exc:
            if failure_mode == "abort":
                raise
            print(f"[InsertFeedback] WARN {exc}; continuing nominal sequence")
            return _nominal_finish(geometry.deep)

    if live_compensate:
        return SkillPlan(
            stages=_finalize(pre_arm),
            meta=meta,
            replan=_next_alignment_phase,
        )
    return SkillPlan(
        stages=_finalize(
            pre_arm
            + _post_stages(geometry.rim, geometry.deep, compensate=False)
        ),
        meta=meta,
    )


def skill_goto_cache_pose(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[StageTarget], ExecutionMeta]:
    """笛卡尔运动到 ``ctx.scratch[key]`` 中的缓存末端位姿（由 ``robot.cache_ee_pose`` 写入）。

    若缓存为双臂结构（``which: both``），须指定 ``side: left|right`` 或依赖 ``task_cfg.common.arm`` 选侧。
    双臂同步回程请用 ``dual_arm.goto_cache_pose``。
    """
    key = str(params.get("key", "saved_ee_pose")).strip() or "saved_ee_pose"
    raw = ctx.scratch_get(key)
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"single_arm.goto_cache_pose: cache[{key!r}] missing or not a mapping; "
            "run robot.cache_ee_pose with the same key earlier in the queue"
        )
    qt = overlay_queue_single_arm_from_params(ctx.task_cfg, params)
    arm_side: ArmSide
    stamped_ee_side: str | None = None  # 双臂缓存时按侧取该臂 EE frame_id
    if _is_bimanual_ee_cache(raw):
        side = params.get("side")
        if side is None or str(side).strip() == "":
            side = qt.common.arm
        side = str(side).strip().lower()
        if side not in ("left", "right"):
            raise ValueError(
                "single_arm.goto_cache_pose: bimanual cache requires params.side left|right "
                "or task_cfg.common.arm"
            )
        sub = raw.get(side)
        if not isinstance(sub, Mapping):
            raise ValueError(
                f"single_arm.goto_cache_pose: bimanual cache[{key!r}][{side!r}] missing or invalid"
            )
        entry = sub
        arm_side = ArmSide.RIGHT if side == "right" else ArmSide.LEFT
        stamped_ee_side = side
    else:
        entry = raw
        arm_side, _sir, _pfx = _arm_side_and_ee_prefix(qt)

    home_pose = _scratch_pose_entry_to_geometry_pose(entry)
    gripper_override = params.get("gripper")
    if gripper_override is not None:
        grip_v = float(gripper_override)
    else:
        grip_v = float(entry.get("gripper", ctx.gripper_for_return_home))
    arm_seq = build_single_arm_return_home_sequence(
        home_pose=home_pose,
        gripper=grip_v,
        stage_name="TaskQ-GotoCachePose",
    )
    stages = assign_to_arm(arm_seq, arm_side)
    if ctx.use_stamped:
        if stamped_ee_side is not None:
            h = (
                ctx.interface.right_arm_handler
                if stamped_ee_side == "right"
                else ctx.interface.left_arm_handler
            )
            ee_fid = (h.frame_id if h else None) or ctx.frame_id
        else:
            ee_fid = queue_primary_ee_frame_id(ctx)
        for st in stages:
            st.frame_id = ee_fid
    return stages, ExecutionMeta(
        send_mode=_stamped_mode(ctx),
        frame_id=ctx.frame_id,
        warn_prefix="TaskQ goto cache pose timeout",
    )


def skill_move_to_pose(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[StageTarget], ExecutionMeta]:
    """笛卡尔空间运动到指定末端位姿。

    params:
        arm (str): ``left`` 或 ``right``，必填。
        position (dict | list): 目标位置，``{x, y, z}`` 或 ``[x, y, z]``（米），必填。
        orientation (dict | list): 目标姿态四元数，``{x, y, z, w}`` 或 ``[x, y, z, w]``，必填。
        motion_frame_id (str, 可选): 位姿所在的参考帧，默认 ``ctx.frame_id``（通常为 ``arm_base``）。
        gripper (float, 可选): 目标夹爪开合值，默认 ``ctx.gripper_for_return_home``（上一步结束时的夹爪状态）。
        arm_movel_duration (float, 可选): 写入 ``arm_controller.movel_duration``。
    """
    arm = str(params.get("arm", "")).strip().lower()
    if arm not in ("left", "right"):
        raise ValueError(
            f"single_arm.move_to_pose: 'arm' must be 'left' or 'right', got {params.get('arm')!r}"
        )

    pos_raw = params.get("position")
    ori_raw = params.get("orientation")
    pose = Pose()
    if isinstance(pos_raw, Mapping):
        pose.position.x = float(pos_raw["x"])
        pose.position.y = float(pos_raw["y"])
        pose.position.z = float(pos_raw["z"])
    elif isinstance(pos_raw, (list, tuple)) and len(pos_raw) == 3:
        pose.position.x = float(pos_raw[0])
        pose.position.y = float(pos_raw[1])
        pose.position.z = float(pos_raw[2])
    else:
        raise ValueError(
            "single_arm.move_to_pose: 'position' must be {x,y,z} or [x,y,z]"
        )

    if isinstance(ori_raw, Mapping):
        pose.orientation.x = float(ori_raw["x"])
        pose.orientation.y = float(ori_raw["y"])
        pose.orientation.z = float(ori_raw["z"])
        pose.orientation.w = float(ori_raw["w"])
    elif isinstance(ori_raw, (list, tuple)) and len(ori_raw) == 4:
        # Quaternion list order is [x, y, z, w].
        pose.orientation.x = float(ori_raw[0])
        pose.orientation.y = float(ori_raw[1])
        pose.orientation.z = float(ori_raw[2])
        pose.orientation.w = float(ori_raw[3])
    else:
        raise ValueError(
            "single_arm.move_to_pose: 'orientation' must be {x,y,z,w} or [x,y,z,w]"
        )

    skip_gripper = bool(params.get("skip_gripper_command", False))
    grip_v = float(params["gripper"]) if params.get("gripper") is not None else ctx.gripper_for_return_home
    motion_frame_id = str(
        params.get("motion_frame_id", ctx.frame_id) or ctx.frame_id
    ).strip() or ctx.frame_id

    _apply_arm_movel_duration(
        ctx, duration=params.get("arm_movel_duration"), label="single_arm.move_to_pose"
    )

    arm_side = ArmSide.RIGHT if arm == "right" else ArmSide.LEFT
    arm_seq = build_single_arm_return_home_sequence(
        home_pose=pose,
        gripper=grip_v,
        stage_name="TaskQ-MoveToPose",
        skip_gripper_command=skip_gripper,
    )
    stages = assign_to_arm(arm_seq, arm_side)
    if ctx.use_stamped:
        for st in stages:
            st.frame_id = motion_frame_id
    stages = _stages_in_command_ee_frame(
        ctx,
        stages,
        arm_side=arm_side,
        ee_target_frame=params.get("ee_target_frame"),
        ee_command_frame=params.get("ee_command_frame"),
        tf_lookup_timeout=params.get("tf_lookup_timeout"),
        label="single_arm.move_to_pose",
    )
    log_sub(
        f"move_to {arm}: {fmt_xyz((pose.position.x, pose.position.y, pose.position.z))} ({motion_frame_id})"
    )
    return stages, ExecutionMeta(
        send_mode=_stamped_mode(ctx),
        frame_id=motion_frame_id,
        warn_prefix="TaskQ move_to_pose timeout",
    )


def skill_move_relative(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[StageTarget], ExecutionMeta]:
    """相对当前末端位姿平移并旋转（在 ``motion_frame_id`` 下解释增量）。

    params:
        arm (str): ``left`` 或 ``right``，必填。
        position_delta (list): ``[dx, dy, dz]``（米），在 ``motion_frame_id`` 下叠加到当前位置，默认 ``[0,0,0]``。
        orientation_delta_rpy (list): ``[roll, pitch, yaw]``（弧度），左乘当前姿态四元数，默认 ``[0,0,0]``。
        motion_frame_id (str, 可选): 增量与位姿计算坐标系，默认与末端反馈 frame 一致。
        gripper (float, 可选): 目标夹爪值；**未写则不发夹爪指令**（保持当前开合）。
        arm_movel_duration (float, 可选): 写入 ``arm_controller.movel_duration``。
    """
    label = "single_arm.move_relative"
    arm = str(params.get("arm", "")).strip().lower()
    if arm not in ("left", "right"):
        raise ValueError(f"{label}: 'arm' must be 'left' or 'right', got {params.get('arm')!r}")

    iface = ctx.interface
    handler = iface.right_arm_handler if arm == "right" else iface.left_arm_handler
    if handler is None:
        raise TypeError(f"{label}: {arm} arm handler is not available")
    base_f = str(ctx.frame_id).strip() or "base_link"
    p0, motion_frame = read_current_ee_pose_in_motion_frame(
        iface, handler, base_f, params, label=label, default_motion_frame=base_f,
    )

    dx, dy, dz = param_vec3(params, "position_delta", (0.0, 0.0, 0.0))
    dr, dp, dyaw = param_vec3(params, "orientation_delta_rpy", (0.0, 0.0, 0.0))
    try:
        min_abs = float(params.get("min_abs_delta", 1e-4))
    except (TypeError, ValueError):
        min_abs = 1e-4
    try:
        min_abs_ori = float(params.get("min_abs_orientation_rpy", 1e-4))
    except (TypeError, ValueError):
        min_abs_ori = 1e-4

    move = max(abs(dx), abs(dy), abs(dz)) >= min_abs
    has_ori = max(abs(dr), abs(dp), abs(dyaw)) >= min_abs_ori
    if not (move or has_ori):
        return [], ExecutionMeta(
            send_mode=_stamped_mode(ctx),
            frame_id=motion_frame,
            warn_prefix=f"TaskQ {label} timeout",
        )

    _apply_arm_movel_duration(
        ctx, duration=params.get("arm_movel_duration"), label=label
    )

    p1 = clone_pose(p0)
    if move:
        p1.position.x += dx
        p1.position.y += dy
        p1.position.z += dz
    if has_ori:
        qd = quat_normalize(euler_rpy_to_quat_xyzw(dr, dp, dyaw))
        q_new = quat_normalize(quat_multiply(qd, pose_quat_xyzw(p1)))
        set_pose_quat_xyzw(p1, q_new)

    skip_gripper = params.get("gripper") is None
    grip_v = float(params["gripper"]) if not skip_gripper else 0.0
    arm_side = ArmSide.RIGHT if arm == "right" else ArmSide.LEFT
    arm_seq = build_single_arm_return_home_sequence(
        home_pose=p1,
        gripper=grip_v,
        stage_name="TaskQ-MoveRelative",
        skip_gripper_command=skip_gripper,
    )
    stages = assign_to_arm(arm_seq, arm_side)
    if ctx.use_stamped:
        for st in stages:
            st.frame_id = motion_frame
    log_sub(
        f"move_rel {arm}: delta={fmt_xyz((dx, dy, dz))} -> "
        f"{fmt_xyz((p1.position.x, p1.position.y, p1.position.z))} ({motion_frame})"
    )
    return stages, ExecutionMeta(
        send_mode=_stamped_mode(ctx),
        frame_id=motion_frame,
        warn_prefix="TaskQ move_relative timeout",
    )


def skill_slide_in_on_pallet(
    ctx: QueueRuntimeContext, params: Mapping[str, Any],
) -> tuple[list[StageTarget], ExecutionMeta]:
    """Single-arm horizontal slide-in of an offset-placed crate, then open, spread, and retreat."""
    label = "single_arm.slide_in_on_pallet"
    arm = str(params.get("arm", "")).strip().lower()
    if arm not in ("left", "right"):
        raise ValueError(f"{label}: 'arm' must be 'left' or 'right', got {params.get('arm')!r}")

    iface = ctx.interface
    handler = iface.right_arm_handler if arm == "right" else iface.left_arm_handler
    if handler is None:
        raise TypeError(f"{label}: {arm} arm handler is not available")
    base_f = str(ctx.frame_id).strip() or "base_link"
    p0, motion_frame = read_current_ee_pose_in_motion_frame(
        iface, handler, base_f, params, label=label, default_motion_frame=base_f,
    )

    out_y = 1.0 if arm == "left" else -1.0
    slide_s = abs(float(params.get("slide_in_offset", 0.0) or 0.0))
    margin = max(0.0, float(params.get("slide_in_margin", 0.008)))
    has_pallet_ref = bool(
        (params.get("object_key") or params.get("reference_object_key") or params.get("object_prim_path"))
        and params.get("layout") is not None
        and params.get("slot") is not None
    )

    if has_pallet_ref:
        from robot_action_composer.task_runtime.skills.dual_arm import (
            _PLACE_EDGE_ROLE,
            _pose_in_motion_frame,
            _surface_child,
        )

        pallet_path = resolve_object_prim_path(
            params,
            objects=ctx.objects,
            prim_param="object_prim_path",
            key_params=("object_key", "reference_object_key"),
            required=True,
            label=label,
        )
        assert pallet_path
        layout = parse_layout(str(params["layout"]))
        slot = parse_slot(params.get("slot"))
        if slot is None:
            raise ValueError(f"{label} requires slot: [col, row]")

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
        cx, cy = parent_xy(frame, cell_center(frame, layout, slot))

        crate_key = str(params.get("crate_object_key") or "").strip()
        if not crate_key:
            crate_key = str(getattr(ctx, "active_object", "") or "").strip()
        if not crate_key and not str(params.get("crate_object_prim_path") or "").strip():
            raise ValueError(
                f"{label} requires crate_object_key or crate_object_prim_path"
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
            object_role="slide_crate_bottom",
            label=label,
            params=params,
        )
        bot_x = float(bottom_pose.position.x)
        bot_y = float(bottom_pose.position.y)
        target_x = cx
        target_y = cy + out_y * margin
        dx = target_x - bot_x
        dy = target_y - bot_y
        max_slide = float(params.get("max_slide_distance", 0.45))
        slide_dist = math.hypot(dx, dy)
        if slide_dist > max_slide:
            raise RuntimeError(
                f"{label}: crate {crate_path!r} slide delta {slide_dist:.2f}m exceeds limit {max_slide:.2f}m"
            )
    else:
        clamped_margin = min(slide_s * 0.5, margin) if slide_s > 0.0 else margin
        dx = 0.0
        dy = -out_y * max(0.0, slide_s - clamped_margin)
        margin = clamped_margin

    push_movel = params.get("push_movel_duration", params.get("arm_movel_duration", 2.0))
    release_movel = params.get("release_movel_duration", 0.4)
    push_movel_f = float(push_movel) if push_movel is not None else None
    release_movel_f = float(release_movel) if release_movel is not None else None

    _apply_arm_movel_duration(
        ctx, duration=push_movel_f, label=label
    )

    spread_half = float(params.get("spread_half", 0.095))
    release_unclamp_half = float(params.get("release_unclamp_half", 0.0))
    release_drop_z = float(params.get("release_drop_z", 0.0) or 0.0)
    retreat_xyz = param_vec3(params, "retreat_xyz", (-0.20, 0.0, 0.15))
    arm_side = ArmSide.RIGHT if arm == "right" else ArmSide.LEFT

    stages = build_single_arm_slide_in_sequence(
        arm_side=arm_side,
        current_pose=p0,
        push_delta_xyz=(dx, dy, 0.0),
        spread_half=spread_half,
        retreat_xyz=retreat_xyz,
        gripper_open=ctx.gripper_open,
        gripper_closed=ctx.gripper_closed,
        release_unclamp_half=release_unclamp_half,
        release_drop_z=release_drop_z,
        push_movel_duration=push_movel_f,
        release_movel_duration=release_movel_f,
        stage_prefix="SlideIn",
        output_frame_id=motion_frame,
    )
    log_sub(f"slide_in {arm}: delta=({dx:+.3f}, {dy:+.3f}, +0.000) margin={margin:.3f} ({motion_frame})")
    return stages, ExecutionMeta(
        send_mode=_stamped_mode(ctx),
        frame_id=motion_frame,
        warn_prefix="TaskQ single_arm slide_in_on_pallet timeout",
    )


def _held_marker_pose(ctx: QueueRuntimeContext, params: Mapping[str, Any], *, label: str) -> tuple[Pose, str]:
    """Live held-object marker pose (position + **marker** orientation) in ``ctx.frame_id``."""
    held = resolve_held_object_pose(ctx, params)
    if held is None:
        raise ValueError(f"{label} requires held_object_key/held_grasp_id (or held_object_prim_path)")
    pose, held_label = held
    out = _clone_pose(pose)
    key = str(params.get("held_object_key") or "").strip()
    grasp = str(params.get("held_grasp_id") or "").strip()
    if key and grasp:
        binding = {"object_key": key, "grasp_id": grasp}
        obj_path, _ = resolve_pick_object_binding(
            binding, objects=ctx.objects, active_object=None, cache=ctx.grasp_offset_cache
        )
        grasp_prim = resolve_grasp_prim_path(binding, objects=ctx.objects, object_prim_path=obj_path)
        if grasp_prim:
            q_loc = resolve_object_local_orient_from_grasp_prim(obj_path, grasp_prim)
            set_pose_quat_xyzw(out, quat_normalize(quat_multiply(pose_quat_xyzw(out), q_loc)))
    return out, held_label


def skill_move_held_to(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[StageTarget], ExecutionMeta]:
    """把手中物体的标记点（held_grasp_id）移动到目标物体标记点（grasp_id）的位姿。

    用于"按场景标定点"摆放手中物体，如倒料：``black_box/mouth -> hopper/pour_tip``。
    抓取关系由实时 EE 与手中物位姿测得（刚体假设），再反算 EE 目标。

    params:
        arm: ``left`` | ``right``（必填）。
        held_object_key / held_grasp_id（或 held_object_prim_path）：手中物体及其标记点。
        object_key / grasp_id（或 object_prim_path / grasp_prim_path）：目标标记点。
        target_offset: 可选 [x,y,z]，在**目标标记点局部系**下的附加位移（米）。
        target_orientation_rpy: 可选 [r,p,y]（弧度），在目标标记点局部系右乘。
        align_orientation: ``full``（默认，6D）| ``level``（仅对齐 +Z）| ``none``（仅平移，保持当前姿态）。
        align_symmetry_deg: 可选，``full`` 时目标绕其 +Z 的对称步长（如矩形箱 180）。
        prepare_offset: 可选 [x,y,z]，目标标记点局部系；先到 target+offset（已是最终姿态）再到目标。
        max_rotation_deg: 可选，对齐所需旋转超过该值则报错（防止大幅翻腕）。
        gripper: 可选；不写则不发夹爪指令。
        motion_frame_id / arm_movel_duration / ee_target_frame / ee_command_frame / tf_lookup_timeout。
    """
    label = "single_arm.move_held_to"
    arm = str(params.get("arm", "")).strip().lower()
    if arm not in ("left", "right"):
        raise ValueError(f"{label}: 'arm' must be 'left' or 'right', got {params.get('arm')!r}")
    arm_side = ArmSide.RIGHT if arm == "right" else ArmSide.LEFT
    iface = ctx.interface
    handler = iface.right_arm_handler if arm_side == ArmSide.RIGHT else iface.left_arm_handler
    if handler is None:
        raise TypeError(f"{label}: {arm} arm handler is not available")
    base_f = str(ctx.frame_id).strip() or "base_link"
    tft = _pick_tf_timeout(params.get("tf_lookup_timeout"))
    _refresh_live_base_pose_if_available(ctx)

    binding: dict[str, Any] = {}
    for key in ("object_prim_path", "object_key", "grasp_id", "grasp_prim_path", "object_position_offset"):
        if params.get(key) is not None:
            binding[key] = params[key]
    if not (binding.get("object_prim_path") or binding.get("object_key")):
        raise ValueError(f"{label} requires object_key/object_prim_path for the target marker")
    target_path, target_offset = resolve_pick_object_binding(
        binding, objects=ctx.objects, active_object=None, cache=ctx.grasp_offset_cache
    )
    target_pose, _obj_orient, exec_f = _resolve_object_target_pose_from_pick_like_params(
        ctx=ctx,
        object_prim_path=target_path,
        object_position_offset=target_offset,
        motion_frame_id=params.get("motion_frame_id"),
        tf_lookup_timeout=tft,
        label=label,
        object_role="move_held_target",
        arm_side=arm,
    )
    q_target = quat_normalize(pose_quat_xyzw(target_pose))
    grasp_prim = resolve_grasp_prim_path(binding, objects=ctx.objects, object_prim_path=target_path)
    if grasp_prim:
        q_target = quat_normalize(
            quat_multiply(q_target, resolve_object_local_orient_from_grasp_prim(target_path, grasp_prim))
        )
    rpy = params.get("target_orientation_rpy")
    if rpy is not None:
        r, p, y = param_vec3(params, "target_orientation_rpy", (0.0, 0.0, 0.0))
        q_target = quat_normalize(quat_multiply(q_target, euler_rpy_to_quat_xyzw(r, p, y)))
    p_target = vec_add(
        xyz(target_pose),
        rotate_vector_by_quat(param_vec3(params, "target_offset", (0.0, 0.0, 0.0)), q_target),
    )

    def _to_exec(pose: Pose, what: str) -> Pose:
        if exec_f == base_f:
            return pose
        out = iface.transform_pose(pose, base_f, exec_f, timeout=tft)
        if out is None:
            raise RuntimeError(f"{label}: TF {base_f!r} -> {exec_f!r} failed for {what}")
        return out

    ee_params = dict(params)
    ee_params["motion_frame_id"] = base_f
    tcp_pose, _ = read_current_ee_pose_in_motion_frame(iface, handler, base_f, ee_params, label=label)
    eef_pose = feedback_pose_as_eef(ctx, tcp_pose, arm_side, tft)
    ee_now = _to_exec(eef_pose if eef_pose is not None else tcp_pose, "current EE pose")
    held_pose, held_label = _held_marker_pose(ctx, params, label=label)
    held_now = _to_exec(held_pose, "held object pose")

    mode = str(params.get("align_orientation", "full") or "full").strip().lower()
    if mode == "full":
        sym = params.get("align_symmetry_deg")
        aligned = align_ee_to_object_pose(
            ee_pose=ee_now,
            held_pose=held_now,
            rim_bottom=p_target,
            target_object_quat=q_target,
            symmetry_axis=rotate_vector_by_quat((0.0, 0.0, 1.0), q_target),
            symmetry_deg=float(sym) if sym is not None else None,
        )
        p_ee, q_ee, rot_deg = aligned.rim, aligned.orientation, aligned.correction_deg
    elif mode == "level":
        aligned = align_ee_to_object_axis(
            ee_pose=ee_now,
            held_pose=held_now,
            rim_bottom=p_target,
            desired_object_axis=rotate_vector_by_quat((0.0, 0.0, 1.0), q_target),
        )
        p_ee, q_ee, rot_deg = aligned.rim, aligned.orientation, aligned.correction_deg
    elif mode == "none":
        q_ee = quat_normalize(pose_quat_xyzw(ee_now))
        p_ee = vec_add(p_target, vec_sub(xyz(ee_now), xyz(held_now)))
        rot_deg = 0.0
    else:
        raise ValueError(f"{label}: align_orientation must be full|level|none, got {mode!r}")
    max_rot = params.get("max_rotation_deg")
    if max_rot is not None and rot_deg > float(max_rot):
        raise ValueError(
            f"{label}: aligning {held_label} needs {rot_deg:.1f}deg > max_rotation_deg={float(max_rot):.1f}"
        )

    _apply_arm_movel_duration(ctx, duration=params.get("arm_movel_duration"), label=label)
    grip_raw = params.get("gripper")
    grip_default = getattr(ctx, "gripper_for_return_home", None)
    if grip_default is None:
        grip_default = ctx.gripper_closed
    grip = float(grip_raw) if grip_raw is not None else float(grip_default)
    arm_stages: list[ArmStage] = []
    if params.get("prepare_offset") is not None:
        prep = rotate_vector_by_quat(param_vec3(params, "prepare_offset", (0.0, 0.0, 0.0)), q_target)
        arm_stages.append(
            ArmStage(
                "TaskQ-MoveHeld-1-Prepare",
                ArmTarget(pose=pose_from_tuple(vec_add(p_ee, prep), q_ee), gripper=grip),
                skip_gripper_command=grip_raw is None,
            )
        )
    arm_stages.append(
        ArmStage(
            "TaskQ-MoveHeld-2-Target",
            ArmTarget(pose=pose_from_tuple(p_ee, q_ee), gripper=grip),
            skip_gripper_command=grip_raw is None,
        )
    )
    log_sub(
        f"move_held {arm}: {short_prim(held_label)} -> {short_prim(grasp_prim or target_path)} "
        f"@ {fmt_xyz(p_target)} align={mode}({rot_deg:.1f}deg) ({exec_f})"
    )
    stages = _stages_in_command_ee_frame(
        ctx,
        assign_to_arm(arm_stages, arm_side),
        arm_side=arm_side,
        ee_target_frame=params.get("ee_target_frame"),
        ee_command_frame=params.get("ee_command_frame"),
        tf_lookup_timeout=tft,
        label=label,
    )
    if ctx.use_stamped:
        for st in stages:
            st.frame_id = exec_f
    return stages, ExecutionMeta(
        send_mode=_stamped_mode(ctx),
        frame_id=exec_f,
        warn_prefix="TaskQ move_held_to timeout",
    )


def _wrap_angle_pi(angle_rad: float) -> float:
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def _axis_angle_to_quat_xyzw(axis_unit: tuple[float, float, float], angle_rad: float) -> tuple[float, float, float, float]:
    half = 0.5 * angle_rad
    s = math.sin(half)
    return quat_normalize((axis_unit[0] * s, axis_unit[1] * s, axis_unit[2] * s, math.cos(half)))


def _rodrigues_rotate(
    vec: tuple[float, float, float],
    axis_unit: tuple[float, float, float],
    angle_rad: float,
) -> tuple[float, float, float]:
    ux, uy, uz = axis_unit
    vx, vy, vz = vec
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    dot = ux * vx + uy * vy + uz * vz
    cx = uy * vz - uz * vy
    cy = uz * vx - ux * vz
    cz = ux * vy - uy * vx
    return (
        vx * c + cx * s + ux * dot * (1.0 - c),
        vy * c + cy * s + uy * dot * (1.0 - c),
        vz * c + cz * s + uz * dot * (1.0 - c),
    )


def _parse_pose_param(raw: Any, *, field_name: str, label: str) -> Pose:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label}: {field_name} must be a mapping with position and orientation")
    pos_raw = raw.get("position")
    ori_raw = raw.get("orientation")
    pose = Pose()
    if isinstance(pos_raw, Mapping):
        pose.position.x = float(pos_raw["x"])
        pose.position.y = float(pos_raw["y"])
        pose.position.z = float(pos_raw["z"])
    elif isinstance(pos_raw, (list, tuple)) and len(pos_raw) == 3:
        pose.position.x = float(pos_raw[0])
        pose.position.y = float(pos_raw[1])
        pose.position.z = float(pos_raw[2])
    else:
        raise ValueError(f"{label}: {field_name}.position must be {{x,y,z}} or [x,y,z]")

    if isinstance(ori_raw, Mapping):
        pose.orientation.x = float(ori_raw["x"])
        pose.orientation.y = float(ori_raw["y"])
        pose.orientation.z = float(ori_raw["z"])
        pose.orientation.w = float(ori_raw["w"])
    elif isinstance(ori_raw, (list, tuple)) and len(ori_raw) == 4:
        pose.orientation.x = float(ori_raw[0])
        pose.orientation.y = float(ori_raw[1])
        pose.orientation.z = float(ori_raw[2])
        pose.orientation.w = float(ori_raw[3])
    else:
        raise ValueError(f"{label}: {field_name}.orientation must be {{x,y,z,w}} or [x,y,z,w]")
    return pose


def skill_move_circle(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[StageTarget], ExecutionMeta]:
    """Execute a smooth OCS2/WBC circular-arc trajectory via ``execute_{left,right}_circle``.

    Supports two modes:
      - ``parametric`` (default): circle defined by ``center`` (explicit ``[x,y,z]`` or
        ``center_object_key`` / ``center_object_prim_path`` + optional ``center_offset``),
        rotation ``axis`` (default ``[0, 0, 1]``), and angle (``rotate_angle_deg`` /
        ``rotate_angle``, or dynamic ``angle_object_key`` + ``target_object_yaw_deg``
        with optional ``reference_object_key``).
      - ``three_point``: circle defined by ``midpoint`` and ``endpoint`` poses.

    In parametric mode, ``project_center_to_start_plane`` (default ``True``) projects
    ``center`` onto the plane orthogonal to ``axis`` through the current OCS2 TCP target
    pose so ``CircularCurver`` produces a strictly planar rigid-body arc with zero chord error.
    """
    label = "single_arm.move_circle"
    arm = str(params.get("arm", "")).strip().lower()
    if arm not in ("left", "right"):
        raise ValueError(f"{label}: 'arm' must be 'left' or 'right', got {params.get('arm')!r}")

    iface = ctx.interface
    handler = iface.right_arm_handler if arm == "right" else iface.left_arm_handler
    if handler is None:
        raise TypeError(f"{label}: {arm} arm handler is not available")
    if not hasattr(iface, "execute_circle"):
        raise TypeError(f"{label}: interface does not implement execute_circle()")

    base_f = str(ctx.frame_id).strip() or "base_link"
    tft = _pick_tf_timeout(params.get("tf_lookup_timeout"))
    _refresh_live_base_pose_if_available(ctx)

    cur_pose, motion_frame = read_current_ee_pose_in_motion_frame(
        iface, handler, base_f, params, label=label, default_motion_frame=base_f,
    )
    start_pose = cur_pose
    get_tgt = getattr(handler, "get_target_pose", None)
    if callable(get_tgt):
        raw_tgt = get_tgt()
        if raw_tgt is not None:
            src_f = (
                handler.get_frame_id()
                if callable(getattr(handler, "get_frame_id", None)) and handler.get_frame_id()
                else base_f
            )
            if src_f == motion_frame:
                start_pose = _clone_pose(raw_tgt)
            elif hasattr(iface, "transform_pose"):
                tf_tgt = iface.transform_pose(raw_tgt, src_f, motion_frame, timeout=tft)
                if tf_tgt is not None:
                    start_pose = tf_tgt

    mode = str(params.get("mode", "parametric") or "parametric").strip().lower()
    use_three_point = mode in ("three_point", "three-point", "3point", "3pt")
    if not use_three_point and mode not in ("parametric", "center_axis", "axis_angle"):
        raise ValueError(f"{label}: mode must be 'parametric' or 'three_point', got {mode!r}")

    use_slerp = bool(params.get("use_slerp_for_orientation", False))
    time_mode = bool(params.get("time_mode", True))
    pose_tol_pos = float(params.get("pose_tol_pos", 0.025))
    pose_tol_ori = float(params.get("pose_tol_ori", 0.12))
    min_wait_ratio = float(params.get("min_wait_ratio", 0.85))
    extra_wait_s = float(params.get("extra_wait_s", 2.5))
    settle_s = float(params.get("settle_s", 0.15))
    poll_period = float(params.get("poll_period", 0.05))
    service_timeout = float(params.get("service_timeout", 5.0))

    opt_limits: dict[str, float] = {}
    for k in (
        "max_linear_velocity",
        "max_linear_acceleration",
        "max_linear_jerk",
        "max_angular_velocity",
        "max_angular_acceleration",
        "max_angular_jerk",
    ):
        if params.get(k) is not None:
            opt_limits[k] = float(params[k])

    def _resolve_entity_pose(
        prim_param: str, key_param: str, role: str
    ) -> Pose:
        prim_path = resolve_object_prim_path(
            params,
            objects=ctx.objects,
            prim_param=prim_param,
            key_params=key_param,
            required=True,
            label=f"{label}.{key_param}",
        )
        assert prim_path is not None
        pose_out, _orient_out, _ef = _resolve_object_target_pose_from_pick_like_params(
            ctx=ctx,
            object_prim_path=prim_path,
            object_position_offset=(0.0, 0.0, 0.0),
            motion_frame_id=motion_frame,
            tf_lookup_timeout=tft,
            label=label,
            object_role=role,
            arm_side=arm,
        )
        return pose_out

    midpoint_pose: Pose | None = None
    endpoint_pose: Pose | None = None
    center_val: tuple[float, float, float] | None = None
    axis_val: tuple[float, float, float] | None = None
    rotate_angle = 0.0
    analytical_end_pose: Pose

    if use_three_point:
        midpoint_pose = _parse_pose_param(params.get("midpoint"), field_name="midpoint", label=label)
        endpoint_pose = _parse_pose_param(params.get("endpoint"), field_name="endpoint", label=label)
        if params.get("rotate_angle_deg") is not None:
            rotate_angle = math.radians(float(params["rotate_angle_deg"]))
        elif params.get("rotate_angle") is not None:
            rotate_angle = float(params["rotate_angle"])
        analytical_end_pose = _clone_pose(endpoint_pose)
        duration = float(params.get("duration", 2.5))
    else:
        if params.get("center") is not None:
            cx, cy, cz = param_vec3(params, "center", (0.0, 0.0, 0.0))
        elif params.get("center_object_key") or params.get("center_object_prim_path"):
            c_pose = _resolve_entity_pose("center_object_prim_path", "center_object_key", "circle_center")
            cx, cy, cz = xyz(c_pose)
        else:
            raise ValueError(
                f"{label}: parametric mode requires 'center' or 'center_object_key'/'center_object_prim_path'"
            )
        ox, oy, oz = param_vec3(params, "center_offset", (0.0, 0.0, 0.0))
        center_raw = (cx + ox, cy + oy, cz + oz)

        # Resolve rotation axis and signed angle (supports fixed or live object-yaw target).
        if params.get("target_object_yaw_deg") is not None:
            if not (params.get("angle_object_key") or params.get("angle_object_prim_path")):
                raise ValueError(
                    f"{label}: target_object_yaw_deg requires angle_object_key or angle_object_prim_path"
                )
            ang_pose = _resolve_entity_pose("angle_object_prim_path", "angle_object_key", "circle_angle_object")
            cur_yaw = quat_xyzw_to_yaw(pose_quat_xyzw(ang_pose))
            if params.get("reference_object_key") or params.get("reference_object_prim_path"):
                ref_pose = _resolve_entity_pose(
                    "reference_object_prim_path", "reference_object_key", "circle_angle_ref"
                )
                ref_yaw = quat_xyzw_to_yaw(pose_quat_xyzw(ref_pose))
                cur_yaw = _wrap_angle_pi(cur_yaw - ref_yaw)
            tgt_yaw = math.radians(float(params["target_object_yaw_deg"]))
            signed_angle = _wrap_angle_pi(tgt_yaw - cur_yaw)
            ax, ay, az = param_vec3(params, "axis", (0.0, 0.0, 1.0))
            log_detail(
                f"[{label}] live yaw={math.degrees(cur_yaw):+.2f}deg -> "
                f"target={float(params['target_object_yaw_deg']):+.2f}deg "
                f"(delta={math.degrees(signed_angle):+.2f}deg)"
            )
        else:
            ax, ay, az = param_vec3(params, "axis", (0.0, 0.0, 1.0))
            if params.get("rotate_angle_deg") is not None:
                signed_angle = math.radians(float(params["rotate_angle_deg"]))
            elif params.get("rotate_angle") is not None:
                signed_angle = float(params["rotate_angle"])
            else:
                raise ValueError(
                    f"{label}: parametric mode requires 'rotate_angle_deg', 'rotate_angle', "
                    "or 'target_object_yaw_deg'"
                )

        min_angle_rad = math.radians(float(params.get("min_angle_deg", 1.0)))
        if abs(signed_angle) < min_angle_rad:
            log_sub(
                f"move_circle {arm}: skipped (|delta|={math.degrees(abs(signed_angle)):.2f}deg "
                f"< min_angle_deg={math.degrees(min_angle_rad):.2f}deg)"
            )
            return [], ExecutionMeta(
                send_mode=_stamped_mode(ctx),
                frame_id=motion_frame,
                warn_prefix=f"TaskQ {label} timeout",
            )

        max_angle_deg = params.get("max_angle_deg")
        if max_angle_deg is not None:
            max_rad = math.radians(abs(float(max_angle_deg)))
            if abs(signed_angle) > max_rad:
                signed_angle = math.copysign(max_rad, signed_angle)

        a_norm = math.sqrt(ax * ax + ay * ay + az * az)
        if a_norm < 1e-9:
            raise ValueError(f"{label}: axis vector cannot be zero")
        ux, uy, uz = ax / a_norm, ay / a_norm, az / a_norm
        if signed_angle < 0.0:
            ux, uy, uz = -ux, -uy, -uz
            rotate_angle = -signed_angle
        else:
            rotate_angle = signed_angle
        axis_val = (ux, uy, uz)

        p0 = xyz(start_pose)
        if bool(params.get("project_center_to_start_plane", True)):
            diff = vec_sub(p0, center_raw)
            proj = diff[0] * ux + diff[1] * uy + diff[2] * uz
            center_val = vec_add(center_raw, (ux * proj, uy * proj, uz * proj))
        else:
            center_val = center_raw

        r0 = vec_sub(p0, center_val)
        radius = vec_norm(r0)
        if radius < 1e-4:
            raise ValueError(f"{label}: start pose {fmt_xyz(p0)} coincides with center {fmt_xyz(center_val)}")

        if params.get("endpoint") is not None:
            endpoint_pose = _parse_pose_param(params.get("endpoint"), field_name="endpoint", label=label)

        p_end = vec_add(center_val, _rodrigues_rotate(r0, axis_val, rotate_angle))
        q0 = quat_normalize(pose_quat_xyzw(start_pose))
        if use_slerp and endpoint_pose is not None:
            q_end = quat_normalize(pose_quat_xyzw(endpoint_pose))
        else:
            q_end = quat_normalize(quat_multiply(_axis_angle_to_quat_xyzw(axis_val, rotate_angle), q0))
        analytical_end_pose = pose_from_tuple(p_end, q_end)

        dur_raw = params.get("duration")
        if dur_raw is None or (isinstance(dur_raw, str) and dur_raw.strip().lower() == "auto"):
            ang_spd = float(params.get("angular_speed_deg_s", 35.0))
            min_dur = float(params.get("min_duration", 1.0))
            max_dur = float(params.get("max_duration", 5.0))
            duration = max(min_dur, min(max_dur, math.degrees(rotate_angle) / max(ang_spd, 1.0)))
        else:
            duration = float(dur_raw)

        log_sub(
            f"move_circle {arm}: center={fmt_xyz(center_val)} axis=({ux:+.2f},{uy:+.2f},{uz:+.2f}) "
            f"angle={math.degrees(rotate_angle):.1f}deg R={radius:.3f}m dur={duration:.2f}s ({motion_frame})"
        )

    ok, est_dur, msg = iface.execute_circle(
        arm,
        center=center_val,
        axis=axis_val,
        rotate_angle=rotate_angle,
        midpoint_pose=midpoint_pose,
        endpoint_pose=endpoint_pose,
        use_three_point=use_three_point,
        use_slerp_for_orientation=use_slerp,
        duration=duration,
        time_mode=time_mode,
        frame_id=motion_frame,
        service_timeout=service_timeout,
        **opt_limits,
    )
    if not ok:
        raise RuntimeError(f"{label}: {arm} execute_circle failed: {msg}")

    sim_time = getattr(ctx, "sim_time", None)
    if sim_time is not None and callable(getattr(sim_time, "now_seconds", None)):
        now_fn = sim_time.now_seconds
        sleep_fn = sim_time.sleep
    else:
        import time as _time  # noqa: PLC0415

        now_fn = _time.monotonic
        sleep_fn = _time.sleep

    est_eff = est_dur if est_dur > 0.0 else duration
    t_start = float(now_fn())
    min_wait = max(0.0, est_eff * min_wait_ratio)
    max_wait = max(min_wait + 0.2, est_eff + extra_wait_s)
    last_check: dict[str, Any] | None = None
    arrived = False

    while True:
        elapsed = max(0.0, float(now_fn()) - t_start)
        if elapsed >= min_wait:
            live_pose, _ = read_current_ee_pose_in_motion_frame(
                iface, handler, base_f, params, label=label, default_motion_frame=base_f,
            )
            tgt_pose = analytical_end_pose
            if callable(get_tgt):
                raw_t = get_tgt()
                if raw_t is not None:
                    src_f = (
                        handler.get_frame_id()
                        if callable(getattr(handler, "get_frame_id", None)) and handler.get_frame_id()
                        else base_f
                    )
                    if src_f == motion_frame:
                        tgt_pose = raw_t
                    elif hasattr(iface, "transform_pose"):
                        tf_t = iface.transform_pose(raw_t, src_f, motion_frame, timeout=tft)
                        if tf_t is not None:
                            tgt_pose = tf_t
            orient_tol_deg = pose_tol_ori_to_orient_deg(pose_tol_ori)
            last_check = check_pose_arrival(
                f"{arm.upper()}_CIRCLE",
                live_pose,
                tgt_pose,
                pose_tol_pos,
                orient_tol_deg if orient_tol_deg is not None else 10.0,
            )
            if last_check.get("arrived"):
                arrived = True
                break
        if elapsed >= max_wait:
            break
        sleep_fn(max(0.01, poll_period))

    elapsed_total = max(0.0, float(now_fn()) - t_start)
    if arrived:
        log_detail(
            f"[{label}] {arm} arrived in {elapsed_total:.2f}s (est={est_eff:.2f}s, "
            f"pos_err={last_check['position_distance']:.4f}m, "
            f"ori_err={last_check['orientation_angle_deg']:.2f}deg)"
        )
    else:
        pos_s = f"{last_check['position_distance']:.4f}m" if last_check else "n/a"
        ori_s = f"{last_check['orientation_angle_deg']:.2f}deg" if last_check else "n/a"
        log_warn(
            f"[{label}] {arm} timed out after {elapsed_total:.2f}s (est={est_eff:.2f}s, "
            f"pos_err={pos_s}, ori_err={ori_s})"
        )

    if settle_s > 0.0:
        sleep_fn(settle_s)

    release_grip = params.get("release_gripper")
    if release_grip is not None:
        grip_h = (
            getattr(iface, "right_gripper_handler", None)
            if arm == "right"
            else getattr(iface, "left_gripper_handler", None)
        )
        if grip_h is not None and (
            hasattr(grip_h, "send_position_percent")
            or hasattr(grip_h, "send_target_command")
            or hasattr(grip_h, "send_joint_positions")
        ):
            _send_one_gripper_command(grip_h, float(release_grip), GripperMode.TARGET_COMMAND)
            release_wait = float(params.get("release_wait_s", 0.8))
            if release_wait > 0.0:
                sleep_fn(release_wait)
            log_detail(f"[{label}] {arm} released gripper={float(release_grip):.2f} (wait={release_wait:.2f}s)")

    return [], ExecutionMeta(
        send_mode=_stamped_mode(ctx),
        frame_id=motion_frame,
        warn_prefix=f"TaskQ {label} timeout",
    )


def register_single_arm_skills() -> None:
    register_skill("single_arm.pick", skill_pick)
    register_skill("single_arm.move_to_object", skill_move_to_object)
    register_skill("single_arm.move_held_to", skill_move_held_to)
    register_skill("single_arm.place", skill_place)
    register_skill("single_arm.insert", skill_insert)
    register_skill("single_arm.goto_cache_pose", skill_goto_cache_pose)
    register_skill("single_arm.move_to_pose", skill_move_to_pose)
    register_skill("single_arm.move_relative", skill_move_relative)
    register_skill("single_arm.move_circle", skill_move_circle)
    register_skill("single_arm.slide_in_on_pallet", skill_slide_in_on_pallet)


register_single_arm_skills()
