"""推入技能：``dual_arm.slide_in`` / ``dual_arm.slide_in_finish``。

接在 ``dual_arm.place_on_pallet``（推入放置：箱子偏出格落稳并松爪）之后，基于实时位姿工作::

    - skill: dual_arm.place_on_pallet     # 箱子偏出格 slide_in_offset 落稳、松爪
    # （可按需在这里插导航，例如先靠近目标格）
    - skill: dual_arm.slide_in            # push: arm → 手臂自己推完并收手
                                          # push: base → 只到推板闭爪就位，后接底盘平移
    - skill: nav.navigate_relative        # （push: base）底盘平移 = 手的世界位移
    - skill: dual_arm.slide_in_finish     # （push: base）推板手外退、后撤、张爪

所有位移量都由 YAML 给出。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from geometry_msgs.msg import Pose

from ros2_robot_interface.utils.quat_pose import (  # pyright: ignore[reportMissingImports]
    rotate_vector_by_quat,
)

from robot_action_composer.motion_generation.sequence.cartesian_stages import (  # pyright: ignore[reportMissingImports]
    ArmTarget,
    StageTarget,
    _lr_unit_xy_left_from_right,
    _pose_translate_copy,
    build_bimanual_slide_in_sequence,
)
from robot_action_composer.task_runtime.context import QueueRuntimeContext
from robot_action_composer.task_runtime.ee_motion_frame import (
    bimanual_pose_source_frame,
    bimanual_poses_in_motion_frame,
    clone_pose,
    param_vec3,
    pose_quat_xyzw,
)
from robot_action_composer.task_runtime.log_utils import fmt_xyz, log_detail, log_sub, log_warn
from robot_action_composer.task_runtime.object_binding import object_dimension, resolve_object_prim_path
from robot_action_composer.task_runtime.pallet_grid import (
    cell_center,
    edge_prim_path,
    pallet_frame_from_edges,
    parent_xy,
    parse_layout,
    parse_slot,
)
from robot_action_composer.task_runtime.registry import register_skill
from robot_action_composer.task_runtime.skills.dual_arm import (
    _PLACE_EDGE_ROLE,
    _apply_arm_movel_duration,
    _dual_mode,
    _hold_body_tracking_pose,
    _pose_in_motion_frame,
    _shrink_support_xy_offset,
    _surface_child,
)
from robot_action_composer.task_runtime.skills.single_arm import _refresh_live_base_pose_if_available
from robot_action_composer.task_runtime.types import ExecutionMeta


def _live_dual_poses(
    ctx: QueueRuntimeContext, params: Mapping[str, Any], label: str,
) -> tuple[Pose, Pose, str]:
    """读当前左右末端位姿并变换到 ``motion_frame_id``。"""
    iface = ctx.interface
    lh, rh = iface.left_arm_handler, iface.right_arm_handler
    if lh is None or rh is None:
        raise TypeError(f"{label} requires left and right arm handlers")
    l_raw, r_raw = lh.get_pose(), rh.get_pose()
    if l_raw is None or r_raw is None:
        raise RuntimeError(f"{label}: could not read current left/right EE poses")
    pose_frame = bimanual_pose_source_frame(lh, rh, ctx.frame_id, label=label)
    return bimanual_poses_in_motion_frame(iface, l_raw, r_raw, pose_frame, params, label=label)


def _body_pose(
    ctx: QueueRuntimeContext, params: Mapping[str, Any], label: str,
) -> tuple[Pose | None, str | None]:
    if bool(params.get("body_tracking", True)):
        return _hold_body_tracking_pose(ctx, label=label)
    return None, None


def _required_float(params: Mapping[str, Any], key: str, label: str) -> float:
    if key not in params or params[key] is None:
        raise ValueError(f"{label}: missing required param {key!r}")
    try:
        value = float(params[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: {key} must be a number, got {params[key]!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{label}: {key} must be finite, got {value}")
    return value


def _resolve_closed_loop_push_context(
    ctx: QueueRuntimeContext,
    params: Mapping[str, Any],
    *,
    left_current: Pose,
    right_current: Pose,
    arm: str,
    nominal_offset: float,
    motion_frame: str,
    label: str,
) -> dict[str, Any] | None:
    """Compute exact closed-loop push vector & live-trim context in ``motion_frame``.

    Activates only when pallet target keys (``object_key``/``object_prim_path``, ``layout``, ``slot``)
    are supplied. On ``layer >= 1`` with ``support_object_key``/``support_prim_path``, tracks the actual
    supporting crate XY (clamped within ``support_xy_max_shift_m``) so stacked crates nest cleanly.
    """
    has_pallet = bool(params.get("object_key") or params.get("object_prim_path"))
    if not (has_pallet and params.get("layout") and params.get("slot") is not None):
        return None
    pallet_path = resolve_object_prim_path(
        params,
        objects=getattr(ctx, "objects", None),
        prim_param="object_prim_path",
        key_params=("object_key", "reference_object_key"),
        required=False,
        label=label,
    )
    if not pallet_path:
        return None
    crate_key = str(params.get("crate_object_key") or getattr(ctx, "active_object", "") or "").strip()
    crate_params: dict[str, Any] = {}
    if params.get("crate_object_prim_path"):
        crate_params["object_prim_path"] = params.get("crate_object_prim_path")
    if crate_key:
        crate_params["object_key"] = crate_key
    crate_path = resolve_object_prim_path(
        crate_params,
        objects=getattr(ctx, "objects", None),
        prim_param="object_prim_path",
        key_params="object_key",
        required=False,
        label=f"{label} crate",
    )
    if not crate_path:
        return None

    try:
        layout = parse_layout(str(params["layout"]))
        slot = parse_slot(params.get("slot"))
        if slot is None:
            return None
        layer = int(params.get("layer", 0) or 0)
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
        support_prim = str(params.get("support_prim_path") or "").strip()
        support_key = str(params.get("support_object_key") or "").strip()
        if layer >= 1 and (support_prim or support_key):
            objs = getattr(ctx, "objects", None)
            support_path = support_prim or ""
            if not support_path and support_key and isinstance(objs, Mapping) and support_key in objs:
                support_path = resolve_object_prim_path(
                    {"object_key": support_key},
                    objects=objs,
                    prim_param="object_prim_path",
                    key_params="object_key",
                    required=False,
                    label=f"{label} support_crate",
                ) or ""
            if support_path:
                sup_pose = _pose_in_motion_frame(
                    ctx,
                    prim_path=support_path,
                    motion_frame=motion_frame,
                    object_role="slide_in_support_crate",
                    label=label,
                    params=params,
                )
                ox, oy = float(sup_pose.position.x) - cx, float(sup_pose.position.y) - cy
                max_shift = float(params.get("support_xy_max_shift_m", 0.030))
                pull_m = max(0.0, float(params.get("support_xy_nominal_pull_m", 0.0) or 0.0))
                ox, oy = _shrink_support_xy_offset(ox, oy, pull_m=pull_m, max_shift_m=max_shift)
                if math.hypot(ox, oy) > 1e-6:
                    cx += ox
                    cy += oy
        bot_pose = _pose_in_motion_frame(
            ctx,
            prim_path=_surface_child(crate_path, "bottom"),
            motion_frame=motion_frame,
            object_role="slide_in_crate_bottom",
            label=label,
            params=params,
        )
        raw_dx = cx - float(bot_pose.position.x)
        raw_dy = cy - float(bot_pose.position.y)
    except Exception as exc:  # noqa: BLE001
        log_warn(f"[{label}] closed-loop target alignment unavailable, using nominal offset: {exc}")
        return None

    ux, uy = _lr_unit_xy_left_from_right(left_current, right_current)
    sign = 1.0 if arm == "left" else -1.0
    in_x, in_y = -sign * ux, -sign * uy
    orth_x, orth_y = -in_y, in_x
    slide_s = abs(float(nominal_offset))
    push_bias = float(params.get("slide_in_push_bias_m", 0.005) or 0.0)
    in_dist_raw = raw_dx * in_x + raw_dy * in_y
    in_dist = max(0.5 * slide_s, min(slide_s + 0.045, in_dist_raw + push_bias))
    orth_max = max(0.0, float(params.get("slide_in_orth_trim_max_m", 0.025)))
    orth_dist = max(-orth_max, min(orth_max, raw_dx * orth_x + raw_dy * orth_y))
    push_dx = in_x * in_dist + orth_x * orth_dist
    push_dy = in_y * in_dist + orth_y * orth_dist
    log_detail(
        f"[{label}] closed-loop push: slot={list(slot)} L{layer} nominal={slide_s:.3f}m "
        f"measured_in={in_dist_raw:.3f}m (+bias {push_bias * 1000.0:+.1f}mm -> {in_dist:.3f}m) "
        f"orth={orth_dist * 1000.0:+.1f}mm"
    )
    return {
        "push_xy_delta": (push_dx, push_dy),
        "target_xy": (cx, cy),
        "crate_path": crate_path,
        "crate_key": crate_key,
        "in_axis": (in_x, in_y),
        "orth_axis": (orth_x, orth_y),
        "layer": layer,
    }


def _resolve_closed_loop_push_xy(
    ctx: QueueRuntimeContext,
    params: Mapping[str, Any],
    *,
    left_current: Pose,
    right_current: Pose,
    arm: str,
    nominal_offset: float,
    motion_frame: str,
    label: str,
) -> tuple[float, float] | None:
    info = _resolve_closed_loop_push_context(
        ctx,
        params,
        left_current=left_current,
        right_current=right_current,
        arm=arm,
        nominal_offset=nominal_offset,
        motion_frame=motion_frame,
        label=label,
    )
    return info["push_xy_delta"] if info is not None else None


def skill_slide_in(
    ctx: QueueRuntimeContext, params: Mapping[str, Any],
) -> tuple[list[StageTarget], ExecutionMeta]:
    """推入：箱子已偏出格放稳、内侧手已张开、外侧手仍抓住时，收起内侧手，外侧手抓着把箱子推进槽位。

    基于实时位姿（不依赖物体 prim），阶段名沿用 ``PlaceRel-*``（Stream Judge 兼容）：

    - ``3-InnerClearOpen``：内侧手向外回收 ``slide_in_inner_clear``，外侧手保持抓住；
    - ``4-InnerRetreatOpen``：内侧手按 ``retreat_xyz`` 收起，避免挡住推入；
    - ``push: arm`` 再做 ``5-GraspPushMid`` / ``6-GraspPushEnd``（外侧手保持抓住，推
      ``slide_in_offset``）/ ``6b-SeatLowerClosed``（抓住下放到托盘）/
      ``7-ReleaseOuterOpen`` / ``8-OuterClearOpen`` / ``9-RetreatOuterOpen``；
      ``push: base`` 到内侧手收起为止，推入由底盘平移完成，再接 ``dual_arm.slide_in_finish``。

    params:
        slide_in_arm (str, 必填): 外侧手 ``left`` / ``right``，须与 ``dual_arm.slide_in`` 一致。
        slide_in_offset (float, 必填): 箱子偏出格的距离（米），须与 ``dual_arm.slide_in`` 一致。
        spread_half (float, 必填): 外侧手外张量（米）。
        retreat_xyz (list, 必填): 内侧手 / 外侧手后撤位移 ``[x, y, z]``（米，``motion_frame_id`` 系）。
        slide_in_margin / slide_in_inner_clear / slide_in_bumper_z_drop (float, 必填): 终点余量、内侧手回收量、推板下压量。
        push (str, 默认 ``arm``): ``arm`` | ``base``。
        body_tracking (bool, 默认 true) / motion_frame_id / arm_movel_duration。
    """
    label = "dual_arm.slide_in"
    arm = str(params.get("slide_in_arm") or "").strip().lower()
    if arm not in ("left", "right"):
        raise ValueError(f"{label}: slide_in_arm must be 'left' or 'right', got {params.get('slide_in_arm')!r}")
    offset = _required_float(params, "slide_in_offset", label)
    spread = _required_float(params, "spread_half", label)
    margin = _required_float(params, "slide_in_margin", label)
    inner_clear = _required_float(params, "slide_in_inner_clear", label)
    drop = _required_float(params, "slide_in_bumper_z_drop", label)
    push_lift = float(params.get("slide_in_push_lift_z", 0.0) or 0.0)
    if "retreat_xyz" not in params:
        raise ValueError(f"{label}: missing required param 'retreat_xyz'")
    retreat = param_vec3(params, "retreat_xyz", (0.0, 0.0, 0.0))
    push = str(params.get("push", "arm")).strip().lower()
    if push not in ("arm", "base"):
        raise ValueError(f"{label}: push must be 'arm' or 'base', got {params.get('push')!r}")
    l0, r0, motion_frame = _live_dual_poses(ctx, params, label)
    body_pose, body_frame_id = _body_pose(ctx, params, label)
    _apply_arm_movel_duration(ctx, duration=params.get("arm_movel_duration"), label=label)
    push_ctx = (
        _resolve_closed_loop_push_context(
            ctx,
            params,
            left_current=l0,
            right_current=r0,
            arm=arm,
            nominal_offset=offset,
            motion_frame=motion_frame,
            label=label,
        )
        if push == "arm"
        else None
    )
    push_xy_delta = push_ctx["push_xy_delta"] if push_ctx is not None else None
    raw_end_tol = params.get("push_end_pose_tol_pos")
    push_end_tol = float(raw_end_tol) if raw_end_tol is not None else None

    stages_ref: list[StageTarget] = []

    def _live_trim_before_lower(trim_stage: StageTarget) -> bool:
        """Compensate live single-jaw slip / tilt lag after 6-GraspPushEnd before lowering in 6b."""
        if push_ctx is None:
            return False
        try:
            _refresh_live_base_pose_if_available(ctx)
            bot_now = _pose_in_motion_frame(
                ctx,
                prim_path=_surface_child(push_ctx["crate_path"], "bottom"),
                motion_frame=motion_frame,
                object_role="slide_in_live_trim_bottom",
                label=label,
                params=params,
            )
            l_now, r_now, _ = _live_dual_poses(ctx, params, label)
        except Exception as exc:  # noqa: BLE001
            log_warn(f"[{label}] live trim skipped (pose read failed): {exc}")
            return False
        cx, cy = push_ctx["target_xy"]
        in_x, in_y = push_ctx["in_axis"]
        orth_x, orth_y = push_ctx["orth_axis"]
        rem_dx = float(cx) - float(bot_now.position.x)
        rem_dy = float(cy) - float(bot_now.position.y)
        rem_in = rem_dx * in_x + rem_dy * in_y
        rem_orth = rem_dx * orth_x + rem_dy * orth_y
        cur_outer = l_now if arm == "left" else r_now
        cur_inner = r_now if arm == "left" else l_now
        # First-principles cantilever un-tilt swing: when suspended from the outer groove at height h_pivot
        # above crate/bottom, the crate normal tilts toward +in by angle theta, so lowering rotates bottom
        # forward along +in by h_pivot * dot(n_z, in_axis). Use crate groove height (~height - 0.035m)
        # rather than wrist TCP z (which sits ~0.12m above the groove).
        raw_untilt = params.get("slide_in_live_trim_untilt_m")
        if raw_untilt is not None:
            untilt_comp = float(raw_untilt)
        else:
            bot_q = pose_quat_xyzw(bot_now)
            n_z = rotate_vector_by_quat((0.0, 0.0, 1.0), bot_q)
            crate_h = object_dimension(getattr(ctx, "objects", None), push_ctx.get("crate_key"), "height")
            if crate_h is not None and crate_h > 0.05:
                h_pivot = max(0.05, float(crate_h) - 0.035)
            else:
                h_pivot = max(0.0, min(0.32, float(cur_outer.position.z) - float(bot_now.position.z) - 0.12))
            untilt_comp = max(0.0, (n_z[0] * in_x + n_z[1] * in_y) * h_pivot)
        adj_in = max(-0.008, min(0.024, rem_in - untilt_comp))
        adj_orth = max(-0.012, min(0.012, rem_orth))
        if math.hypot(adj_in, adj_orth) < float(params.get("slide_in_live_trim_deadband_m", 0.003)):
            log_detail(
                f"[{label}] live trim skip: rem_in={rem_in * 1000.0:+.1f}mm "
                f"untilt={untilt_comp * 1000.0:.1f}mm "
                f"(adj_in={adj_in * 1000.0:+.1f}mm orth={adj_orth * 1000.0:+.1f}mm)"
            )
            return False
        sx = in_x * adj_in + orth_x * adj_orth
        sy = in_y * adj_in + orth_y * adj_orth
        new_x = float(cur_outer.position.x) + sx
        new_y = float(cur_outer.position.y) + sy
        trim_target = trim_stage.left if arm == "left" else trim_stage.right
        if trim_target is None:
            return False
        # Hold the retracted inner arm at its current live pose so arrival checks only wait on the pushing arm.
        inner_target = trim_stage.right if arm == "left" else trim_stage.left
        if inner_target is not None:
            inner_target.pose = clone_pose(cur_inner)
        ref_x = float(trim_target.pose.position.x)
        ref_y = float(trim_target.pose.position.y)
        delta_from_plan_x = new_x - ref_x
        delta_from_plan_y = new_y - ref_y
        trim_target.pose.position.x = new_x
        trim_target.pose.position.y = new_y
        # Keep downstream 6b/7/8/9 stages aligned with the trimmed outer-arm XY.
        seen_trim = False
        for st in stages_ref:
            if st is trim_stage:
                seen_trim = True
                continue
            if not seen_trim:
                continue
            ot = st.left if arm == "left" else st.right
            if ot is not None:
                ot.pose.position.x += delta_from_plan_x
                ot.pose.position.y += delta_from_plan_y
        log_sub(
            f"slide_in live-trim: rem_in={rem_in * 1000.0:+.1f}mm untilt={untilt_comp * 1000.0:.1f}mm -> "
            f"adj=({adj_in * 1000.0:+.1f}, {adj_orth * 1000.0:+.1f})mm"
        )
        return True

    stages = build_bimanual_slide_in_sequence(
        left_current=l0,
        right_current=r0,
        slide_in_arm=arm,
        slide_in_offset=offset,
        spread_half=spread,
        retreat_xyz=retreat,
        gripper_open=float(ctx.gripper_open),
        gripper_closed=float(ctx.gripper_closed),
        slide_in_margin=margin,
        slide_in_inner_clear=inner_clear,
        slide_in_bumper_z_drop=drop,
        slide_in_push_lift_z=push_lift,
        push_xy_delta=push_xy_delta,
        push_end_pose_tol_pos=push_end_tol,
        live_trim_fn=_live_trim_before_lower if push_ctx is not None else None,
        push=push,
        output_frame_id=motion_frame,
        body_pose=body_pose,
        body_frame_id=body_frame_id,
    )
    stages_ref.extend(stages)
    travel = math.hypot(*push_xy_delta) if push_xy_delta is not None else abs(offset)
    mode_tag = "closed-loop" if push_xy_delta is not None else "nominal"
    log_sub(
        f"slide_in: arm={arm} push={push} ({mode_tag}) offset={offset:.3f} grasp travel={travel:.3f}m ({motion_frame})"
    )
    return stages, ExecutionMeta(
        send_mode=_dual_mode(ctx),
        frame_id=motion_frame,
        warn_prefix=f"TaskQ {label} timeout",
    )


def skill_slide_in_finish(
    ctx: QueueRuntimeContext, params: Mapping[str, Any],
) -> tuple[list[StageTarget], ExecutionMeta]:
    """推入完成后的收尾：外侧手松爪、外退，再收手。

    接在 ``dual_arm.slide_in``（``push: base``）和底盘平移推入之后。此时外侧手仍抓住箱子。
    基于实时位姿：外侧手边张开边沿 motion 系横向（左手 +Y、右手 -Y；须用
    ``base_footprint`` 之类 +Y 朝左的系）外退 ``clear_dist``，离开沟槽后再
    再按 ``retreat_xyz`` 后撤并上抬 ``bumper_z_rise``；对侧手原地不动。

    params:
        slide_in_arm (str, 必填): ``left`` / ``right``，须与 ``dual_arm.slide_in`` 一致。
        clear_dist (float, 必填): 推板手向外退开量（米）。
        retreat_xyz (list, 必填): 后撤位移 ``[x, y, z]``（米，``motion_frame_id`` 系）。
        bumper_z_rise (float, 必填): 张爪后额外上抬量（米），与 ``slide_in_bumper_z_drop`` 对应。
        body_tracking (bool, 默认 true) / motion_frame_id / arm_movel_duration。
    """
    label = "dual_arm.slide_in_finish"
    arm = str(params.get("slide_in_arm") or "").strip().lower()
    if arm not in ("left", "right"):
        raise ValueError(f"{label}: slide_in_arm must be 'left' or 'right', got {params.get('slide_in_arm')!r}")
    clear = _required_float(params, "clear_dist", label)
    rise = _required_float(params, "bumper_z_rise", label)
    if "retreat_xyz" not in params:
        raise ValueError(f"{label}: missing required param 'retreat_xyz'")
    rx, ry, rz = param_vec3(params, "retreat_xyz", (0.0, 0.0, 0.0))
    l0, r0, motion_frame = _live_dual_poses(ctx, params, label)
    body_pose, body_frame_id = _body_pose(ctx, params, label)
    _apply_arm_movel_duration(ctx, duration=params.get("arm_movel_duration"), label=label)

    gripper_open = float(ctx.gripper_open)
    gripper_closed = float(ctx.gripper_closed)
    # 外退方向取 motion 系的横向轴 ±Y（base_footprint 下 +Y = 机器人左）。内侧手此时已后撤，
    # 实时“右→左”连线不再平行于 Y，不能像 place_on_pallet 内置序列那样用它定方向。
    sign = 1.0 if arm == "left" else -1.0
    out_x, out_y = 0.0, sign
    outer0, inner0 = (l0, r0) if arm == "left" else (r0, l0)
    outer_clear = _pose_translate_copy(outer0, out_x * clear, out_y * clear, 0.0)
    outer_retreat = _pose_translate_copy(outer_clear, rx, ry, rz + rise)

    def pair(outer: Pose, outer_grip: float) -> tuple[ArmTarget, ArmTarget]:
        o = ArmTarget(pose=outer, gripper=outer_grip)
        i = ArmTarget(pose=clone_pose(inner0), gripper=gripper_open)
        return (o, i) if arm == "left" else (i, o)

    def stage(name: str, outer: Pose, outer_grip: float, *, settle: bool = False) -> StageTarget:
        left_t, right_t = pair(outer, outer_grip)
        return StageTarget(
            name=name,
            left=left_t,
            right=right_t,
            frame_id=motion_frame,
            skip_gripper_command=not settle,
            wait_gripper_settle=settle,
            wait_gripper_open_min=0.98 if settle and outer_grip >= 0.5 else None,
            hold_current_pose=settle,
            skip_arrival_check=settle,
            body_pose=body_pose,
            body_frame_id=body_frame_id,
        )

    stages = [
        # 沟槽里原地张开会把箱子顶开；松爪和外退同时做。
        stage("PlaceRel-7-ReleaseOuterOpen", outer_clear, gripper_open, settle=True),
        stage("PlaceRel-8-OuterClearOpen", outer_clear, gripper_open),
        stage("PlaceRel-9-RetreatOuterOpen", outer_retreat, gripper_open, settle=True),
    ]
    log_sub(
        f"slide_in_finish: arm={arm} clear={clear:.3f} retreat={fmt_xyz((rx, ry, rz + rise))} ({motion_frame})"
    )
    return stages, ExecutionMeta(
        send_mode=_dual_mode(ctx),
        frame_id=motion_frame,
        warn_prefix=f"TaskQ {label} timeout",
    )


def skill_slide_pushin(ctx: QueueRuntimeContext, params: Mapping[str, Any]) -> tuple[list[StageTarget], ExecutionMeta]:
    """Push a placed crate into its pallet slot using a straight arm motion.

    The base remains stationary. This combines the existing slide preparation,
    arm push, and arm retreat/open sequence in one registered skill.
    """
    args = dict(params)
    requested = str(args.pop("push", "arm")).strip().lower()
    if requested != "arm":
        raise ValueError("dual_arm.slide_pushin always uses a straight arm push with the base locked")
    return skill_slide_in(ctx, {**args, "push": "arm"})


register_skill("dual_arm.slide_pushin", skill_slide_pushin)


register_skill("dual_arm.slide_in", skill_slide_in)
register_skill("dual_arm.slide_in_finish", skill_slide_in_finish)
