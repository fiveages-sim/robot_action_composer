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

from robot_action_composer.motion_generation.sequence.cartesian_stages import (  # pyright: ignore[reportMissingImports]
    ArmTarget,
    StageTarget,
    _pose_translate_copy,
    build_bimanual_slide_in_sequence,
)
from robot_action_composer.task_runtime.context import QueueRuntimeContext
from robot_action_composer.task_runtime.ee_motion_frame import (
    bimanual_pose_source_frame,
    bimanual_poses_in_motion_frame,
    clone_pose,
    param_vec3,
)
from robot_action_composer.task_runtime.log_utils import fmt_xyz, log_sub
from robot_action_composer.task_runtime.registry import register_skill
from robot_action_composer.task_runtime.skills.dual_arm import (
    _apply_arm_movel_duration,
    _dual_mode,
    _hold_body_tracking_pose,
)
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
    if "retreat_xyz" not in params:
        raise ValueError(f"{label}: missing required param 'retreat_xyz'")
    retreat = param_vec3(params, "retreat_xyz", (0.0, 0.0, 0.0))
    push = str(params.get("push", "arm")).strip().lower()
    if push not in ("arm", "base"):
        raise ValueError(f"{label}: push must be 'arm' or 'base', got {params.get('push')!r}")
    l0, r0, motion_frame = _live_dual_poses(ctx, params, label)
    body_pose, body_frame_id = _body_pose(ctx, params, label)
    _apply_arm_movel_duration(ctx, duration=params.get("arm_movel_duration"), label=label)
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
        push=push,
        output_frame_id=motion_frame,
        body_pose=body_pose,
        body_frame_id=body_frame_id,
    )
    travel = abs(offset)
    log_sub(
        f"slide_in: arm={arm} push={push} offset={offset:.3f} grasp travel={travel:.3f}m ({motion_frame})"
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
