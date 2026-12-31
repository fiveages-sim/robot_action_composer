"""Cartesian stage sequences and execution on :class:`ROS2RobotInterface`.

本模块位于 :mod:`robot_action_composer.motion_generation.sequence`；同级的
:mod:`robot_action_composer.motion_generation.tasks` 中的模块在其上组合具体任务序列。

Pose-native builders for common motion sequences (pick, place, handover, carry)
and a configurable executor for unstamped / stamped / dual-arm stamped targets.
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable

from geometry_msgs.msg import Pose

from ros2_robot_interface.utils.quat_pose import (  # pyright: ignore[reportMissingImports]
    euler_rpy_to_quat_xyzw,
    quat_multiply,
    quat_normalize,
    rotate_vector_by_quat,
)

if TYPE_CHECKING:
    from ros2_robot_interface.ros_interface import ROS2RobotInterface

logger = logging.getLogger(__name__)

DirectionVec = tuple[float, float, float]

PICK_STAGE_SUFFIXES: tuple[str, ...] = ("Approach", "CloseIn", "Grasp", "Lift", "Retreat")
PLACE_STAGE_SUFFIXES: tuple[str, ...] = ("Place", "Release", "PostReleaseRetreat")
HANDOVER_STAGE_SUFFIXES: tuple[str, ...] = ("SyncMove", "ReceiverGrasp", "SourceRelease")
CARRY_STAGE_SUFFIXES: tuple[str, ...] = (
    "Approach",
    "Forward",
    "CloseIn",
    "PregraspLift",
    "Grasp",
    "Lift",
    "Retreat",
)


def _tool_offset_xyz_to_world_lr(
    vec_tool: tuple[float, float, float],
    q_left_xyzw: tuple[float, float, float, float],
    q_right_xyzw: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """将工具系位移分别用左、右抓取四元数旋转到 ``output_frame_id`` / motion 系。"""
    return (
        rotate_vector_by_quat(vec_tool, q_left_xyzw),
        rotate_vector_by_quat(vec_tool, q_right_xyzw),
    )


def _pose_xyz_orientation(
    x: float,
    y: float,
    z: float,
    q_xyzw: tuple[float, float, float, float],
) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = x, y, z
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = q_xyzw[0], q_xyzw[1], q_xyzw[2], q_xyzw[3]
    return p


def _object_orientation_xyzw(p: Pose) -> tuple[float, float, float, float]:
    """从物体 :class:`Pose` 读取姿态四元数 xyzw（与 ``object_position`` 所用坐标系一致，一般为 TF 后的 motion 系）。"""
    return quat_normalize(
        (
            float(p.orientation.x),
            float(p.orientation.y),
            float(p.orientation.z),
            float(p.orientation.w),
        ),
    )


def _bimanual_carry_lr_xyz_triple_from_object_body(
    object_position: Pose,
    object_position_offset: tuple[float, float, float],
    object_dual_arm_half_span_y: float,
    arm_merge_distance_y: float,
    vertical_approach_clearance_z: float | None,
    carry_prepare_offset: tuple[float, float, float] | None,
    *,
    object_span_frame: str = "motion",
    object_span_axis: str = "y",
    carry_left_orientation: tuple[float, float, float, float],
    carry_right_orientation: tuple[float, float, float, float],
) -> tuple[
    tuple[tuple[float, float, float], tuple[float, float, float]],
    tuple[tuple[float, float, float], tuple[float, float, float]],
    tuple[tuple[float, float, float], tuple[float, float, float]],
]:
    """抓取几何：中线用物体姿态，``y`` 横向插入；``x`` 顶部竖直下抓。

    - 名义抓取中线相对物体原点：物体系 ``(object_position_offset[0], 0, object_position_offset[2])``，经 ``R(q)`` 映到输出系后加到物体原点位置。
    - ``object_span_axis='y'``：历史横抓方案。左右半宽和 Forward 余量沿 span 轴展开，然后 CloseIn 横向夹入。
    - ``object_span_axis='x'``：顶部下抓方案。左右半宽沿 X 展开，Forward 位姿在 CloseIn 正上方
      ``vertical_approach_clearance_z``，然后 CloseIn 竖直向下。
    - ``carry_prepare_offset``：与各臂 **末端工具系** 下的平移（与 ``ee_lift_offset`` 在 ``tool`` 帧语义一致），
      同一 ``(dx,dy,dz)`` 分别经 ``carry_left_orientation`` / ``carry_right_orientation`` 旋到输出系后加到 Forward 远点。
    """
    q = _object_orientation_xyzw(object_position)
    cx = float(object_position.position.x)
    cy = float(object_position.position.y)
    cz = float(object_position.position.z)
    ocx, ocy, ocz = float(object_position_offset[0]), float(object_position_offset[1]), float(object_position_offset[2])
    half = float(object_dual_arm_half_span_y) + ocy
    clear = float(arm_merge_distance_y)

    d_mid = rotate_vector_by_quat((ocx, 0.0, ocz), q)
    p_mid = (cx + d_mid[0], cy + d_mid[1], cz + d_mid[2])

    axis_raw = str(object_span_axis or "y").strip().lower()
    sign = -1.0 if axis_raw.startswith("-") else 1.0
    axis = axis_raw.lstrip("+-")
    if axis in ("x", "forward", "front_back", "front-back", "longitudinal", "top_down", "top-down", "down"):
        span_axis = "x"
        axis_unit = (sign, 0.0, 0.0)
    elif axis in ("y", "side", "sideways", "left_right", "left-right", "lateral"):
        span_axis = "y"
        axis_unit = (0.0, sign, 0.0)
    elif axis in ("z", "up", "vertical"):
        span_axis = "z"
        axis_unit = (0.0, 0.0, sign)
    else:
        raise ValueError(f"unsupported object_span_axis {object_span_axis!r}; expected 'x', 'y', or 'z'")

    span_frame = str(object_span_frame or "motion").strip().lower()
    if span_frame in ("", "motion", "base", "world"):
        d_half = (axis_unit[0] * half, axis_unit[1] * half, axis_unit[2] * half)
        d_clear = (axis_unit[0] * clear, axis_unit[1] * clear, axis_unit[2] * clear)
    elif span_frame in ("object", "object_body", "body", "local"):
        d_half = rotate_vector_by_quat((axis_unit[0] * half, axis_unit[1] * half, axis_unit[2] * half), q)
        d_clear = rotate_vector_by_quat((axis_unit[0] * clear, axis_unit[1] * clear, axis_unit[2] * clear), q)
    else:
        raise ValueError(f"unsupported object_span_frame {object_span_frame!r}; expected 'motion' or 'object'")

    pl_close = (p_mid[0] + d_half[0], p_mid[1] + d_half[1], p_mid[2] + d_half[2])
    pr_close = (p_mid[0] - d_half[0], p_mid[1] - d_half[1], p_mid[2] - d_half[2])
    if span_axis == "x":
        z_clear = float(vertical_approach_clearance_z) if vertical_approach_clearance_z is not None else clear
        pl_fwd = (pl_close[0], pl_close[1], pl_close[2] + z_clear)
        pr_fwd = (pr_close[0], pr_close[1], pr_close[2] + z_clear)
    else:
        pl_fwd = (
            p_mid[0] + d_half[0] + d_clear[0],
            p_mid[1] + d_half[1] + d_clear[1],
            p_mid[2] + d_half[2] + d_clear[2],
        )
        pr_fwd = (
            p_mid[0] - d_half[0] - d_clear[0],
            p_mid[1] - d_half[1] - d_clear[1],
            p_mid[2] - d_half[2] - d_clear[2],
        )

    if carry_prepare_offset_is_active(carry_prepare_offset):
        ox = float(carry_prepare_offset[0])
        oy = float(carry_prepare_offset[1])
        oz = float(carry_prepare_offset[2])
        vec = (ox, oy, oz)
        d_l = rotate_vector_by_quat(vec, carry_left_orientation)
        d_r = rotate_vector_by_quat(vec, carry_right_orientation)
        pl_app = (pl_fwd[0] + d_l[0], pl_fwd[1] + d_l[1], pl_fwd[2] + d_l[2])
        pr_app = (pr_fwd[0] + d_r[0], pr_fwd[1] + d_r[1], pr_fwd[2] + d_r[2])
    else:
        pl_app, pr_app = pl_fwd, pr_fwd

    return (pl_close, pr_close), (pl_fwd, pr_fwd), (pl_app, pr_app)


def _lr_poses_from_xyz_pair(
    pl: tuple[float, float, float],
    pr: tuple[float, float, float],
    carry_left_orientation: tuple[float, float, float, float],
    carry_right_orientation: tuple[float, float, float, float],
) -> tuple[Pose, Pose]:
    return (
        _pose_xyz_orientation(pl[0], pl[1], pl[2], carry_left_orientation),
        _pose_xyz_orientation(pr[0], pr[1], pr[2], carry_right_orientation),
    )


def carry_prepare_offset_is_active(carry_prepare_offset: tuple[float, float, float] | None) -> bool:
    """为真时生成独立「远」预接近段；``None`` 或三轴全为 0 时与 Forward 位姿重合，由序列中省略该段。"""
    if carry_prepare_offset is None:
        return False
    return any(abs(float(x)) > 1e-12 for x in carry_prepare_offset)
# 与 :func:`build_bimanual_carry_sequence` 互逆：持箱到位 → 下降 → 张开 → Y 向张开 → 后撤
BIMANUAL_PLACE_SUFFIXES: tuple[str, ...] = (
    "AdvanceToLift",
    "LowerToCloseIn",
    "Release",
    "PostReleaseLower",
    "SpreadY",
    "RetreatOpen",
)
# 相对当前末端：平移(持箱) → 松爪 → 沿左右连线外张 → 后撤（与货架 prim 无关）
PLACE_RELATIVE_SUFFIXES: tuple[str, ...] = (
    "TranslateClosed",
    "ReleaseOpen",
    "PostReleaseLower",
    "SpreadOpen",
    "RetreatOpen",
)

_AXIS_LABEL_TO_UNIT_VEC: dict[str, DirectionVec] = {
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
    # Backward-compatible aliases.
    "top": (0.0, 0.0, 1.0),
    "front": (-1.0, 0.0, 0.0),
    "back": (1.0, 0.0, 0.0),
    "left": (0.0, 1.0, 0.0),
    "right": (0.0, -1.0, 0.0),
}


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class ArmSide(Enum):
    LEFT = "left"
    RIGHT = "right"


class SendMode(Enum):
    """Which ROS2 transport to use when publishing arm targets."""
    UNSTAMPED = "unstamped"
    STAMPED = "stamped"
    DUAL_ARM_STAMPED = "dual_stamped"


class GripperMode(Enum):
    """Which gripper command interface to use."""
    JOINT_POSITION = "joint_position"
    TARGET_COMMAND = "target_command"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ArmTarget:
    """Arm-agnostic target: a Pose plus a gripper value."""
    pose: Pose
    gripper: float
    skip_gripper_command: bool = False


@dataclass(frozen=True)
class ArmStage:
    """单臂侧一段（尚未绑定 left/right）：名称 + 目标 + 是否在发送后等待夹爪稳定。"""

    name: str
    target: ArmTarget
    wait_gripper_settle: bool = False
    skip_arrival_check: bool = False
    skip_gripper_command: bool = False
    #: 为 True 时不沿用本段预先算好的位姿，改为发送当前反馈位姿（只闭夹爪、不再往前顶）。
    hold_current_pose: bool = False
    #: 可选单段 movel_duration 覆盖（秒），由 assign_to_arm 透传至 StageTarget。
    movel_duration: float | None = None
    #: 与 wait_gripper_settle=True 联用：轮询实时夹爪开度直到达到该比例即提前结束等待。
    wait_gripper_open_min: float | None = None


@dataclass
class StageTarget:
    """A single execution stage with optional left/right arm targets."""

    name: str
    left: ArmTarget | None = None
    right: ArmTarget | None = None
    frame_id: str | None = None
    #: 为 True 时，在发臂目标与夹爪指令后额外 ``sleep(gripper_action_wait)``（替代按名字子串猜测）。
    wait_gripper_settle: bool = False
    #: 为 True 时跳过本段夹爪命令下发（仅发送左右臂 pose）。
    skip_gripper_command: bool = False
    #: 为 True 时跳过 ``wait_until_arrive`` 位姿到位检查，仅靠 ``wait_gripper_settle`` 的固定等待。
    #: 用于 Grasp 阶段：夹爪夹到物体后接触力会把 TCP 顶离目标，基于位姿的到位判断会持续超时。
    skip_arrival_check: bool = False
    #: 为 True 时用当前末端反馈位姿覆盖本段目标，避免闭爪时把靠近目标再发一遍。
    hold_current_pose: bool = False
    #: 与 hold_current_pose=True 联用：从当前左右反馈位姿沿「右→左」XY 单位向量各偏移该距离（米，正=外张、负=内收，Z 不变）。
    hold_current_pose_spread_half: float = 0.0
    #: 为 True（且 hold_current_pose=False）时，保留计划 XY 与姿态，仅将目标 Z 锁定为当前末端实时反馈 Z，避免外张退爪下压。
    hold_current_z: bool = False
    #: 与 hold_current_pose=True 联用：在当前左右末端反馈位姿 Z 基础上叠 加该偏移（米，如 -0.024 垂直退出提手凹槽）。
    hold_current_pose_dz: float = 0.0
    #: 与 wait_gripper_settle=True 联用：轮询实时夹爪开度直到达到该比例（如 0.98）即提前结束等待；未达则等到 gripper_action_wait。
    wait_gripper_open_min: float | None = None
    #: 若给出，且本段所有待张开夹爪实时开度均已 >= 该阈值，则直接跳过本段（避免已完全张开后继续微晃）。
    skip_if_grippers_open_min: float | None = None
    #: 与双臂一起发给 ``/dual_target/stamped`` 的身体位姿。给出后接口切到 ``BODY_TRACKING``。
    body_pose: Any | None = None
    body_frame_id: str | None = None
    movel_duration: float | None = None
    #: 可选单段位置到位容差覆盖（米），为空时沿用 execute_stage_sequence 的 pose_tol_pos。
    pose_tol_pos: float | None = None
    #: 可选单段笛卡尔连续轨迹拐角混合比例（[0, 1]），用于 CartesianTrajectory 合并段。
    blend_ratio: float | None = None
    #: 可选单段夹爪等待超时覆盖（秒），为空时沿用 execute_stage_sequence 的 gripper_action_wait。
    wait_gripper_timeout: float | None = None
    #: 为 True 时禁止与相邻段合并进同一条 CartesianTrajectory（如落箱垂直下插前要求先水平收敛）。
    no_trajectory_merge: bool = False
    #: 可选段前实时回调：在执行本段前调用，可原地微调本段/后续段目标；返回 False 时跳过本段（0s）。
    pre_execute_fn: Callable[[StageTarget], bool] | None = None

    def to_action_dict(
        self,
        left_ee_prefix: str = "left_ee",
        left_gripper_key: str = "left_gripper.pos",
        right_ee_prefix: str = "right_ee",
        right_gripper_key: str = "right_gripper.pos",
    ) -> dict[str, float]:
        """Flatten to a ``{key: float}`` dict (for recording / LeRobot compatibility)."""
        d: dict[str, float] = {}
        if self.left:
            d.update(_arm_target_to_flat_dict(self.left, left_ee_prefix, left_gripper_key))
        if self.right:
            d.update(_arm_target_to_flat_dict(self.right, right_ee_prefix, right_gripper_key))
        return d


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _arm_target_to_flat_dict(
    target: ArmTarget, ee_prefix: str, gripper_key: str,
) -> dict[str, float]:
    return {
        f"{ee_prefix}.pos.x": target.pose.position.x,
        f"{ee_prefix}.pos.y": target.pose.position.y,
        f"{ee_prefix}.pos.z": target.pose.position.z,
        f"{ee_prefix}.quat.x": target.pose.orientation.x,
        f"{ee_prefix}.quat.y": target.pose.orientation.y,
        f"{ee_prefix}.quat.z": target.pose.orientation.z,
        f"{ee_prefix}.quat.w": target.pose.orientation.w,
        gripper_key: target.gripper,
    }


def _stage_name(prefix: str, index: int, suffix: str) -> str:
    return f"{prefix}-{index}-{suffix}"


def _stages_with_output_frame_id(
    stages: list[StageTarget],
    output_frame_id: str | None,
) -> list[StageTarget]:
    """为 stamped 发送写入每段 ``frame_id``，与 ``execute_stage_sequence`` 中 ``effective_frame_id`` 一致。"""
    if output_frame_id is None:
        return stages
    fid = str(output_frame_id).strip()
    if not fid:
        return stages
    return [replace(s, frame_id=fid) for s in stages]


def _resolve_axis_direction_unit_vec(
    *,
    axis_label: str,
    explicit_direction_vector: DirectionVec | None,
) -> DirectionVec:
    if explicit_direction_vector is not None:
        vx, vy, vz = (
            float(explicit_direction_vector[0]),
            float(explicit_direction_vector[1]),
            float(explicit_direction_vector[2]),
        )
    else:
        key = axis_label.lower()
        if key not in _AXIS_LABEL_TO_UNIT_VEC:
            raise ValueError(
                f"Unsupported axis label: {axis_label}. "
                f"Expected one of: {', '.join(sorted(_AXIS_LABEL_TO_UNIT_VEC))}"
            )
        vx, vy, vz = _AXIS_LABEL_TO_UNIT_VEC[key]

    norm = math.sqrt(vx * vx + vy * vy + vz * vz)
    if norm < 1e-8:
        raise ValueError("explicit_direction_vector norm is too small")
    return (vx / norm, vy / norm, vz / norm)


def _make_pose_from_target(
    target_pose: Pose,
    *,
    offset: float,
    direction_vec: DirectionVec,
    orientation: tuple[float, float, float, float],
) -> Pose:
    pose = Pose()
    dx, dy, dz = direction_vec
    pose.position.x = target_pose.position.x + dx * offset
    pose.position.y = target_pose.position.y + dy * offset
    pose.position.z = target_pose.position.z + dz * offset
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = orientation
    return pose


def _make_pose(
    position: tuple[float, float, float],
    orientation: tuple[float, float, float, float],
) -> Pose:
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = position
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = orientation
    return pose


_PLACE_POSE_POS_EPS_SQ = 1e-10


def _poses_same_position(a: Pose, b: Pose, *, eps_sq: float = _PLACE_POSE_POS_EPS_SQ) -> bool:
    dx = float(a.position.x - b.position.x)
    dy = float(a.position.y - b.position.y)
    dz = float(a.position.z - b.position.z)
    return (dx * dx + dy * dy + dz * dz) <= eps_sq


# ---------------------------------------------------------------------------
# Sequence builders (arm-agnostic → list[ArmStage])
# ---------------------------------------------------------------------------

def build_single_arm_pick_sequence(
    *,
    target_pose: Pose,
    ee_base_orientation: tuple[float, float, float, float],
    prepare_offset: tuple[float, float, float] | None = None,
    pick_clearance: float = 0.01,
    object_position_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    retreat_offset: tuple[float, float, float] | None = None,
    retreat_xyz: tuple[float, float, float] | None = None,
    retreat_open_gripper: bool = False,
    gripper_open: float,
    gripper_closed: float,
    stage_prefix: str = "Pickup",
    hold_current_pose_on_grasp: bool = True,
    close_gripper: bool = True,
    skip_gripper_command: bool = False,
) -> list[ArmStage]:
    """Build pick stages: Approach (optional) → CloseIn → Grasp → Lift (optional) → Retreat (optional).

    Used by ``single_arm.pick`` and ``dual_arm.parallel_pick`` only. Drawer pull uses
    :func:`robot_action_composer.motion_generation.tasks.drawer.build_single_arm_pull_drawer_sequence`.

    Lift / Retreat (aligned with :func:`build_bimanual_carry_sequence`):

    - ``retreat_offset`` (motion/output frame): **Lift** delta from CloseIn; ``None`` → skip Lift
      (YAML ``ee_lift_offset`` omitted).
    - ``retreat_xyz`` (motion/output frame): **Retreat** delta from the post-lift pose (CloseIn when
      Lift skipped); ``None`` → skip Retreat (YAML ``ee_retreat_offset`` omitted).
    """
    # pick_clearance 采用工具系语义：沿 ee_base_orientation 的局部 +Z 偏移到 close-in。
    cdx, cdy, cdz = rotate_vector_by_quat((0.0, 0.0, pick_clearance), ee_base_orientation)
    close_in_pose = Pose()
    close_in_pose.position.x = target_pose.position.x + cdx
    close_in_pose.position.y = target_pose.position.y + cdy
    close_in_pose.position.z = target_pose.position.z + cdz
    close_in_pose.orientation.x, close_in_pose.orientation.y, close_in_pose.orientation.z, close_in_pose.orientation.w = (
        ee_base_orientation
    )
    close_in_pose.position.x += object_position_offset[0]
    close_in_pose.position.y += object_position_offset[1]
    close_in_pose.position.z += object_position_offset[2]
    has_prepare = (
        prepare_offset is not None
        and any(abs(float(x)) > 1e-12 for x in prepare_offset)
    )
    if has_prepare and prepare_offset is not None:
        pdx, pdy, pdz = rotate_vector_by_quat(prepare_offset, ee_base_orientation)
        approach_pose = Pose()
        approach_pose.position.x = close_in_pose.position.x + pdx
        approach_pose.position.y = close_in_pose.position.y + pdy
        approach_pose.position.z = close_in_pose.position.z + pdz
        approach_pose.orientation = close_in_pose.orientation
    else:
        approach_pose = close_in_pose

    lift_dx, lift_dy, lift_dz = (
        (float(retreat_offset[0]), float(retreat_offset[1]), float(retreat_offset[2]))
        if retreat_offset is not None
        else (0.0, 0.0, 0.0)
    )
    lift_pose = Pose()
    lift_pose.position.x = close_in_pose.position.x + lift_dx
    lift_pose.position.y = close_in_pose.position.y + lift_dy
    lift_pose.position.z = close_in_pose.position.z + lift_dz
    lift_pose.orientation = close_in_pose.orientation
    has_lift = retreat_offset is not None
    retreat_pose: Pose | None
    if retreat_xyz is not None:
        rdx, rdy, rdz = (float(retreat_xyz[0]), float(retreat_xyz[1]), float(retreat_xyz[2]))
        retreat_pose = Pose()
        retreat_pose.position.x = lift_pose.position.x + rdx
        retreat_pose.position.y = lift_pose.position.y + rdy
        retreat_pose.position.z = lift_pose.position.z + rdz
        retreat_pose.orientation = lift_pose.orientation
    else:
        retreat_pose = None
    stages: list[ArmStage] = []
    skip_g = bool(skip_gripper_command)
    i = 1
    if has_prepare:
        stages.append(
            ArmStage(
                _stage_name(stage_prefix, i, PICK_STAGE_SUFFIXES[0]),
                ArmTarget(pose=approach_pose, gripper=gripper_open),
                skip_gripper_command=skip_g,
            )
        )
        i += 1
    stages.append(
        ArmStage(
            _stage_name(stage_prefix, i, PICK_STAGE_SUFFIXES[1]),
            ArmTarget(pose=close_in_pose, gripper=gripper_open),
            skip_gripper_command=skip_g,
        )
    )
    i += 1
    # close_gripper=False keeps the jaws open and skips the in-place grasp stage,
    # so a later block can close both hands together.
    held = gripper_closed if close_gripper else gripper_open
    if close_gripper:
        stages.append(
            ArmStage(
                _stage_name(stage_prefix, i, PICK_STAGE_SUFFIXES[2]),
                ArmTarget(pose=close_in_pose, gripper=gripper_closed),
                wait_gripper_settle=True,
                skip_arrival_check=True,
                hold_current_pose=bool(hold_current_pose_on_grasp),
                skip_gripper_command=skip_g,
            )
        )
    else:
        i -= 1
    if has_lift:
        i += 1
        stages.append(
            ArmStage(
                _stage_name(stage_prefix, i, PICK_STAGE_SUFFIXES[3]),
                ArmTarget(pose=lift_pose, gripper=held),
                skip_gripper_command=skip_g,
            )
        )
    if retreat_pose is not None:
        i += 1
        stages.append(
            ArmStage(
                _stage_name(stage_prefix, i, PICK_STAGE_SUFFIXES[4]),
                ArmTarget(
                    pose=retreat_pose,
                    gripper=gripper_open if (retreat_open_gripper or not close_gripper) else gripper_closed,
                ),
                skip_gripper_command=skip_g,
            )
        )
    return stages


def build_single_arm_place_sequence(
    *,
    place_position: tuple[float, float, float],
    place_orientation: tuple[float, float, float, float],
    ee_retreat_offset: tuple[float, float, float],
    gripper_open: float,
    place_axis: str = "top",
    prepare_offset: tuple[float, float, float] | None = None,
    place_insert_clearance: float = 0.0,
    stage_prefix: str = "Place",
    start_index: int = 1,
) -> list[ArmStage]:
    """Build place stages from a target pose, mirroring pick ``prepare → close-in`` semantics.

    The place *target* is ``place_position`` / ``place_orientation`` (object or slot frame).
    For consistency with single-arm pick, place offsets are interpreted in **tool frame**
    and resolved by ``place_axis``:

    - ``place_insert_clearance``: offset along local place axis from the nominal place target.
    - ``prepare_offset``: tool-frame vector offset from insert pose (same semantics as pick
      ``prepare_offset``), rotated by ``place_orientation``.
    - ``ee_retreat_offset``: local tool-frame vector after release, rotated by
      ``place_orientation`` before being applied.

    When approach and insert poses coincide (e.g. both clearances ``0``), the explicit approach
    stage is omitted (3 stages: Place / Release / PostReleaseRetreat).
    """
    local_axis = _resolve_axis_direction_unit_vec(
        axis_label=place_axis,
        explicit_direction_vector=None,
    )
    target_pose = _make_pose(place_position, place_orientation)
    local_insert = (
        local_axis[0] * float(place_insert_clearance),
        local_axis[1] * float(place_insert_clearance),
        local_axis[2] * float(place_insert_clearance),
    )
    idx, idy, idz = rotate_vector_by_quat(local_insert, place_orientation)
    final_pose = _make_pose(
        (
            float(target_pose.position.x) + idx,
            float(target_pose.position.y) + idy,
            float(target_pose.position.z) + idz,
        ),
        place_orientation,
    )
    has_prepare = prepare_offset is not None and any(abs(float(x)) > 1e-12 for x in prepare_offset)
    if has_prepare and prepare_offset is not None:
        adx, ady, adz = rotate_vector_by_quat(prepare_offset, place_orientation)
        approach_pose = _make_pose(
            (
                float(final_pose.position.x) + adx,
                float(final_pose.position.y) + ady,
                float(final_pose.position.z) + adz,
            ),
            place_orientation,
        )
    else:
        approach_pose = final_pose
    ox, oy, oz = rotate_vector_by_quat(ee_retreat_offset, place_orientation)
    retract_pose = _make_pose(
        (
            float(final_pose.position.x) + ox,
            float(final_pose.position.y) + oy,
            float(final_pose.position.z) + oz,
        ),
        place_orientation,
    )

    need_approach = has_prepare and (not _poses_same_position(approach_pose, final_pose))
    idx = start_index
    stages: list[ArmStage] = []

    if need_approach:
        stages.append(
            ArmStage(
                _stage_name(stage_prefix, idx, "Approach"),
                ArmTarget(pose=approach_pose, gripper=0.0),
                skip_gripper_command=True,
            ),
        )
        idx += 1

    stages.append(
        ArmStage(
            _stage_name(stage_prefix, idx, PLACE_STAGE_SUFFIXES[0]),
            ArmTarget(pose=final_pose, gripper=0.0),
            skip_gripper_command=True,
        ),
    )
    idx += 1
    stages.append(
        ArmStage(
            _stage_name(stage_prefix, idx, PLACE_STAGE_SUFFIXES[1]),
            ArmTarget(pose=final_pose, gripper=gripper_open),
            wait_gripper_settle=True,
        ),
    )
    idx += 1
    stages.append(
        ArmStage(
            _stage_name(stage_prefix, idx, PLACE_STAGE_SUFFIXES[2]),
            ArmTarget(pose=retract_pose, gripper=gripper_open),
        ),
    )
    return stages


def build_single_arm_return_home_sequence(
    *,
    home_pose: Pose,
    gripper: float,
    stage_name: str = "Return-1-ReturnHome",
    skip_gripper_command: bool = False,
) -> list[ArmStage]:
    return [
        ArmStage(
            stage_name,
            ArmTarget(pose=home_pose, gripper=gripper),
            skip_gripper_command=skip_gripper_command,
        )
    ]


def build_single_arm_slide_in_sequence(
    *,
    arm_side: ArmSide,
    current_pose: Pose,
    push_delta_xyz: tuple[float, float, float],
    spread_half: float,
    retreat_xyz: tuple[float, float, float],
    gripper_open: float,
    gripper_closed: float,
    release_unclamp_half: float = 0.0,
    release_drop_z: float = 0.0,
    push_movel_duration: float | None = None,
    release_movel_duration: float | None = None,
    stage_prefix: str = "SlideIn",
    output_frame_id: str | None = None,
) -> list[StageTarget]:
    """Single-arm slide-in sequence while holding the outer crate handle, then releasing & retreating."""
    dx, dy, dz = (float(push_delta_xyz[0]), float(push_delta_xyz[1]), float(push_delta_xyz[2]))
    out_y = 1.0 if arm_side == ArmSide.LEFT else -1.0
    p_push = _pose_translate_copy(current_pose, dx, dy, dz)
    clear_dist = abs(float(spread_half))
    p_spread = _pose_translate_copy(p_push, 0.0, out_y * clear_dist, 0.0)
    rx, ry, rz = (float(retreat_xyz[0]), float(retreat_xyz[1]), float(retreat_xyz[2]))
    p_retreat = _pose_translate_copy(p_spread, rx, ry, rz)

    def _arm_stage(
        name: str,
        pose: Pose,
        grip: float,
        *,
        wait_gripper_settle: bool = False,
        skip_gripper_command: bool = False,
        skip_arrival_check: bool = False,
        hold_current_pose: bool = False,
        hold_current_pose_spread_half: float = 0.0,
        hold_current_pose_dz: float = 0.0,
        hold_current_z: bool = False,
        wait_gripper_open_min: float | None = None,
        skip_if_grippers_open_min: float | None = None,
        movel_duration: float | None = None,
    ) -> StageTarget:
        tgt = ArmTarget(
            pose=_clone_pose_msg(pose),
            gripper=grip,
            skip_gripper_command=skip_gripper_command,
        )
        return StageTarget(
            name=name,
            left=tgt if arm_side == ArmSide.LEFT else None,
            right=tgt if arm_side == ArmSide.RIGHT else None,
            wait_gripper_settle=wait_gripper_settle,
            skip_gripper_command=skip_gripper_command,
            skip_arrival_check=skip_arrival_check,
            hold_current_pose=hold_current_pose,
            hold_current_pose_spread_half=hold_current_pose_spread_half,
            hold_current_pose_dz=hold_current_pose_dz,
            hold_current_z=hold_current_z,
            wait_gripper_open_min=wait_gripper_open_min,
            skip_if_grippers_open_min=skip_if_grippers_open_min,
            movel_duration=movel_duration,
        )

    ruh = abs(float(release_unclamp_half))
    stages: list[StageTarget] = [
        _arm_stage(
            f"{stage_prefix}-1-PushSlow",
            p_push,
            gripper_closed,
            skip_gripper_command=True,
            movel_duration=push_movel_duration,
        ),
        _arm_stage(
            f"{stage_prefix}-2-ReleaseOpen",
            p_push,
            gripper_open,
            wait_gripper_settle=True,
            wait_gripper_open_min=0.98,
            hold_current_pose=True,
            hold_current_pose_spread_half=(ruh if ruh >= 1e-12 else 0.0),
            hold_current_pose_dz=(-abs(float(release_drop_z)) if abs(float(release_drop_z)) >= 1e-6 else 0.0),
            skip_arrival_check=True,
            movel_duration=release_movel_duration,
        ),
    ]
    if ruh >= 1e-12:
        spread_step = max(0.004, ruh)
        for suffix, spread_val, dz_val in (
            ("2a-ReleaseUnclamp1", spread_step, 0.0),
            ("2b-ReleaseUnclamp2", spread_step, -0.005),
            ("2c-ReleaseUnclamp3", 0.0, 0.008),
        ):
            stages.append(
                _arm_stage(
                    f"{stage_prefix}-{suffix}",
                    p_push,
                    gripper_open,
                    wait_gripper_settle=True,
                    wait_gripper_open_min=0.98,
                    skip_if_grippers_open_min=0.98,
                    hold_current_pose=True,
                    hold_current_pose_spread_half=spread_val,
                    hold_current_pose_dz=dz_val,
                    skip_arrival_check=True,
                    movel_duration=release_movel_duration,
                )
            )
    if clear_dist >= 1e-12:
        stages.append(
            _arm_stage(
                f"{stage_prefix}-3-SpreadOpen",
                p_spread,
                gripper_open,
                hold_current_z=True,
                movel_duration=release_movel_duration,
            )
        )
    stages.append(
        _arm_stage(
            f"{stage_prefix}-4-RetreatOpen",
            p_retreat,
            gripper_open,
            movel_duration=release_movel_duration,
        )
    )
    return _stages_with_output_frame_id(stages, output_frame_id)


# ---------------------------------------------------------------------------
# Arm assignment / composition (ArmStage → StageTarget)
# ---------------------------------------------------------------------------

def assign_to_arm(
    sequence: list[ArmStage],
    side: ArmSide,
) -> list[StageTarget]:
    """Assign an arm-agnostic sequence to a specific arm side."""
    result: list[StageTarget] = []
    for spec in sequence:
        if side == ArmSide.LEFT:
            result.append(
                StageTarget(
                    name=spec.name,
                    left=spec.target,
                    wait_gripper_settle=spec.wait_gripper_settle,
                    skip_arrival_check=spec.skip_arrival_check,
                    skip_gripper_command=spec.skip_gripper_command,
                    hold_current_pose=spec.hold_current_pose,
                    movel_duration=spec.movel_duration,
                    wait_gripper_open_min=spec.wait_gripper_open_min,
                ),
            )
        else:
            result.append(
                StageTarget(
                    name=spec.name,
                    right=spec.target,
                    wait_gripper_settle=spec.wait_gripper_settle,
                    skip_arrival_check=spec.skip_arrival_check,
                    skip_gripper_command=spec.skip_gripper_command,
                    hold_current_pose=spec.hold_current_pose,
                    movel_duration=spec.movel_duration,
                    wait_gripper_open_min=spec.wait_gripper_open_min,
                ),
            )
    return result


def compose_bimanual_synchronized_sequence(
    left_sequence: list[ArmStage],
    right_sequence: list[ArmStage],
) -> list[StageTarget]:
    """Merge two arm-agnostic sequences into a synchronised bimanual sequence."""
    if len(left_sequence) != len(right_sequence):
        raise ValueError(
            "Left/right sequences must have the same number of stages "
            "for synchronized composition"
        )
    merged: list[StageTarget] = []
    for idx, (left_spec, right_spec) in enumerate(zip(left_sequence, right_sequence), start=1):
        stage_label = f"{idx:02d}-{left_spec.name}|{right_spec.name}"
        merged.append(
            StageTarget(
                name=stage_label,
                left=left_spec.target,
                right=right_spec.target,
                wait_gripper_settle=(
                    left_spec.wait_gripper_settle or right_spec.wait_gripper_settle
                ),
                skip_arrival_check=(
                    left_spec.skip_arrival_check and right_spec.skip_arrival_check
                ),
                skip_gripper_command=(
                    left_spec.skip_gripper_command and right_spec.skip_gripper_command
                ),
                hold_current_pose=(
                    left_spec.hold_current_pose and right_spec.hold_current_pose
                ),
            ),
        )
    return merged


def build_handover_sequence(
    *,
    source_handover_pose: Pose,
    receiver_handover_pose: Pose,
    source_arm: ArmSide,
    gripper_open: float,
    gripper_closed: float,
    stage_prefix: str = "Handover",
) -> list[StageTarget]:
    """Build a bimanual handover sequence (inherently two-armed)."""
    receiver_open = ArmTarget(pose=receiver_handover_pose, gripper=gripper_open)
    receiver_closed = ArmTarget(pose=receiver_handover_pose, gripper=gripper_closed)
    source_closed = ArmTarget(pose=source_handover_pose, gripper=gripper_closed)
    source_open = ArmTarget(pose=source_handover_pose, gripper=gripper_open)

    def _target(
        idx: int,
        suffix: str,
        src: ArmTarget,
        rcv: ArmTarget,
        *,
        wait_gripper_settle: bool = False,
    ) -> StageTarget:
        name = _stage_name(stage_prefix, idx, suffix)
        if source_arm == ArmSide.LEFT:
            return StageTarget(
                name=name,
                left=src,
                right=rcv,
                wait_gripper_settle=wait_gripper_settle,
            )
        return StageTarget(
            name=name,
            left=rcv,
            right=src,
            wait_gripper_settle=wait_gripper_settle,
        )

    return [
        _target(1, HANDOVER_STAGE_SUFFIXES[0], source_closed, receiver_open),
        _target(
            2,
            HANDOVER_STAGE_SUFFIXES[1],
            source_closed,
            receiver_closed,
            wait_gripper_settle=True,
        ),
        _target(
            3,
            HANDOVER_STAGE_SUFFIXES[2],
            source_open,
            receiver_closed,
            wait_gripper_settle=True,
        ),
    ]


def build_bimanual_carry_sequence(
    *,
    object_position: Pose,
    object_dual_arm_half_span_y: float,
    carry_prepare_offset: tuple[float, float, float] | None = None,
    arm_merge_distance_y: float = 0.0,
    vertical_approach_clearance_z: float | None = None,
    object_position_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    object_span_frame: str = "motion",
    object_span_axis: str = "y",
    carry_left_orientation: tuple[float, float, float, float],
    carry_right_orientation: tuple[float, float, float, float],
    ee_pregrasp_lift_offset: tuple[float, float, float] | None = None,
    ee_lift_offset: tuple[float, float, float] | None = None,
    ee_retreat_offset: tuple[float, float, float] | None = None,
    carry_linear_displacement_frame: str = "tool",
    carry_lift_motion_delta: tuple[float, float, float] | None = None,
    carry_retreat_motion_delta: tuple[float, float, float] | None = None,
    gripper_open: float,
    gripper_closed: float,
    stage_prefix: str = "Carry",
    output_frame_id: str | None = None,
) -> list[StageTarget]:
    """Build a bimanual symmetric carry sequence.

    Both arms approach, close in, optionally pregrasp-lift while keeping grippers open,
    grasp, then optional lift / retreat.

    **抓取几何**：``object_position_offset[0]`` / ``object_position_offset[2]`` 与物体系 X/Z 对齐，经 ``R(q)`` 映到输出系后定抓取中线。
    ``object_span_axis='y'`` 沿左右横向展开并横插；``object_span_axis='x'`` 沿 X 分开双手，
    Forward 位姿在 CloseIn 上方 ``vertical_approach_clearance_z``，再竖直下抓。
    ``carry_prepare_offset`` 为末端工具系 ``(dx,dy,dz)``，左右各用 ``carry_*_orientation`` 旋到输出系后加到 Forward 远点。

    ``ee_pregrasp_lift_offset`` / ``ee_lift_offset`` / ``ee_retreat_offset`` 为 ``None``
    （YAML 不写）时**不生成**对应段；
    几何上仍用 ``(0,0,0)`` 合成另一段的终点（例如仅后撤时终点相对抓取点只加 ``ee_retreat_offset``）。

    **Lift/Retreat 位移系**（``carry_linear_displacement_frame``）：``motion`` 时 ``carry_*_xyz`` 为输出系
    轴向分量，左右同加；``tool`` 时为末端工具系，经 ``carry_*_orientation`` 旋到输出系；若传入
    ``carry_lift_motion_delta`` / ``carry_retreat_motion_delta``（已为输出系向量），则优先用于该段。

    ``carry_prepare_offset`` 为 ``None`` 或 ``[0,0,0]`` 时**不生成**第一段 Approach（与 Forward 重合），
    序列以 Forward → CloseIn 起。

    ``output_frame_id``：写入各 :class:`StageTarget` 的 ``frame_id``，供 stamped / dual_stamped
    与位姿数值所用系一致（一般为队列 ``ctx.frame_id``）。
    """
    (pl_close, pr_close), (pl_fwd, pr_fwd), (pl_app, pr_app) = _bimanual_carry_lr_xyz_triple_from_object_body(
        object_position,
        object_position_offset,
        object_dual_arm_half_span_y,
        arm_merge_distance_y,
        vertical_approach_clearance_z,
        carry_prepare_offset,
        object_span_frame=object_span_frame,
        object_span_axis=object_span_axis,
        carry_left_orientation=carry_left_orientation,
        carry_right_orientation=carry_right_orientation,
    )
    has_prepare = carry_prepare_offset_is_active(carry_prepare_offset)
    closein_l, closein_r = _lr_poses_from_xyz_pair(
        pl_close, pr_close, carry_left_orientation, carry_right_orientation,
    )
    forward_l, forward_r = _lr_poses_from_xyz_pair(
        pl_fwd, pr_fwd, carry_left_orientation, carry_right_orientation,
    )
    approach_l, approach_r = _lr_poses_from_xyz_pair(
        pl_app, pr_app, carry_left_orientation, carry_right_orientation,
    )
    # 4-PregraspLift (optional): keep gripper open and move up in tool/motion frame.
    eepx, eepy, eepz = (
        (
            float(ee_pregrasp_lift_offset[0]),
            float(ee_pregrasp_lift_offset[1]),
            float(ee_pregrasp_lift_offset[2]),
        )
        if ee_pregrasp_lift_offset is not None
        else (0.0, 0.0, 0.0)
    )
    # 5-Grasp: close grippers at current close-in/pregrasp-lift pose.
    eff_lx, eff_ly, eff_lz = (
        (float(ee_lift_offset[0]), float(ee_lift_offset[1]), float(ee_lift_offset[2]))
        if ee_lift_offset is not None
        else (0.0, 0.0, 0.0)
    )
    eff_rx, eff_ry, eff_rz = (
        (float(ee_retreat_offset[0]), float(ee_retreat_offset[1]), float(ee_retreat_offset[2]))
        if ee_retreat_offset is not None
        else (0.0, 0.0, 0.0)
    )
    glx, gly, glz = pl_close[0], pl_close[1], pl_close[2]
    grx, gry, grz = pr_close[0], pr_close[1], pr_close[2]
    lin_frame = str(carry_linear_displacement_frame or "tool").strip().lower()
    if carry_lift_motion_delta is not None:
        dl = dr = (
            float(carry_lift_motion_delta[0]),
            float(carry_lift_motion_delta[1]),
            float(carry_lift_motion_delta[2]),
        )
    elif ee_lift_offset is not None and lin_frame == "motion":
        dl = dr = (eff_lx, eff_ly, eff_lz)
    elif ee_lift_offset is not None:
        dl, dr = _tool_offset_xyz_to_world_lr(
            (eff_lx, eff_ly, eff_lz), carry_left_orientation, carry_right_orientation,
        )
    else:
        z0 = (0.0, 0.0, 0.0)
        dl = dr = z0
    if carry_retreat_motion_delta is not None:
        tl = tr = (
            float(carry_retreat_motion_delta[0]),
            float(carry_retreat_motion_delta[1]),
            float(carry_retreat_motion_delta[2]),
        )
    elif ee_retreat_offset is not None and lin_frame == "motion":
        tl = tr = (eff_rx, eff_ry, eff_rz)
    elif ee_retreat_offset is not None:
        tl, tr = _tool_offset_xyz_to_world_lr(
            (eff_rx, eff_ry, eff_rz), carry_left_orientation, carry_right_orientation,
        )
    else:
        tl = tr = (0.0, 0.0, 0.0)
    if ee_pregrasp_lift_offset is not None and lin_frame == "motion":
        pdl = pdr = (eepx, eepy, eepz)
    elif ee_pregrasp_lift_offset is not None:
        pdl, pdr = _tool_offset_xyz_to_world_lr(
            (eepx, eepy, eepz), carry_left_orientation, carry_right_orientation,
        )
    else:
        pdl = pdr = (0.0, 0.0, 0.0)
    pregrasp_l = _pose_xyz_orientation(glx + pdl[0], gly + pdl[1], glz + pdl[2], carry_left_orientation)
    pregrasp_r = _pose_xyz_orientation(grx + pdr[0], gry + pdr[1], grz + pdr[2], carry_right_orientation)
    lift_l = _pose_xyz_orientation(
        glx + pdl[0] + dl[0],
        gly + pdl[1] + dl[1],
        glz + pdl[2] + dl[2],
        carry_left_orientation,
    )
    lift_r = _pose_xyz_orientation(
        grx + pdr[0] + dr[0],
        gry + pdr[1] + dr[1],
        grz + pdr[2] + dr[2],
        carry_right_orientation,
    )
    retreat_l = _pose_xyz_orientation(
        glx + pdl[0] + dl[0] + tl[0],
        gly + pdl[1] + dl[1] + tl[1],
        glz + pdl[2] + dl[2] + tl[2],
        carry_left_orientation,
    )
    retreat_r = _pose_xyz_orientation(
        grx + pdr[0] + dr[0] + tr[0],
        gry + pdr[1] + dr[1] + tr[1],
        grz + pdr[2] + dr[2] + tr[2],
        carry_right_orientation,
    )

    stages: list[StageTarget] = []
    si = 0
    if has_prepare:
        si += 1
        stages.append(
            StageTarget(
                name=_stage_name(stage_prefix, si, CARRY_STAGE_SUFFIXES[0]),
                left=ArmTarget(pose=approach_l, gripper=gripper_open),
                right=ArmTarget(pose=approach_r, gripper=gripper_open),
            ),
        )
    si += 1
    stages.append(
        StageTarget(
            name=_stage_name(stage_prefix, si, CARRY_STAGE_SUFFIXES[1]),
            left=ArmTarget(pose=forward_l, gripper=gripper_open),
            right=ArmTarget(pose=forward_r, gripper=gripper_open),
        ),
    )
    si += 1
    stages.append(
        StageTarget(
            name=_stage_name(stage_prefix, si, CARRY_STAGE_SUFFIXES[2]),
            left=ArmTarget(pose=closein_l, gripper=gripper_open),
            right=ArmTarget(pose=closein_r, gripper=gripper_open),
        ),
    )
    if ee_pregrasp_lift_offset is not None:
        si += 1
        stages.append(
            StageTarget(
                name=_stage_name(stage_prefix, si, CARRY_STAGE_SUFFIXES[3]),
                left=ArmTarget(pose=pregrasp_l, gripper=gripper_open),
                right=ArmTarget(pose=pregrasp_r, gripper=gripper_open),
            ),
        )
    si += 1
    stages.append(
        StageTarget(
            name=_stage_name(stage_prefix, si, CARRY_STAGE_SUFFIXES[4]),
            left=ArmTarget(
                pose=pregrasp_l if ee_pregrasp_lift_offset is not None else closein_l,
                gripper=gripper_closed,
            ),
            right=ArmTarget(
                pose=pregrasp_r if ee_pregrasp_lift_offset is not None else closein_r,
                gripper=gripper_closed,
            ),
            wait_gripper_settle=True,
        ),
    )
    idx = si + 1
    if ee_lift_offset is not None:
        stages.append(
            StageTarget(
                name=_stage_name(stage_prefix, idx, CARRY_STAGE_SUFFIXES[5]),
                left=ArmTarget(pose=lift_l, gripper=gripper_closed),
                right=ArmTarget(pose=lift_r, gripper=gripper_closed),
            ),
        )
        idx += 1
    if ee_retreat_offset is not None:
        stages.append(
            StageTarget(
                name=_stage_name(stage_prefix, idx, CARRY_STAGE_SUFFIXES[6]),
                left=ArmTarget(pose=retreat_l, gripper=gripper_closed),
                right=ArmTarget(pose=retreat_r, gripper=gripper_closed),
            ),
        )
    return _stages_with_output_frame_id(stages, output_frame_id)


def _assemble_bimanual_carry_stages(
    *,
    pl_close: tuple[float, float, float],
    pr_close: tuple[float, float, float],
    pl_fwd: tuple[float, float, float],
    pr_fwd: tuple[float, float, float],
    pl_app: tuple[float, float, float],
    pr_app: tuple[float, float, float],
    has_prepare: bool,
    emit_forward: bool,
    carry_left_orientation: tuple[float, float, float, float],
    carry_right_orientation: tuple[float, float, float, float],
    ee_pregrasp_lift_offset: tuple[float, float, float] | None,
    ee_lift_offset: tuple[float, float, float] | None,
    ee_retreat_offset: tuple[float, float, float] | None,
    carry_linear_displacement_frame: str,
    carry_lift_motion_delta: tuple[float, float, float] | None,
    carry_retreat_motion_delta: tuple[float, float, float] | None,
    gripper_open: float,
    gripper_closed: float,
    stage_prefix: str,
    output_frame_id: str | None,
) -> list[StageTarget]:
    """Assemble Approach/Forward/CloseIn/PregraspLift/Grasp/Lift/Retreat carry stages."""
    closein_l, closein_r = _lr_poses_from_xyz_pair(
        pl_close, pr_close, carry_left_orientation, carry_right_orientation,
    )
    forward_l, forward_r = _lr_poses_from_xyz_pair(
        pl_fwd, pr_fwd, carry_left_orientation, carry_right_orientation,
    )
    approach_l, approach_r = _lr_poses_from_xyz_pair(
        pl_app, pr_app, carry_left_orientation, carry_right_orientation,
    )
    # 4-PregraspLift (optional): keep gripper open and move up in tool/motion frame.
    eepx, eepy, eepz = (
        (
            float(ee_pregrasp_lift_offset[0]),
            float(ee_pregrasp_lift_offset[1]),
            float(ee_pregrasp_lift_offset[2]),
        )
        if ee_pregrasp_lift_offset is not None
        else (0.0, 0.0, 0.0)
    )
    # 5-Grasp: close grippers at current close-in/pregrasp-lift pose.
    eff_lx, eff_ly, eff_lz = (
        (float(ee_lift_offset[0]), float(ee_lift_offset[1]), float(ee_lift_offset[2]))
        if ee_lift_offset is not None
        else (0.0, 0.0, 0.0)
    )
    eff_rx, eff_ry, eff_rz = (
        (float(ee_retreat_offset[0]), float(ee_retreat_offset[1]), float(ee_retreat_offset[2]))
        if ee_retreat_offset is not None
        else (0.0, 0.0, 0.0)
    )
    glx, gly, glz = pl_close[0], pl_close[1], pl_close[2]
    grx, gry, grz = pr_close[0], pr_close[1], pr_close[2]
    lin_frame = str(carry_linear_displacement_frame or "tool").strip().lower()
    if carry_lift_motion_delta is not None:
        dl = dr = (
            float(carry_lift_motion_delta[0]),
            float(carry_lift_motion_delta[1]),
            float(carry_lift_motion_delta[2]),
        )
    elif ee_lift_offset is not None and lin_frame == "motion":
        dl = dr = (eff_lx, eff_ly, eff_lz)
    elif ee_lift_offset is not None:
        dl, dr = _tool_offset_xyz_to_world_lr(
            (eff_lx, eff_ly, eff_lz), carry_left_orientation, carry_right_orientation,
        )
    else:
        z0 = (0.0, 0.0, 0.0)
        dl = dr = z0
    if carry_retreat_motion_delta is not None:
        tl = tr = (
            float(carry_retreat_motion_delta[0]),
            float(carry_retreat_motion_delta[1]),
            float(carry_retreat_motion_delta[2]),
        )
    elif ee_retreat_offset is not None and lin_frame == "motion":
        tl = tr = (eff_rx, eff_ry, eff_rz)
    elif ee_retreat_offset is not None:
        tl, tr = _tool_offset_xyz_to_world_lr(
            (eff_rx, eff_ry, eff_rz), carry_left_orientation, carry_right_orientation,
        )
    else:
        tl = tr = (0.0, 0.0, 0.0)
    if ee_pregrasp_lift_offset is not None and lin_frame == "motion":
        pdl = pdr = (eepx, eepy, eepz)
    elif ee_pregrasp_lift_offset is not None:
        pdl, pdr = _tool_offset_xyz_to_world_lr(
            (eepx, eepy, eepz), carry_left_orientation, carry_right_orientation,
        )
    else:
        pdl = pdr = (0.0, 0.0, 0.0)
    pregrasp_l = _pose_xyz_orientation(glx + pdl[0], gly + pdl[1], glz + pdl[2], carry_left_orientation)
    pregrasp_r = _pose_xyz_orientation(grx + pdr[0], gry + pdr[1], grz + pdr[2], carry_right_orientation)
    lift_l = _pose_xyz_orientation(
        glx + pdl[0] + dl[0],
        gly + pdl[1] + dl[1],
        glz + pdl[2] + dl[2],
        carry_left_orientation,
    )
    lift_r = _pose_xyz_orientation(
        grx + pdr[0] + dr[0],
        gry + pdr[1] + dr[1],
        grz + pdr[2] + dr[2],
        carry_right_orientation,
    )
    retreat_l = _pose_xyz_orientation(
        glx + pdl[0] + dl[0] + tl[0],
        gly + pdl[1] + dl[1] + tl[1],
        glz + pdl[2] + dl[2] + tl[2],
        carry_left_orientation,
    )
    retreat_r = _pose_xyz_orientation(
        grx + pdr[0] + dr[0] + tr[0],
        gry + pdr[1] + dr[1] + tr[1],
        grz + pdr[2] + dr[2] + tr[2],
        carry_right_orientation,
    )

    stages: list[StageTarget] = []
    si = 0
    if has_prepare:
        si += 1
        stages.append(
            StageTarget(
                name=_stage_name(stage_prefix, si, CARRY_STAGE_SUFFIXES[0]),
                left=ArmTarget(pose=approach_l, gripper=gripper_open),
                right=ArmTarget(pose=approach_r, gripper=gripper_open),
            ),
        )
    if emit_forward:
        si += 1
        stages.append(
            StageTarget(
                name=_stage_name(stage_prefix, si, CARRY_STAGE_SUFFIXES[1]),
                left=ArmTarget(pose=forward_l, gripper=gripper_open),
                right=ArmTarget(pose=forward_r, gripper=gripper_open),
            ),
        )
    si += 1
    stages.append(
        StageTarget(
            name=_stage_name(stage_prefix, si, CARRY_STAGE_SUFFIXES[2]),
            left=ArmTarget(pose=closein_l, gripper=gripper_open),
            right=ArmTarget(pose=closein_r, gripper=gripper_open),
        ),
    )
    if ee_pregrasp_lift_offset is not None:
        si += 1
        stages.append(
            StageTarget(
                name=_stage_name(stage_prefix, si, CARRY_STAGE_SUFFIXES[3]),
                left=ArmTarget(pose=pregrasp_l, gripper=gripper_open),
                right=ArmTarget(pose=pregrasp_r, gripper=gripper_open),
            ),
        )
    si += 1
    stages.append(
        StageTarget(
            name=_stage_name(stage_prefix, si, CARRY_STAGE_SUFFIXES[4]),
            left=ArmTarget(
                pose=pregrasp_l if ee_pregrasp_lift_offset is not None else closein_l,
                gripper=gripper_closed,
            ),
            right=ArmTarget(
                pose=pregrasp_r if ee_pregrasp_lift_offset is not None else closein_r,
                gripper=gripper_closed,
            ),
            wait_gripper_settle=True,
            skip_arrival_check=True,
        ),
    )
    idx = si + 1
    if ee_lift_offset is not None:
        stages.append(
            StageTarget(
                name=_stage_name(stage_prefix, idx, CARRY_STAGE_SUFFIXES[5]),
                left=ArmTarget(pose=lift_l, gripper=gripper_closed),
                right=ArmTarget(pose=lift_r, gripper=gripper_closed),
            ),
        )
        idx += 1
    if ee_retreat_offset is not None:
        stages.append(
            StageTarget(
                name=_stage_name(stage_prefix, idx, CARRY_STAGE_SUFFIXES[6]),
                left=ArmTarget(pose=retreat_l, gripper=gripper_closed),
                right=ArmTarget(pose=retreat_r, gripper=gripper_closed),
            ),
        )
    return _stages_with_output_frame_id(stages, output_frame_id)


def build_bimanual_carry_sequence_from_handles(
    *,
    left_target_pose: Pose,
    right_target_pose: Pose,
    carry_left_orientation: tuple[float, float, float, float],
    carry_right_orientation: tuple[float, float, float, float],
    arm_merge_distance_y: float = 0.0,
    pick_clearance: float = 0.0,
    carry_prepare_offset: tuple[float, float, float] | None = None,
    ee_pregrasp_lift_offset: tuple[float, float, float] | None = None,
    ee_lift_offset: tuple[float, float, float] | None = None,
    ee_retreat_offset: tuple[float, float, float] | None = None,
    carry_linear_displacement_frame: str = "tool",
    gripper_open: float,
    gripper_closed: float,
    stage_prefix: str = "Carry",
    output_frame_id: str | None = None,
) -> list[StageTarget]:
    """Build synchronized bimanual carry stages from resolved left/right handle poses."""
    cdx_l, cdy_l, cdz_l = rotate_vector_by_quat((0.0, 0.0, float(pick_clearance)), carry_left_orientation)
    cdx_r, cdy_r, cdz_r = rotate_vector_by_quat((0.0, 0.0, float(pick_clearance)), carry_right_orientation)
    pl_close = (
        float(left_target_pose.position.x) + cdx_l,
        float(left_target_pose.position.y) + cdy_l,
        float(left_target_pose.position.z) + cdz_l,
    )
    pr_close = (
        float(right_target_pose.position.x) + cdx_r,
        float(right_target_pose.position.y) + cdy_r,
        float(right_target_pose.position.z) + cdz_r,
    )
    merge_d = float(arm_merge_distance_y)
    vx = pl_close[0] - pr_close[0]
    vy = pl_close[1] - pr_close[1]
    vz = pl_close[2] - pr_close[2]
    dist = math.sqrt(vx * vx + vy * vy + vz * vz)
    if abs(merge_d) > 1e-12 and dist > 1e-6:
        ux, uy, uz = vx / dist, vy / dist, vz / dist
        pl_fwd = (pl_close[0] + merge_d * ux, pl_close[1] + merge_d * uy, pl_close[2] + merge_d * uz)
        pr_fwd = (pr_close[0] - merge_d * ux, pr_close[1] - merge_d * uy, pr_close[2] - merge_d * uz)
    else:
        pl_fwd, pr_fwd = pl_close, pr_close

    has_prepare = carry_prepare_offset_is_active(carry_prepare_offset)
    if has_prepare and carry_prepare_offset is not None:
        al = rotate_vector_by_quat(carry_prepare_offset, carry_left_orientation)
        ar = rotate_vector_by_quat(carry_prepare_offset, carry_right_orientation)
        pl_app = (pl_fwd[0] + al[0], pl_fwd[1] + al[1], pl_fwd[2] + al[2])
        pr_app = (pr_fwd[0] + ar[0], pr_fwd[1] + ar[1], pr_fwd[2] + ar[2])
    else:
        pl_app, pr_app = pl_fwd, pr_fwd

    return _assemble_bimanual_carry_stages(
        pl_close=pl_close,
        pr_close=pr_close,
        pl_fwd=pl_fwd,
        pr_fwd=pr_fwd,
        pl_app=pl_app,
        pr_app=pr_app,
        has_prepare=has_prepare,
        emit_forward=abs(merge_d) > 1e-12,
        carry_left_orientation=carry_left_orientation,
        carry_right_orientation=carry_right_orientation,
        ee_pregrasp_lift_offset=ee_pregrasp_lift_offset,
        ee_lift_offset=ee_lift_offset,
        ee_retreat_offset=ee_retreat_offset,
        carry_linear_displacement_frame=carry_linear_displacement_frame,
        carry_lift_motion_delta=None,
        carry_retreat_motion_delta=None,
        gripper_open=gripper_open,
        gripper_closed=gripper_closed,
        stage_prefix=stage_prefix,
        output_frame_id=output_frame_id,
    )


def build_bimanual_place_sequence(
    *,
    object_position: Pose,
    object_dual_arm_half_span_y: float,
    carry_prepare_offset: tuple[float, float, float] | None = None,
    arm_merge_distance_y: float = 0.0,
    vertical_approach_clearance_z: float | None = None,
    object_position_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    object_span_frame: str = "motion",
    object_span_axis: str = "y",
    carry_left_orientation: tuple[float, float, float, float],
    carry_right_orientation: tuple[float, float, float, float],
    ee_pregrasp_lift_offset: tuple[float, float, float] | None = None,
    ee_lift_offset: tuple[float, float, float] | None = None,
    ee_retreat_offset: tuple[float, float, float] | None = None,
    gripper_open: float,
    gripper_closed: float,
    stage_prefix: str = "Place",
    output_frame_id: str | None = None,
) -> list[StageTarget]:
    """双臂对称放置：与 :func:`build_bimanual_carry_sequence` 几何一致，阶段顺序为其逆（持箱后释放）。

    起始姿态与 carry 末段一致：若有后撤段则双手在 retreat，否则在 lift（或未抬升则已在合拢位）。
    ``ee_pregrasp_lift_offset`` / ``ee_lift_offset`` / ``ee_retreat_offset`` 为 ``None`` 时不生成与 carry 对应逆段（与 YAML 不写即跳过一致）。

    ``carry_prepare_offset`` 为 ``None`` 或全 0 时，末段 ``RetreatOpen`` 与 ``SpreadY`` 位姿重合，不生成该末段
    （与 :func:`build_bimanual_carry_sequence` 省略 Approach 一致）。

    ``output_frame_id``：各段 ``StageTarget.frame_id``，与 stamped 位姿系一致（一般为 ``ctx.frame_id``）。

    与 :func:`build_bimanual_carry_sequence` 相同：抓取几何见该函数；``carry_prepare_offset`` 与
    ``ee_pregrasp_lift_offset`` / ``ee_lift_offset`` / ``ee_retreat_offset`` 均为末端工具系位移（经各自姿态旋到输出系）。
    """
    (pl_close, pr_close), (pl_fwd, pr_fwd), (pl_app, pr_app) = _bimanual_carry_lr_xyz_triple_from_object_body(
        object_position,
        object_position_offset,
        object_dual_arm_half_span_y,
        arm_merge_distance_y,
        vertical_approach_clearance_z,
        carry_prepare_offset,
        object_span_frame=object_span_frame,
        object_span_axis=object_span_axis,
        carry_left_orientation=carry_left_orientation,
        carry_right_orientation=carry_right_orientation,
    )
    has_prepare = carry_prepare_offset_is_active(carry_prepare_offset)
    closein_l, closein_r = _lr_poses_from_xyz_pair(
        pl_close, pr_close, carry_left_orientation, carry_right_orientation,
    )
    forward_l, forward_r = _lr_poses_from_xyz_pair(
        pl_fwd, pr_fwd, carry_left_orientation, carry_right_orientation,
    )
    approach_l, approach_r = _lr_poses_from_xyz_pair(
        pl_app, pr_app, carry_left_orientation, carry_right_orientation,
    )
    has_pregrasp_lift = ee_pregrasp_lift_offset is not None
    has_lift = ee_lift_offset is not None
    has_retreat = ee_retreat_offset is not None
    eff_px, eff_py, eff_pz = (
        (
            float(ee_pregrasp_lift_offset[0]),
            float(ee_pregrasp_lift_offset[1]),
            float(ee_pregrasp_lift_offset[2]),
        )
        if ee_pregrasp_lift_offset is not None
        else (0.0, 0.0, 0.0)
    )
    eff_lx, eff_ly, eff_lz = (
        (float(ee_lift_offset[0]), float(ee_lift_offset[1]), float(ee_lift_offset[2]))
        if ee_lift_offset is not None
        else (0.0, 0.0, 0.0)
    )
    eff_rx, eff_ry, eff_rz = (
        (float(ee_retreat_offset[0]), float(ee_retreat_offset[1]), float(ee_retreat_offset[2]))
        if ee_retreat_offset is not None
        else (0.0, 0.0, 0.0)
    )
    glx, gly, glz = pl_close[0], pl_close[1], pl_close[2]
    grx, gry, grz = pr_close[0], pr_close[1], pr_close[2]
    if ee_pregrasp_lift_offset is not None:
        pdl, pdr = _tool_offset_xyz_to_world_lr(
            (eff_px, eff_py, eff_pz), carry_left_orientation, carry_right_orientation,
        )
    else:
        pdl = pdr = (0.0, 0.0, 0.0)
    if ee_lift_offset is not None:
        dl, dr = _tool_offset_xyz_to_world_lr(
            (eff_lx, eff_ly, eff_lz), carry_left_orientation, carry_right_orientation,
        )
    else:
        z0 = (0.0, 0.0, 0.0)
        dl = dr = z0
    if ee_retreat_offset is not None:
        tl, tr = _tool_offset_xyz_to_world_lr(
            (eff_rx, eff_ry, eff_rz), carry_left_orientation, carry_right_orientation,
        )
    else:
        tl = tr = (0.0, 0.0, 0.0)
    pregrasp_l = _pose_xyz_orientation(glx + pdl[0], gly + pdl[1], glz + pdl[2], carry_left_orientation)
    pregrasp_r = _pose_xyz_orientation(grx + pdr[0], gry + pdr[1], grz + pdr[2], carry_right_orientation)
    lift_l = _pose_xyz_orientation(
        glx + pdl[0] + dl[0],
        gly + pdl[1] + dl[1],
        glz + pdl[2] + dl[2],
        carry_left_orientation,
    )
    lift_r = _pose_xyz_orientation(
        grx + pdr[0] + dr[0],
        gry + pdr[1] + dr[1],
        grz + pdr[2] + dr[2],
        carry_right_orientation,
    )
    retreat_l = _pose_xyz_orientation(
        glx + pdl[0] + dl[0] + tl[0],
        gly + pdl[1] + dl[1] + tl[1],
        glz + pdl[2] + dl[2] + tl[2],
        carry_left_orientation,
    )
    retreat_r = _pose_xyz_orientation(
        grx + pdr[0] + dr[0] + tr[0],
        gry + pdr[1] + dr[1] + tr[1],
        grz + pdr[2] + dr[2] + tr[2],
        carry_right_orientation,
    )

    stages: list[StageTarget] = []
    si = 0
    if has_retreat:
        si += 1
        stages.append(
            StageTarget(
                name=_stage_name(stage_prefix, si, BIMANUAL_PLACE_SUFFIXES[0]),
                left=ArmTarget(pose=retreat_l, gripper=gripper_closed),
                right=ArmTarget(pose=retreat_r, gripper=gripper_closed),
            ),
        )
    if has_lift:
        si += 1
        stages.append(
            StageTarget(
                name=_stage_name(stage_prefix, si, BIMANUAL_PLACE_SUFFIXES[1]),
                left=ArmTarget(
                    pose=pregrasp_l if has_pregrasp_lift else closein_l,
                    gripper=gripper_closed,
                ),
                right=ArmTarget(
                    pose=pregrasp_r if has_pregrasp_lift else closein_r,
                    gripper=gripper_closed,
                ),
            ),
        )
    si += 1
    stages.append(
        StageTarget(
            name=_stage_name(stage_prefix, si, BIMANUAL_PLACE_SUFFIXES[2]),
            left=ArmTarget(
                pose=pregrasp_l if has_pregrasp_lift else closein_l,
                gripper=gripper_open,
            ),
            right=ArmTarget(
                pose=pregrasp_r if has_pregrasp_lift else closein_r,
                gripper=gripper_open,
            ),
            wait_gripper_settle=True,
        ),
    )
    if has_pregrasp_lift:
        si += 1
        stages.append(
            StageTarget(
                name=_stage_name(stage_prefix, si, BIMANUAL_PLACE_SUFFIXES[3]),
                left=ArmTarget(pose=closein_l, gripper=gripper_open),
                right=ArmTarget(pose=closein_r, gripper=gripper_open),
            ),
        )
    si += 1
    stages.append(
        StageTarget(
            name=_stage_name(stage_prefix, si, BIMANUAL_PLACE_SUFFIXES[4]),
            left=ArmTarget(pose=forward_l, gripper=gripper_open),
            right=ArmTarget(pose=forward_r, gripper=gripper_open),
        ),
    )
    if has_prepare:
        si += 1
        stages.append(
            StageTarget(
                name=_stage_name(stage_prefix, si, BIMANUAL_PLACE_SUFFIXES[5]),
                left=ArmTarget(pose=approach_l, gripper=gripper_open),
                right=ArmTarget(pose=approach_r, gripper=gripper_open),
            ),
        )
    return _stages_with_output_frame_id(stages, output_frame_id)


def _pose_translate_copy(p: Pose, dx: float, dy: float, dz: float) -> Pose:
    out = Pose()
    out.position.x = p.position.x + dx
    out.position.y = p.position.y + dy
    out.position.z = p.position.z + dz
    out.orientation.x = p.orientation.x
    out.orientation.y = p.orientation.y
    out.orientation.z = p.orientation.z
    out.orientation.w = p.orientation.w
    return out


def _lr_unit_xy_left_from_right(left: Pose, right: Pose) -> tuple[float, float]:
    """XY 平面内由右腕指向左腕的单位向量（用于两侧对称外张）。"""
    dx = left.position.x - right.position.x
    dy = left.position.y - right.position.y
    h = math.hypot(dx, dy)
    if h < 1e-9:
        return 0.0, 1.0
    return dx / h, dy / h


def build_bimanual_place_relative_sequence(
    *,
    left_current: Pose,
    right_current: Pose,
    translation_xyz: tuple[float, float, float],
    spread_half: float,
    post_release_lower_xyz: tuple[float, float, float] | None,
    retreat_xyz: tuple[float, float, float],
    gripper_open: float,
    gripper_closed: float,
    stage_prefix: str = "PlaceRel",
    output_frame_id: str | None = None,
    orientation_delta_rpy: tuple[float, float, float] | None = None,
    post_release_right_delta_xyz: tuple[float, float, float] | None = None,
    post_release_right_orientation_delta_rpy: tuple[float, float, float] | None = None,
    prepare_offset_xyz: tuple[float, float, float] | None = None,
    release_unclamp_half: float = 0.0,
    release_unhook_drop_z: float = 0.0,
    slide_in_arm: str | None = None,
    slide_in_offset: float = 0.0,
    slide_in_margin: float | None = None,
    slide_in_inner_clear: float | None = None,
    slide_in_bumper_z_drop: float | None = None,
    slide_in_hold_outer: bool | None = None,
    body_pose: Any | None = None,
    body_frame_id: str | None = None,
) -> list[StageTarget]:
    """基于**当前**左右末端位姿的相对放置（与物体/货架 prim 无关）。

    调用方保证 ``left_current`` / ``right_current`` 与发送目标使用**同一**坐标系
    （通常为 ``ctx.frame_id``；若使用随腰转动的系，则由 ``dual_arm.place_relative`` 先做 TF 再传入）。

    ``output_frame_id``：写入各段 ``frame_id``，须与位姿数值及 ``ExecutionMeta.frame_id`` 一致。

    1. 左右同加一段平移（夹爪仍闭合）。
       - 未配置 ``post_release_lower_xyz``：该段就是完整 ``translation_xyz``（一段到参考 offset）。
       - 配置了 ``post_release_lower_xyz``：该段先走 ``translation_xyz - post_release_lower_xyz``。
    2. （可选）左右手同时左乘 ``orientation_delta_rpy``，用于松爪前整体调整姿态。
    3. 同一位姿松爪（``wait_gripper_settle``）。
    4. （可选）在松爪后再同加 ``post_release_lower_xyz``（米），使两段合计到达 ``translation_xyz``（两段到参考 offset）。
    5. （可选）再单独对右手同加 ``post_release_right_delta_xyz``，用于先避开卡点再外抽。
    6. （可选）再单独对右手左乘 ``post_release_right_orientation_delta_rpy``，用于小角度避让。
    7. （可选）若 ``spread_half`` 非零：沿「右→左」在 XY 平面的方向各外张 ``spread_half``（米）；为 0 则跳过。
    8. 再对左右同加 ``retreat_xyz`` 后撤。

    未配置姿态增量时，姿态全程保持与平移前一致（仅位置变）。

    **推入（``slide_in_arm`` + ``slide_in_offset``）**：本函数只负责“箱子偏出格 ``slide_in_offset``
    双手放稳，然后只松开内侧手、外侧手继续抓住”，到此为止。内侧手收起和外侧手抓着推入
    由 ``build_bimanual_slide_in_sequence`` 基于实时位姿接着做。
    """
    tx, ty, tz = translation_xyz
    if post_release_lower_xyz is not None:
        lx, ly, lz = post_release_lower_xyz
        # 两段到位：先走 (translation - lower)，开爪后再补 lower 到达最终参考 offset。
        pre_tx, pre_ty, pre_tz = tx - lx, ty - ly, tz - lz
        l1 = _pose_translate_copy(left_current, pre_tx, pre_ty, pre_tz)
        r1 = _pose_translate_copy(right_current, pre_tx, pre_ty, pre_tz)
        l_mid = _pose_translate_copy(l1, lx, ly, lz)
        r_mid = _pose_translate_copy(r1, lx, ly, lz)
    else:
        l1 = _pose_translate_copy(left_current, tx, ty, tz)
        r1 = _pose_translate_copy(right_current, tx, ty, tz)
        l_mid, r_mid = l1, r1

    if orientation_delta_rpy is not None:
        dr, dp, dyaw = orientation_delta_rpy
        qd = quat_normalize(euler_rpy_to_quat_xyzw(dr, dp, dyaw))

        def _rotate_pose(p: Pose) -> Pose:
            q = quat_normalize(quat_multiply(qd, _object_orientation_xyzw(p)))
            return _pose_xyz_orientation(p.position.x, p.position.y, p.position.z, q)

        l1 = _rotate_pose(l1)
        r1 = _rotate_pose(r1)
        l_mid = _rotate_pose(l_mid)
        r_mid = _rotate_pose(r_mid)

    slide_in_combined = any(
        value is not None
        for value in (slide_in_margin, slide_in_inner_clear, slide_in_bumper_z_drop, slide_in_hold_outer)
    )
    slide_arm_norm = str(slide_in_arm or "").strip().lower()
    slide_s = abs(float(slide_in_offset))
    if slide_arm_norm and slide_s >= 1e-6 and slide_in_combined:
        if slide_arm_norm not in ("left", "right"):
            raise ValueError(f"slide_in_arm must be 'left' or 'right', got {slide_in_arm!r}")
        ux, uy = _lr_unit_xy_left_from_right(l1, r1)
        sign = 1.0 if slide_arm_norm == "left" else -1.0
        out_x, out_y = sign * ux, sign * uy
        margin_v = 0.01 if slide_in_margin is None else float(slide_in_margin)
        clear_v = 0.055 if slide_in_inner_clear is None else float(slide_in_inner_clear)
        drop_v = 0.05 if slide_in_bumper_z_drop is None else float(slide_in_bumper_z_drop)
        margin = max(0.0, min(slide_s * 0.5, margin_v))
        inner_clear = max(0.0, clear_v)
        bumper_drop = max(0.0, drop_v)
        slide_in_hold_outer = bool(slide_in_hold_outer)

        l_off = _pose_translate_copy(l1, out_x * slide_s, out_y * slide_s, 0.0)
        r_off = _pose_translate_copy(r1, out_x * slide_s, out_y * slide_s, 0.0)
        l_mid_off = _pose_translate_copy(l_mid, out_x * slide_s, out_y * slide_s, 0.0)
        r_mid_off = _pose_translate_copy(r_mid, out_x * slide_s, out_y * slide_s, 0.0)
        outer_off, inner_off = (l_off, r_off) if slide_arm_norm == "left" else (r_off, l_off)
        outer_mid_off, inner_mid_off = (
            (l_mid_off, r_mid_off) if slide_arm_norm == "left" else (r_mid_off, l_mid_off)
        )
        outer_nom = l1 if slide_arm_norm == "left" else r1
        sh = float(spread_half)
        clear_dist = abs(sh) if abs(sh) >= 1e-12 else 0.08
        outer_spread_off = _pose_translate_copy(
            outer_mid_off, out_x * clear_dist, out_y * clear_dist, 0.0
        )
        outer_bumper_start = _pose_translate_copy(
            outer_off, out_x * clear_dist, out_y * clear_dist, -bumper_drop
        )
        push_dist = max(0.0, slide_s - margin)
        outer_bumper_mid = _pose_translate_copy(
            outer_off, -out_x * (0.5 * push_dist), -out_y * (0.5 * push_dist), -bumper_drop
        )
        outer_bumper_end = _pose_translate_copy(outer_nom, out_x * margin, out_y * margin, -bumper_drop)
        bumper_clear_dist = clear_dist + 0.03
        outer_bumper_clear = _pose_translate_copy(
            outer_bumper_end, out_x * bumper_clear_dist, out_y * bumper_clear_dist, 0.0
        )

        inner_clear_pose = _pose_translate_copy(
            inner_mid_off, -out_x * inner_clear, -out_y * inner_clear, 0.0
        )
        rx, ry, rz = retreat_xyz
        inner_retreat_pose = _pose_translate_copy(inner_clear_pose, rx, ry, rz)
        outer_retreat_pose = _pose_translate_copy(outer_bumper_clear, rx, ry, rz + bumper_drop)

        def _pair(
            outer_pose: Pose,
            outer_grip: float,
            inner_pose: Pose,
            inner_grip: float,
            *,
            outer_skip_gripper: bool = False,
        ) -> tuple[ArmTarget, ArmTarget]:
            outer_t = ArmTarget(
                pose=_clone_pose_msg(outer_pose),
                gripper=outer_grip,
                skip_gripper_command=outer_skip_gripper,
            )
            inner_t = ArmTarget(pose=_clone_pose_msg(inner_pose), gripper=inner_grip)
            return (outer_t, inner_t) if slide_arm_norm == "left" else (inner_t, outer_t)

        stages_slide: list[StageTarget] = []
        if prepare_offset_xyz is not None:
            px, py, pz = (
                float(prepare_offset_xyz[0]),
                float(prepare_offset_xyz[1]),
                float(prepare_offset_xyz[2]),
            )
            if max(abs(px), abs(py), abs(pz)) >= 1e-12:
                lt, rt = _pair(
                    _pose_translate_copy(outer_off, px, py, pz),
                    gripper_closed,
                    _pose_translate_copy(inner_off, px, py, pz),
                    gripper_closed,
                )
                stages_slide.append(
                    StageTarget(name=_stage_name(stage_prefix, 0, "Prepare"), left=lt, right=rt)
                )

        lt, rt = _pair(outer_off, gripper_closed, inner_off, gripper_closed)
        stages_slide.append(
            StageTarget(
                name=_stage_name(stage_prefix, 1, "TranslateClosed"),
                left=lt,
                right=rt,
                no_trajectory_merge=True,
            )
        )
        hold_outer = bool(slide_in_hold_outer)
        outer_rel_grip = gripper_closed if hold_outer else gripper_open
        lt, rt = _pair(
            outer_off,
            outer_rel_grip,
            inner_off,
            gripper_open,
            outer_skip_gripper=hold_outer,
        )
        stages_slide.append(
            StageTarget(
                name=_stage_name(stage_prefix, 2, "ReleaseOpen"),
                left=lt,
                right=rt,
                wait_gripper_settle=True,
                wait_gripper_open_min=0.98,
                hold_current_pose=True,
                skip_arrival_check=True,
            )
        )
        ruh = abs(float(release_unclamp_half))
        if ruh >= 1e-12:
            step_spread = ruh / 3.0
            for suffix, step_val in (
                ("2a-ReleaseUnclamp1", -step_spread),
                ("2b-ReleaseUnclamp2", step_spread),
                ("2c-ReleaseUnclamp3", step_spread),
                ("2c1-ReleaseUnclamp4", -2.0 * step_spread),
                ("2c2-ReleaseUnclamp5", -2.0 * step_spread),
            ):
                lt, rt = _pair(
                    outer_off,
                    outer_rel_grip,
                    inner_off,
                    gripper_open,
                    outer_skip_gripper=hold_outer,
                )
                stages_slide.append(
                    StageTarget(
                        name=f"{stage_prefix}-{suffix}",
                        left=lt,
                        right=rt,
                        wait_gripper_settle=True,
                        wait_gripper_open_min=0.98,
                        skip_if_grippers_open_min=0.98,
                        hold_current_pose=True,
                        hold_current_pose_spread_half=step_val,
                        skip_arrival_check=True,
                    )
                )
        drop_z = abs(float(release_unhook_drop_z))
        if drop_z >= 1e-6:
            lt, rt = _pair(
                outer_off,
                outer_rel_grip,
                inner_off,
                gripper_open,
                outer_skip_gripper=hold_outer,
            )
            stages_slide.append(
                StageTarget(
                    name=f"{stage_prefix}-2d-UnhookDropOpen",
                    left=lt,
                    right=rt,
                    wait_gripper_settle=True,
                    wait_gripper_open_min=0.98,
                    skip_if_grippers_open_min=0.98,
                    hold_current_pose=True,
                    hold_current_pose_dz=-drop_z,
                    skip_arrival_check=False,
                )
            )
        if post_release_lower_xyz is not None:
            lt, rt = _pair(
                outer_mid_off,
                outer_rel_grip,
                inner_mid_off,
                gripper_open,
                outer_skip_gripper=hold_outer,
            )
            stages_slide.append(
                StageTarget(name=f"{stage_prefix}-2d-LowerOpen", left=lt, right=rt)
            )
        if hold_outer:
            lt, rt = _pair(
                outer_mid_off,
                gripper_closed,
                inner_clear_pose,
                gripper_open,
                outer_skip_gripper=True,
            )
            stages_slide.append(
                StageTarget(
                    name=_stage_name(stage_prefix, 3, "SpreadClearOpen"),
                    left=lt,
                    right=rt,
                    hold_current_z=True,
                )
            )
            lt, rt = _pair(
                outer_mid_off,
                gripper_closed,
                inner_retreat_pose,
                gripper_open,
                outer_skip_gripper=True,
            )
            stages_slide.append(
                StageTarget(
                    name=_stage_name(stage_prefix, 4, "InnerRetreatOpen"),
                    left=lt,
                    right=rt,
                )
            )
            if body_pose is not None:
                for stage in stages_slide:
                    stage.body_pose = body_pose
                    stage.body_frame_id = body_frame_id
            return _stages_with_output_frame_id(stages_slide, output_frame_id)

        lt, rt = _pair(outer_spread_off, gripper_open, inner_clear_pose, gripper_open)
        stages_slide.append(
            StageTarget(
                name=_stage_name(stage_prefix, 3, "SpreadClearOpen"),
                left=lt,
                right=rt,
                hold_current_z=True,
            )
        )
        lt, rt = _pair(outer_bumper_start, gripper_open, inner_retreat_pose, gripper_open)
        stages_slide.append(
            StageTarget(name=_stage_name(stage_prefix, 4, "InnerRetreatOuterBumperLower"), left=lt, right=rt)
        )
        lt, rt = _pair(outer_bumper_start, gripper_closed, inner_retreat_pose, gripper_open)
        stages_slide.append(
            StageTarget(
                name=f"{stage_prefix}-4a-OuterBumperClose",
                left=lt,
                right=rt,
                wait_gripper_settle=True,
                hold_current_pose=True,
                skip_arrival_check=True,
            )
        )
        lt, rt = _pair(outer_bumper_mid, gripper_closed, inner_retreat_pose, gripper_open)
        stages_slide.append(
            StageTarget(name=_stage_name(stage_prefix, 5, "BumperPushMid"), left=lt, right=rt)
        )
        lt, rt = _pair(outer_bumper_end, gripper_closed, inner_retreat_pose, gripper_open)
        stages_slide.append(
            StageTarget(name=_stage_name(stage_prefix, 6, "BumperPushEnd"), left=lt, right=rt)
        )
        lt, rt = _pair(outer_bumper_clear, gripper_closed, inner_retreat_pose, gripper_open)
        stages_slide.append(
            StageTarget(name=_stage_name(stage_prefix, 7, "BumperClearOut"), left=lt, right=rt)
        )
        lt, rt = _pair(outer_retreat_pose, gripper_open, inner_retreat_pose, gripper_open)
        stages_slide.append(
            StageTarget(
                name=_stage_name(stage_prefix, 8, "RetreatOuterOpen"),
                left=lt,
                right=rt,
                wait_gripper_settle=True,
            )
        )
        if body_pose is not None:
            for stage in stages_slide:
                stage.body_pose = body_pose
                stage.body_frame_id = body_frame_id
        return _stages_with_output_frame_id(stages_slide, output_frame_id)

    slide_arm_norm = str(slide_in_arm or "").strip().lower()
    slide_s = abs(float(slide_in_offset))
    if slide_arm_norm and slide_s >= 1e-6 and not slide_in_combined:
        if slide_arm_norm not in ("left", "right"):
            raise ValueError(f"slide_in_arm must be 'left' or 'right', got {slide_in_arm!r}")
        ux, uy = _lr_unit_xy_left_from_right(l1, r1)
        sign = 1.0 if slide_arm_norm == "left" else -1.0
        out_x, out_y = sign * ux, sign * uy
        l_off = _pose_translate_copy(l1, out_x * slide_s, out_y * slide_s, 0.0)
        r_off = _pose_translate_copy(r1, out_x * slide_s, out_y * slide_s, 0.0)
        l_mid_off = _pose_translate_copy(l_mid, out_x * slide_s, out_y * slide_s, 0.0)
        r_mid_off = _pose_translate_copy(r_mid, out_x * slide_s, out_y * slide_s, 0.0)
        outer_off, inner_off = (l_off, r_off) if slide_arm_norm == "left" else (r_off, l_off)
        outer_mid_off, inner_mid_off = (
            (l_mid_off, r_mid_off) if slide_arm_norm == "left" else (r_mid_off, l_mid_off)
        )

        def _pair(
            outer_pose: Pose,
            outer_grip: float,
            inner_pose: Pose,
            inner_grip: float,
        ) -> tuple[ArmTarget, ArmTarget]:
            outer_t = ArmTarget(pose=_clone_pose_msg(outer_pose), gripper=outer_grip)
            inner_t = ArmTarget(pose=_clone_pose_msg(inner_pose), gripper=inner_grip)
            return (outer_t, inner_t) if slide_arm_norm == "left" else (inner_t, outer_t)

        stages_slide: list[StageTarget] = []
        if prepare_offset_xyz is not None:
            px, py, pz = (
                float(prepare_offset_xyz[0]),
                float(prepare_offset_xyz[1]),
                float(prepare_offset_xyz[2]),
            )
            if max(abs(px), abs(py), abs(pz)) >= 1e-12:
                lt, rt = _pair(
                    _pose_translate_copy(outer_off, px, py, pz),
                    gripper_closed,
                    _pose_translate_copy(inner_off, px, py, pz),
                    gripper_closed,
                )
                stages_slide.append(
                    StageTarget(name=_stage_name(stage_prefix, 0, "Prepare"), left=lt, right=rt)
                )

        lt, rt = _pair(outer_off, gripper_closed, inner_off, gripper_closed)
        stages_slide.append(
            StageTarget(
                name=_stage_name(stage_prefix, 1, "TranslateClosed"),
                left=lt,
                right=rt,
                no_trajectory_merge=True,
            )
        )
        # 只松内侧手。外侧手继续抓住，后面由它把箱子推进槽位。
        lt, rt = _pair(outer_off, gripper_closed, inner_off, gripper_open)
        stages_slide.append(
            StageTarget(
                name=_stage_name(stage_prefix, 2, "ReleaseOpen"),
                left=lt,
                right=rt,
                wait_gripper_settle=True,
                wait_gripper_open_min=0.98,
                wait_gripper_timeout=0.65,
                hold_current_pose=True,
                skip_arrival_check=True,
            )
        )
        if post_release_lower_xyz is not None:
            lt, rt = _pair(outer_mid_off, gripper_closed, inner_mid_off, gripper_open)
            stages_slide.append(
                StageTarget(name=f"{stage_prefix}-2d-LowerOpen", left=lt, right=rt)
            )
        # 到此为止：箱子已偏出格放稳，内侧手张开，外侧手仍抓住。
        # 内侧手收起和抓着推入由 dual_arm.slide_in 基于实时位姿完成。
        if body_pose is not None:
            for stage in stages_slide:
                stage.body_pose = body_pose
                stage.body_frame_id = body_frame_id
        return _stages_with_output_frame_id(stages_slide, output_frame_id)

    stages: list[StageTarget] = []
    if prepare_offset_xyz is not None:
        px, py, pz = (
            float(prepare_offset_xyz[0]),
            float(prepare_offset_xyz[1]),
            float(prepare_offset_xyz[2]),
        )
        if max(abs(px), abs(py), abs(pz)) >= 1e-12:
            l_prep = _pose_translate_copy(l1, px, py, pz)
            r_prep = _pose_translate_copy(r1, px, py, pz)
            stages.append(
                StageTarget(
                    name=_stage_name(stage_prefix, 0, "Prepare"),
                    left=ArmTarget(pose=l_prep, gripper=gripper_closed),
                    right=ArmTarget(pose=r_prep, gripper=gripper_closed),
                ),
            )

    ruh = abs(float(release_unclamp_half))
    stages.extend(
        [
            StageTarget(
                name=_stage_name(stage_prefix, 1, PLACE_RELATIVE_SUFFIXES[0]),
                left=ArmTarget(pose=l1, gripper=gripper_closed),
                right=ArmTarget(pose=r1, gripper=gripper_closed),
                no_trajectory_merge=True,
            ),
            StageTarget(
                name=_stage_name(stage_prefix, 2, PLACE_RELATIVE_SUFFIXES[1]),
                left=ArmTarget(pose=l1, gripper=gripper_open),
                right=ArmTarget(pose=r1, gripper=gripper_open),
                wait_gripper_settle=True,
                wait_gripper_open_min=0.98,
                wait_gripper_timeout=0.55 if ruh >= 1e-12 else None,
                hold_current_pose=True,
                skip_arrival_check=True,
            ),
        ]
    )
    if ruh >= 1e-12:
        # 基于实时反馈位姿做对中-微外张 (-r/3, +r/3, +r/3，Z 不变)，先离外侧边、回中再微离内壁，
        # 严格留在 4.7mm 槽内并在双爪开度 >=0.98 时跳过剩余微步。
        step_spread = ruh / 3.0
        for suffix, step_val, step_wait in (
            ("2a-ReleaseUnclamp1", -step_spread, 0.55),
            ("2b-ReleaseUnclamp2", step_spread, None),
            ("2c-ReleaseUnclamp3", step_spread, None),
        ):
            stages.append(
                StageTarget(
                    name=f"{stage_prefix}-{suffix}",
                    left=ArmTarget(pose=_clone_pose_msg(l1), gripper=gripper_open),
                    right=ArmTarget(pose=_clone_pose_msg(r1), gripper=gripper_open),
                    wait_gripper_settle=True,
                    wait_gripper_open_min=0.98,
                    wait_gripper_timeout=step_wait,
                    skip_if_grippers_open_min=0.98,
                    hold_current_pose=True,
                    hold_current_pose_spread_half=step_val,
                    skip_arrival_check=True,
                )
            )
    drop_z = abs(float(release_unhook_drop_z))
    if drop_z >= 1e-6:
        stages.append(
            StageTarget(
                name=f"{stage_prefix}-2d-UnhookDropOpen",
                left=ArmTarget(pose=_clone_pose_msg(l1), gripper=gripper_open),
                right=ArmTarget(pose=_clone_pose_msg(r1), gripper=gripper_open),
                wait_gripper_settle=True,
                wait_gripper_open_min=0.98,
                hold_current_pose=True,
                hold_current_pose_dz=-drop_z,
                skip_arrival_check=False,
            )
        )
    idx = 3
    if post_release_lower_xyz is not None:
        stages.append(
            StageTarget(
                name=_stage_name(stage_prefix, idx, PLACE_RELATIVE_SUFFIXES[2]),
                left=ArmTarget(pose=l_mid, gripper=gripper_open),
                right=ArmTarget(pose=r_mid, gripper=gripper_open),
            ),
        )
        idx += 1
    if post_release_right_delta_xyz is not None:
        rdx, rdy, rdz = post_release_right_delta_xyz
        r_mid = _pose_translate_copy(r_mid, rdx, rdy, rdz)
    if post_release_right_orientation_delta_rpy is not None:
        dr, dp, dyaw = post_release_right_orientation_delta_rpy
        qd = quat_normalize(euler_rpy_to_quat_xyzw(dr, dp, dyaw))
        qr = quat_normalize(quat_multiply(qd, _object_orientation_xyzw(r_mid)))
        r_mid = _pose_xyz_orientation(
            r_mid.position.x,
            r_mid.position.y,
            r_mid.position.z,
            qr,
        )
    if post_release_right_delta_xyz is not None or post_release_right_orientation_delta_rpy is not None:
        stages.append(
            StageTarget(
                name=_stage_name(stage_prefix, idx, "PostReleaseRightAdjust"),
                left=ArmTarget(pose=l_mid, gripper=gripper_open),
                right=ArmTarget(pose=r_mid, gripper=gripper_open),
            ),
        )
        idx += 1

    sh = float(spread_half)
    l2, r2 = l_mid, r_mid
    if abs(sh) >= 1e-12:
        ux, uy = _lr_unit_xy_left_from_right(l_mid, r_mid)
        l2 = _pose_translate_copy(l_mid, ux * sh, uy * sh, 0.0)
        r2 = _pose_translate_copy(r_mid, -ux * sh, -uy * sh, 0.0)
        stages.append(
            StageTarget(
                name=_stage_name(stage_prefix, idx, PLACE_RELATIVE_SUFFIXES[3]),
                left=ArmTarget(pose=l2, gripper=gripper_open),
                right=ArmTarget(pose=r2, gripper=gripper_open),
                hold_current_z=True,
            ),
        )
        idx += 1

    rx, ry, rz = retreat_xyz
    l3 = _pose_translate_copy(l2, rx, ry, rz)
    r3 = _pose_translate_copy(r2, rx, ry, rz)

    stages.append(
        StageTarget(
            name=_stage_name(stage_prefix, idx, PLACE_RELATIVE_SUFFIXES[4]),
            left=ArmTarget(pose=l3, gripper=gripper_open),
            right=ArmTarget(pose=r3, gripper=gripper_open),
        ),
    )
    if body_pose is not None:
        for stage in stages:
            stage.body_pose = body_pose
            stage.body_frame_id = body_frame_id
    return _stages_with_output_frame_id(stages, output_frame_id)


def build_bimanual_slide_in_sequence(
    *,
    left_current: Pose,
    right_current: Pose,
    slide_in_arm: str,
    slide_in_offset: float,
    spread_half: float,
    retreat_xyz: tuple[float, float, float],
    gripper_open: float,
    gripper_closed: float,
    slide_in_margin: float = 0.01,
    slide_in_inner_clear: float = 0.055,
    slide_in_bumper_z_drop: float = 0.05,
    slide_in_push_lift_z: float = 0.0,
    push_xy_delta: tuple[float, float] | None = None,
    push_end_pose_tol_pos: float | None = None,
    live_trim_fn: Callable[[StageTarget], bool] | None = None,
    push: str = "arm",
    stage_prefix: str = "PlaceRel",
    output_frame_id: str | None = None,
    body_pose: Any | None = None,
    body_frame_id: str | None = None,
) -> list[StageTarget]:
    """放箱后的推入序列，基于**实时**左右末端位姿。

    放置结束时内侧手已张开、外侧手仍抓住，箱子偏出格 ``slide_in_offset``。
    ``slide_in_arm`` 为外侧手，推入方向 = 朝向对侧手（与「右→左」单位向量相反）。

    1. ``3-InnerClearOpen``：内侧手向外回收 ``slide_in_inner_clear``，离开沟槽；外侧手保持抓住。
    2. ``4-InnerRetreatOpen``：内侧手按 ``retreat_xyz`` 收起，避免挡住推入。
    3. ``push == "arm"``：外侧手保持抓住，``5-GraspPushMid`` → ``6-GraspPushEnd`` 把箱子推进
       ``slide_in_offset``。手已经抓在箱侧，推入行程就是落箱时偏出格的距离。
       ``slide_in_margin`` 是推板从箱外接触时的终点余量，抓着推时再减掉会让箱子停在格外。
       推到位后箱子还被外侧手吊着，离托盘约 12 mm。``6b-SeatLowerClosed`` 保持抓住并下放 25 mm。
       推入块的到位公差是 15 mm，只下 12 mm 会被当成已经到位，箱子仍悬空。
       再 ``7-ReleaseOuterOpen`` 边松爪边外退离开沟槽、``8-OuterClearOpen``、``9-RetreatOuterOpen``。
       悬空松爪时箱子落下并被手指带回槽外。
       ``push == "base"`` 到第 2 步为止，推入由底盘平移完成。
    """
    arm = str(slide_in_arm or "").strip().lower()
    if arm not in ("left", "right"):
        raise ValueError(f"slide_in_arm must be 'left' or 'right', got {slide_in_arm!r}")
    push_mode = str(push or "arm").strip().lower()
    if push_mode not in ("arm", "base"):
        raise ValueError(f"push must be 'arm' or 'base', got {push!r}")
    slide_s = abs(float(slide_in_offset))
    if slide_s < 1e-6:
        raise ValueError("slide_in_offset must be non-zero")
    ux, uy = _lr_unit_xy_left_from_right(left_current, right_current)
    sign = 1.0 if arm == "left" else -1.0
    out_x, out_y = sign * ux, sign * uy
    margin = max(0.0, min(slide_s * 0.5, float(slide_in_margin)))
    inner_clear = max(0.0, float(slide_in_inner_clear))
    bumper_drop = max(0.0, float(slide_in_bumper_z_drop))
    outer0, inner0 = (left_current, right_current) if arm == "left" else (right_current, left_current)
    sh = float(spread_half)
    clear_dist = abs(sh) if abs(sh) >= 1e-12 else 0.08
    # 抓着推：外侧手从落箱沟槽出发，行程等于箱子偏出量。margin 只约束旧推板终点。
    push_dist = slide_s
    # bumper_drop / margin 仍由调用方传入；可选 slide_in_push_lift_z 在抓着横推时轻微抬起，
    # 避免 L1+ 叠放时箱底嵌合裙边刮卡在下层箱口（11 mm 嵌套台阶）上。
    push_lift = max(0.0, float(slide_in_push_lift_z))
    _ = (bumper_drop, margin)

    inner_clear_pose = _pose_translate_copy(inner0, -out_x * inner_clear, -out_y * inner_clear, 0.0)
    rx, ry, rz = retreat_xyz
    inner_retreat_pose = _pose_translate_copy(inner_clear_pose, rx, ry, rz)
    if push_xy_delta is not None:
        push_dx, push_dy = float(push_xy_delta[0]), float(push_xy_delta[1])
    else:
        push_dx, push_dy = -out_x * push_dist, -out_y * push_dist
    # Lift clear of the lower crate rim early (0.15 horizontal fraction) when push_lift > 0 so the
    # crate bottom foot does not drag across the lower TopLip and deflect orthogonally in Y.
    mid_frac = 0.15 if push_lift > 1e-4 else 0.5
    outer_push_mid = _pose_translate_copy(outer0, mid_frac * push_dx, mid_frac * push_dy, push_lift)
    outer_push_end = _pose_translate_copy(outer0, push_dx, push_dy, push_lift)
    outer_clear = _pose_translate_copy(
        outer_push_end, out_x * (clear_dist + 0.03), out_y * (clear_dist + 0.03), -push_lift
    )
    outer_retreat_pose = _pose_translate_copy(outer_clear, rx, ry, rz)

    def _pair(
        outer_pose: Pose, outer_grip: float, inner_pose: Pose, inner_grip: float,
    ) -> tuple[ArmTarget, ArmTarget]:
        outer_t = ArmTarget(pose=_clone_pose_msg(outer_pose), gripper=outer_grip)
        inner_t = ArmTarget(pose=_clone_pose_msg(inner_pose), gripper=inner_grip)
        return (outer_t, inner_t) if arm == "left" else (inner_t, outer_t)

    stages: list[StageTarget] = []
    lt, rt = _pair(outer0, gripper_closed, inner_clear_pose, gripper_open)
    stages.append(
        StageTarget(
            name=_stage_name(stage_prefix, 3, "InnerClearOpen"),
            left=lt,
            right=rt,
            hold_current_z=True,
            # 内侧手离开沟槽后，被卡住的爪子才能继续张开。推入前等到内侧手全开。
            wait_gripper_settle=True,
            wait_gripper_open_min=0.98,
        )
    )
    lt, rt = _pair(outer0, gripper_closed, inner_retreat_pose, gripper_open)
    stages.append(
        StageTarget(name=_stage_name(stage_prefix, 4, "InnerRetreatOpen"), left=lt, right=rt)
    )
    if push_mode == "arm":
        outer_seat_lower = _pose_translate_copy(
            outer_push_end, 0.0, 0.0, -(0.020 + push_lift)
        )
        lt, rt = _pair(outer_push_mid, gripper_closed, inner_retreat_pose, gripper_open)
        stages.append(StageTarget(name=_stage_name(stage_prefix, 5, "GraspPushMid"), left=lt, right=rt))
        lt, rt = _pair(outer_push_end, gripper_closed, inner_retreat_pose, gripper_open)
        stages.append(
            StageTarget(
                name=_stage_name(stage_prefix, 6, "GraspPushEnd"),
                left=lt,
                right=rt,
                pose_tol_pos=push_end_pose_tol_pos,
                blend_ratio=0.10,
            )
        )
        # 推入时箱子仍被外侧手吊离托盘。先等 5->6 水平对准到 <= push_end_pose_tol_pos 后，
        # 可选在 6a-LiveTrimClosed 根据实时箱底位姿补偿单臂推入打滑，再以精确目标 XY 独立垂直下放。
        lt, rt = _pair(outer_push_end, gripper_closed, inner_retreat_pose, gripper_open)
        if live_trim_fn is not None:
            stages.append(
                StageTarget(
                    name=f"{stage_prefix}-6a-LiveTrimClosed",
                    left=lt,
                    right=rt,
                    pose_tol_pos=0.013,
                    movel_duration=0.45,
                    no_trajectory_merge=True,
                    pre_execute_fn=live_trim_fn,
                )
            )
        lt, rt = _pair(outer_seat_lower, gripper_closed, inner_retreat_pose, gripper_open)
        stages.append(
            StageTarget(
                name=f"{stage_prefix}-6b-SeatLowerClosed",
                left=lt,
                right=rt,
                pose_tol_pos=0.015,
                no_trajectory_merge=True,
            )
        )
        # 外侧手还抓在沟槽里。原地张开时手指会顶住沟槽壁，箱子被顶离槽位。
        # 松爪的同时沿离开箱子的方向外退，手指边张开边离开沟槽。
        lt, rt = _pair(outer_clear, gripper_open, inner_retreat_pose, gripper_open)
        stages.append(
            StageTarget(
                name=f"{stage_prefix}-7-ReleaseOuterOpen",
                left=lt,
                right=rt,
                wait_gripper_settle=True,
                wait_gripper_open_min=0.98,
                skip_arrival_check=True,
            )
        )
        lt, rt = _pair(outer_clear, gripper_open, inner_retreat_pose, gripper_open)
        stages.append(StageTarget(name=_stage_name(stage_prefix, 8, "OuterClearOpen"), left=lt, right=rt))
        lt, rt = _pair(outer_retreat_pose, gripper_open, inner_retreat_pose, gripper_open)
        stages.append(
            StageTarget(
                name=_stage_name(stage_prefix, 9, "RetreatOuterOpen"),
                left=lt,
                right=rt,
                wait_gripper_settle=True,
                wait_gripper_open_min=0.98,
            )
        )
    if body_pose is not None:
        for stage in stages:
            stage.body_pose = body_pose
            stage.body_frame_id = body_frame_id
    return _stages_with_output_frame_id(stages, output_frame_id)


# ---------------------------------------------------------------------------
# Executor helpers
# ---------------------------------------------------------------------------

def _clone_pose_msg(pose: Any) -> Any:
    out = type(pose)()
    out.position.x = float(pose.position.x)
    out.position.y = float(pose.position.y)
    out.position.z = float(pose.position.z)
    out.orientation.x = float(pose.orientation.x)
    out.orientation.y = float(pose.orientation.y)
    out.orientation.z = float(pose.orientation.z)
    out.orientation.w = float(pose.orientation.w)
    return out


def _apply_hold_current_pose(interface: ROS2RobotInterface, stage: StageTarget) -> None:
    """闭爪段改发当前反馈位姿，避免把还没走到的靠近点再命令一次。"""
    if not stage.hold_current_pose:
        if not stage.hold_current_z:
            return
        for side, handler in (
            ("left", interface.left_arm_handler),
            ("right", interface.right_arm_handler),
        ):
            arm_target = getattr(stage, side)
            if arm_target is None or handler is None:
                continue
            current = handler.get_pose()
            if current is None:
                continue
            target_frame = str(stage.frame_id or "").strip()
            cur_frame_raw = handler.get_frame_id() if hasattr(handler, "get_frame_id") else None
            cur_frame = str(cur_frame_raw or "").strip()
            if (
                target_frame
                and cur_frame
                and target_frame != cur_frame
                and hasattr(interface, "transform_pose")
            ):
                transformed = interface.transform_pose(current, cur_frame, target_frame, timeout=1.0)
                if transformed is not None:
                    current = transformed
            cloned = _clone_pose_msg(arm_target.pose)
            cloned.position.z = float(current.position.z)
            arm_target.pose = cloned
        logger.info("[Stage] %s hold_current_z", stage.name)
        return
    held_frame: str | None = None
    for side, handler in (
        ("left", interface.left_arm_handler),
        ("right", interface.right_arm_handler),
    ):
        arm_target = getattr(stage, side)
        if arm_target is None or handler is None:
            continue
        current = handler.get_pose()
        if current is None:
            logger.warning("[Stage] %s hold_current_pose: %s pose unavailable", stage.name, side)
            continue
        arm_target.pose = _clone_pose_msg(current)
        frame_id = handler.get_frame_id() if hasattr(handler, "get_frame_id") else None
        frame_id = str(frame_id).strip() if frame_id else ""
        if frame_id:
            if held_frame is not None and held_frame != frame_id:
                logger.warning(
                    "[Stage] %s hold_current_pose: left frame %s != right frame %s",
                    stage.name,
                    held_frame,
                    frame_id,
                )
            held_frame = frame_id
    if held_frame:
        stage.frame_id = held_frame
    sh = float(stage.hold_current_pose_spread_half)
    if abs(sh) >= 1e-12 and stage.left is not None and stage.right is not None:
        ux, uy = _lr_unit_xy_left_from_right(stage.left.pose, stage.right.pose)
        stage.left.pose = _pose_translate_copy(stage.left.pose, ux * sh, uy * sh, 0.0)
        stage.right.pose = _pose_translate_copy(stage.right.pose, -ux * sh, -uy * sh, 0.0)
    dz = float(stage.hold_current_pose_dz)
    if abs(dz) >= 1e-12:
        if stage.left is not None:
            stage.left.pose = _pose_translate_copy(stage.left.pose, 0.0, 0.0, dz)
        if stage.right is not None:
            stage.right.pose = _pose_translate_copy(stage.right.pose, 0.0, 0.0, dz)
    logger.info("[Stage] %s hold_current_pose frame=%s", stage.name, stage.frame_id)


def _send_arm_targets(
    interface: ROS2RobotInterface,
    stage: StageTarget,
    send_mode: SendMode,
    frame_id: str,
) -> None:
    if send_mode == SendMode.DUAL_ARM_STAMPED and stage.left and stage.right:
        interface.send_dual_arm_target_stamped(
            stage.left.pose,
            stage.right.pose,
            frame_id,
            body_pose=stage.body_pose,
            body_frame_id=stage.body_frame_id or "base_footprint",
        )
        return

    use_stamped = send_mode in (SendMode.STAMPED, SendMode.DUAL_ARM_STAMPED)
    if stage.left:
        if use_stamped:
            interface.left_arm_handler.send_target_stamped(frame_id, stage.left.pose)
        else:
            interface.left_arm_handler.send_target(stage.left.pose)
    if stage.right and interface.right_arm_handler:
        if use_stamped:
            interface.right_arm_handler.send_target_stamped(frame_id, stage.right.pose)
        else:
            interface.right_arm_handler.send_target(stage.right.pose)


def _send_one_gripper_command(handler: Any, gripper: float, gripper_mode: GripperMode) -> None:
    """Send gripper target; prefer ``target_percent`` when the handler exposes it."""
    g = float(gripper)
    if gripper_mode == GripperMode.TARGET_COMMAND:
        if getattr(handler, "target_percent_pub", None) is not None:
            handler.send_position_percent(g)
            return
        if g >= 1.0 - 1e-6:
            handler.send_target_command(1)
            return
        if g <= 1e-6:
            handler.send_target_command(0)
            return
        if getattr(handler, "command_pub", None) is not None:
            cfg = handler.config
            lo = float(cfg.gripper_min_position)
            hi = float(cfg.gripper_max_position)
            handler.send_joint_positions(lo + g * (hi - lo))
            return
        handler.send_target_command(1 if g >= 0.5 else 0)
        return
    handler.send_joint_positions(g)


def _send_gripper_commands(
    interface: ROS2RobotInterface,
    stage: StageTarget,
    gripper_mode: GripperMode,
) -> None:
    if stage.skip_gripper_command:
        return
    if stage.left and interface.left_gripper_handler:
        _send_one_gripper_command(
            interface.left_gripper_handler, stage.left.gripper, gripper_mode
        )
    if stage.right and interface.right_gripper_handler:
        _send_one_gripper_command(
            interface.right_gripper_handler, stage.right.gripper, gripper_mode
        )


# ---------------------------------------------------------------------------
# Main executor
# ---------------------------------------------------------------------------

def pose_tol_ori_to_orient_deg(pose_tol_ori: float | None) -> float | None:
    """将 ``QueueSliceCommon.pose_tol_ori``（四元数距离 ``1-|dot|``）转为 handler 使用的角度（度）。

    ``ArmHandler.check_arrival`` 的 ``orient_threshold`` 单位是度。
    若传入值 ``> 1``，视为已是度（兼容误填），原样返回。
    """
    if pose_tol_ori is None:
        return None
    try:
        d = float(pose_tol_ori)
    except (TypeError, ValueError):
        return None
    if d > 1.0:
        return d
    d = max(0.0, min(1.0, d))
    abs_dot = max(0.0, min(1.0, 1.0 - d))
    return math.degrees(2.0 * math.acos(abs_dot))


def _timeout_diag(interface: Any, part: str) -> str:
    """超时诊断：目标-当前的位置差向量（mm，与手臂位姿同系）和夹爪开度；取不到就返回空串。

    看差向量的方向能区分“被挡住”（只差在运动方向上）和“够不着/姿态不可行”（差向量乱指）。
    """
    side = "left" if part.startswith("left") else "right"
    out = ""
    try:
        handler = getattr(interface, f"{side}_arm_handler", None)
        cur = handler.get_pose() if handler is not None else None
        tgt = handler.get_target_pose() if handler is not None else None
        if cur is not None and tgt is not None:
            d = (
                (tgt.position.x - cur.position.x) * 1000.0,
                (tgt.position.y - cur.position.y) * 1000.0,
                (tgt.position.z - cur.position.z) * 1000.0,
            )
            out += f" target-current=({d[0]:+.1f},{d[1]:+.1f},{d[2]:+.1f})mm"
    except Exception:
        pass
    try:
        lo, ro = _live_gripper_open_fractions(interface)
        frac = lo if side == "left" else ro
        if frac is not None:
            out += f" gripper_open={frac:.2f}"
    except Exception:
        pass
    return out


def _live_gripper_open_fractions(interface: Any) -> tuple[float | None, float | None]:
    """Read live [0, 1] open fraction (0=closed, 1=open) for left & right grippers."""
    if interface is None:
        return None, None
    latest_js = getattr(interface, "latest_joint_state", None)
    raw_by_side: dict[str, float] = {}
    if isinstance(latest_js, Mapping):
        names = latest_js.get("names") or latest_js.get("name") or ()
        positions = latest_js.get("positions") or latest_js.get("position") or ()
        for jname, jpos in zip(names, positions):
            lname = str(jname).lower()
            if "gripper" not in lname:
                continue
            if "left_" in lname or lname.startswith("left"):
                raw_by_side["left"] = float(jpos)
            elif "right_" in lname or lname.startswith("right"):
                raw_by_side["right"] = float(jpos)

    out: dict[str, float | None] = {"left": None, "right": None}
    for side in ("left", "right"):
        handler = getattr(interface, f"{side}_gripper_handler", None)
        pos = raw_by_side.get(side)
        if pos is None and handler is not None:
            hist = getattr(handler, "position_history", None)
            if hist:
                try:
                    pos = float(hist[-1])
                except (TypeError, ValueError):
                    pos = None
        if pos is None or handler is None:
            continue
        cfg = getattr(handler, "config", None)
        lo = getattr(cfg, "gripper_min_position", None)
        hi = getattr(cfg, "gripper_max_position", None)
        if lo is None or hi is None or abs(float(hi) - float(lo)) <= 1e-9:
            continue
        frac = (float(pos) - float(lo)) / (float(hi) - float(lo))
        out[side] = max(0.0, min(1.0, frac))
    return out["left"], out["right"]


def _wait_gripper_open_barrier(
    *,
    interface: Any,
    stage: StageTarget,
    arrival_poll: float,
    gripper_action_wait: float,
    time_now_fn: Callable[[], float],
    sleep_fn: Callable[[float], None],
) -> None:
    eff_wait = (
        float(stage.wait_gripper_timeout)
        if stage.wait_gripper_timeout is not None
        else float(gripper_action_wait)
    )
    wait_s = max(0.0, eff_wait)
    if wait_s <= 0.0:
        return
    min_open = stage.wait_gripper_open_min
    open_indices = [
        idx
        for idx, arm_t in ((0, stage.left), (1, stage.right))
        if arm_t is not None and not arm_t.skip_gripper_command and float(arm_t.gripper) >= 0.5
    ]
    close_indices = [
        idx
        for idx, arm_t in ((0, stage.left), (1, stage.right))
        if arm_t is not None and not arm_t.skip_gripper_command and float(arm_t.gripper) < 0.5
    ]
    use_open_barrier = min_open is not None and bool(open_indices)
    # Remote close barrier: wait at least 0.35s for jaw travel/contact, then exit
    # once every closing gripper stays within 0.5 mm for 3 polls.
    close_min_wait = 0.35
    close_delta_tol = 0.006
    close_stable_req = 3
    use_close_barrier = (not use_open_barrier) and bool(close_indices) and wait_s > close_min_wait
    if not use_open_barrier and not use_close_barrier:
        sleep_fn(wait_s)
        return
    t0 = float(time_now_fn())
    deadline = t0 + wait_s
    poll_dt = max(0.01, min(float(arrival_poll), 0.05))
    elapsed_fallback = 0.0
    prev_fr: tuple[float | None, float | None] | None = None
    stable_ticks = 0
    while True:
        fr = _live_gripper_open_fractions(interface)
        now = float(time_now_fn())
        eff_elapsed = max(now - t0, elapsed_fallback)
        if use_open_barrier:
            if all(fr[i] is not None and fr[i] >= float(min_open) for i in open_indices):
                return
        elif use_close_barrier:
            if all(fr[i] is not None for i in close_indices):
                if (
                    eff_elapsed >= close_min_wait
                    and prev_fr is not None
                    and all(
                        prev_fr[i] is not None
                        and abs(float(fr[i]) - float(prev_fr[i])) <= close_delta_tol
                        for i in close_indices
                    )
                ):
                    stable_ticks += 1
                    if stable_ticks >= close_stable_req:
                        return
                else:
                    stable_ticks = 0
            else:
                stable_ticks = 0
            prev_fr = fr
        rem = deadline - now
        if rem <= 0.0 or elapsed_fallback >= wait_s:
            return
        step = min(poll_dt, rem, max(0.0, wait_s - elapsed_fallback))
        if step <= 0.0:
            return
        sleep_fn(step)
        elapsed_fallback += step


def _pose_xyz_tuple(pose: Any) -> tuple[float, float, float] | None:
    pos = getattr(pose, "position", None)
    if pos is None:
        return None
    try:
        x, y, z = float(pos.x), float(pos.y), float(pos.z)
    except (TypeError, ValueError, AttributeError):
        return None
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return None
    return (x, y, z)


def _wait_arm_arrive_and_settle(
    *,
    interface: ROS2RobotInterface,
    part: str,
    timeout: float,
    poll_period: float,
    time_now_fn: Callable[[], float],
    sleep_fn: Callable[[float], None],
    arm_pose_threshold: float | None,
    arm_orient_threshold: float | None,
    settle_window: float,
    settle_pos_tol: float,
    on_poll: Callable[[dict[str, Any] | None, float], None] | None = None,
) -> dict[str, Any]:
    """Wait until ``part`` enters arrival threshold and EE drift stays <= ``settle_pos_tol`` for ``settle_window``."""
    t0 = float(time_now_fn())
    first = interface.wait_until_arrive(
        part=part,
        timeout=timeout,
        poll_period=poll_period,
        time_now_fn=time_now_fn,
        sleep_fn=sleep_fn,
        arm_pose_threshold=arm_pose_threshold,
        arm_orient_threshold=arm_orient_threshold,
        on_poll=on_poll,
    )
    if settle_window <= 0.0 or not first.get("arrived", False):
        return first

    side = "left" if part.startswith("left") else "right"
    handler = getattr(interface, f"{side}_arm_handler", None)
    if handler is None or not hasattr(handler, "get_pose") or not hasattr(interface, "check_arrive"):
        return first
    probe = interface.check_arrive(
        part=part,
        arm_pose_threshold=arm_pose_threshold,
        arm_orient_threshold=arm_orient_threshold,
    )
    if not isinstance(probe, dict):
        return first
    init_xyz = _pose_xyz_tuple(handler.get_pose())
    if init_xyz is None:
        return first

    poll_dt = max(0.01, min(float(poll_period), 0.05))
    anchor_t: float | None = float(time_now_fn())
    anchor_xyz: tuple[float, float, float] | None = init_xyz
    last_res: dict[str, Any] | None = probe

    while True:
        now = float(time_now_fn())
        elapsed = now - t0
        if elapsed > timeout:
            return {"arrived": False, "elapsed": elapsed, "result": last_res}
        sleep_fn(min(poll_dt, max(0.01, timeout - elapsed + 1e-3)))
        now = float(time_now_fn())
        elapsed = now - t0

        res = interface.check_arrive(
            part=part,
            arm_pose_threshold=arm_pose_threshold,
            arm_orient_threshold=arm_orient_threshold,
        )
        if not isinstance(res, dict):
            return first
        last_res = res
        if on_poll is not None:
            try:
                on_poll(res, elapsed)
            except Exception:
                pass
        in_tol = bool(res.get("arrived", False))
        cur_xyz = _pose_xyz_tuple(handler.get_pose())

        if not in_tol or cur_xyz is None:
            anchor_t = None
            anchor_xyz = None
            if elapsed >= timeout:
                return {"arrived": False, "elapsed": elapsed, "result": last_res}
            continue

        if anchor_t is None or anchor_xyz is None:
            anchor_t = now
            anchor_xyz = cur_xyz
            continue

        if math.dist(cur_xyz, anchor_xyz) > settle_pos_tol:
            anchor_t = now
            anchor_xyz = cur_xyz
            if elapsed >= timeout:
                return {"arrived": False, "elapsed": elapsed, "result": last_res}
            continue

        if now - anchor_t >= settle_window:
            return {"arrived": True, "elapsed": elapsed, "result": last_res, "settled": True}


def _pose_lin_ang_dist(a: Pose, b: Pose) -> tuple[float, float]:
    """Return ``(linear_dist_m, angular_dist_rad)`` between two ``Pose`` messages."""
    d_lin = math.sqrt(
        (float(b.position.x) - float(a.position.x)) ** 2
        + (float(b.position.y) - float(a.position.y)) ** 2
        + (float(b.position.z) - float(a.position.z)) ** 2
    )
    dot = abs(
        float(a.orientation.x) * float(b.orientation.x)
        + float(a.orientation.y) * float(b.orientation.y)
        + float(a.orientation.z) * float(b.orientation.z)
        + float(a.orientation.w) * float(b.orientation.w)
    )
    d_ang = 2.0 * math.acos(max(0.0, min(1.0, dot)))
    return d_lin, d_ang


def _stage_arm_signature(stage: StageTarget, default_frame_id: str) -> tuple[bool, bool, str, float | None, float | None]:
    eff_frame = stage.frame_id if stage.frame_id is not None else default_frame_id
    l_g = None if stage.left is None else (None if stage.left.skip_gripper_command else float(stage.left.gripper))
    r_g = None if stage.right is None else (None if stage.right.skip_gripper_command else float(stage.right.gripper))
    return (stage.left is not None, stage.right is not None, eff_frame, l_g, r_g)


def _stage_eligible_for_cartesian_traj(stage: StageTarget) -> bool:
    return (
        (stage.left is not None or stage.right is not None)
        and not stage.hold_current_pose
        and not stage.hold_current_z
        and not stage.no_trajectory_merge
        and stage.pre_execute_fn is None
        and stage.skip_if_grippers_open_min is None
        and not stage.skip_arrival_check
        and stage.body_pose is None
    )


def _arm_moved_between(prev_stage: StageTarget | None, stage: StageTarget) -> tuple[bool, bool]:
    """Return ``(left_moved, right_moved)`` compared against ``prev_stage`` (True if no prior pose)."""
    l_moved = stage.left is not None
    r_moved = stage.right is not None
    if prev_stage is not None:
        if stage.left is not None and prev_stage.left is not None:
            dl, da = _pose_lin_ang_dist(prev_stage.left.pose, stage.left.pose)
            l_moved = dl >= 2e-3 or da >= 5e-3
        if stage.right is not None and prev_stage.right is not None:
            dr, da = _pose_lin_ang_dist(prev_stage.right.pose, stage.right.pose)
            r_moved = dr >= 2e-3 or da >= 5e-3
    return l_moved, r_moved


def _partition_cartesian_runs(
    sequence: list[StageTarget],
    *,
    default_frame_id: str,
) -> list[list[StageTarget]]:
    """Group contiguous stages eligible for a single multi-waypoint ``CartesianTrajectory`` call.

    Never merges across an active-arm handoff (e.g., inner-arm retreat followed by outer-arm push),
    so sequential hand-clearance dependencies are strictly preserved.
    """
    runs: list[list[StageTarget]] = []
    cur: list[StageTarget] = []
    cur_sig: tuple[bool, bool, str, float | None, float | None] | None = None
    cur_move_mask: tuple[bool, bool] | None = None
    prev_stage: StageTarget | None = None

    for stage in sequence:
        move_mask = _arm_moved_between(prev_stage, stage)
        if not _stage_eligible_for_cartesian_traj(stage):
            if cur:
                runs.append(cur)
                cur = []
                cur_sig = None
                cur_move_mask = None
            runs.append([stage])
            prev_stage = stage
            continue
        sig = _stage_arm_signature(stage, default_frame_id)
        handoff_mismatch = (
            cur_move_mask is not None
            and (move_mask != cur_move_mask)
            and any(cur_move_mask)
            and any(move_mask)
        )
        if cur and (sig != cur_sig or cur[-1].wait_gripper_settle or handoff_mismatch):
            runs.append(cur)
            cur = [stage]
            cur_sig = sig
            cur_move_mask = move_mask
        else:
            cur.append(stage)
            cur_sig = sig
            if cur_move_mask is None:
                cur_move_mask = move_mask
        prev_stage = stage
    if cur:
        runs.append(cur)
    return runs


def _can_use_cartesian_trajectory_action(interface: Any) -> bool:
    client = getattr(interface, "cartesian_trajectory_action_client", None)
    fn = getattr(interface, "execute_cartesian_trajectory_action", None)
    return client is not None and callable(fn)


def _pose_in_frame_best_effort(
    interface: Any,
    pose: Pose,
    src_frame: str | None,
    dst_frame: str | None,
) -> Pose:
    s = str(src_frame or "").strip()
    d = str(dst_frame or "").strip()
    if not s or not d or s == d:
        return pose
    tf_fn = getattr(interface, "transform_pose", None)
    if callable(tf_fn):
        try:
            moved = tf_fn(pose, s, d, timeout=0.5)
            if moved is not None:
                return moved
        except Exception:  # noqa: BLE001
            pass
    return pose


def _wait_live_pose_within(
    *,
    interface: Any,
    part: str,
    target_pose: Pose,
    target_frame_id: str,
    timeout: float,
    poll_period: float,
    time_now_fn: Callable[[], float],
    sleep_fn: Callable[[float], None],
    arm_pose_threshold: float | None,
    arm_orient_threshold: float | None,
    settle_window: float,
    settle_pos_tol: float,
) -> dict[str, Any]:
    """Verify final EE pose against ``target_pose`` after a ``CartesianTrajectory`` finishes."""
    side = "left" if part.startswith("left") else "right"
    handler = getattr(interface, f"{side}_arm_handler", None)
    if handler is None or not hasattr(handler, "get_pose"):
        return {"arrived": True, "elapsed": 0.0, "result": {}}
    handler_frame = handler.get_frame_id() if hasattr(handler, "get_frame_id") else None
    cmp_target = _pose_in_frame_best_effort(interface, target_pose, target_frame_id, handler_frame)
    pos_tol = float(arm_pose_threshold) if arm_pose_threshold is not None else 0.02
    ori_deg_tol = float(arm_orient_threshold) if arm_orient_threshold is not None else 5.0
    poll_dt = max(0.01, min(float(poll_period), 0.05))
    t0 = float(time_now_fn())
    anchor_t: float | None = None
    anchor_xyz: tuple[float, float, float] | None = None
    last_d = 0.0
    last_deg = 0.0
    while True:
        cur = handler.get_pose()
        now = float(time_now_fn())
        elapsed = now - t0
        if cur is not None:
            d_lin, d_ang = _pose_lin_ang_dist(cur, cmp_target)
            last_d, last_deg = d_lin, math.degrees(d_ang)
            in_tol = d_lin <= pos_tol and last_deg <= ori_deg_tol
            if in_tol:
                if settle_window <= 0.0:
                    return {
                        "arrived": True,
                        "elapsed": elapsed,
                        "result": {"arrived": True, "position_distance": d_lin, "orientation_angle_deg": last_deg},
                    }
                cur_xyz = _pose_xyz_tuple(cur)
                if cur_xyz is None:
                    return {
                        "arrived": True,
                        "elapsed": elapsed,
                        "result": {"arrived": True, "position_distance": d_lin, "orientation_angle_deg": last_deg},
                    }
                if anchor_t is None or anchor_xyz is None or math.dist(cur_xyz, anchor_xyz) > settle_pos_tol:
                    anchor_t = now
                    anchor_xyz = cur_xyz
                elif now - anchor_t >= settle_window:
                    return {
                        "arrived": True,
                        "elapsed": elapsed,
                        "settled": True,
                        "result": {"arrived": True, "position_distance": d_lin, "orientation_angle_deg": last_deg},
                    }
            else:
                anchor_t = None
                anchor_xyz = None
        if elapsed >= timeout:
            return {
                "arrived": False,
                "elapsed": elapsed,
                "result": {"arrived": False, "position_distance": last_d, "orientation_angle_deg": last_deg},
            }
        sleep_fn(min(poll_dt, max(0.01, timeout - elapsed + 1e-3)))


def _try_execute_cartesian_trajectory_run(
    *,
    interface: ROS2RobotInterface,
    run: list[StageTarget],
    frame_id: str,
    gripper_mode: GripperMode,
    arrival_timeout: float,
    arrival_poll: float,
    time_now_fn: Callable[[], float],
    sleep_fn: Callable[[float], None],
    gripper_action_wait: float,
    pose_tol_pos: float | None,
    arm_orient_threshold: float | None,
    settle_window: float,
    settle_pos_tol: float,
    blend_ratio: float,
    max_linear_velocity: float,
    max_angular_velocity: float,
    on_stage_start: Callable[[str, StageTarget], None] | None,
    on_stage_end: Callable[[str, dict[str, Any], dict[str, Any]], None] | None,
    on_arrival_timeout: str,
    warn_prefix: str,
) -> bool:
    """Attempt to execute ``run`` (>= 2 stages) as one continuous ``CartesianTrajectory`` action.

    Returns ``True`` if executed via ``CartesianTrajectory``, or ``False`` if the caller should
    fall back to standard stage-by-stage execution.
    """
    eff_frame = run[0].frame_id if run[0].frame_id is not None else frame_id
    has_left = run[0].left is not None
    has_right = run[0].right is not None
    lh = getattr(interface, "left_arm_handler", None)
    rh = getattr(interface, "right_arm_handler", None)
    cur_l_raw = lh.get_pose() if (has_left and lh is not None and hasattr(lh, "get_pose")) else None
    cur_r_raw = rh.get_pose() if (has_right and rh is not None and hasattr(rh, "get_pose")) else None
    cur_l = (
        _pose_in_frame_best_effort(
            interface, cur_l_raw, lh.get_frame_id() if hasattr(lh, "get_frame_id") else None, eff_frame
        )
        if cur_l_raw is not None
        else None
    )
    cur_r = (
        _pose_in_frame_best_effort(
            interface, cur_r_raw, rh.get_frame_id() if hasattr(rh, "get_frame_id") else None, eff_frame
        )
        if cur_r_raw is not None
        else None
    )

    # Determine which arm(s) actually move across this run; omit a completely stationary companion
    # arm (whose planned waypoints are identical) so lina_planning never receives zero-length segments.
    def _arm_has_motion(poses: list[Pose]) -> bool:
        if len(poses) < 2:
            return bool(poses)
        ref = poses[0]
        for p in poses[1:]:
            dl, da = _pose_lin_ang_dist(ref, p)
            if dl >= 2e-3 or da >= 5e-3:
                return True
        return False

    all_left = [s.left.pose for s in run if s.left is not None] if has_left else []
    all_right = [s.right.pose for s in run if s.right is not None] if has_right else []
    move_left = has_left and _arm_has_motion(all_left)
    move_right = has_right and _arm_has_motion(all_right)
    if not (move_left or move_right):
        return False
    left_poses: list[Pose] = all_left if move_left else []
    right_poses: list[Pose] = all_right if move_right else []

    stamps: list[float] = []
    t_acc = 0.0
    v_lin = max(0.05, float(max_linear_velocity))
    v_ang = max(0.20, float(max_angular_velocity))
    prev_l = cur_l
    prev_r = cur_r
    for i, st in enumerate(run):
        seg_d = 0.0
        seg_a = 0.0
        if move_left and st.left is not None:
            if prev_l is not None:
                dl, da = _pose_lin_ang_dist(prev_l, st.left.pose)
                if i > 0 and dl < 1e-4 and da < 1e-3:
                    return False
                seg_d = max(seg_d, dl)
                seg_a = max(seg_a, da)
            prev_l = st.left.pose
        if move_right and st.right is not None:
            if prev_r is not None:
                dl, da = _pose_lin_ang_dist(prev_r, st.right.pose)
                if i > 0 and dl < 1e-4 and da < 1e-3:
                    return False
                seg_d = max(seg_d, dl)
                seg_a = max(seg_a, da)
            prev_r = st.right.pose
        if seg_d < 1e-4 and seg_a < 1e-3 and i > 0:
            return False
        est_dt = max(0.22, seg_d / v_lin, seg_a / v_ang)
        if st.movel_duration is not None and float(st.movel_duration) > 0.0:
            est_dt = max(0.20, min(est_dt, float(st.movel_duration)))
        t_acc += est_dt
        stamps.append(t_acc)

    n = len(run)
    default_blend = max(0.0, min(0.50, float(blend_ratio)))
    blends = [
        (0.0 if i == n - 1 else max(0.0, min(0.50, float(run[i].blend_ratio if run[i].blend_ratio is not None else default_blend))))
        for i in range(n)
    ]

    _t0 = time_now_fn()
    _send_gripper_commands(interface, run[0], gripper_mode)
    if on_stage_start is not None:
        on_stage_start(run[0].name, run[0])

    run_label = " -> ".join(s.name for s in run)
    logger.info("[StageTraj] %s (dur=%.2fs, blend=%.2f)", run_label, t_acc, default_blend)

    try:
        res = interface.execute_cartesian_trajectory_action(
            left_poses=left_poses,
            right_poses=right_poses,
            frame_id=eff_frame,
            time_mode=True,
            blend_ratio_percent=blends,
            left_time_from_start=stamps if move_left else None,
            right_time_from_start=stamps if move_right else None,
            max_linear_velocity=v_lin,
            max_angular_velocity=v_ang,
            auto_switch_fsm=True,
            timeout=max(30.0, float(arrival_timeout) * n * 3.0),
            wait_for_server_timeout=1.5,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("[StageTraj] %s failed (%s); falling back to stage-by-stage", run_label, exc)
        return False

    if res is None or not bool(getattr(res, "success", False)):
        msg = getattr(res, "message", "no result") if res is not None else "no result"
        logger.warning("[StageTraj] %s rejected/failed (%s); falling back to stage-by-stage", run_label, msg)
        return False

    last_stage = run[-1]
    stage_pose_tol = last_stage.pose_tol_pos if last_stage.pose_tol_pos is not None else pose_tol_pos
    post_timeout = max(0.5, min(float(arrival_timeout), 3.0))
    arrive_results: dict[str, dict[str, Any]] = {}
    if move_left and last_stage.left is not None:
        arrive_results["left_arm"] = _wait_live_pose_within(
            interface=interface,
            part="left_arm",
            target_pose=last_stage.left.pose,
            target_frame_id=eff_frame,
            timeout=post_timeout,
            poll_period=arrival_poll,
            time_now_fn=time_now_fn,
            sleep_fn=sleep_fn,
            arm_pose_threshold=stage_pose_tol,
            arm_orient_threshold=arm_orient_threshold,
            settle_window=settle_window,
            settle_pos_tol=settle_pos_tol,
        )
    if move_right and last_stage.right is not None:
        arrive_results["right_arm"] = _wait_live_pose_within(
            interface=interface,
            part="right_arm",
            target_pose=last_stage.right.pose,
            target_frame_id=eff_frame,
            timeout=post_timeout,
            poll_period=arrival_poll,
            time_now_fn=time_now_fn,
            sleep_fn=sleep_fn,
            arm_pose_threshold=stage_pose_tol,
            arm_orient_threshold=arm_orient_threshold,
            settle_window=settle_window,
            settle_pos_tol=settle_pos_tol,
        )

    if last_stage.wait_gripper_settle:
        _wait_gripper_open_barrier(
            interface=interface,
            stage=last_stage,
            arrival_poll=arrival_poll,
            gripper_action_wait=gripper_action_wait,
            time_now_fn=time_now_fn,
            sleep_fn=sleep_fn,
        )

    not_arrived = {part: r for part, r in arrive_results.items() if not r.get("arrived", False)}
    timeout_msg: str | None = None
    if not_arrived:
        parts = []
        for part, r in not_arrived.items():
            inner = r.get("result") or {}
            pos_d = inner.get("position_distance")
            ori_deg = inner.get("orientation_angle_deg")
            elapsed = r.get("elapsed", 0.0)
            if isinstance(pos_d, (int, float)) and isinstance(ori_deg, (int, float)):
                parts.append(f"{part} pos_err={float(pos_d) * 1000.0:.1f}mm ori_err={float(ori_deg):.1f}deg ({elapsed:.2f}s)")
            else:
                parts.append(f"{part}(elapsed={elapsed:.2f}s)")
        from robot_action_composer.task_runtime.log_utils import log_warn

        timeout_msg = f"timeout [{last_stage.name}]: {', '.join(parts)}"
        log_warn(timeout_msg)
        logger.debug("%s %s", warn_prefix, timeout_msg)

    from robot_action_composer.task_runtime.log_utils import log_sub as _log_stage_time

    def _fmt_part(part: str, r: dict[str, Any]) -> str:
        side_lbl = part.split("_")[0]
        if not r.get("arrived", False):
            return f"{side_lbl}=TIMEOUT"
        inner = r.get("result") or {}
        pos_d = inner.get("position_distance")
        settled_tag = "+settled" if r.get("settled") else ""
        if isinstance(pos_d, (int, float)):
            return f"{side_lbl}=ok{settled_tag}({float(pos_d) * 1000.0:.1f}mm)"
        return f"{side_lbl}=ok{settled_tag}"

    _arrived = ",".join(_fmt_part(p, r) for p, r in arrive_results.items()) or "no-arrival-check"
    _log_stage_time(
        f"[StageTime] {run_label} (CartesianTraj): {time_now_fn() - _t0:.2f}s ({_arrived})"
    )

    left_arrive = arrive_results.get("left_arm", {"arrived": True})
    right_arrive = arrive_results.get("right_arm", {"arrived": True})
    if on_stage_end is not None:
        for st in run[:-1]:
            on_stage_end(st.name, {"arrived": True}, {"arrived": True})
        on_stage_end(last_stage.name, left_arrive, right_arrive)
    if timeout_msg is not None and on_arrival_timeout == "abort":
        raise RuntimeError(
            f"Arrival {timeout_msg}; aborting (set on_arrival_timeout: warn on this block "
            "or in runtime_defaults to continue)"
        )
    return True


def execute_stage_sequence(
    *,
    interface: ROS2RobotInterface,
    sequence: list[StageTarget],
    send_mode: SendMode = SendMode.UNSTAMPED,
    frame_id: str = "arm_base",
    gripper_mode: GripperMode = GripperMode.TARGET_COMMAND,
    arrival_timeout: float,
    arrival_poll: float,
    time_now_fn: Callable[[], float],
    sleep_fn: Callable[[float], None],
    gripper_action_wait: float,
    left_arrival_guard_stage: str | None = None,
    warn_prefix: str = "Stage timeout",
    pose_tol_pos: float | None = None,
    pose_tol_ori: float | None = None,
    on_arrival_timeout: str = "warn",
    settle_window: float = 0.0,
    settle_pos_tol: float = 0.001,
    cartesian_trajectory: bool = False,
    trajectory_blend_ratio: float = 0.30,
    trajectory_max_linear_velocity: float = 0.45,
    trajectory_max_angular_velocity: float = 1.20,
    on_stage_start: Callable[[str, StageTarget], None] | None = None,
    on_stage_poll: Callable[[str, str, dict[str, Any] | None, float], None] | None = None,
    on_stage_end: Callable[[str, dict[str, Any], dict[str, Any]], None] | None = None,
) -> None:
    """Execute a sequence of :class:`StageTarget` stages.

    Which arms are waited on is determined automatically from which
    :class:`ArmTarget` slots are populated in each stage — no need for
    ``wait_both_arms`` / ``single_arm_part`` parameters.

    After each stage, if :attr:`StageTarget.wait_gripper_settle` is True, calls
    ``sleep_fn(gripper_action_wait)`` so the gripper can finish closing/opening
    (set by built-in pick/place/handover/carry builders; custom stages may set it explicitly).

    ``pose_tol_pos`` / ``pose_tol_ori``（米 / 无量纲姿态距离，与 ``QueueSliceCommon`` 一致）若给出，
    则传给 ``ROS2RobotInterface.wait_until_arrive`` 用于左右臂笛卡尔到位判定；否则使用接口默认阈值。
    ``pose_tol_ori`` 会换算成度再交给 handler（见 :func:`pose_tol_ori_to_orient_deg`）。

    ``on_arrival_timeout``：某段任一臂到位超时时的处理。``"warn"`` 只打 ``[WARN]`` 继续；
    ``"abort"`` 在该段收尾（日志、夹爪等待、``on_stage_end``）后抛 ``RuntimeError`` 中止后续。
    任务队列默认 ``abort``（``runtime_defaults.on_arrival_timeout``，可在块内覆盖）。
    """
    if on_arrival_timeout not in ("warn", "abort"):
        raise ValueError(f"on_arrival_timeout must be 'warn' or 'abort', got {on_arrival_timeout!r}")
    arm_orient_threshold = pose_tol_ori_to_orient_deg(pose_tol_ori)
    last_stage_movel: float | None = None

    use_cart_traj = bool(cartesian_trajectory) and _can_use_cartesian_trajectory_action(interface)
    runs = (
        _partition_cartesian_runs(sequence, default_frame_id=frame_id)
        if use_cart_traj
        else [[s] for s in sequence]
    )

    for run in runs:
        if (
            use_cart_traj
            and len(run) >= 2
            and not (left_arrival_guard_stage and any(s.name == left_arrival_guard_stage for s in run))
        ):
            if _try_execute_cartesian_trajectory_run(
                interface=interface,
                run=run,
                frame_id=frame_id,
                gripper_mode=gripper_mode,
                arrival_timeout=arrival_timeout,
                arrival_poll=arrival_poll,
                time_now_fn=time_now_fn,
                sleep_fn=sleep_fn,
                gripper_action_wait=gripper_action_wait,
                pose_tol_pos=pose_tol_pos,
                arm_orient_threshold=arm_orient_threshold,
                settle_window=settle_window,
                settle_pos_tol=settle_pos_tol,
                blend_ratio=trajectory_blend_ratio,
                max_linear_velocity=trajectory_max_linear_velocity,
                max_angular_velocity=trajectory_max_angular_velocity,
                on_stage_start=on_stage_start,
                on_stage_end=on_stage_end,
                on_arrival_timeout=on_arrival_timeout,
                warn_prefix=warn_prefix,
            ):
                continue

        for stage in run:
            if stage.skip_if_grippers_open_min is not None:
                fr = _live_gripper_open_fractions(interface)
                req_idx = [
                    idx
                    for idx, arm_t in ((0, stage.left), (1, stage.right))
                    if arm_t is not None and float(arm_t.gripper) >= 0.5
                ]
                if req_idx and all(
                    fr[i] is not None and fr[i] >= float(stage.skip_if_grippers_open_min)
                    for i in req_idx
                ):
                    logger.info(
                        "[Stage] %s skipped (grippers already >= %.2f: L=%s R=%s)",
                        stage.name,
                        float(stage.skip_if_grippers_open_min),
                        fr[0],
                        fr[1],
                    )
                    continue
            if stage.pre_execute_fn is not None:
                if stage.pre_execute_fn(stage) is False:
                    logger.info("[Stage] %s skipped (pre_execute_fn)", stage.name)
                    continue
            logger.info("[Stage] %s", stage.name)
            _t_stage0 = time_now_fn()
            # Resolve hold-current targets before notifying hooks so recorded actions
            # match what is actually published.
            _apply_hold_current_pose(interface, stage)
            if on_stage_start is not None:
                on_stage_start(stage.name, stage)

            if stage.movel_duration is not None:
                dur = float(stage.movel_duration)
                if dur > 0.0 and dur != last_stage_movel:
                    arm_ctrl = str(getattr(interface, "arm_controller", "") or "").strip()
                    set_params = getattr(interface, "set_node_parameters", None)
                    if arm_ctrl and callable(set_params):
                        try:
                            set_params(full_node_name=arm_ctrl, parameters={"movel_duration": dur})
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("[Stage] %s failed to set movel_duration=%.3f: %s", stage.name, dur, exc)
                    last_stage_movel = dur

            effective_frame_id = stage.frame_id if stage.frame_id is not None else frame_id
            _send_arm_targets(interface, stage, send_mode, effective_frame_id)
            _send_gripper_commands(interface, stage, gripper_mode)

            arrive_results: dict[str, dict[str, Any]] = {}

            if not stage.skip_arrival_check:
                stage_pose_tol = stage.pose_tol_pos if stage.pose_tol_pos is not None else pose_tol_pos
                if stage.left:
                    arrive_results["left_arm"] = _wait_arm_arrive_and_settle(
                        interface=interface,
                        part="left_arm",
                        timeout=arrival_timeout,
                        poll_period=arrival_poll,
                        time_now_fn=time_now_fn,
                        sleep_fn=sleep_fn,
                        arm_pose_threshold=stage_pose_tol,
                        arm_orient_threshold=arm_orient_threshold,
                        settle_window=settle_window,
                        settle_pos_tol=settle_pos_tol,
                        on_poll=(
                            (lambda _r, _e, _sn=stage.name: on_stage_poll(_sn, "left_arm", _r, _e))
                            if on_stage_poll is not None
                            else None
                        ),
                    )
                if stage.right:
                    # Both targets were sent together, so the second arm only gets the
                    # remaining stage budget (or one immediate state check).
                    remaining = arrival_timeout
                    if stage.left:
                        remaining = max(0.0, arrival_timeout - (time_now_fn() - _t_stage0))
                    arrive_results["right_arm"] = _wait_arm_arrive_and_settle(
                        interface=interface,
                        part="right_arm",
                        timeout=remaining,
                        poll_period=arrival_poll,
                        time_now_fn=time_now_fn,
                        sleep_fn=sleep_fn,
                        arm_pose_threshold=stage_pose_tol,
                        arm_orient_threshold=arm_orient_threshold,
                        settle_window=settle_window,
                        settle_pos_tol=settle_pos_tol,
                        on_poll=(
                            (lambda _r, _e, _sn=stage.name: on_stage_poll(_sn, "right_arm", _r, _e))
                            if on_stage_poll is not None
                            else None
                        ),
                    )

            if stage.wait_gripper_settle:
                _wait_gripper_open_barrier(
                    interface=interface,
                    stage=stage,
                    arrival_poll=arrival_poll,
                    gripper_action_wait=gripper_action_wait,
                    time_now_fn=time_now_fn,
                    sleep_fn=sleep_fn,
                )

            not_arrived = {
                part: r for part, r in arrive_results.items()
                if not r.get("arrived", False)
            }
            timeout_msg: str | None = None
            if not_arrived:
                parts: list[str] = []
                for part, r in not_arrived.items():
                    inner = r.get("result") or {}
                    pos_d = inner.get("position_distance")
                    ori_deg = inner.get("orientation_angle_deg")
                    ori_d = inner.get("orientation_distance")
                    elapsed = r.get("elapsed")
                    if not isinstance(ori_deg, (int, float)) and isinstance(ori_d, (int, float)):
                        ori_deg = math.degrees(2.0 * math.acos(max(0.0, min(1.0, 1.0 - float(ori_d)))))
                    if isinstance(pos_d, (int, float)) and isinstance(ori_deg, (int, float)):
                        parts.append(
                            f"{part} pos_err={float(pos_d) * 1000.0:.1f}mm ori_err={float(ori_deg):.1f}deg ({elapsed:.2f}s)"
                            f"{_timeout_diag(interface, part)}"
                        )
                    else:
                        parts.append(f"{part}(no_feedback, elapsed={elapsed:.2f}s)" if elapsed else f"{part}(no_feedback)")
                from robot_action_composer.task_runtime.log_utils import log_warn

                msg = f"timeout [{stage.name}]: {', '.join(parts)}"
                log_warn(msg)
                logger.debug("%s %s", warn_prefix, msg)
                timeout_msg = msg

            # 每步耗时（仿真秒）：含发送、等到位、夹爪等待。排查“哪一步停得久”看这行。
            from robot_action_composer.task_runtime.log_utils import log_sub as _log_stage_time

            def _fmt_part_status(part: str, r: dict[str, Any]) -> str:
                side_lbl = part.split("_")[0]
                if not r.get("arrived", False):
                    return f"{side_lbl}=TIMEOUT"
                inner = r.get("result") or {}
                pos_d = inner.get("position_distance")
                settled_tag = "+settled" if r.get("settled") else ""
                if isinstance(pos_d, (int, float)):
                    return f"{side_lbl}=ok{settled_tag}({float(pos_d) * 1000.0:.1f}mm)"
                return f"{side_lbl}=ok{settled_tag}"

            _arrived = ",".join(
                _fmt_part_status(part, r)
                for part, r in arrive_results.items()
            ) or "no-arrival-check"
            _log_stage_time(
                f"[StageTime] {stage.name}: {time_now_fn() - _t_stage0:.2f}s ({_arrived})"
            )
            left_arrive = arrive_results.get("left_arm", {"arrived": True})
            right_arrive = arrive_results.get("right_arm", {"arrived": True})

            if (
                on_arrival_timeout == "abort"
                and left_arrival_guard_stage
                and stage.name == left_arrival_guard_stage
                and not left_arrive.get("arrived", False)
            ):
                raise RuntimeError(
                    "Left arm did not arrive at guarded stage; skip subsequent grasp."
                )
            if (
                os.environ.get("RAC_STREAM_TRACE", "").strip().lower() in ("1", "true", "yes")
                and (stage.name.startswith("PlaceRel") or "ParallelPick" in stage.name)
            ):
                def _fmt_ee(handler: Any) -> str:
                    p = handler.get_pose() if handler is not None else None
                    if p is None:
                        return "None"
                    return f"({p.position.x:.3f},{p.position.y:.3f},{p.position.z:.3f})"

                l_str = _fmt_ee(getattr(interface, "left_arm_handler", None))
                r_str = _fmt_ee(getattr(interface, "right_arm_handler", None))
                print(f"[StageTrace] {stage.name}: L_ee={l_str} R_ee={r_str}")
            if on_stage_end is not None:
                on_stage_end(stage.name, left_arrive, right_arrive)
            if timeout_msg is not None and on_arrival_timeout == "abort":
                raise RuntimeError(
                    f"Arrival {timeout_msg}; aborting (set on_arrival_timeout: warn on this block "
                    "or in runtime_defaults to continue)"
                )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__ = [
    "ArmSide",
    "ArmStage",
    "ArmTarget",
    "DirectionVec",
    "GripperMode",
    "SendMode",
    "StageTarget",
    "BIMANUAL_PLACE_SUFFIXES",
    "CARRY_STAGE_SUFFIXES",
    "carry_prepare_offset_is_active",
    "HANDOVER_STAGE_SUFFIXES",
    "PICK_STAGE_SUFFIXES",
    "PLACE_STAGE_SUFFIXES",
    "assign_to_arm",
    "build_bimanual_carry_sequence",
    "build_bimanual_carry_sequence_from_handles",
    "build_bimanual_place_sequence",
    "build_handover_sequence",
    "build_single_arm_pick_sequence",
    "build_single_arm_place_sequence",
    "build_single_arm_return_home_sequence",
    "build_single_arm_slide_in_sequence",
    "compose_bimanual_synchronized_sequence",
    "execute_stage_sequence",
    "pose_tol_ori_to_orient_deg",
]
