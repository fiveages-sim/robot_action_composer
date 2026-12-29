"""单臂队列切片：common / pick / place 三段 dataclass（由结构化配置叠层解析）。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Any

from robot_action_composer.task_runtime.merge.utils import kwargs_for_dataclass


@dataclass(frozen=True)
class QueueSliceCommon:
    """流程级公共字段（臂别、阶段超时、位姿容差等）。"""

    arm: str = "left"
    max_stage_duration: float = 2.0
    pose_tol_pos: float = 0.025
    pose_tol_ori: float = 0.08
    #: 笛卡尔到位超时：``abort`` 抛错中止任务；``warn`` 只告警继续。
    on_arrival_timeout: str = "abort"
    require_orientation_reach: bool = False
    use_object_orientation: bool = False
    gripper_open: float | None = None
    gripper_closed: float | None = None


@dataclass(frozen=True)
class QueueSlicePick:
    """当前工作臂抓取几何（由 ``common.arm`` 决定左/右）。"""

    object_position_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    prepare_offset: tuple[float, float, float] | None = None
    pick_clearance: float = 0.01
    ee_lift_offset: tuple[float, float, float] | None = None
    ee_retreat_offset: tuple[float, float, float] | None = None
    retreat_open_gripper: bool = False
    close_gripper: bool = True
    gripper_closed: float | None = None
    object_prim_path: str = ""
    #: 任务 ``objects`` / ``active_object`` 引用
    object_key: str | None = None
    #: 相对刚体的抓取 frame id（见 objects.grasps）
    grasp_id: str | None = None
    #: 完整抓取 prim path（须为 object_prim_path 子孙）
    grasp_prim_path: str | None = None
    ee_base_orientation: tuple[float, float, float, float] = (-0.7, 0.7, 0.0, 0.0)
    ee_pick_axis: str = "+z"
    ee_pick_direction_vector: tuple[float, float, float] | None = None
    motion_frame_id: str | None = None
    tf_lookup_timeout: float | None = None
    arm_movel_duration: float | None = None
    #: 闭爪段改为发送当前反馈位姿（避免把接近目标再命令一次）。默认开；旧行为可写 false。
    hold_current_pose_on_grasp: bool = True
    #: 本段目标位姿属于哪个末端 link。省略则用机器人 ``ee_target_frame``；写空字符串则本段不换算。
    ee_target_frame: str | None = None
    #: 本段运控跟踪的 link。省略则用机器人 ``ee_command_frame``，再没有则 ``{arm}_tcp``。
    ee_command_frame: str | None = None
    # 标定语义：ee_base / 工具系偏移假定机物 X 对齐；object 时按物体姿态（默认仅 yaw）左乘。
    ee_orientation_frame: str = "motion"
    object_orientation_mode: str = "yaw"
    # 标称物体 yaw：数值（弧度）或 "auto"（吸附到最近的 k·π/2）
    aligned_object_yaw: float | str = "auto"
    # 标称物体 roll：仅 object_orientation_mode=yaw_roll 时生效；数值或 "auto"
    aligned_object_roll: float | str = "auto"


@dataclass(frozen=True)
class QueueSlicePlace:
    object_prim_path: str = ""
    #: 任务 ``objects`` / ``.meta/objects`` 引用（放置参考物；不回退 active_object）
    object_key: str | None = None
    #: 相对刚体的放置 frame id（见 objects.grasps）
    grasp_id: str | None = None
    #: 完整放置 prim path（须为 object_prim_path 子孙）
    grasp_prim_path: str | None = None
    object_position_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ee_place_axis: str | None = None
    prepare_offset: tuple[float, float, float] | None = None
    place_insert_clearance: float = 0.0
    place_position: tuple[float, float, float] | None = None
    ee_base_orientation: tuple[float, float, float, float] | None = None
    ee_retreat_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gripper_open: float | None = None
    motion_frame_id: str | None = None
    tf_lookup_timeout: float | None = None
    arm_movel_duration: float | None = None


QUEUE_SINGLE_ARM_KEYS: frozenset[str] = (
    {f.name for f in fields(QueueSliceCommon)}
    | {f.name for f in fields(QueueSlicePick)}
    | {f.name for f in fields(QueueSlicePlace)}
)


@dataclass(frozen=True)
class QueueSingleArmSlice:
    """一次队列运行中的单臂配置切片（嵌套 common + pick + place）。"""

    common: QueueSliceCommon
    pick: QueueSlicePick
    place: QueueSlicePlace

    @property
    def arm(self) -> str:
        return self.common.arm

    @property
    def object_prim_path(self) -> str:
        return self.pick.object_prim_path

    @classmethod
    def from_overrides(cls, overrides: Mapping[str, Any]) -> QueueSingleArmSlice:
        """从结构化叠层后的 root overrides 解析单臂切片。"""
        ov = dict(overrides)
        common = QueueSliceCommon(**kwargs_for_dataclass(QueueSliceCommon, ov))
        pick = QueueSlicePick(**kwargs_for_dataclass(QueueSlicePick, ov))
        place_kw = kwargs_for_dataclass(QueueSlicePlace, ov)
        return cls(
            common=common,
            pick=pick,
            place=QueueSlicePlace(**place_kw),
        )


def format_queue_single_arm_summary(scene: str, task: QueueSingleArmSlice) -> str:
    """CLI 一行摘要。"""
    p, pl, c = task.pick, task.place, task.common
    parts = [
        f"[Scene] {scene} -> {p.object_prim_path}",
        f"arm={c.arm}, ee_pick_axis={p.ee_pick_axis}",
        f"orientation={p.ee_base_orientation}",
        f"prepare_offset={p.prepare_offset}, pick_clearance={p.pick_clearance}",
        f"ee_lift_offset={p.ee_lift_offset}, ee_retreat_offset={p.ee_retreat_offset}",
        f"object_position_offset={p.object_position_offset}",
        f"motion_frame_id={p.motion_frame_id}, arm_movel_duration={p.arm_movel_duration}",
    ]
    if pl.object_prim_path or pl.object_key:
        parts.append(
            f"place_object={pl.object_prim_path or pl.object_key}, "
            f"place_offset={pl.object_position_offset}, grasp_id={pl.grasp_id}"
        )
    else:
        parts.append(f"place_position={pl.place_position}")
    parts.append(f"ee_base_orientation={pl.ee_base_orientation}")
    parts.append(
        f"ee_place_axis={pl.ee_place_axis}, prepare_offset={pl.prepare_offset}, "
        f"place_insert={pl.place_insert_clearance}"
    )
    parts.append(f"place_motion_frame_id={pl.motion_frame_id}, place_arm_movel_duration={pl.arm_movel_duration}")
    return ", ".join(parts)


def overlay_single_arm_pick_place(
    queue: QueueSingleArmSlice,
    pick_sd: Mapping[str, Any],
    place_sd: Mapping[str, Any],
) -> QueueSingleArmSlice:
    """与 ``merge_pick_place_skill_overlay`` 的 arm 规则一致：pick/place 同时指定 arm 时去掉 place 的 arm。"""
    pick_d = dict(pick_sd)
    place_d = dict(place_sd)
    if "arm" in pick_d and "arm" in place_d:
        place_d = {k: v for k, v in place_d.items() if k != "arm"}
    q = overlay_queue_single_arm_pick_from_params(queue, pick_d)
    return overlay_queue_single_arm_place_from_params(q, place_d)


_GRIPPER_SLICE_ONLY_KEYS = frozenset({"gripper_open", "gripper_closed"})


def _params_for_common_overlay(params: Mapping[str, Any]) -> dict[str, Any]:
    """``gripper_*`` on pick/place blocks apply to that slice only, not ``common``."""
    return {k: v for k, v in params.items() if k not in _GRIPPER_SLICE_ONLY_KEYS}


def overlay_queue_single_arm_pick_from_params(
    queue: QueueSingleArmSlice,
    params: Mapping[str, Any],
) -> QueueSingleArmSlice:
    """只将 ``params`` 叠到 ``common`` + ``pick``（不改 place）。"""
    if not params:
        return queue
    p = dict(params)
    co = kwargs_for_dataclass(QueueSliceCommon, _params_for_common_overlay(p))
    pc = kwargs_for_dataclass(QueueSlicePick, p)
    new_common = replace(queue.common, **co) if co else queue.common
    new_pick = replace(queue.pick, **pc) if pc else queue.pick
    return QueueSingleArmSlice(common=new_common, pick=new_pick, place=queue.place)


def overlay_queue_single_arm_place_from_params(
    queue: QueueSingleArmSlice,
    params: Mapping[str, Any],
) -> QueueSingleArmSlice:
    """只将 ``params`` 叠到 ``common`` + ``place``（不改 pick）。"""
    if not params:
        return queue
    p = dict(params)
    co = kwargs_for_dataclass(QueueSliceCommon, _params_for_common_overlay(p))
    pl = kwargs_for_dataclass(QueueSlicePlace, p)
    new_common = replace(queue.common, **co) if co else queue.common
    new_place = replace(queue.place, **pl) if pl else queue.place
    return QueueSingleArmSlice(common=new_common, pick=queue.pick, place=new_place)


def overlay_queue_single_arm_from_params(
    queue: QueueSingleArmSlice,
    params: Mapping[str, Any],
) -> QueueSingleArmSlice:
    if not params:
        return queue
    p = dict(params)
    co = kwargs_for_dataclass(QueueSliceCommon, _params_for_common_overlay(p))
    pc = kwargs_for_dataclass(QueueSlicePick, p)
    pl = kwargs_for_dataclass(QueueSlicePlace, p)
    new_common = replace(queue.common, **co) if co else queue.common
    new_pick = replace(queue.pick, **pc) if pc else queue.pick
    new_place = replace(queue.place, **pl) if pl else queue.place
    return QueueSingleArmSlice(common=new_common, pick=new_pick, place=new_place)
