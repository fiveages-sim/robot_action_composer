"""队列执行期上下文：在 ``task_queue`` 各 skill 之间传递。"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from robot_action_composer.motion_generation.tasks.drawer import DrawerGeometryConfig  # pyright: ignore[reportMissingImports]
from robot_action_composer.motion_generation.tasks.handover import HandoverSyncConfig  # pyright: ignore[reportMissingImports]
from robot_action_composer.motion_generation.tasks.bimanual_place import BimanualPlaceTaskConfig  # pyright: ignore[reportMissingImports]


@dataclass(frozen=True)
class SegmentContext:
    """Batch/chain segment lifecycle context for ``run_on`` block filtering."""

    index: int = 0
    total: int = 1
    same_task_as_prev: bool = False
    same_task_as_next: bool = False
    mode: str = "single"  # single | batch | chain | stream

    @property
    def is_first(self) -> bool:
        return self.index <= 0

    @property
    def is_last(self) -> bool:
        return self.index >= self.total - 1

    @property
    def is_middle(self) -> bool:
        return not self.is_first and not self.is_last

    @property
    def is_first_of_task(self) -> bool:
        return self.is_first or not self.same_task_as_prev

    @property
    def is_last_of_task(self) -> bool:
        return self.is_last or not self.same_task_as_next


@dataclass(frozen=True)
class CurrentBlockMeta:
    task_key: str
    scene: str
    skill: str
    block_key: str
    block_index: int
    parallel_index: int | None = None


@dataclass
class ObjectResolutionSession:
    mode: str = "live"  # live | replay
    record_json_path: str | None = None
    replay_json_path: str | None = None
    replay_index: dict[tuple[str, str, str, str, str], dict[str, Any]] = field(default_factory=dict)


_block_meta_tls = threading.local()


def set_thread_block_meta(meta: CurrentBlockMeta | None) -> None:
    """并行子 block 在线程内写入 block 元信息，避免共享 ``ctx.current_block`` 竞态。"""
    _block_meta_tls.current = meta


def get_effective_block_meta(ctx: QueueRuntimeContext) -> CurrentBlockMeta | None:
    tls_meta = getattr(_block_meta_tls, "current", None)
    if tls_meta is not None:
        return tls_meta
    return ctx.current_block


@dataclass
class DrawerPhaseState:
    """跨 ``single_arm.drawer.*`` 技能传递的会话状态（拉手 → 关抽屉 → 撤退）。

    与 **柜门、开关柜** 等同类任务：建议同样使用独立命名空间（例如未来的
    :class:`DoorPhaseState` + ``ctx.door``），避免往通用上下文中平铺字段。
    """

    place_pose_ref: tuple[float, float, float]
    ee_base_orientation_xyzw: tuple[float, float, float, float]
    pull_direction_xyz: tuple[float, float, float]


@dataclass
class QueueRuntimeContext:
    """一次 ``run_task_queue`` 的会话：接口快照 + :class:`QueueSingleArmSlice` + 可选子任务配置。

    **scratch**：跨 skill 的通用键值暂存区（任务 YAML 可用 ``session.scratch_put``、``robot.cache_ee_pose`` 等写入；
    自定义 skill 内用 :meth:`scratch_get` / :meth:`scratch_put` 或直接使用 ``ctx.scratch``）。
    笛卡尔「回程」位姿由 ``robot.cache_ee_pose`` + ``goto_cache_pose`` 显式缓存，不再在 Runner 连接时写入 home。
    """

    interface: Any  # ROS2RobotInterface
    robot_cfg: Any
    sim_time: Any
    task_cfg: Any  # QueueSingleArmSlice
    base_link_entity_path: str  # 已解析的 Isaac base prim（任务可覆盖 robot_cfg）
    gripper_open: float
    gripper_closed: float
    use_stamped: bool
    frame_id: str
    base_world_pos: Any
    base_world_quat: Any
    gripper_for_return_home: float = 0.0
    drawer: DrawerPhaseState | None = None
    carry_task_cfg: Any | None = None
    place_task_cfg: BimanualPlaceTaskConfig | None = None
    carry_object_position: Any | None = None  # dual_arm.carry_approach 写入；后续搬运段复用
    place_object_position: Any | None = None  # dual_arm.place_advance 写入；后续放置段复用
    parallel_pick_target_poses: dict[str, Any] | None = None
    handover_sync: HandoverSyncConfig | None = None
    drawer_geometry: DrawerGeometryConfig | None = None
    scratch: dict[str, Any] = field(default_factory=dict)
    #: 批量 / chain 执行分段生命周期上下文（供 ``run_on`` 条件判定）
    segment: SegmentContext = field(default_factory=SegmentContext)
    #: 单任务 ``__all__`` 批量中，本段不是第一个 scene preset 时为 True（兼容旧字段）。
    not_first_scene_in_batch: bool = False
    #: 多段 chain 中，本段与前一段**连续**且 task_key 相同时为 True（兼容旧字段）。
    consecutive_same_task_in_chain: bool = False
    task_key: str = ""
    scene: str = ""
    current_block: CurrentBlockMeta | None = None
    object_resolution: ObjectResolutionSession | None = None
    #: 合并后的物体清单（task/scene/.meta）
    objects: dict[str, dict[str, Any]] | None = None
    active_object: str | None = None
    #: 跨 skill / chain segment 复用的 grasp local-offset 缓存
    grasp_offset_cache: dict[tuple[str, str], tuple[float, float, float]] = field(default_factory=dict)
    #: 跨 skill / stream job 复用的 USD ee_tip 相对偏移缓存（固定在闭爪初始状态）
    ee_tip_pose_cache: dict[tuple[str, str], Any] = field(default_factory=dict)
    #: 多机编排协同上下文（单机运行为 None）
    fleet: Any | None = None
    #: 多机编排中的机器人标识（用于日志与 cinema cue 前缀）
    robot_id: str = ""

    def __post_init__(self) -> None:
        if self.gripper_for_return_home == 0.0:
            self.gripper_for_return_home = float(self.gripper_closed)
        if self.segment == SegmentContext() and (
            self.not_first_scene_in_batch or self.consecutive_same_task_in_chain
        ):
            self.segment = SegmentContext(
                index=1,
                total=2,
                same_task_as_prev=True,
                same_task_as_next=False,
                mode="chain" if self.consecutive_same_task_in_chain else "batch",
            )

    def scratch_put(self, key: str, value: Any) -> None:
        """写入暂存区（与 ``session.scratch_put`` skill 一致）。"""
        self.scratch[str(key)] = value

    def scratch_get(self, key: str, default: Any = None) -> Any:
        """读取暂存区；缺省键返回 ``default``。"""
        return self.scratch.get(str(key), default)


def queue_pick_arm_is_right(ctx: QueueRuntimeContext) -> bool:
    """当前 ``task_cfg.common.arm`` 是否为右侧（抓取侧 / 主序列侧）。"""
    a = ctx.task_cfg.common.arm.strip().lower()
    if a not in {"left", "right"}:
        raise ValueError(f"arm must be 'left' or 'right', got {ctx.task_cfg.common.arm!r}")
    return a == "right"


def queue_primary_ee_frame_id(ctx: QueueRuntimeContext) -> str:
    """抓取侧末端链路的 ``frame_id``（无 handler 时退回 ``ctx.frame_id``）。"""
    h = (
        ctx.interface.right_arm_handler
        if queue_pick_arm_is_right(ctx)
        else ctx.interface.left_arm_handler
    )
    fid = h.frame_id if h else None
    return fid or ctx.frame_id
