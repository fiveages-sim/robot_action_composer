"""Data models and YAML schema parser for streaming pallet/crate orchestration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from typing import Any, Literal

from robot_action_composer.sim_backend.base import QuatXyzw, Vec3
from robot_action_composer.task_runtime.object_binding import deep_merge_dicts
from robot_action_composer.task_runtime.pallet_grid import (
    PalletFrame,
    parse_approach_side,
    parse_layout,
)


@dataclass(frozen=True)
class ItemPoolSpec:
    """Configuration for discovering and classifying manipulable items in the world."""

    prim_prefix: str = ""
    explicit_items: tuple[dict[str, Any], ...] = ()
    name_pattern: str = "*"
    grasps: dict[str, str] = field(default_factory=dict)
    category_rules: dict[str, str] = field(default_factory=dict)
    item_height: float = 0.23
    upright_cos_min: float = 0.85
    settled_speed_max: float = 0.05
    # 合并进每个发现物体 objects 注册表条目的额外字段（如 ``height`` / ``stack_pitch``），
    # 让没有 ``.meta/objects/<item>.yaml`` 的箱子也能被 ``place_on_pallet`` / ``groove_pick`` 读到箱高与层间距。
    object_defaults: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PalletZoneSpec:
    """One pallet source or sink zone participating in streaming orchestration."""

    zone_id: str
    object_key: str
    role: Literal["source", "sink"]
    layout: tuple[int, int] = (2, 2)
    max_layers: int = 4
    approach_sides: tuple[str, ...] = ("+y", "-y")
    accept_categories: tuple[str, ...] | None = None
    safety_radius_m: float = 1.45
    recycle_at_count: int | None = None
    replenish_below_count: int = 0
    replenish_layers: int = 1
    slot_order: tuple[tuple[int, int], ...] | None = None
    grid_margin_m: float = 0.12
    # source 专用：只允许从这些 ``[col, row]`` 格取箱（默认 ``None`` = 全部格）。
    # 用于机器人够不到的格（如只能从 +Y 面取货时，远侧一排）。设置后 WorldFlow 的补货余量也只统计这些格。
    pick_slots: tuple[tuple[int, int], ...] | None = None

    @property
    def layout_str(self) -> str:
        return f"{self.layout[0]}x{self.layout[1]}"

    @property
    def capacity(self) -> int:
        return int(self.layout[0]) * int(self.layout[1]) * int(self.max_layers)

    @property
    def effective_recycle_at(self) -> int:
        if self.recycle_at_count is not None:
            return int(self.recycle_at_count)
        return self.capacity


@dataclass(frozen=True)
class RoutingPolicySpec:
    """Scheduler routing, verification, cooldown, and idle policy."""

    pick_order: str = "top_layer_first"
    routing: str = "fill_first"
    category_map: dict[str, str] = field(default_factory=dict)
    max_jobs: int | None = None
    max_consecutive_failures: int = 3
    verify_placement: bool = True
    verify_tol_xy: float = 0.18
    verify_tol_z: float = 0.12
    idle_poll_s: float = 0.5
    max_idle_s: float | None = None
    park_pose_world: Vec3 | None = None
    failed_item_cooldown_jobs: int = 3
    # ``"asc"``: within a layer/row take columns low -> high. ``"right_first"``: take columns in the order
    # that keeps the robot's right arm on the free side (+y approach: col asc, -y approach: col desc),
    # so a lateral pull is always right-arm-first.
    pick_col_order: str = "asc"
    # If set (``"left"`` / ``"right"``), jobs that need a lateral pull with a different first arm are skipped.
    lateral_first_arm: str | None = None


@dataclass(frozen=True)
class WorldFlowSpec:
    """Simulation-side object pool recycling and pallet replenishment settings."""

    enabled: bool = False
    parking_origin: Vec3 = (7.5, 8.0, 0.02)
    parking_spacing: tuple[float, float] = (0.9, 0.7)
    parking_cols: int = 4
    replenish_jitter_xy: float = 0.0
    settle_seconds: float = 0.15


PARKING_SLOT_TOL_M = 0.35


def parking_slot_index(wf: WorldFlowSpec, pos: Vec3) -> int | None:
    """Parking grid index (``row * cols + col``) of the cell within ``PARKING_SLOT_TOL_M`` of ``pos``."""
    ox, oy, _oz = wf.parking_origin
    sx, sy = wf.parking_spacing
    col = int(round((float(pos[0]) - ox) / max(sx, 1e-4)))
    row = int(round((float(pos[1]) - oy) / max(sy, 1e-4)))
    if not (0 <= col < wf.parking_cols and row >= 0):
        return None
    if math.hypot(float(pos[0]) - (ox + col * sx), float(pos[1]) - (oy + row * sy)) > PARKING_SLOT_TOL_M:
        return None
    return row * wf.parking_cols + col


@dataclass(frozen=True)
class JudgePolicySpec:
    """Thresholds and runtime behavior for per-phase/per-job Stream Judge checks."""

    enabled: bool = True
    fail_fast_on_phase_fail: bool = False
    disturbance_warn_xy_m: float = 0.015
    disturbance_fail_xy_m: float = 0.035
    disturbance_warn_z_m: float = 0.010
    disturbance_fail_z_m: float = 0.025
    target_lift_min_m: float = 0.10
    target_upright_cos_min: float = 0.85
    grip_open_warn_min: float = 0.70
    grip_open_fail_min: float = 0.35
    grasp_grip_min_closed: float = 0.08
    grasp_grip_max_closed: float = 0.70
    pull_min_displacement_m: float = 0.06
    spread_drag_warn_xy_m: float = 0.010
    spread_drag_fail_xy_m: float = 0.025
    place_tol_xy_m: float = 0.08
    place_tol_z_m: float = 0.04
    place_tilt_max_deg: float = 12.0
    place_tilt_fail_deg: float | None = None
    max_z_plunge_during_spread_m: float = 0.004
    short_circuit_sim_artifact: bool = False
    ee_pos_conflict_m: float = 0.05
    joint_limit_margin_rad: float = 0.03
    detect_wbc_conflict: bool = True
    report_path: str | None = None


@dataclass(frozen=True)
class RobotPosturesSpec:
    """Robot-specific joint posture tables & approach distances for stream templates."""

    layer_body_positions: dict[int, tuple[float, ...]]
    retract_body_positions: tuple[float, ...]
    retract_left_arm_positions: tuple[float, ...]
    retract_right_arm_positions: tuple[float, ...]
    pre_pick_left_arm_positions: tuple[float, ...]
    pre_pick_right_arm_positions: tuple[float, ...]
    pre_pick_head_positions: tuple[float, ...]
    retract_head_positions: tuple[float, ...]
    pick_approach_distance_l0: float = 0.45
    pick_approach_distance: float = 0.52
    pick_approach_distance_bimanual: float | None = None
    pick_approach_distance_inner: float | None = None
    place_approach_distance: float = 0.45
    place_approach_distance_inner: float | None = None
    pick_lateral_offset: float = 0.0
    second_pick_offset_x: float = 0.011
    bimanual_pick_offset_x: float = 0.0125
    place_slide_in_offset: float = 0.22
    place_lateral_offset: float = 0.18
    recenter_position_delta: Vec3 = (-0.12, 0.0, 0.11)
    layer_recenter_deltas: dict[int, Vec3] = field(default_factory=dict)
    layer_recenter_body_positions: dict[int, Vec3] = field(default_factory=dict)
    waist_turn_place_enabled: bool = False
    waist_turn_yaw_rad: float = 3.10
    waist_turn_min_layer: int = 0
    waist_turn_layer_body_positions: dict[int, tuple[float, ...]] = field(default_factory=dict)
    waist_turn_approach_distance_by_layer: dict[int, float] = field(default_factory=dict)
    waist_turn_approach_distance_inner_by_layer: dict[int, float] = field(default_factory=dict)
    inner_row_body_lock_min_layer: int | None = None
    inner_row_layer_body_positions: dict[int, tuple[float, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class WorkzoneSpec:
    """Configuration for continuous ground-truth workzone triggering (``stream.mode: workzone``)."""

    zone_id: str = "workbench"
    object_key: str = "workbench"
    sink_object_key: str = "outfeed_belt"
    roi_x: tuple[float, float] = (-1.45, -0.35)
    roi_y: tuple[float, float] = (-0.92, -0.10)
    roi_z: tuple[float, float] = (0.80, 1.25)
    # Optional outfeed/exclusion frame in world XY to exclude items already on outfeed belt:
    # (origin_x, origin_y, yaw_rad, u_min, u_max, v_min, v_max)
    exclude_oriented_box: tuple[float, float, float, float, float, float, float] | None = None
    settle_s: float = 0.6
    waybill_local_axis: Vec3 = (0.0, 0.0, 1.0)
    waybill_up_cos_min: float = 0.78
    waybill_down_cos_max: float = -0.78
    default_item_size: Vec3 = (0.21, 0.21, 0.09)
    palm_contact_margin_m: float = 0.004
    outfeed_world_xy: tuple[float, float] = (-0.35, -0.855)
    outfeed_yaw_rad: float = -0.2818
    # Aim point on outfeed_belt for the waybill_up sweep (defaults to outfeed_world_xy when unset).
    sweep_outfeed_world_xy: tuple[float, float] | None = None
    workbench_flip_world_xy: tuple[float, float] = (-0.92, -0.42)
    verify_waybill_up: bool = True
    verify_waybill_cos_min: float = 0.75
    verify_left_workzone: bool = True
    keep_alive_when_empty: bool = True
    dual_arm_pipeline: bool = False
    arrival_poll_s: float | None = None


@dataclass(frozen=True)
class StreamConfig:
    """Full parsed ``stream`` block for a streaming task."""

    items: ItemPoolSpec
    sources: tuple[PalletZoneSpec, ...]
    sinks: tuple[PalletZoneSpec, ...]
    policy: RoutingPolicySpec
    world_flow: WorldFlowSpec
    judge: JudgePolicySpec = field(default_factory=JudgePolicySpec)
    robot_postures: dict[str, RobotPosturesSpec] = field(default_factory=dict)
    # ``{binding_name: {str(binding_value): {extra_binding: value, ...}}}``; merged into every job's bindings.
    binding_variants: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    mode: Literal["pallet", "workzone"] = "pallet"
    workzone: WorkzoneSpec | None = None


@dataclass(frozen=True)
class PalletGeometry:
    """Static world frame & top height cached for one pallet prim."""

    zone: PalletZoneSpec
    prim_path: str
    frame: PalletFrame
    top_z: float


@dataclass(frozen=True)
class ItemState:
    """Live observed pose and zone assignment for one item rigid body."""

    key: str
    prim_path: str
    category: str
    position: Vec3
    orientation: QuatXyzw
    linear_speed: float
    upright: bool
    zone_id: str | None = None
    slot: tuple[int, int] | None = None
    layer: int | None = None
    in_parking: bool = False
    settled_s: float = 0.0
    size: Vec3 | None = None


@dataclass(frozen=True)
class PalletOccupancy:
    """Occupancy snapshot of one pallet zone."""

    geometry: PalletGeometry
    stacks: dict[tuple[int, int], list[ItemState]]
    robot_distance_m: float

    def all_items(self) -> list[ItemState]:
        out: list[ItemState] = []
        for slot_items in self.stacks.values():
            out.extend(slot_items)
        return out

    @property
    def count(self) -> int:
        return sum(len(v) for v in self.stacks.values())

    @property
    def active_count(self) -> int:
        """Items in the slots the robot can actually pick from (all slots when ``pick_slots`` is unset)."""
        slots = self.geometry.zone.pick_slots
        if slots is None:
            return self.count
        return sum(len(self.stacks.get(slot) or []) for slot in slots)

    def top_items(self) -> list[ItemState]:
        tops: list[ItemState] = []
        for slot_items in self.stacks.values():
            if slot_items:
                tops.append(slot_items[-1])
        return tops

    def ordered_slots(self) -> tuple[tuple[int, int], ...]:
        zone = self.geometry.zone
        if zone.slot_order:
            return zone.slot_order
        cols, rows = zone.layout
        return tuple((c, r) for r in range(rows) for c in range(cols))

    def next_free_slot_and_layer(self) -> tuple[tuple[int, int], int] | None:
        zone = self.geometry.zone
        slots = self.ordered_slots()
        for layer in range(zone.max_layers):
            for slot in slots:
                stack = self.stacks.get(slot) or []
                if len(stack) == layer:
                    return slot, layer
        return None


@dataclass(frozen=True)
class WorldSnapshot:
    """Single point-in-time snapshot of robot, items, and pallet occupancy."""

    robot_xy: tuple[float, float]
    robot_yaw: float
    items: dict[str, ItemState]
    pallets: dict[str, PalletOccupancy]


@dataclass(frozen=True)
class StreamJob:
    """Concrete transfer job emitted by :class:`StreamScheduler`."""

    job_index: int
    item: ItemState
    source_zone: PalletZoneSpec
    sink_zone: PalletZoneSpec
    pick_slot: tuple[int, int]
    pick_layer: int
    place_slot: tuple[int, int]
    place_layer: int
    bindings: dict[str, Any]


def _as_vec3(raw: Any, default: Vec3) -> Vec3:
    if raw is None:
        return default
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(f"Expected length-3 [x, y, z], got {raw!r}")
    return (float(raw[0]), float(raw[1]), float(raw[2]))


def _as_vec2(raw: Any, default: tuple[float, float]) -> tuple[float, float]:
    if raw is None:
        return default
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"Expected length-2 [x, y], got {raw!r}")
    return (float(raw[0]), float(raw[1]))


def _parse_slot_order(raw: Any, layout: tuple[int, int]) -> tuple[tuple[int, int], ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"slot_order must be a list of [col, row], got {raw!r}")
    cols, rows = layout
    out: list[tuple[int, int]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"slot_order entry must be [col, row], got {item!r}")
        c, r = int(item[0]), int(item[1])
        if c < 0 or c >= cols or r < 0 or r >= rows:
            raise ValueError(f"slot_order entry [{c}, {r}] out of bounds for {cols}x{rows}")
        out.append((c, r))
    return tuple(out)


def _parse_zone(raw: Mapping[str, Any], *, role: Literal["source", "sink"]) -> PalletZoneSpec:
    zone_id = str(raw.get("zone_id") or raw.get("object_key") or "").strip()
    if not zone_id:
        raise ValueError(f"stream.{role} entry requires 'zone_id' or 'object_key'")
    object_key = str(raw.get("object_key") or zone_id).strip()
    layout = parse_layout(str(raw.get("layout", "2x2")))
    raw_sides = raw.get("approach_sides") or (("+y", "-y") if role == "source" else ("-y", "+y"))
    if not isinstance(raw_sides, (list, tuple)) or not raw_sides:
        raise ValueError(f"zone {zone_id!r} approach_sides must be a non-empty list")
    sides = tuple(parse_approach_side(str(s)) for s in raw_sides)

    raw_cats = raw.get("accept_categories")
    accept_cats = (
        tuple(str(c).strip() for c in raw_cats if str(c).strip())
        if isinstance(raw_cats, (list, tuple))
        else None
    )
    max_layers = int(raw.get("max_layers", 4 if role == "source" else 1))
    if max_layers < 1:
        raise ValueError(f"zone {zone_id!r} max_layers must be >= 1, got {max_layers}")
    recycle_raw = raw.get("recycle_at_count")
    recycle_at = int(recycle_raw) if recycle_raw is not None else None
    return PalletZoneSpec(
        zone_id=zone_id,
        object_key=object_key,
        role=role,
        layout=layout,
        max_layers=max_layers,
        approach_sides=sides,
        accept_categories=accept_cats,
        safety_radius_m=float(raw.get("safety_radius_m", 1.45)),
        recycle_at_count=recycle_at,
        replenish_below_count=int(raw.get("replenish_below_count", 0)),
        replenish_layers=int(raw.get("replenish_layers", 1)),
        slot_order=_parse_slot_order(raw.get("slot_order"), layout),
        grid_margin_m=float(raw.get("grid_margin_m", 0.12)),
        pick_slots=_parse_slot_order(raw.get("pick_slots"), layout),
    )


def _as_float_tuple(raw: Any, *, field_name: str) -> tuple[float, ...]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"Expected non-empty float list for {field_name}, got {raw!r}")
    return tuple(float(v) for v in raw)


def _parse_robot_postures_entry(raw: Mapping[str, Any], *, robot_key: str) -> RobotPosturesSpec:
    raw_layers = raw.get("layer_body_positions")
    if not isinstance(raw_layers, Mapping) or not raw_layers:
        raise ValueError(
            f"stream.robot_postures.{robot_key}.layer_body_positions must be a non-empty mapping"
        )
    layer_body: dict[int, tuple[float, ...]] = {}
    for layer_idx, vals in raw_layers.items():
        layer_body[int(layer_idx)] = _as_float_tuple(
            vals, field_name=f"stream.robot_postures.{robot_key}.layer_body_positions[{layer_idx}]"
        )
    raw_recenter_layers = raw.get("layer_recenter_deltas")
    layer_recenter: dict[int, Vec3] = {}
    if raw_recenter_layers is not None:
        if not isinstance(raw_recenter_layers, Mapping):
            raise ValueError(
                f"stream.robot_postures.{robot_key}.layer_recenter_deltas must be a mapping"
            )
        for layer_idx, vals in raw_recenter_layers.items():
            layer_recenter[int(layer_idx)] = _as_vec3(vals, (-0.12, 0.0, 0.11))
    raw_recenter_body_layers = raw.get("layer_recenter_body_positions")
    layer_recenter_body: dict[int, Vec3] = {}
    if raw_recenter_body_layers is not None:
        if not isinstance(raw_recenter_body_layers, Mapping):
            raise ValueError(
                f"stream.robot_postures.{robot_key}.layer_recenter_body_positions must be a mapping"
            )
        for layer_idx, vals in raw_recenter_body_layers.items():
            layer_recenter_body[int(layer_idx)] = _as_vec3(vals, (0.0, 0.0, 0.0))
    raw_bi_dist = raw.get("pick_approach_distance_bimanual")
    pick_approach_distance_bimanual = float(raw_bi_dist) if raw_bi_dist is not None else None
    raw_pick_inner = raw.get("pick_approach_distance_inner")
    pick_approach_distance_inner = float(raw_pick_inner) if raw_pick_inner is not None else None
    raw_place_inner = raw.get("place_approach_distance_inner")
    place_approach_distance_inner = float(raw_place_inner) if raw_place_inner is not None else None
    return RobotPosturesSpec(
        layer_body_positions=layer_body,
        retract_body_positions=_as_float_tuple(
            raw.get("retract_body_positions"),
            field_name=f"stream.robot_postures.{robot_key}.retract_body_positions",
        ),
        retract_left_arm_positions=_as_float_tuple(
            raw.get("retract_left_arm_positions"),
            field_name=f"stream.robot_postures.{robot_key}.retract_left_arm_positions",
        ),
        retract_right_arm_positions=_as_float_tuple(
            raw.get("retract_right_arm_positions"),
            field_name=f"stream.robot_postures.{robot_key}.retract_right_arm_positions",
        ),
        pre_pick_left_arm_positions=_as_float_tuple(
            raw.get("pre_pick_left_arm_positions"),
            field_name=f"stream.robot_postures.{robot_key}.pre_pick_left_arm_positions",
        ),
        pre_pick_right_arm_positions=_as_float_tuple(
            raw.get("pre_pick_right_arm_positions"),
            field_name=f"stream.robot_postures.{robot_key}.pre_pick_right_arm_positions",
        ),
        pre_pick_head_positions=_as_float_tuple(
            raw.get("pre_pick_head_positions"),
            field_name=f"stream.robot_postures.{robot_key}.pre_pick_head_positions",
        ),
        retract_head_positions=_as_float_tuple(
            raw.get("retract_head_positions"),
            field_name=f"stream.robot_postures.{robot_key}.retract_head_positions",
        ),
        pick_approach_distance_l0=float(raw.get("pick_approach_distance_l0", 0.45)),
        pick_approach_distance=float(raw.get("pick_approach_distance", 0.52)),
        pick_approach_distance_bimanual=pick_approach_distance_bimanual,
        pick_approach_distance_inner=pick_approach_distance_inner,
        place_approach_distance=float(raw.get("place_approach_distance", 0.45)),
        place_approach_distance_inner=place_approach_distance_inner,
        pick_lateral_offset=max(0.0, float(raw.get("pick_lateral_offset", 0.0))),
        second_pick_offset_x=float(raw.get("second_pick_offset_x", 0.011)),
        bimanual_pick_offset_x=float(raw.get("bimanual_pick_offset_x", 0.0125)),
        place_slide_in_offset=max(0.0, float(raw.get("place_slide_in_offset", 0.22))),
        place_lateral_offset=max(0.0, float(raw.get("place_lateral_offset", 0.18))),
        recenter_position_delta=_as_vec3(raw.get("recenter_position_delta"), (-0.12, 0.0, 0.11)),
        layer_recenter_deltas=layer_recenter,
        layer_recenter_body_positions=layer_recenter_body,
        waist_turn_place_enabled=bool(raw.get("waist_turn_place_enabled", False)),
        waist_turn_yaw_rad=float(raw.get("waist_turn_yaw_rad", 3.10)),
        waist_turn_min_layer=max(0, int(raw.get("waist_turn_min_layer", 0))),
        waist_turn_layer_body_positions={
            int(k): _as_float_tuple(
                v,
                field_name=f"stream.robot_postures.{robot_key}.waist_turn_layer_body_positions.{k}",
            )
            for k, v in (raw.get("waist_turn_layer_body_positions") or {}).items()
        },
        waist_turn_approach_distance_by_layer={
            int(k): float(v)
            for k, v in (raw.get("waist_turn_approach_distance_by_layer") or {}).items()
        },
        waist_turn_approach_distance_inner_by_layer={
            int(k): float(v)
            for k, v in (raw.get("waist_turn_approach_distance_inner_by_layer") or {}).items()
        },
        inner_row_body_lock_min_layer=(
            max(0, int(raw["inner_row_body_lock_min_layer"]))
            if raw.get("inner_row_body_lock_min_layer") is not None
            else None
        ),
        inner_row_layer_body_positions={
            int(k): _as_float_tuple(
                v,
                field_name=f"stream.robot_postures.{robot_key}.inner_row_layer_body_positions.{k}",
            )
            for k, v in (raw.get("inner_row_layer_body_positions") or {}).items()
        },
    )


def _parse_pick_col_order(raw: Any) -> str:
    val = str(raw or "asc").strip().lower()
    if val not in ("asc", "right_first"):
        raise ValueError(f"stream.policy.pick_col_order must be 'asc' or 'right_first', got {raw!r}")
    return val


def _parse_lateral_first_arm(raw: Any) -> str | None:
    if raw is None or str(raw).strip() == "":
        return None
    val = str(raw).strip().lower()
    if val not in ("left", "right"):
        raise ValueError(f"stream.policy.lateral_first_arm must be 'left' or 'right', got {raw!r}")
    return val


def _parse_binding_variants(raw: Any) -> dict[str, dict[str, dict[str, Any]]]:
    """``stream.binding_variants``: extra template bindings chosen by an existing binding's value."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("stream.binding_variants must be a mapping")
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for name, table in raw.items():
        if not isinstance(table, Mapping):
            raise ValueError(f"stream.binding_variants.{name} must be a mapping of value -> bindings")
        out[str(name)] = {}
        for value, extra in table.items():
            if not isinstance(extra, Mapping):
                raise ValueError(f"stream.binding_variants.{name}.{value} must be a mapping")
            out[str(name)][str(value)] = dict(extra)
    return out


def _as_range2(raw: Any, default: tuple[float, float], *, name: str) -> tuple[float, float]:
    lo, hi = _as_vec2(raw, default)
    if lo > hi:
        raise ValueError(f"{name} range must have min <= max, got [{lo}, {hi}]")
    return (lo, hi)


def _parse_workzone(raw: Any) -> WorkzoneSpec:
    if not isinstance(raw, Mapping):
        raise ValueError("stream.workzone must be a mapping when stream.mode == 'workzone'")
    excl_raw = raw.get("exclude_oriented_box")
    excl_box: tuple[float, float, float, float, float, float, float] | None = None
    if excl_raw is not None:
        if not isinstance(excl_raw, (list, tuple)) or len(excl_raw) != 7:
            raise ValueError(
                "stream.workzone.exclude_oriented_box must be "
                "[ox, oy, yaw_rad, u_min, u_max, v_min, v_max]"
            )
        excl_box = tuple(float(v) for v in excl_raw)  # type: ignore[assignment]
    return WorkzoneSpec(
        zone_id=str(raw.get("zone_id") or "workbench").strip() or "workbench",
        object_key=str(raw.get("object_key") or "workbench").strip() or "workbench",
        sink_object_key=str(raw.get("sink_object_key") or "outfeed_belt").strip() or "outfeed_belt",
        roi_x=_as_range2(raw.get("roi_x"), (-1.45, -0.35), name="stream.workzone.roi_x"),
        roi_y=_as_range2(raw.get("roi_y"), (-0.92, -0.10), name="stream.workzone.roi_y"),
        roi_z=_as_range2(raw.get("roi_z"), (0.80, 1.25), name="stream.workzone.roi_z"),
        exclude_oriented_box=excl_box,
        settle_s=max(0.0, float(raw.get("settle_s", 0.6))),
        waybill_local_axis=_as_vec3(raw.get("waybill_local_axis"), (0.0, 0.0, 1.0)),
        waybill_up_cos_min=float(raw.get("waybill_up_cos_min", 0.78)),
        waybill_down_cos_max=float(raw.get("waybill_down_cos_max", -0.78)),
        default_item_size=_as_vec3(raw.get("default_item_size"), (0.21, 0.21, 0.09)),
        palm_contact_margin_m=float(raw.get("palm_contact_margin_m", 0.004)),
        outfeed_world_xy=_as_vec2(raw.get("outfeed_world_xy"), (-0.35, -0.855)),
        outfeed_yaw_rad=float(raw.get("outfeed_yaw_rad", -0.2818)),
        sweep_outfeed_world_xy=(
            _as_vec2(raw.get("sweep_outfeed_world_xy"), (0.0, 0.0))
            if raw.get("sweep_outfeed_world_xy") is not None
            else None
        ),
        workbench_flip_world_xy=_as_vec2(raw.get("workbench_flip_world_xy"), (-0.92, -0.42)),
        verify_waybill_up=bool(raw.get("verify_waybill_up", True)),
        verify_waybill_cos_min=float(raw.get("verify_waybill_cos_min", 0.75)),
        verify_left_workzone=bool(raw.get("verify_left_workzone", True)),
        keep_alive_when_empty=bool(raw.get("keep_alive_when_empty", True)),
        dual_arm_pipeline=bool(raw.get("dual_arm_pipeline", False)),
        arrival_poll_s=(
            max(0.005, float(raw["arrival_poll_s"]))
            if raw.get("arrival_poll_s") is not None
            else None
        ),
    )


def parse_stream_config(
    task_entry: Mapping[str, Any],
    *,
    scene: str | None = None,
    max_jobs_override: int | None = None,
) -> StreamConfig:
    """Parse & validate ``stream`` config with optional ``scene_presets.<scene>.stream`` overlay."""
    base_stream = task_entry.get("stream")
    if not isinstance(base_stream, Mapping):
        raise ValueError("Task entry does not define a 'stream' mapping")
    merged: dict[str, Any] = dict(base_stream)
    if scene:
        presets = task_entry.get("scene_presets") or {}
        if isinstance(presets, Mapping):
            sc = presets.get(scene)
            if isinstance(sc, Mapping) and isinstance(sc.get("stream"), Mapping):
                merged = deep_merge_dicts(merged, sc["stream"])

    mode_raw = str(merged.get("mode") or "pallet").strip().lower()
    if mode_raw not in ("pallet", "workzone"):
        raise ValueError(f"stream.mode must be 'pallet' or 'workzone', got {mode_raw!r}")
    mode: Literal["pallet", "workzone"] = mode_raw  # type: ignore[assignment]
    workzone = _parse_workzone(merged.get("workzone")) if mode == "workzone" else None

    raw_items = merged.get("items") or {}
    if not isinstance(raw_items, Mapping):
        raise ValueError("stream.items must be a mapping")
    explicit_raw = raw_items.get("explicit_items") or ()
    explicit_items = tuple(dict(x) for x in explicit_raw if isinstance(x, Mapping))
    grasps_raw = raw_items.get("grasps") or {}
    cat_raw = raw_items.get("category_rules") or {}
    defaults_raw = raw_items.get("object_defaults") or {}
    if not isinstance(defaults_raw, Mapping):
        raise ValueError("stream.items.object_defaults must be a mapping")
    items = ItemPoolSpec(
        prim_prefix=str(raw_items.get("prim_prefix") or "").strip(),
        explicit_items=explicit_items,
        name_pattern=str(raw_items.get("name_pattern") or "*").strip() or "*",
        grasps={str(k).strip(): str(v).strip() for k, v in grasps_raw.items() if str(k).strip()},
        category_rules={str(k): str(v) for k, v in cat_raw.items()},
        item_height=float(raw_items.get("item_height", 0.23)),
        upright_cos_min=float(raw_items.get("upright_cos_min", 0.85)),
        settled_speed_max=float(raw_items.get("settled_speed_max", 0.05)),
        object_defaults={str(k): v for k, v in defaults_raw.items()},
    )
    if not items.prim_prefix and not items.explicit_items:
        raise ValueError("stream.items requires 'prim_prefix' or 'explicit_items'")

    raw_sources = merged.get("sources") or ()
    raw_sinks = merged.get("sinks") or ()
    sources = tuple(_parse_zone(s, role="source") for s in raw_sources if isinstance(s, Mapping))
    sinks = tuple(_parse_zone(s, role="sink") for s in raw_sinks if isinstance(s, Mapping))
    if mode == "pallet":
        if not sources:
            raise ValueError("stream requires at least one entry in 'sources'")
        if not sinks:
            raise ValueError("stream requires at least one entry in 'sinks'")
    elif workzone is not None:
        if not sources:
            sources = (
                PalletZoneSpec(
                    zone_id=workzone.zone_id,
                    object_key=workzone.object_key,
                    role="source",
                    layout=(1, 1),
                    max_layers=1,
                ),
            )
        if not sinks:
            sinks = (
                PalletZoneSpec(
                    zone_id=workzone.sink_object_key,
                    object_key=workzone.sink_object_key,
                    role="sink",
                    layout=(1, 1),
                    max_layers=1,
                ),
            )

    seen_zone_ids: set[str] = set()
    for z in (*sources, *sinks):
        if z.zone_id in seen_zone_ids:
            raise ValueError(f"Duplicate stream zone_id: {z.zone_id!r}")
        seen_zone_ids.add(z.zone_id)

    raw_policy = merged.get("policy") or {}
    if not isinstance(raw_policy, Mapping):
        raise ValueError("stream.policy must be a mapping")
    raw_max_jobs = raw_policy.get("max_jobs")
    max_jobs = int(raw_max_jobs) if raw_max_jobs is not None else None
    if max_jobs_override is not None:
        override_val = int(max_jobs_override)
        max_jobs = override_val if override_val > 0 else None
    raw_max_idle = raw_policy.get("max_idle_s")
    max_idle_s = float(raw_max_idle) if raw_max_idle is not None else None
    park_raw = raw_policy.get("park_pose_world")
    park_pose = _as_vec3(park_raw, (0.0, 0.0, 0.0)) if park_raw is not None else None
    cat_map_raw = raw_policy.get("category_map") or {}
    policy = RoutingPolicySpec(
        pick_order=str(raw_policy.get("pick_order") or "top_layer_first").strip(),
        routing=str(raw_policy.get("routing") or "fill_first").strip(),
        category_map={str(k): str(v) for k, v in cat_map_raw.items()},
        max_jobs=max_jobs,
        max_consecutive_failures=max(1, int(raw_policy.get("max_consecutive_failures", 3))),
        verify_placement=bool(raw_policy.get("verify_placement", True)),
        verify_tol_xy=float(raw_policy.get("verify_tol_xy", 0.18)),
        verify_tol_z=float(raw_policy.get("verify_tol_z", 0.12)),
        idle_poll_s=max(0.05, float(raw_policy.get("idle_poll_s", 0.5))),
        max_idle_s=max_idle_s,
        park_pose_world=park_pose,
        failed_item_cooldown_jobs=max(0, int(raw_policy.get("failed_item_cooldown_jobs", 3))),
        pick_col_order=_parse_pick_col_order(raw_policy.get("pick_col_order")),
        lateral_first_arm=_parse_lateral_first_arm(raw_policy.get("lateral_first_arm")),
    )

    raw_wf = merged.get("world_flow") or {}
    if not isinstance(raw_wf, Mapping):
        raise ValueError("stream.world_flow must be a mapping")
    world_flow = WorldFlowSpec(
        enabled=bool(raw_wf.get("enabled", False)),
        parking_origin=_as_vec3(raw_wf.get("parking_origin"), (7.5, 8.0, 0.02)),
        parking_spacing=_as_vec2(raw_wf.get("parking_spacing"), (0.9, 0.7)),
        parking_cols=max(1, int(raw_wf.get("parking_cols", 4))),
        replenish_jitter_xy=max(0.0, float(raw_wf.get("replenish_jitter_xy", 0.0))),
        settle_seconds=max(0.0, float(raw_wf.get("settle_seconds", 0.15))),
    )

    raw_judge = merged.get("judge") or {}
    if not isinstance(raw_judge, Mapping):
        raise ValueError("stream.judge must be a mapping")
    raw_report = raw_judge.get("report_path")
    report_path = str(raw_report).strip() if raw_report is not None and str(raw_report).strip() else None
    judge = JudgePolicySpec(
        enabled=bool(raw_judge.get("enabled", True)),
        fail_fast_on_phase_fail=bool(raw_judge.get("fail_fast_on_phase_fail", False)),
        disturbance_warn_xy_m=max(0.0, float(raw_judge.get("disturbance_warn_xy_m", 0.015))),
        disturbance_fail_xy_m=max(0.0, float(raw_judge.get("disturbance_fail_xy_m", 0.035))),
        disturbance_warn_z_m=max(0.0, float(raw_judge.get("disturbance_warn_z_m", 0.010))),
        disturbance_fail_z_m=max(0.0, float(raw_judge.get("disturbance_fail_z_m", 0.025))),
        target_lift_min_m=max(0.0, float(raw_judge.get("target_lift_min_m", 0.10))),
        target_upright_cos_min=float(raw_judge.get("target_upright_cos_min", 0.85)),
        grip_open_warn_min=float(raw_judge.get("grip_open_warn_min", 0.70)),
        grip_open_fail_min=float(raw_judge.get("grip_open_fail_min", 0.35)),
        grasp_grip_min_closed=max(0.0, float(raw_judge.get("grasp_grip_min_closed", 0.08))),
        grasp_grip_max_closed=max(0.0, float(raw_judge.get("grasp_grip_max_closed", 0.70))),
        pull_min_displacement_m=max(0.0, float(raw_judge.get("pull_min_displacement_m", 0.06))),
        spread_drag_warn_xy_m=max(0.0, float(raw_judge.get("spread_drag_warn_xy_m", 0.010))),
        spread_drag_fail_xy_m=max(0.0, float(raw_judge.get("spread_drag_fail_xy_m", 0.025))),
        place_tol_xy_m=max(0.0, float(raw_judge.get("place_tol_xy_m", 0.08))),
        place_tol_z_m=max(0.0, float(raw_judge.get("place_tol_z_m", 0.04))),
        place_tilt_max_deg=max(0.0, float(raw_judge.get("place_tilt_max_deg", 12.0))),
        place_tilt_fail_deg=(
            max(0.0, float(raw_judge["place_tilt_fail_deg"]))
            if raw_judge.get("place_tilt_fail_deg") is not None
            else None
        ),
        max_z_plunge_during_spread_m=max(0.0, float(raw_judge.get("max_z_plunge_during_spread_m", 0.004))),
        short_circuit_sim_artifact=bool(raw_judge.get("short_circuit_sim_artifact", False)),
        ee_pos_conflict_m=max(0.005, float(raw_judge.get("ee_pos_conflict_m", 0.05))),
        joint_limit_margin_rad=max(0.001, float(raw_judge.get("joint_limit_margin_rad", 0.03))),
        detect_wbc_conflict=bool(raw_judge.get("detect_wbc_conflict", True)),
        report_path=report_path,
    )

    raw_postures = merged.get("robot_postures") or {}
    if not isinstance(raw_postures, Mapping):
        raise ValueError("stream.robot_postures must be a mapping")
    robot_postures: dict[str, RobotPosturesSpec] = {}
    for rk, entry in raw_postures.items():
        if not isinstance(entry, Mapping):
            raise ValueError(f"stream.robot_postures.{rk} must be a mapping")
        key_str = str(rk).strip()
        if not key_str:
            raise ValueError("stream.robot_postures keys must be non-empty strings")
        robot_postures[key_str] = _parse_robot_postures_entry(entry, robot_key=key_str)

    return StreamConfig(
        items=items,
        sources=sources,
        sinks=sinks,
        policy=policy,
        world_flow=world_flow,
        judge=judge,
        robot_postures=robot_postures,
        binding_variants=_parse_binding_variants(merged.get("binding_variants")),
        mode=mode,
        workzone=workzone,
    )
