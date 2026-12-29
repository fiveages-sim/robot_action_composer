"""Kinematic bindings and multi-pallet routing scheduler for crate streams."""

from __future__ import annotations

import copy
import math
from typing import Any

from robot_action_composer.task_runtime.stream.models import (
    ItemState,
    PalletOccupancy,
    PalletZoneSpec,
    RobotPosturesSpec,
    StreamConfig,
    StreamJob,
    WorldSnapshot,
)

# Verified W2 torso postures indexed by target crate layer (0 = pallet top, 3 = 4th layer).
_LAYER_BODY_POSITIONS: dict[int, list[float]] = {
    0: [-1.3, -2.6, -1.3, 0.0],
    1: [-1.0, -2.0, -1.0, 0.0],
    2: [-0.65, -1.3, -0.65, 0.0],
    3: [-0.3, -0.6, -0.35, 0.0],
}

_RETRACT_LEFT_ARM: list[float] = [-0.638, 1.528, 1.562, -1.680, 0.0, -0.787, 0.0]
_RETRACT_RIGHT_ARM: list[float] = [0.638, 1.528, -1.562, -1.680, 0.0, -0.787, 0.0]

# Exact Y-mirror verified in Motrix FK (link7 = [0.1597, ±0.5398, 1.2807]).
_PRE_PICK_RIGHT_ARM: list[float] = [0.55, 1.0266, -0.8165, -1.8487, 0.9908, -0.5437, 0.4515]
_PRE_PICK_LEFT_ARM: list[float] = [-0.55, 1.0266, 0.8165, -1.8487, -0.9908, -0.5437, -0.4515]

BUILTIN_ROBOT_POSTURES: dict[str, RobotPosturesSpec] = {
    "fiveages_w2": RobotPosturesSpec(
        layer_body_positions={k: tuple(v) for k, v in _LAYER_BODY_POSITIONS.items()},
        retract_body_positions=tuple(_LAYER_BODY_POSITIONS[0]),
        retract_left_arm_positions=tuple(_RETRACT_LEFT_ARM),
        retract_right_arm_positions=tuple(_RETRACT_RIGHT_ARM),
        pre_pick_left_arm_positions=tuple(_PRE_PICK_LEFT_ARM),
        pre_pick_right_arm_positions=tuple(_PRE_PICK_RIGHT_ARM),
        pre_pick_head_positions=(0.0, 0.18),
        retract_head_positions=(0.0, 0.0),
        pick_approach_distance_l0=0.45,
        pick_approach_distance=0.52,
    ),
    "agibot_g2": RobotPosturesSpec(
        # G2 5-DOF torso [j1, j2, j3, j4, j5]: j1+j2+j3=0 keeps body_link5 upright
        # within limits j1[-1.082..0], j2[0..2.653], j3[-1.919..1.117].
        layer_body_positions={
            0: (-0.98, 1.96, -0.98, 0.0, 0.0),
            1: (-0.64, 1.28, -0.64, 0.0, 0.0),
            2: (-0.14, 0.28, -0.14, 0.0, 0.0),
            3: (-0.05, 0.10, -0.05, 0.0, 0.0),
        },
        retract_body_positions=(-0.98, 1.96, -0.98, 0.0, 0.0),
        # G2 compact high tuck: L4=[-0.168,±0.280,1.293], L7=[0.093,±0.283,1.118], tip=[0.359,±0.251,1.180] (L3),
        # inside G2 chassis (±0.318m) and laterally clear of pulled crate even with pick_lateral_offset=0.08m.
        retract_left_arm_positions=(-0.25, 1.45, 1.45, -2.35, 0.30, -0.75, 0.21),
        retract_right_arm_positions=(0.25, 1.45, -1.45, -2.35, -0.30, -0.75, -0.21),
        pre_pick_left_arm_positions=tuple(_PRE_PICK_LEFT_ARM),
        pre_pick_right_arm_positions=tuple(_PRE_PICK_RIGHT_ARM),
        # G2 3-DOF neck [yaw(Z), roll(X), pitch(Y)].
        pre_pick_head_positions=(0.0, 0.0, 0.18),
        retract_head_positions=(0.0, 0.0, 0.0),
        pick_approach_distance_l0=0.48,
        pick_approach_distance=0.52,
        pick_approach_distance_bimanual=0.46,
        pick_lateral_offset=0.08,
        second_pick_offset_x=0.0095,
        bimanual_pick_offset_x=0.0095,
    ),
}


def resolve_robot_postures(
    config: StreamConfig | None = None,
    *,
    robot_key: str = "",
) -> RobotPosturesSpec:
    """Resolve robot posture table: YAML override -> built-in robot_key -> fiveages_w2 default."""
    key = str(robot_key or "").strip()
    if config is not None and config.robot_postures:
        if key and key in config.robot_postures:
            return config.robot_postures[key]
        if "default" in config.robot_postures:
            return config.robot_postures["default"]
    if key and key in BUILTIN_ROBOT_POSTURES:
        return BUILTIN_ROBOT_POSTURES[key]
    return BUILTIN_ROBOT_POSTURES["fiveages_w2"]


def _body_positions_for_layer(layer: int, postures: RobotPosturesSpec | None = None) -> list[float]:
    table = postures.layer_body_positions if postures is not None else _LAYER_BODY_POSITIONS
    max_layer = max(table.keys())
    min_layer = min(table.keys())
    clamped = max(min_layer, min(int(layer), max_layer))
    if clamped in table:
        return list(table[clamped])
    nearest = min(table.keys(), key=lambda k: abs(k - clamped))
    return list(table[nearest])


def _recenter_delta_for_layer(layer: int, postures: RobotPosturesSpec | None = None) -> list[float]:
    """Resolve ``coupled_hands_recenter`` position delta for the pick layer."""
    active = postures or BUILTIN_ROBOT_POSTURES["fiveages_w2"]
    table = active.layer_recenter_deltas
    if not table:
        return list(active.recenter_position_delta)
    max_layer = max(table.keys())
    min_layer = min(table.keys())
    clamped = max(min_layer, min(int(layer), max_layer))
    if clamped in table:
        return list(table[clamped])
    nearest = min(table.keys(), key=lambda k: abs(k - clamped))
    return list(table[nearest])


def _recenter_body_position_for_layer(
    layer: int, postures: RobotPosturesSpec | None = None,
) -> list[float] | None:
    """Resolve optional upright ``body_position`` held during ``coupled_hands_recenter``."""
    active = postures or BUILTIN_ROBOT_POSTURES["fiveages_w2"]
    table = active.layer_recenter_body_positions
    if not table:
        return None
    max_layer = max(table.keys())
    min_layer = min(table.keys())
    clamped = max(min_layer, min(int(layer), max_layer))
    if clamped in table:
        return list(table[clamped])
    nearest = min(table.keys(), key=lambda k: abs(k - clamped))
    return list(table[nearest])


def compute_bimanual_crate_pick_binding(
    *,
    pick_side: str,
    pick_slot: tuple[int, int],
    source_layout: tuple[int, int],
    pick_layer: int,
    place_side: str,
    place_slot: tuple[int, int],
    place_layer: int,
    item_key: str,
    source_object_key: str,
    sink_object_key: str,
    source_layout_str: str,
    sink_layout_str: str,
    item_height: float,
    adjacent_occupied: bool = True,
    sink_layout: tuple[int, int] = (2, 2),
    place_adjacent_occupied: bool = False,
    place_via_waypoints: list[list[float]] | tuple[tuple[float, ...], ...] | None = None,
    pick_via_waypoints: list[list[float]] | tuple[tuple[float, ...], ...] | None = None,
    should_retract_after_place: bool = True,
    postures: RobotPosturesSpec | None = None,
) -> dict[str, Any]:
    """Compute side- and slot-aware kinematic parameters for a single crate transfer job."""
    active_postures = postures or BUILTIN_ROBOT_POSTURES["fiveages_w2"]
    cols, _rows = source_layout
    col, _row = pick_slot
    needs_lateral_pull = bool(adjacent_occupied)
    can_bimanual_pick = not needs_lateral_pull
    pull_mag = 0.16 if needs_lateral_pull else 0.0

    if pick_side == "+y":
        pick_ee_ori = [0.0, 0.0, 0.0, 1.0]
        # Facing -Y: world -X is robot right (-Y_b, handle_02); world +X is robot left (+Y_b, handle_01).
        arm_spec = {
            "right": {
                "grasp_id": "handle_02",
                "offset": [-0.011, 0.0, 0.0],
                "prepare": [-0.10, 0.0, 0.08],
                "pull_delta": [0.0, -pull_mag, 0.0],
            },
            "left": {
                "grasp_id": "handle_01",
                "offset": [0.011, 0.0, 0.0],
                "prepare": [0.10, 0.0, 0.08],
                "pull_delta": [0.0, pull_mag, 0.0],
            },
        }
        first_arm = "left" if col >= max(1, cols - 1) and cols > 1 else "right"
    elif pick_side == "-y":
        # Facing +Y: rotated 180 deg in Z; handle_01 sits on robot right (-Y_b), handle_02 on left (+Y_b).
        pick_ee_ori = [0.0, 0.0, 1.0, 0.0]
        arm_spec = {
            "right": {
                "grasp_id": "handle_01",
                "offset": [0.011, 0.0, 0.0],
                "prepare": [-0.10, 0.0, 0.08],
                "pull_delta": [0.0, -pull_mag, 0.0],
            },
            "left": {
                "grasp_id": "handle_02",
                "offset": [-0.011, 0.0, 0.0],
                "prepare": [0.10, 0.0, 0.08],
                "pull_delta": [0.0, pull_mag, 0.0],
            },
        }
        first_arm = "right" if col >= max(1, cols - 1) and cols > 1 else "left"
    else:
        raise ValueError(f"Unsupported crate pick_side={pick_side!r}; expected '+y' or '-y'")

    second_arm = "left" if first_arm == "right" else "right"
    first = arm_spec[first_arm]
    second = arm_spec[second_arm]

    sink_cols = int(sink_layout[0])
    place_col = int(place_slot[0])
    if place_side == "-y":
        place_outer = "right" if place_col >= max(1, sink_cols - 1) and sink_cols > 1 else "left"
    elif place_side == "+y":
        place_outer = "left" if place_col >= max(1, sink_cols - 1) and sink_cols > 1 else "right"
    else:
        place_outer = ""
    place_slide_active = bool(place_adjacent_occupied and place_outer)
    slide_off = abs(float(active_postures.place_slide_in_offset))
    lat_off = abs(float(active_postures.place_lateral_offset))
    pick_lat_off = abs(float(active_postures.pick_lateral_offset))
    pick_lateral_offset = (
        (pick_lat_off if first_arm == "left" else -pick_lat_off)
        if needs_lateral_pull
        else 0.0
    )
    nominal_pick_dist = (
        float(active_postures.pick_approach_distance_l0)
        if int(pick_layer) == 0
        else float(active_postures.pick_approach_distance)
    )
    if can_bimanual_pick and active_postures.pick_approach_distance_bimanual is not None:
        pick_dist = min(nominal_pick_dist, float(active_postures.pick_approach_distance_bimanual))
    else:
        pick_dist = nominal_pick_dist
    recenter_delta = _recenter_delta_for_layer(pick_layer, active_postures)
    if abs(nominal_pick_dist - pick_dist) > 1e-6:
        recenter_delta = [
            round(recenter_delta[0] + (nominal_pick_dist - pick_dist), 4),
            recenter_delta[1],
            recenter_delta[2],
        ]

    return {
        "item_key": item_key,
        "source_object_key": source_object_key,
        "sink_object_key": sink_object_key,
        "source_layout": source_layout_str,
        "sink_layout": sink_layout_str,
        "crate_height": float(item_height),
        "pick_side": pick_side,
        "pick_slot": [int(pick_slot[0]), int(pick_slot[1])],
        "pick_layer": int(pick_layer),
        "place_side": place_side,
        "place_slot": [int(place_slot[0]), int(place_slot[1])],
        "place_layer": int(place_layer),
        "place_adjacent_occupied": place_slide_active,
        # 与 place_adjacent_occupied 互补：模板里 ``when`` 只能判真，需要“普通放置”分支时用它。
        "place_plain": not place_slide_active,
        "place_slide_in_arm": place_outer if place_slide_active else "",
        "place_slide_in_offset": slide_off if place_slide_active else 0.0,
        "place_lateral_offset": (lat_off if place_outer == "left" else -lat_off) if place_slide_active else 0.0,
        "place_slide_hold_outer": place_slide_active,
        "place_slide_retract_left_arm_positions": (
            list(active_postures.retract_left_arm_positions)
            if (place_slide_active and place_outer == "right")
            else []
        ),
        "place_slide_retract_right_arm_positions": (
            list(active_postures.retract_right_arm_positions)
            if (place_slide_active and place_outer == "left")
            else []
        ),
        "place_slide_mode_commands": (
            (["RIGHT_ARM_DISABLE", "BODY_FREE"] if place_outer == "left" else ["LEFT_ARM_DISABLE", "BODY_FREE"])
            if place_slide_active
            else []
        ),
        "retract_body_positions": list(active_postures.retract_body_positions),
        "retract_left_arm_positions": list(active_postures.retract_left_arm_positions),
        "retract_right_arm_positions": list(active_postures.retract_right_arm_positions),
        "pre_pick_head_positions": list(active_postures.pre_pick_head_positions),
        "retract_head_positions": list(active_postures.retract_head_positions),
        "pre_pick_body_positions": _body_positions_for_layer(pick_layer, active_postures),
        "pre_pick_left_arm_positions": (
            list(active_postures.pre_pick_left_arm_positions)
            if (can_bimanual_pick or first_arm == "left")
            else list(active_postures.retract_left_arm_positions)
        ),
        "pre_pick_right_arm_positions": (
            list(active_postures.pre_pick_right_arm_positions)
            if (can_bimanual_pick or first_arm == "right")
            else list(active_postures.retract_right_arm_positions)
        ),
        "pick_approach_distance": pick_dist,
        "pick_lateral_offset": pick_lateral_offset,
        "can_bimanual_pick": can_bimanual_pick,
        "left_grasp_id": arm_spec["left"]["grasp_id"],
        "left_object_offset": [
            math.copysign(float(active_postures.bimanual_pick_offset_x), float(arm_spec["left"]["offset"][0])),
            0.0,
            0.0,
        ],
        "left_prepare_offset": list(arm_spec["left"]["prepare"]),
        "right_grasp_id": arm_spec["right"]["grasp_id"],
        "right_object_offset": [
            math.copysign(float(active_postures.bimanual_pick_offset_x), float(arm_spec["right"]["offset"][0])),
            0.0,
            0.0,
        ],
        "right_prepare_offset": list(arm_spec["right"]["prepare"]),
        "first_arm": first_arm,
        "first_grasp_id": first["grasp_id"],
        "first_object_offset": list(first["offset"]),
        "first_prepare_offset": list(first["prepare"]),
        "first_pull_delta": list(first["pull_delta"]),
        "needs_lateral_pull": needs_lateral_pull,
        "pick_ee_base_orientation": list(pick_ee_ori),
        "enable_second_arm_commands": ["LEFT_ARM_ENABLE"] if first_arm == "right" else ["RIGHT_ARM_ENABLE"],
        "second_arm": second_arm,
        "second_grasp_id": second["grasp_id"],
        "second_object_offset": [
            math.copysign(float(active_postures.second_pick_offset_x), float(second["offset"][0])),
            0.0,
            0.0,
        ],
        "second_prepare_offset": [math.copysign(0.12, float(second["prepare"][0])), 0.0, 0.14],
        "recenter_position_delta": recenter_delta,
        "recenter_body_position": _recenter_body_position_for_layer(pick_layer, active_postures),
        "place_fold_waist_positions": _body_positions_for_layer(place_layer, active_postures),
        "place_via_waypoints": [list(float(v) for v in wp) for wp in (place_via_waypoints or ())],
        "pick_via_waypoints": [list(float(v) for v in wp) for wp in (pick_via_waypoints or ())],
        "should_retract_after_place": bool(should_retract_after_place),
    }


def _compute_pick_via_waypoints(
    snapshot: WorldSnapshot,
    src_occ: PalletOccupancy,
    pick_side: str,
) -> list[list[float]]:
    if pick_side not in ("+y", "-y"):
        return []
    cx, cy = src_occ.geometry.frame.center
    rx, ry = snapshot.robot_xy
    target_y = float(cy) + 1.25 if pick_side == "+y" else float(cy) - 1.25
    lo_y, hi_y = min(float(ry), target_y), max(float(ry), target_y)
    blocking = [
        occ
        for occ in snapshot.pallets.values()
        if lo_y + 0.35 < float(occ.geometry.frame.center[1]) < hi_y - 0.35
        and abs(float(occ.geometry.frame.center[0]) - float(cx)) < 1.5
    ]
    if not blocking:
        return []
    aisle_x = (
        min([float(cx)] + [float(o.geometry.frame.center[0]) for o in blocking])
        - 1.65
    )
    transit_yaw = math.pi * 0.5 if target_y > float(ry) else -math.pi * 0.5
    waypoints: list[list[float]] = []
    if float(rx) > aisle_x + 0.45:
        waypoints.append([aisle_x, float(ry), transit_yaw])
    waypoints.append([aisle_x, target_y, 0.0])
    return waypoints


def _choose_approach_side(zone: PalletZoneSpec, slot: tuple[int, int]) -> str:
    cols, rows = zone.layout
    col, row = slot
    preferred = "+y" if row >= rows - 1 else "-y"
    if rows == 1:
        preferred = zone.approach_sides[0]
    if preferred in zone.approach_sides:
        return preferred
    # Fallback order: +y / -y matching configured sides.
    for candidate in zone.approach_sides:
        if candidate in ("+y", "-y"):
            return candidate
    del cols, col
    return zone.approach_sides[0]


class StreamScheduler:
    """Stateless-per-tick scheduler choosing the next `(item, sink_slot)` job from live state."""

    def __init__(self, config: StreamConfig, *, robot_key: str = "") -> None:
        self._config = config
        self._robot_key = str(robot_key or "").strip()
        self._postures = resolve_robot_postures(config, robot_key=self._robot_key)
        self._rr_cursor = 0
        self._cooldown_until: dict[str, int] = {}

    def mark_failed(self, item_key: str, current_attempt_count: int) -> None:
        cd = self._config.policy.failed_item_cooldown_jobs
        if cd > 0:
            self._cooldown_until[item_key] = current_attempt_count + cd

    def clear_cooldown(self, item_key: str) -> None:
        self._cooldown_until.pop(item_key, None)

    def _eligible_sinks(
        self,
        snapshot: WorldSnapshot,
        item: ItemState,
    ) -> list[tuple[PalletOccupancy, tuple[int, int], int]]:
        out: list[tuple[PalletOccupancy, tuple[int, int], int]] = []
        for zone in self._config.sinks:
            if zone.accept_categories is not None and item.category not in zone.accept_categories:
                continue
            occ = snapshot.pallets.get(zone.zone_id)
            if occ is None:
                continue
            if self._config.world_flow.enabled and occ.count >= zone.effective_recycle_at:
                continue
            free = occ.next_free_slot_and_layer()
            if free is not None:
                out.append((occ, free[0], free[1]))
        return out

    def _select_sink(
        self,
        snapshot: WorldSnapshot,
        item: ItemState,
    ) -> tuple[PalletOccupancy, tuple[int, int], int] | None:
        eligible = self._eligible_sinks(snapshot, item)
        if not eligible:
            return None
        pol = self._config.policy
        if pol.routing == "by_category":
            mapped_zone = pol.category_map.get(item.category)
            if mapped_zone:
                for cand in eligible:
                    if cand[0].geometry.zone.zone_id == mapped_zone:
                        return cand
        if pol.routing == "round_robin":
            idx = self._rr_cursor % len(eligible)
            self._rr_cursor += 1
            return eligible[idx]
        return eligible[0]

    def _source_candidates(
        self,
        snapshot: WorldSnapshot,
        attempt_counter: int,
    ) -> list[tuple[PalletZoneSpec, PalletOccupancy, ItemState]]:
        pol = self._config.policy
        settled_max = self._config.items.settled_speed_max
        candidates: list[tuple[PalletZoneSpec, PalletOccupancy, ItemState]] = []
        for zone in self._config.sources:
            occ = snapshot.pallets.get(zone.zone_id)
            if occ is None:
                continue
            for item in occ.top_items():
                if zone.pick_slots is not None and item.slot not in zone.pick_slots:
                    continue
                if not item.upright or item.linear_speed > settled_max:
                    continue
                if self._cooldown_until.get(item.key, 0) > attempt_counter:
                    continue
                if item.slot is None or item.layer is None:
                    continue
                candidates.append((zone, occ, item))

        def _sort_key(entry: tuple[PalletZoneSpec, PalletOccupancy, ItemState]) -> tuple[Any, ...]:
            zone, _occ, item = entry
            assert item.slot is not None and item.layer is not None
            cols, rows = zone.layout
            col, row = item.slot
            if pol.pick_order == "nearest_top_layer":
                dist = math.hypot(
                    float(item.position[0]) - snapshot.robot_xy[0],
                    float(item.position[1]) - snapshot.robot_xy[1],
                )
                return (-int(item.layer), dist, item.key)
            # Default: top_layer_first -> higher layer first, +Y row before -Y row, -X col first.
            row_pri = 0 if row == rows - 1 else 1
            # right_first: the -y approach faces +y, so world +X is on the robot's right -> take high cols first.
            col_pri = -col if (pol.pick_col_order == "right_first" and row != rows - 1) else col
            return (-int(item.layer), row_pri, col_pri, item.key)

        return sorted(candidates, key=_sort_key)

    def _should_retract_after_place(
        self,
        snapshot: WorldSnapshot,
        *,
        job_index: int,
        sink_zone: PalletZoneSpec,
    ) -> bool:
        if self._config.policy.max_jobs is not None and int(job_index) >= int(self._config.policy.max_jobs):
            return True
        total_src_items = sum(
            snapshot.pallets[z.zone_id].count
            for z in self._config.sources
            if z.zone_id in snapshot.pallets
        )
        if not self._config.world_flow.enabled and total_src_items <= 1:
            return True
        rem_sink_slots = 0
        for z in self._config.sinks:
            occ = snapshot.pallets.get(z.zone_id)
            if occ is None:
                continue
            post_count = occ.count + (1 if z.zone_id == sink_zone.zone_id else 0)
            cap = min(z.capacity, z.effective_recycle_at) if self._config.world_flow.enabled else z.capacity
            rem_sink_slots += max(0, cap - post_count)
        return rem_sink_slots <= 0

    def next_job(
        self,
        snapshot: WorldSnapshot,
        job_index: int,
        *,
        attempt_counter: int = 0,
    ) -> StreamJob | None:
        """Choose the next feasible `(item, destination)` job, or ``None`` if blocked/empty."""
        for src_zone, src_occ, item in self._source_candidates(snapshot, attempt_counter):
            sink_choice = self._select_sink(snapshot, item)
            if sink_choice is None:
                continue
            sink_occ, place_slot, place_layer = sink_choice
            sink_zone = sink_occ.geometry.zone
            assert item.slot is not None and item.layer is not None
            pick_slot = item.slot
            pick_layer = item.layer
            pick_side = _choose_approach_side(src_zone, pick_slot)
            place_side = _choose_approach_side(sink_zone, place_slot)
            if src_zone.layout[0] == 2:
                adj_slot = (1 - pick_slot[0], pick_slot[1])
                adjacent_occupied = len(src_occ.stacks.get(adj_slot) or []) > pick_layer
            else:
                adjacent_occupied = True

            if sink_zone.layout[0] == 2:
                place_adj_slot = (1 - place_slot[0], place_slot[1])
                place_adjacent_occupied = len(sink_occ.stacks.get(place_adj_slot) or []) > place_layer
            else:
                place_adjacent_occupied = False

            src_cx, src_cy = src_occ.geometry.frame.center
            sink_cx, sink_cy = sink_occ.geometry.frame.center
            aisle_x = min(float(src_cx), float(sink_cx)) - 1.65
            if sink_cy > src_cy + 0.5:
                if pick_side == "-y" and place_side == "-y":
                    place_via_waypoints = [
                        [aisle_x, float(src_cy) - 1.35, math.pi * 0.5],
                        [aisle_x, float(src_cy) + 1.45, 0.0],
                    ]
                elif pick_side == "+y" and place_side == "+y":
                    place_via_waypoints = [
                        [aisle_x, float(sink_cy) - 1.35, math.pi * 0.5],
                        [aisle_x, float(sink_cy) + 1.25, 0.0],
                    ]
                elif pick_side == "-y" and place_side == "+y":
                    place_via_waypoints = [
                        [aisle_x, float(src_cy) - 1.35, math.pi * 0.5],
                        [aisle_x, float(sink_cy) + 1.25, 0.0],
                    ]
                else:
                    place_via_waypoints = []
            elif sink_cy < src_cy - 0.5:
                if pick_side == "+y" and place_side == "+y":
                    place_via_waypoints = [
                        [aisle_x, float(src_cy) + 1.35, -math.pi * 0.5],
                        [aisle_x, float(src_cy) - 1.45, 0.0],
                    ]
                elif pick_side == "-y" and place_side == "-y":
                    place_via_waypoints = [
                        [aisle_x, float(sink_cy) + 1.35, -math.pi * 0.5],
                        [aisle_x, float(sink_cy) - 1.25, 0.0],
                    ]
                elif pick_side == "+y" and place_side == "-y":
                    place_via_waypoints = [
                        [aisle_x, float(src_cy) + 1.35, -math.pi * 0.5],
                        [aisle_x, float(sink_cy) - 1.25, 0.0],
                    ]
                else:
                    place_via_waypoints = []
            else:
                place_via_waypoints = []

            pick_via_waypoints = _compute_pick_via_waypoints(snapshot, src_occ, pick_side)
            should_retract_after_place = self._should_retract_after_place(
                snapshot,
                job_index=job_index,
                sink_zone=sink_zone,
            )

            bindings = compute_bimanual_crate_pick_binding(
                pick_side=pick_side,
                pick_slot=pick_slot,
                source_layout=src_zone.layout,
                pick_layer=pick_layer,
                place_side=place_side,
                place_slot=place_slot,
                place_layer=place_layer,
                item_key=item.key,
                source_object_key=src_zone.object_key,
                sink_object_key=sink_zone.object_key,
                source_layout_str=src_zone.layout_str,
                sink_layout_str=sink_zone.layout_str,
                item_height=self._config.items.item_height,
                adjacent_occupied=adjacent_occupied,
                sink_layout=sink_zone.layout,
                place_adjacent_occupied=place_adjacent_occupied,
                place_via_waypoints=place_via_waypoints,
                pick_via_waypoints=pick_via_waypoints,
                should_retract_after_place=should_retract_after_place,
                postures=self._postures,
            )
            required_arm = self._config.policy.lateral_first_arm
            if required_arm and bindings["needs_lateral_pull"] and bindings["first_arm"] != required_arm:
                continue
            for var_name, table in self._config.binding_variants.items():
                extra = table.get(str(bindings.get(var_name)))
                if extra:
                    bindings.update(copy.deepcopy(extra))
            return StreamJob(
                job_index=int(job_index),
                item=item,
                source_zone=src_zone,
                sink_zone=sink_zone,
                pick_slot=pick_slot,
                pick_layer=pick_layer,
                place_slot=place_slot,
                place_layer=place_layer,
                bindings=bindings,
            )
        return None
