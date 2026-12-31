"""Kinematic bindings and multi-pallet routing scheduler for crate streams."""

from __future__ import annotations

import copy
import math
from typing import Any

from robot_action_composer.task_runtime.pallet_grid import pallet_approach_pose
from robot_action_composer.task_runtime.stream.models import (
    ItemState,
    PalletOccupancy,
    PalletZoneSpec,
    RobotPosturesSpec,
    StreamConfig,
    StreamJob,
    WorkzoneSpec,
    WorldSnapshot,
)
from robot_action_composer.task_runtime.stream.world_state import waybill_world_normal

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
    place_smooth_via_waypoints: list[list[float]] | tuple[tuple[float, ...], ...] | None = None,
    pick_smooth_via_waypoints: list[list[float]] | tuple[tuple[float, ...], ...] | None = None,
    pick_nav_single_arc: bool = False,
    place_nav_single_arc: bool = False,
    should_retract_after_place: bool = True,
    postures: RobotPosturesSpec | None = None,
    first_arm_override: str | None = None,
    place_outer_override: str | None = None,
    pick_is_inner_row: bool = False,
    place_is_inner_row: bool = False,
    place_support_object_key: str = "",
    place_support_prim_path: str = "",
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

    if first_arm_override in ("left", "right"):
        first_arm = first_arm_override
    second_arm = "left" if first_arm == "right" else "right"
    first = arm_spec[first_arm]
    second = arm_spec[second_arm]

    sink_cols = int(sink_layout[0])
    place_col = int(place_slot[0])
    if place_outer_override in ("left", "right"):
        place_outer = place_outer_override
    elif place_side == "-y":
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
    if pick_is_inner_row and active_postures.pick_approach_distance_inner is not None:
        pick_dist = float(active_postures.pick_approach_distance_inner)
    elif can_bimanual_pick and active_postures.pick_approach_distance_bimanual is not None:
        pick_dist = min(nominal_pick_dist, float(active_postures.pick_approach_distance_bimanual))
    else:
        pick_dist = nominal_pick_dist
    place_dist = (
        float(active_postures.place_approach_distance_inner)
        if (place_is_inner_row and active_postures.place_approach_distance_inner is not None)
        else float(active_postures.place_approach_distance)
    )
    is_middle_aisle = (
        not bool(place_via_waypoints)
        and not bool(place_nav_single_arc)
        and ((pick_side == "+y" and place_side == "-y") or (pick_side == "-y" and place_side == "+y"))
    )
    # Inner-row BODY_LOCK mode prevents OCS2 BODY_FREE from lunging the torso past the front wheel axle
    # (which tips the robot base forward on stacked 3x3 inner-row placements).
    place_inner_body_lock = bool(
        place_is_inner_row
        and active_postures.inner_row_body_lock_min_layer is not None
        and int(place_layer) >= int(active_postures.inner_row_body_lock_min_layer)
    )
    # Rear-facing waist-turn on L2+ inner row (or any BODY_LOCK inner row) forces either torso collision
    # with the stacked front-row crate or axle CoM tip-over; keep those inner rows forward-facing while
    # retaining fast waist-turn on all eligible outer rows and 2x2 middle-aisle jobs.
    place_waist_turn = bool(
        active_postures.waist_turn_place_enabled
        and is_middle_aisle
        and int(place_layer) >= int(active_postures.waist_turn_min_layer)
        and not place_inner_body_lock
        and not (bool(place_is_inner_row) and int(place_layer) >= 2)
    )
    if place_waist_turn:
        wt_body_tbl = active_postures.waist_turn_layer_body_positions
        if wt_body_tbl:
            nearest_l = min(wt_body_tbl.keys(), key=lambda k: abs(k - int(place_layer)))
            place_fold_waist_positions = list(wt_body_tbl[nearest_l])
        else:
            place_fold_waist_positions = _body_positions_for_layer(place_layer, active_postures)
            if len(place_fold_waist_positions) >= 4:
                place_fold_waist_positions[3] = float(active_postures.waist_turn_yaw_rad)
        wt_dist_tbl = (
            active_postures.waist_turn_approach_distance_inner_by_layer
            if (place_is_inner_row and active_postures.waist_turn_approach_distance_inner_by_layer)
            else active_postures.waist_turn_approach_distance_by_layer
        )
        if wt_dist_tbl:
            nearest_d = min(wt_dist_tbl.keys(), key=lambda k: abs(k - int(place_layer)))
            place_dist = float(wt_dist_tbl[nearest_d])
        place_approach_yaw_offset = math.pi
        place_retreat_xyz = [0.18, 0.0, 0.22]
        post_place_back_out_rel = [0.50, 0.0, 0.0]
    else:
        inner_body_tbl = active_postures.inner_row_layer_body_positions
        if place_inner_body_lock and inner_body_tbl:
            nearest_l = min(inner_body_tbl.keys(), key=lambda k: abs(k - int(place_layer)))
            place_fold_waist_positions = list(inner_body_tbl[nearest_l])
        else:
            place_fold_waist_positions = _body_positions_for_layer(place_layer, active_postures)
        place_approach_yaw_offset = 0.0
        place_retreat_xyz = [-0.18, 0.0, 0.22]
        post_place_back_out_rel = [-0.50, 0.0, 0.0]
    place_body_mode = "BODY_LOCK" if place_inner_body_lock else "BODY_FREE"
    place_arm_mode_commands = ["ARMS_INDEPENDENT", place_body_mode]
    place_align_distance = (
        max(1.12, round(place_dist + 0.45, 3))
        if bool(place_nav_single_arc)
        else max(0.95, round(place_dist + 0.25, 3))
    )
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
        "place_support_object_key": str(place_support_object_key or "").strip(),
        "place_support_prim_path": str(place_support_prim_path or "").strip(),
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
        "place_approach_distance": place_dist,
        "pick_is_inner_row": bool(pick_is_inner_row),
        "place_is_inner_row": bool(place_is_inner_row),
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
        "place_fold_waist_positions": place_fold_waist_positions,
        "place_fold_waist_duration": 2.2 if place_waist_turn else 1.8,
        "place_waist_turn": place_waist_turn,
        "place_body_mode": place_body_mode,
        "place_arm_mode_commands": place_arm_mode_commands,
        "place_approach_yaw_offset": place_approach_yaw_offset,
        "place_align_distance": place_align_distance,
        "place_retreat_xyz": place_retreat_xyz,
        "post_place_back_out_rel": post_place_back_out_rel,
        "place_via_waypoints": [list(float(v) for v in wp) for wp in (place_via_waypoints or ())],
        "pick_via_waypoints": [list(float(v) for v in wp) for wp in (pick_via_waypoints or ())],
        "place_smooth_via_waypoints": [list(float(v) for v in wp) for wp in (place_smooth_via_waypoints or ())],
        "pick_smooth_via_waypoints": [list(float(v) for v in wp) for wp in (pick_smooth_via_waypoints or ())],
        "pick_nav_single_arc": bool(pick_nav_single_arc),
        "pick_nav_split": not bool(pick_nav_single_arc),
        "place_nav_single_arc": bool(place_nav_single_arc),
        "place_nav_split": not bool(place_nav_single_arc),
        "should_retract_after_place": bool(should_retract_after_place),
    }


def _pallet_backout_waypoint(
    snapshot: WorldSnapshot,
    *,
    backout_edge_dist: float = 0.96,
    blend_radius: float = 0.14,
) -> list[float] | None:
    """If the robot is parked near any pallet's ``±Y`` face, emit a straight outward back-out via point."""
    rx, ry = float(snapshot.robot_xy[0]), float(snapshot.robot_xy[1])
    ryaw = float(snapshot.robot_yaw)
    for occ in snapshot.pallets.values():
        cx, cy = float(occ.geometry.frame.center[0]), float(occ.geometry.frame.center[1])
        hx, hy = float(occ.geometry.frame.half_x), float(occ.geometry.frame.half_y)
        if abs(rx - cx) <= hx + 0.65 and (hy + 0.05) < abs(ry - cy) < (hy + 0.80):
            sign = 1.0 if ry >= cy else -1.0
            out_y = cy + sign * (hy + float(backout_edge_dist))
            if abs(out_y - ry) >= 0.18:
                return [round(rx, 4), round(out_y, 4), round(ryaw, 4), round(float(blend_radius), 3)]
    return None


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
    if abs(target_y - float(ry)) > 2.0:
        waypoints.append([aisle_x, 0.5 * (float(ry) + target_y), transit_yaw])
    waypoints.append([aisle_x, target_y, 0.0])
    return waypoints


def _compute_pick_smooth_via_waypoints(
    snapshot: WorldSnapshot,
    src_occ: PalletOccupancy,
    pick_side: str,
) -> tuple[list[list[float]], bool]:
    """Compute WeiFu-V3-style curved progressive-yaw empty-return waypoints around pallets.

    Returns ``(waypoints, is_corridor_arc)`` where each waypoint is ``[x, y, yaw, blend_radius]``.
    ``is_corridor_arc`` is True when crossing around one or more pallets via the ``-X`` corridor
    (allowing a single non-stop ``direct + continuous_blend`` arc straight to ``approach_distance``).
    """
    if pick_side not in ("+y", "-y"):
        return [], False
    backout_wp = _pallet_backout_waypoint(snapshot, backout_edge_dist=0.96, blend_radius=0.14)
    start_x = float(backout_wp[0]) if backout_wp is not None else float(snapshot.robot_xy[0])
    start_y = float(backout_wp[1]) if backout_wp is not None else float(snapshot.robot_xy[1])
    cx, cy = float(src_occ.geometry.frame.center[0]), float(src_occ.geometry.frame.center[1])
    src_hy = float(src_occ.geometry.frame.half_y)
    target_y = cy + (src_hy + 0.85) if pick_side == "+y" else cy - (src_hy + 0.85)
    lo_y, hi_y = min(start_y, target_y), max(start_y, target_y)
    blocking = [
        occ
        for occ in snapshot.pallets.values()
        if lo_y + 0.35 < float(occ.geometry.frame.center[1]) < hi_y - 0.35
        and abs(float(occ.geometry.frame.center[0]) - cx) < 1.5
    ]
    if not blocking:
        return ([backout_wp] if backout_wp is not None else []), False

    aisle_x = min([cx] + [float(o.geometry.frame.center[0]) for o in blocking]) - 1.74
    top_block_y = max(float(o.geometry.frame.center[1]) + float(o.geometry.frame.half_y) for o in blocking)
    bot_block_y = min(float(o.geometry.frame.center[1]) - float(o.geometry.frame.half_y) for o in blocking)
    mid_y = 0.5 * (top_block_y + bot_block_y)

    waypoints: list[list[float]] = [backout_wp] if backout_wp is not None else []
    going_south = target_y < start_y
    if going_south:
        entry_y = max(start_y - 0.20, top_block_y + 0.72)
        if start_x > aisle_x + 0.45:
            waypoints.append([round(aisle_x + 0.22, 4), round(entry_y, 4), round(-2.3562, 4), 0.40])
        mid_yaw = math.pi if (entry_y - (bot_block_y - 0.72) > 2.2 or pick_side == "-y") else -2.25
        waypoints.append([round(aisle_x, 4), round(mid_y, 4), round(mid_yaw, 4), 0.44])
        exit_y = min(target_y + 0.15, bot_block_y - 0.72)
        exit_yaw = 2.3562 if pick_side == "-y" else -1.85
        waypoints.append([round(aisle_x + 0.25, 4), round(exit_y, 4), round(exit_yaw, 4), 0.40])
    else:
        entry_y = min(start_y + 0.20, bot_block_y - 0.72)
        if start_x > aisle_x + 0.45:
            waypoints.append([round(aisle_x + 0.22, 4), round(entry_y, 4), round(2.3562, 4), 0.40])
        mid_yaw = math.pi if ((top_block_y + 0.72) - entry_y > 2.2 or pick_side == "+y") else 2.25
        waypoints.append([round(aisle_x, 4), round(mid_y, 4), round(mid_yaw, 4), 0.44])
        exit_y = max(target_y - 0.15, top_block_y + 0.72)
        exit_yaw = -2.3562 if pick_side == "+y" else 1.85
        waypoints.append([round(aisle_x + 0.25, 4), round(exit_y, 4), round(exit_yaw, 4), 0.40])
    return waypoints, True


def _compute_place_smooth_via_waypoints(
    *,
    src_occ: PalletOccupancy,
    sink_occ: PalletOccupancy,
    pick_side: str,
    place_side: str,
    pick_slot: tuple[int, int],
    pick_dist: float,
    pick_lateral_offset: float,
    place_align_dist: float,
) -> tuple[list[list[float]], bool]:
    """Compute WeiFu-V3-style curved progressive-yaw loaded-carry waypoints (including straight back-out).

    Keeps the carried crate pointing outward toward ``-X`` (away from pallets) throughout every turn.
    Returns ``(waypoints, is_corridor_arc)``.
    """
    src_cx, src_cy = float(src_occ.geometry.frame.center[0]), float(src_occ.geometry.frame.center[1])
    sink_cx, sink_cy = float(sink_occ.geometry.frame.center[0]), float(sink_occ.geometry.frame.center[1])
    src_hy = float(src_occ.geometry.frame.half_y)
    sink_hy = float(sink_occ.geometry.frame.half_y)
    mid_corridor_y = 0.5 * (src_cy + sink_cy)

    pick_app = pallet_approach_pose(
        src_occ.geometry.frame,
        layout=src_occ.geometry.zone.layout,
        side=pick_side,
        distance_m=float(pick_dist),
        slot=pick_slot,
    )
    pick_yaw = float(pick_app.yaw)
    pick_x = float(pick_app.x) - math.sin(pick_yaw) * float(pick_lateral_offset)

    # Straight back-out waypoint clear of adjacent source-pallet crates before any curve/rotation.
    if pick_side == "+y":
        raw_back_y = src_cy + src_hy + float(pick_dist) + 0.52
        back_y = min(mid_corridor_y, raw_back_y) if sink_cy > src_cy + 0.5 else raw_back_y
    elif pick_side == "-y":
        raw_back_y = src_cy - src_hy - float(pick_dist) - 0.52
        back_y = max(mid_corridor_y, raw_back_y) if sink_cy < src_cy - 0.5 else raw_back_y
    else:
        return [], False
    backout_wp = [round(pick_x, 4), round(back_y, 4), round(pick_yaw, 4), 0.14]

    # Carried crate extends ~0.85 m ahead of base_footprint; keep wide -X aisle and outer Y clearance
    # strictly clear of both pallets even when traversing across all 3 columns (col=0..2).
    aisle_x = min(src_cx, sink_cx) - 1.76
    outer_clear_dist = max(1.22, float(place_align_dist) + 0.10)
    sink_outer_y_pos = sink_cy + sink_hy + outer_clear_dist
    sink_outer_y_neg = sink_cy - sink_hy - outer_clear_dist
    src_outer_y_pos = src_cy + src_hy + max(1.18, float(pick_dist) + 0.55)
    src_outer_y_neg = src_cy - src_hy - max(1.18, float(pick_dist) + 0.55)

    if sink_cy > src_cy + 0.5:
        if pick_side == "-y" and place_side == "-y":
            return [
                [round(pick_x, 4), round(src_outer_y_neg, 4), round(pick_yaw, 4), 0.15],
                [round(aisle_x + 0.35, 4), round(src_outer_y_neg, 4), round(2.3562, 4), 0.42],
                [round(aisle_x, 4), round(src_cy, 4), round(2.0944, 4), 0.44],
                [round(aisle_x + 0.40, 4), round(mid_corridor_y, 4), round(1.85, 4), 0.42],
            ], True
        if pick_side == "+y" and place_side == "+y":
            return [
                backout_wp,
                [round(aisle_x + 0.35, 4), round(mid_corridor_y, 4), round(-2.3562, 4), 0.42],
                [round(aisle_x, 4), round(sink_cy, 4), round(-2.60, 4), 0.44],
                [round(aisle_x + 0.40, 4), round(sink_outer_y_pos, 4), round(-2.3562, 4), 0.42],
            ], True
        if pick_side == "-y" and place_side == "+y":
            return [
                [round(pick_x, 4), round(src_outer_y_neg, 4), round(pick_yaw, 4), 0.15],
                [round(aisle_x + 0.35, 4), round(src_outer_y_neg, 4), round(2.3562, 4), 0.42],
                [round(aisle_x, 4), round(src_cy, 4), round(2.0944, 4), 0.44],
                [round(aisle_x, 4), round(sink_cy, 4), round(2.0944, 4), 0.44],
                [round(aisle_x + 0.40, 4), round(sink_outer_y_pos, 4), round(-2.3562, 4), 0.42],
            ], True
        return [backout_wp], False

    if sink_cy < src_cy - 0.5:
        if pick_side == "+y" and place_side == "+y":
            return [
                [round(pick_x, 4), round(src_outer_y_pos, 4), round(pick_yaw, 4), 0.15],
                [round(aisle_x + 0.35, 4), round(src_outer_y_pos, 4), round(-2.3562, 4), 0.42],
                [round(aisle_x, 4), round(src_cy, 4), round(-2.0944, 4), 0.44],
                [round(aisle_x + 0.40, 4), round(mid_corridor_y, 4), round(-1.85, 4), 0.42],
            ], True
        if pick_side == "-y" and place_side == "-y":
            return [
                backout_wp,
                [round(aisle_x + 0.35, 4), round(mid_corridor_y, 4), round(2.3562, 4), 0.42],
                [round(aisle_x, 4), round(sink_cy, 4), round(2.60, 4), 0.44],
                [round(aisle_x + 0.40, 4), round(sink_outer_y_neg, 4), round(2.3562, 4), 0.42],
            ], True
        if pick_side == "+y" and place_side == "-y":
            return [
                [round(pick_x, 4), round(src_outer_y_pos, 4), round(pick_yaw, 4), 0.15],
                [round(aisle_x + 0.35, 4), round(src_outer_y_pos, 4), round(-2.3562, 4), 0.42],
                [round(aisle_x, 4), round(src_cy, 4), round(-2.0944, 4), 0.44],
                [round(aisle_x, 4), round(sink_cy, 4), round(-2.0944, 4), 0.44],
                [round(aisle_x + 0.40, 4), round(sink_outer_y_neg, 4), round(2.3562, 4), 0.42],
            ], True
        return [backout_wp], False

    return [backout_wp], False


def _mat3_from_quat_xyzw(q: tuple[float, float, float, float]) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Return 3x3 rotation matrix as 3 column vectors ``(ex, ey, ez)``."""
    qx, qy, qz, qw = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    ex = (1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + qz * qw), 2.0 * (qx * qz - qy * qw))
    ey = (2.0 * (qx * qy - qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz + qx * qw))
    ez = (2.0 * (qx * qz + qy * qw), 2.0 * (qy * qz - qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy))
    return (ex, ey, ez)


def _vdot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vcross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vscale(a: tuple[float, float, float], s: float) -> tuple[float, float, float]:
    return (a[0] * s, a[1] * s, a[2] * s)


def _vnorm(a: tuple[float, float, float]) -> tuple[float, float, float]:
    n = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    if n < 1e-12:
        return (1.0, 0.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def _quat_xyzw_from_cols(
    cx: tuple[float, float, float],
    cy: tuple[float, float, float],
    cz: tuple[float, float, float],
) -> list[float]:
    """Convert right-handed 3x3 column basis ``(cx, cy, cz)`` to unit quaternion ``[x, y, z, w]``."""
    m00, m10, m20 = cx
    m01, m11, m21 = cy
    m02, m12, m22 = cz
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m00 - m11 - m22)) * 2.0
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m11 - m00 - m22)) * 2.0
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + m22 - m00 - m11)) * 2.0
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) or 1.0
    return [qx / n, qy / n, qz / n, qw / n]


def _rot_z_vec(v: tuple[float, float, float], yaw: float) -> tuple[float, float, float]:
    c, s = math.cos(yaw), math.sin(yaw)
    return (c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])


def _wrap_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _quat_mul_xyzw(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _quat_conj_xyzw(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x, y, z, w = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    n2 = x * x + y * y + z * z + w * w
    if n2 < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (-x / n2, -y / n2, -z / n2, w / n2)


def _quat_from_yaw_pitch(yaw: float, pitch: float) -> tuple[float, float, float, float]:
    """Return world quaternion ``Rz(yaw) * Ry(pitch)`` in ``xyzw`` order."""
    qz = (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))
    qy = (0.0, math.sin(0.5 * pitch), 0.0, math.cos(0.5 * pitch))
    return _quat_mul_xyzw(qz, qy)


def _vadd(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _claw_tip_pose(
    p_face: tuple[float, float, float],
    n_in: tuple[float, float, float],
    u_fingers: tuple[float, float, float],
    *,
    side: str,
    alpha_deg: float = 14.0,
    d_face: float = 0.076,
    d_u: float = -0.056,
) -> tuple[list[float], list[float]]:
    """Compute Xhand1 arched-claw ``task_palm_tip`` pose ``(pos_xyz, quat_xyzw)`` in the given frame.

    Matches the empirically verified PhysX arched-claw geometry (``claw_open`` / ``claw_grasp``,
    ``alpha=+14 deg``, ``d_face=68 mm``, ``d_u=-56 mm``) and ``task_palm_tip`` offset
    ``(+0.025, 0, +0.095)`` in ``hand_base`` with Left ``[hb_z, -hb_x, -hb_y]`` and
    Right ``[hb_z, +hb_x, +hb_y]``.
    """
    n = _vnorm(n_in)
    proj = _vdot(u_fingers, n)
    u = _vnorm((u_fingers[0] - proj * n[0], u_fingers[1] - proj * n[1], u_fingers[2] - proj * n[2]))
    hb_y = _vnorm(_vcross(u, n))
    a = math.radians(alpha_deg)
    ca, sa = math.cos(a), math.sin(a)
    hb_x = (ca * n[0] - sa * u[0], ca * n[1] - sa * u[1], ca * n[2] - sa * u[2])
    hb_z = (sa * n[0] + ca * u[0], sa * n[1] + ca * u[1], sa * n[2] + ca * u[2])
    p_hb = _vadd(_vadd(p_face, _vscale(n, -d_face)), _vscale(u, d_u))
    p_tip = _vadd(_vadd(p_hb, _vscale(hb_x, 0.025)), _vscale(hb_z, 0.095))
    if side == "left":
        q_tip = _quat_xyzw_from_cols(hb_z, _vscale(hb_x, -1.0), _vscale(hb_y, -1.0))
    else:
        q_tip = _quat_xyzw_from_cols(hb_z, hb_x, hb_y)
    return [round(v, 4) for v in p_tip], [round(v, 6) for v in q_tip]


def compute_workzone_parcel_bindings(
    *,
    item: ItemState,
    wz: WorkzoneSpec,
    robot_xy: tuple[float, float],
    robot_yaw: float,
) -> dict[str, Any]:
    """Compute orientation-aware dual-palm grasp & flip bindings for one parcel in ``workzone``.

    Every orientation converges to a collision-free flat ``waybill_up`` parcel on the
    workbench before transferring at constant ergonomic ``+25 deg`` pitch to ``outfeed_belt``:
      - ``waybill_up``: Stage C only (pick ``+25 deg`` -> place outfeed ``+25 deg``).
      - ``waybill_down``: Stage A (pick ``+5 deg`` -> flip ``+90 deg`` to edge with waybill ``-fwd``)
        -> Stage B (pick ``-2 deg`` -> flip ``+90 deg`` to flat UP at ``+88 deg``) -> Stage C.
      - ``waybill_side`` (waybill facing ``-fwd``): Stage B (``-2 -> +88 deg``) -> Stage C.
      - ``waybill_side`` (waybill facing ``+fwd``): Stage B' (horizontal ``+93 -> +3 deg``) -> Stage C.
      - ``waybill_side`` (waybill facing left/right): Stage A' (yaw ``+/-90 deg`` to ``-fwd``)
        -> Stage B (``-2 -> +88 deg``) -> Stage C.
    """
    cols = _mat3_from_quat_xyzw(item.orientation)
    wn = waybill_world_normal(item.orientation, wz.waybill_local_axis)
    cos_z = float(wn[2])
    if cos_z >= wz.waybill_up_cos_min:
        waybill_state = "up"
    elif cos_z <= wz.waybill_down_cos_max:
        waybill_state = "down"
    else:
        waybill_state = "side"

    size = item.size if item.size is not None else wz.default_item_size
    half_ext = (0.5 * float(size[0]), 0.5 * float(size[1]), 0.5 * float(size[2]))
    margin = float(wz.palm_contact_margin_m)
    z_up = (0.0, 0.0, 1.0)

    dx_p = float(item.position[0]) - float(robot_xy[0])
    dy_p = float(item.position[1]) - float(robot_xy[1])
    yaw_app = math.atan2(dy_p, dx_p)
    y_lat_app = (-math.sin(yaw_app), math.cos(yaw_app), 0.0)

    # Identify current vertical local axis and the two horizontal local axes
    k_up = max((0, 1, 2), key=lambda k: abs(cols[k][2]))
    sign_up = 1.0 if cols[k_up][2] >= 0.0 else -1.0
    horiz = [k for k in (0, 1, 2) if k != k_up]

    side_needs_yaw = False
    if waybill_state == "side" and 2 in horiz:
        k_non_wb = [k for k in horiz if k != 2][0]
        if abs(_vdot(cols[k_non_wb], y_lat_app)) >= 0.50:
            k_lat = k_non_wb
            side_needs_yaw = False
        else:
            k_lat = 2
            side_needs_yaw = True
    else:
        # Align flat-parcel grasp yaw to workbench nominal direction (prevents +-90 deg sideways
        # flips on parcels near +-45 deg symmetry).
        dx_w0 = float(wz.workbench_flip_world_xy[0]) - float(robot_xy[0])
        dy_w0 = float(wz.workbench_flip_world_xy[1]) - float(robot_xy[1])
        yaw_w0 = math.atan2(dy_w0, dx_w0)
        y_lat_pref = (-math.sin(yaw_w0), math.cos(yaw_w0), 0.0)
        k_lat = max(horiz, key=lambda k: abs(_vdot(cols[k], y_lat_pref)))

    k_fwd = [k for k in horiz if k != k_lat][0]
    sign_lat = 1.0 if _vdot(cols[k_lat], y_lat_app) >= 0.0 else -1.0

    # Exact horizontal left-axis and approach forward yaw in world & base_link frames
    left_w = _vscale(cols[k_lat], sign_lat)
    lxy_n = math.hypot(left_w[0], left_w[1]) or 1.0
    left_xy = (left_w[0] / lxy_n, left_w[1] / lxy_n)
    fwd_xy = (left_xy[1], -left_xy[0])
    fwd_3 = (fwd_xy[0], fwd_xy[1], 0.0)
    sign_fwd = 1.0 if _vdot(cols[k_fwd], fwd_3) >= 0.0 else -1.0
    grasp_yaw_world = math.atan2(fwd_xy[1], fwd_xy[0])
    grasp_yaw_base = _wrap_pi(grasp_yaw_world - float(robot_yaw))

    wb_fwd_dot = wn[0] * fwd_xy[0] + wn[1] * fwd_xy[1]
    wb_on_left_app = _vdot(cols[2], left_w) >= 0.0 if side_needs_yaw else False
    # For side_needs_yaw, ALWAYS yaw +65 deg CCW (easy arm kinematics):
    #   - waybill on +left  -> +65 deg CCW lands waybill in -fwd hemisphere -> Stage B (flip_pos_90)
    #   - waybill on -left  -> +65 deg CCW lands waybill in +fwd hemisphere -> Stage B' (flip_neg_90)
    flip_neg_90 = bool(
        (waybill_state == "side" and not side_needs_yaw and wb_fwd_dot > 0.0)
        or (side_needs_yaw and not wb_on_left_app)
    )
    flip_pos_90 = bool(
        waybill_state == "down"
        or (side_needs_yaw and wb_on_left_app)
        or (waybill_state == "side" and not side_needs_yaw and wb_fwd_dot <= 0.0)
    )

    # Workbench & outfeed frames
    dx_wb = float(wz.workbench_flip_world_xy[0]) - float(robot_xy[0])
    dy_wb = float(wz.workbench_flip_world_xy[1]) - float(robot_xy[1])
    yaw_wb = math.atan2(dy_wb, dx_wb)
    left_wb = (-math.sin(yaw_wb), math.cos(yaw_wb), 0.0)
    fwd_wb = (math.cos(yaw_wb), math.sin(yaw_wb), 0.0)
    neg_fwd_wb = (-fwd_wb[0], -fwd_wb[1], 0.0)

    dx_o = float(wz.outfeed_world_xy[0]) - float(robot_xy[0])
    dy_o = float(wz.outfeed_world_xy[1]) - float(robot_xy[1])
    yaw_out = math.atan2(dy_o, dx_o)
    left_out = (-math.sin(yaw_out), math.cos(yaw_out), 0.0)

    # --- Stage A (waybill_down): pick flat at +5 deg (with +25mm fwd, +15mm world-Z offset),
    #     flip +90 deg -> edge-standing on workbench with waybill facing -fwd_wb (toward robot).
    down_off_mag = half_ext[k_lat] + margin
    # Xhand1 fingertips extend 111.5 mm ahead of task_palm_tip (235.1 mm from link7/tcp).
    # Shifting task_palm_tip 20 mm behind box center keeps fully extended open_flat fingertips
    # ~20 mm inside the box front edge -> +20 mm clear of the tabletop after +90 deg pitch-down!
    down_fwd_off = -0.020
    down_pick_left_off = [0.0, 0.0, 0.0]
    down_pick_right_off = [0.0, 0.0, 0.0]
    down_pick_left_off[k_lat] = sign_lat * down_off_mag
    down_pick_right_off[k_lat] = -sign_lat * down_off_mag
    down_pick_left_off[k_fwd] = sign_fwd * down_fwd_off
    down_pick_right_off[k_fwd] = sign_fwd * down_fwd_off
    down_pick_left_off[k_up] = sign_up * 0.015
    down_pick_right_off[k_up] = sign_up * 0.015
    down_pick_ee_in_parcel = _quat_mul_xyzw(
        _quat_conj_xyzw(item.orientation),
        _quat_from_yaw_pitch(grasp_yaw_world, math.radians(2.0)),
    )

    if k_lat == 1:
        cy_f1 = _vscale(left_wb, sign_lat)
        cz_f1 = neg_fwd_wb
        cx_f1 = _vnorm(_vcross(cy_f1, cz_f1))
    else:
        cx_f1 = _vscale(left_wb, sign_lat)
        cz_f1 = neg_fwd_wb
        cy_f1 = _vnorm(_vcross(cz_f1, cx_f1))
    flip1_target_ori_xyzw = _quat_xyzw_from_cols(cx_f1, cy_f1, cz_f1)
    flip1_edge_half_z = half_ext[k_fwd]

    # --- Stage A' (side_needs_yaw): pick at +10 deg (below CoM on tall standing boxes so horizontal
    #     close-in never tips narrow parcels), ALWAYS yaw +65 deg CCW on workbench
    #     so waybill lands near -fwd_wb (+left -> flip_pos_90) or +fwd_wb (-left -> flip_neg_90)
    #     with edge grasp yaw aligned near robot forward (+50 deg).
    yaw_pick_left_off = [0.0, 0.0, 0.0]
    yaw_pick_right_off = [0.0, 0.0, 0.0]
    yaw_pick_left_off[k_lat] = sign_lat * (half_ext[k_lat] + margin)
    yaw_pick_right_off[k_lat] = -sign_lat * (half_ext[k_lat] + margin)
    if half_ext[k_up] > 0.095:
        yaw_pick_left_off[k_up] = -sign_up * 0.015
        yaw_pick_right_off[k_up] = -sign_up * 0.015
    yaw_pick_ee_in_parcel = _quat_mul_xyzw(
        _quat_conj_xyzw(item.orientation),
        _quat_from_yaw_pitch(grasp_yaw_world, math.radians(10.0)),
    )
    if wb_on_left_app:
        cz_y = _rot_z_vec(left_wb, math.radians(65.0))
        fwd_y_edge = (-cz_y[0], -cz_y[1], 0.0)
    else:
        cz_y = _rot_z_vec(_vscale(left_wb, -1.0), math.radians(65.0))
        fwd_y_edge = (cz_y[0], cz_y[1], 0.0)
    yaw_y_edge = math.atan2(fwd_y_edge[1], fwd_y_edge[0])
    left_y_edge = (-math.sin(yaw_y_edge), math.cos(yaw_y_edge), 0.0)
    if k_up == 0:
        cx_y = z_up if cols[0][2] >= 0.0 else (0.0, 0.0, -1.0)
        cy_y = _vnorm(_vcross(cz_y, cx_y))
        yaw_final_k_lat = 1
        yaw_final_sign_lat = 1.0 if _vdot(cy_y, left_y_edge) >= 0.0 else -1.0
    else:
        cy_y = z_up if cols[1][2] >= 0.0 else (0.0, 0.0, -1.0)
        cx_y = _vnorm(_vcross(cy_y, cz_y))
        yaw_final_k_lat = 0
        yaw_final_sign_lat = 1.0 if _vdot(cx_y, left_y_edge) >= 0.0 else -1.0
    side_yaw_target_ori_xyzw = _quat_xyzw_from_cols(cx_y, cy_y, cz_y)
    side_yaw_half_z = half_ext[k_up]

    # Lateral axis clamped during Stage B / B' (flip to flat UP) and Stage C (transfer to outfeed)
    final_k_lat = yaw_final_k_lat if side_needs_yaw else k_lat
    final_sign_lat = yaw_final_sign_lat if side_needs_yaw else sign_lat

    # --- Flat waybill-UP orientation on workbench (output of Stage B / B')
    if final_k_lat == 1:
        cy_flat = _vscale(left_wb, final_sign_lat)
        cx_flat = _vnorm(_vcross(cy_flat, z_up))
        cz_flat = z_up
    else:
        cx_flat = _vscale(left_wb, final_sign_lat)
        cy_flat = _vnorm(_vcross(z_up, cx_flat))
        cz_flat = z_up
    flat_up_target_ori_xyzw = _quat_xyzw_from_cols(cx_flat, cy_flat, cz_flat)

    # --- Stage B (flip_pos_90): standing on edge (waybill -fwd) -> pick -2 deg -> flip +90 deg (+88 deg) flat UP
    if waybill_state == "down":
        q_edge_ref: tuple[float, float, float, float] = tuple(flip1_target_ori_xyzw)  # type: ignore[assignment]
        yaw_edge = yaw_wb
    elif side_needs_yaw:
        q_edge_ref = tuple(side_yaw_target_ori_xyzw)  # type: ignore[assignment]
        yaw_edge = yaw_y_edge
    else:
        q_edge_ref = item.orientation
        yaw_edge = grasp_yaw_world

    edge_pos_off_mag = half_ext[final_k_lat] + margin
    edge_pos_pick_left_off = [0.0, 0.0, 0.0]
    edge_pos_pick_right_off = [0.0, 0.0, 0.0]
    edge_pos_pick_left_off[final_k_lat] = final_sign_lat * edge_pos_off_mag
    edge_pos_pick_right_off[final_k_lat] = -final_sign_lat * edge_pos_off_mag
    # Grasp 10mm below vertical center on tall standing parcels: below CoM so lateral closing
    # never tips thin boxes, while keeping horizontal Xhand1 pinky edge +17mm clear of tabletop.
    edge_cols = _mat3_from_quat_xyzw(q_edge_ref)
    k_edge_up = max((0, 1, 2), key=lambda k: abs(edge_cols[k][2]))
    sign_edge_up = 1.0 if edge_cols[k_edge_up][2] >= 0.0 else -1.0
    if half_ext[k_edge_up] > 0.095:
        edge_pos_pick_left_off[k_edge_up] = -sign_edge_up * 0.010
        edge_pos_pick_right_off[k_edge_up] = -sign_edge_up * 0.010
    edge_pos_pick_ee_in_parcel = _quat_mul_xyzw(
        _quat_conj_xyzw(q_edge_ref),
        _quat_from_yaw_pitch(yaw_edge, math.radians(-2.0)),
    )

    # --- Stage B' (flip_neg_90): standing on edge (waybill +fwd) -> horizontal pick +90 deg -> flip -90 deg (0 deg) flat UP
    #     +22mm along +Z (+fwd) rotates to +22mm UP (+Z_world) under Ry(-90), keeping arms well clear of tabletop!
    q_neg_ref: tuple[float, float, float, float] = (
        tuple(side_yaw_target_ori_xyzw) if side_needs_yaw else item.orientation  # type: ignore[assignment]
    )
    yaw_neg = yaw_y_edge if side_needs_yaw else grasp_yaw_world
    edge_neg_pick_left_off = [0.0, 0.0, 0.0]
    edge_neg_pick_right_off = [0.0, 0.0, 0.0]
    edge_neg_pick_left_off[final_k_lat] = final_sign_lat * (half_ext[final_k_lat] + margin)
    edge_neg_pick_right_off[final_k_lat] = -final_sign_lat * (half_ext[final_k_lat] + margin)
    edge_neg_pick_left_off[k_up] = -sign_up * 0.025
    edge_neg_pick_right_off[k_up] = -sign_up * 0.025
    edge_neg_pick_left_off[2] = 0.022
    edge_neg_pick_right_off[2] = 0.022
    edge_neg_pick_ee_in_parcel = _quat_mul_xyzw(
        _quat_conj_xyzw(q_neg_ref),
        _quat_from_yaw_pitch(yaw_neg, math.radians(90.0)),
    )

    # --- Stage C (ALWAYS): pick flat waybill-UP parcel at +25 deg -> place outfeed_belt at +25 deg
    if waybill_state == "up" or (waybill_state == "side" and k_up == 2 and sign_up > 0):
        q_flat_ref = item.orientation
        yaw_flat = grasp_yaw_world
    else:
        q_flat_ref = tuple(flat_up_target_ori_xyzw)  # type: ignore[assignment]
        yaw_flat = yaw_wb

    transfer_off_mag = half_ext[final_k_lat] + margin
    transfer_pick_left_off = [0.0, 0.0, 0.016]
    transfer_pick_right_off = [0.0, 0.0, 0.016]
    transfer_pick_left_off[final_k_lat] = final_sign_lat * transfer_off_mag
    transfer_pick_right_off[final_k_lat] = -final_sign_lat * transfer_off_mag
    transfer_pick_ee_in_parcel = _quat_mul_xyzw(
        _quat_conj_xyzw(q_flat_ref),
        _quat_from_yaw_pitch(yaw_flat, math.radians(25.0)),
    )

    # Target placement orientation on outfeed_belt (waybill +Z UP, clamped faces stay left/right!)
    if final_k_lat == 1:
        cy_out = _vscale(left_out, final_sign_lat)
        cx_out = _vnorm(_vcross(cy_out, z_up))
        cz_out = z_up
    else:
        cx_out = _vscale(left_out, final_sign_lat)
        cy_out = _vnorm(_vcross(z_up, cx_out))
        cz_out = z_up
    place_target_ori_xyzw = _quat_xyzw_from_cols(
        _rot_z_vec(cx_out, -wz.outfeed_yaw_rad),
        _rot_z_vec(cy_out, -wz.outfeed_yaw_rad),
        _rot_z_vec(cz_out, -wz.outfeed_yaw_rad),
    )

    # Mid-transit flat waybill-UP orientation halfway between workbench and outfeed_belt
    # (expressed in outfeed_place_target frame so dual_arm.place can transit cleanly around the torso).
    yaw_transit = _wrap_pi(yaw_wb + 0.5 * _wrap_pi(yaw_out - yaw_wb))
    left_transit = (-math.sin(yaw_transit), math.cos(yaw_transit), 0.0)
    if final_k_lat == 1:
        cy_tr = _vscale(left_transit, final_sign_lat)
        cx_tr = _vnorm(_vcross(cy_tr, z_up))
        cz_tr = z_up
    else:
        cx_tr = _vscale(left_transit, final_sign_lat)
        cy_tr = _vnorm(_vcross(z_up, cx_tr))
        cz_tr = z_up
    transit_target_ori_xyzw = _quat_xyzw_from_cols(
        _rot_z_vec(cx_tr, -wz.outfeed_yaw_rad),
        _rot_z_vec(cy_tr, -wz.outfeed_yaw_rad),
        _rot_z_vec(cz_tr, -wz.outfeed_yaw_rad),
    )

    wb_yaw_base = _wrap_pi(yaw_wb - float(robot_yaw))
    q_ee_pick_base = _quat_from_yaw_pitch(grasp_yaw_base, math.radians(25.0))
    wb_pick_ee_ori_base = list(_quat_from_yaw_pitch(wb_yaw_base, math.radians(25.0)))

    # =========================================================================
    # v2 Single-Hand Motion Primitives (Direct Sweep + Single-Hand In-Air Flip)
    # =========================================================================
    def _w2b_vec(v: tuple[float, float, float]) -> tuple[float, float, float]:
        return _rot_z_vec(v, -float(robot_yaw))

    def _w2b_pos(p: tuple[float, float, float]) -> list[float]:
        rel = (p[0] - float(robot_xy[0]), p[1] - float(robot_xy[1]), p[2])
        b = _rot_z_vec(rel, -float(robot_yaw))
        return [round(b[0], 4), round(b[1], 4), round(b[2], 4)]

    e_loc = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    k_narrow = 0 if float(size[0]) <= float(size[1]) else 1
    k_long = 1 - k_narrow
    half_narrow, half_long, half_thick = half_ext[k_narrow], half_ext[k_long], half_ext[2]

    # --- 1) Direct Left-Hand Sweep Push (for waybill_up parcels) ---
    table_z_w = max(0.84, min(0.88, float(item.position[2]) - half_ext[k_up]))
    z_sweep_w = table_z_w + 0.056  # pinky edge +10mm above workbench, palm spans middle of parcel
    wb_xy = wz.workbench_flip_world_xy
    out_xy = wz.sweep_outfeed_world_xy if wz.sweep_outfeed_world_xy is not None else wz.outfeed_world_xy
    # When a parcel lands near the north lifting_conveyo exit lip (Y_w > -0.38), aim slightly farther
    # north-east on outfeed_belt (still squarely inside belt entry) so the straight CoM push line stays
    # flatter and both palm + fingertips stay strictly south of the Z=1.038m belt lip (Y_w=-0.090).
    if float(item.position[1]) > -0.38:
        belt_entry_xy = (
            0.84 * float(out_xy[0]) + 0.16 * float(wb_xy[0]),
            0.70 * float(out_xy[1]) + 0.30 * float(wb_xy[1]),
        )
    else:
        belt_entry_xy = (
            0.78 * float(out_xy[0]) + 0.22 * float(wb_xy[0]),
            0.78 * float(out_xy[1]) + 0.22 * float(wb_xy[1]),
        )
    d_push_w = _vnorm((belt_entry_xy[0] - float(item.position[0]), belt_entry_xy[1] - float(item.position[1]), 0.0))
    # Xhand1 fingertips extend +11.2 cm along +tip_x_sw_w (= z_up x d_push_w); shifting the palm center
    # -5.5 cm along tip_x_sw_w centers the 19 cm palm+finger paddle on the parcel CoM and keeps fingertips
    # strictly clear of lifting_conveyo (Y=-0.090, Z=1.038) and its left baffle (X=-1.41, Y>=-0.223).
    tip_x_sw0_w = _vnorm(_vcross(z_up, d_push_w))
    r_push = sum(abs(_vdot(cols[k], d_push_w)) * half_ext[k] for k in (0, 1, 2))
    paddle_back = 0.055
    p_sw_start_w = (
        float(item.position[0]) - (r_push + 0.045) * d_push_w[0] - paddle_back * tip_x_sw0_w[0],
        float(item.position[1]) - (r_push + 0.045) * d_push_w[1] - paddle_back * tip_x_sw0_w[1],
        z_sweep_w,
    )
    ft_x = p_sw_start_w[0] + 0.115 * tip_x_sw0_w[0]
    ft_y = p_sw_start_w[1] + 0.115 * tip_x_sw0_w[1]
    if ft_y > -0.145 and tip_x_sw0_w[1] > 0.25:
        extra_back = min(0.050, (ft_y - (-0.145)) / tip_x_sw0_w[1])
        p_sw_start_w = (
            p_sw_start_w[0] - extra_back * tip_x_sw0_w[0],
            p_sw_start_w[1] - extra_back * tip_x_sw0_w[1],
            z_sweep_w,
        )
        paddle_back += extra_back
        ft_x = p_sw_start_w[0] + 0.115 * tip_x_sw0_w[0]
        ft_y = p_sw_start_w[1] + 0.115 * tip_x_sw0_w[1]
    if ft_x < -1.34 and ft_y > -0.27 and tip_x_sw0_w[1] > 0.25:
        extra_back = min(0.050, (ft_y - (-0.27)) / tip_x_sw0_w[1])
        p_sw_start_w = (
            p_sw_start_w[0] - extra_back * tip_x_sw0_w[0],
            p_sw_start_w[1] - extra_back * tip_x_sw0_w[1],
            z_sweep_w,
        )
        paddle_back += extra_back
    p_sw_hover_w = (p_sw_start_w[0], p_sw_start_w[1], z_sweep_w + 0.14)
    end_back = min(paddle_back, 0.065)
    p_sw_end_w = (
        belt_entry_xy[0] - max(0.02, r_push - 0.015) * d_push_w[0] - end_back * tip_x_sw0_w[0],
        belt_entry_xy[1] - max(0.02, r_push - 0.015) * d_push_w[1] - end_back * tip_x_sw0_w[1],
        z_sweep_w,
    )
    p_sw_lift_w = (p_sw_end_w[0], p_sw_end_w[1], z_sweep_w + 0.16)
    d_push_b = _vnorm(_w2b_vec(d_push_w))
    tip_x_sw0 = _vnorm(_vcross(z_up, d_push_b))
    tip_y_sw0 = _vscale(d_push_b, -1.0)
    tip_z_sw0 = _vnorm(_vcross(tip_x_sw0, tip_y_sw0))
    sweep_start_ori_base = [round(v, 6) for v in _quat_xyzw_from_cols(tip_x_sw0, tip_y_sw0, tip_z_sw0)]
    # Rotate palm -18 deg clockwise around +Z during the cross-body sweep so Left Arm tracks with <2mm IK error
    # all the way past the wooden workbench drop-off onto outfeed_belt while gently cupping the parcel.
    tip_x_sw1 = _rot_z_vec(tip_x_sw0, math.radians(-18.0))
    tip_y_sw1 = _rot_z_vec(tip_y_sw0, math.radians(-18.0))
    sweep_end_ori_base = [round(v, 6) for v in _quat_xyzw_from_cols(tip_x_sw1, tip_y_sw1, tip_z_sw0)]

    # --- 2) Real-Site Motion Primitives: Center-Table Relay (waybill_up) & Chest-Front Prayer Flip (side/down) ---
    # Natural chest-open ready poses matching real-site default joint angles (elbows flared out, palms inward).
    left_ready_pos, left_ready_ori = _claw_tip_pose((0.58, 0.34, 1.14), (0.0, -0.5, -0.866025), (1.0, 0.0, 0.0), side="left")
    right_ready_pos, right_ready_ori = _claw_tip_pose((0.58, -0.34, 1.14), (0.0, 0.5, -0.866025), (1.0, 0.0, 0.0), side="right")

    right_place_u_yaw_base = math.radians(-15.0)
    needs_left_rotate_out = False
    left_rotate_out_pos = left_ready_pos
    # Default center-table relay bindings (populated accurately for waybill_up; safe fallbacks otherwise).
    left_table_pre_pos = left_ready_pos
    left_table_put_pos = left_ready_pos
    left_table_ori = left_ready_ori
    right_pre_table_pos = right_ready_pos
    right_pre_table_ori = right_ready_ori
    right_grasp_pose = "claw_pinch"

    # Natural Left-hand pick preferred direction in base_footprint: exact linear fit to Pinocchio's
    # j7=0 ergonomic wrist center across 100% of the workbench (by=0.15->-30d, 0.45->+3d, 0.58->+18d,
    # 0.67->+28d). Strictly forward-bounded (never flips -X backward toward wheel/baffle!) and keeps
    # alpha=14 deg constant so claw_open fingers stay level +48 mm above the wooden tabletop!
    p_item_b = _w2b_pos(item.position)
    theta_L_pref = max(-0.55, min(0.55, 1.95 * (p_item_b[1] - 0.40)))
    v_pref_L = (math.cos(theta_L_pref), math.sin(theta_L_pref), 0.0)
    # Deeper finger bite (d_face=0.072 -> 27mm fingertip depth, +48mm above tabletop in claw_open)
    d_face_L_pick = 0.072
    # Zero-overlap lateral separation along the box long axis for dual-arm handoffs:
    # Xhand1 fingers span [-26.5, +36.0] mm along hb_y; separating Left & Right by +/-lat_handoff
    # (~54-56 mm -> 108-112 mm center-to-center) keeps ALL 4 fingers inside the 205-240 mm box
    # while guaranteeing >= 46-66 mm 3D clearance between Left & Right hands (both claw_open & claw_pinch)!
    lat_handoff = min(0.056, max(0.050, half_long - 0.0485))

    right_direct = False
    if waybill_state == "up" or (waybill_state == "side" and k_up == 2 and sign_up > 0):
        # Check if this flat waybill_up parcel is ALREADY in Right arm's direct-pick zone
        # (center/right of workbench: bx >= 0.44, by <= +0.14) at a collision-free Right grasp yaw.
        # When so, Right arm picks it directly to outfeed_belt with ZERO Left-arm adjustment!
        n_narrow_base = _w2b_vec(cols[k_narrow])
        theta_R_pref = max(math.radians(20.0), min(math.radians(75.0), math.radians(50.0) + 1.1 * p_item_b[1]))
        v_pref_R = (math.cos(theta_R_pref), math.sin(theta_R_pref), 0.0)
        sign_n_R = 1.0 if _vdot(n_narrow_base, v_pref_R) >= 0.0 else -1.0
        u_f_R_cand_b = _vscale(n_narrow_base, sign_n_R)
        ang_R_deg = math.degrees(math.atan2(u_f_R_cand_b[1], u_f_R_cand_b[0]))
        ang_R_min_deg = max(-20.0, 20.0 + 185.0 * p_item_b[1])
        ang_R_max_deg = min(138.0, 125.0 + 100.0 * p_item_b[1])
        can_right_direct = (
            p_item_b[0] >= 0.44
            and p_item_b[1] <= 0.14
            and (
                (ang_R_min_deg <= ang_R_deg <= ang_R_max_deg)
                or p_item_b[1] <= -0.08
            )
        )
        n_in_L_loc = _vscale(e_loc[2], -1.0)
        if can_right_direct:
            right_direct = True
            u_f_R_loc = _vscale(e_loc[k_narrow], sign_n_R)
            p_face_R_loc = _vscale(e_loc[2], +half_thick)
            right_catch_off, right_catch_ee = _claw_tip_pose(
                p_face_R_loc, _vscale(e_loc[2], -1.0), u_f_R_loc, side="right", d_face=0.072
            )
            left_single_pick_off, left_single_pick_ee = right_catch_off, right_catch_ee
            left_midair_pos, left_midair_ori = left_ready_pos, left_ready_ori
            right_pre_catch_pos, right_pre_catch_ori = right_ready_pos, right_ready_ori
            left_grasp_pose = "claw_grasp"
            right_grasp_pose = "claw_grasp"
            left_retreat_delta = [0.0, 0.10, 0.12]
            needs_right_flip2 = False
            handoff_mode = "right_direct"
        else:
            # Center-table relay (no flip): Left picks +Y_base half on workbench -> sets flat onto center wooden
            # bench (0.68, -0.02) in base_footprint -> Right picks -Y_base half from live parcel truth -> outfeed.
            # Keeps HOME_JOINT_ON 100% active and both arms strictly on their natural sides (+33.6 mm min selfCol).
            sign_n_L = 1.0 if _vdot(n_narrow_base, v_pref_L) >= 0.0 else -1.0
            u_f_L_loc = _vscale(e_loc[k_narrow], sign_n_L)
            hb_y_loc = _vnorm(_vcross(u_f_L_loc, n_in_L_loc))
            u_f_L_base = _vscale(n_narrow_base, sign_n_L)
            hb_y_base = _vcross(u_f_L_base, (0.0, 0.0, -1.0))
            lat_sign = 1.0 if hb_y_base[1] >= 0.0 else -1.0
            # Keep Left on +Y_base both on workbench AND at center table; if lat_sign < 0 (rare near +100 deg), use center grasp.
            if lat_sign < 0.0:
                lat_u = 0.0
            elif float(item.position[1]) > -0.26:
                lat_u = 0.010
            else:
                lat_u = min(0.038, max(0.028, 0.36 * half_long))
            p_face_L_loc = _vadd(_vscale(e_loc[2], +half_thick), _vscale(hb_y_loc, lat_sign * lat_u))
            left_single_pick_off, left_single_pick_ee = _claw_tip_pose(
                p_face_L_loc, n_in_L_loc, u_f_L_loc, side="left", d_face=d_face_L_pick
            )
            # Place onto center wooden bench at base (0.68, -0.02) with narrow axis at -10 deg (only 10 deg from outfeed!)
            tx_b, ty_b = 0.68, -0.02
            ang_tbl = math.radians(-10.0)
            u_tbl = (math.cos(ang_tbl), math.sin(ang_tbl), 0.0)
            hby_tbl = (-math.sin(ang_tbl), math.cos(ang_tbl), 0.0)  # u_tbl x (0, 0, -1) -> +Y_base
            z_top_put = table_z_w + 2.0 * half_thick + 0.010
            p_L_tbl_put_face = (
                tx_b + lat_sign * lat_u * hby_tbl[0],
                ty_b + lat_sign * lat_u * hby_tbl[1],
                z_top_put,
            )
            p_L_tbl_pre_face = (p_L_tbl_put_face[0], p_L_tbl_put_face[1], z_top_put + 0.08)
            left_table_pre_pos, left_table_ori = _claw_tip_pose(p_L_tbl_pre_face, (0.0, 0.0, -1.0), u_tbl, side="left", d_face=d_face_L_pick)
            left_table_put_pos, _ = _claw_tip_pose(p_L_tbl_put_face, (0.0, 0.0, -1.0), u_tbl, side="left", d_face=d_face_L_pick)
            # Right pre-hovers clear on the -Y_base side of the center table (dLR >= 250 mm during Left drop),
            # then picks the -Y_base half (-lat_sign * lat_r_tbl) from live parcel truth!
            lat_r_tbl = min(0.038, max(0.028, 0.36 * half_long))
            p_R_tbl_pre_face = (
                tx_b - (lat_r_tbl + 0.14) * hby_tbl[0],
                ty_b - (lat_r_tbl + 0.14) * hby_tbl[1],
                z_top_put + 0.13,
            )
            right_pre_table_pos, right_pre_table_ori = _claw_tip_pose(
                p_R_tbl_pre_face, (0.0, 0.0, -1.0), u_tbl, side="right"
            )
            p_face_R_loc = _vadd(_vscale(e_loc[2], +half_thick), _vscale(hb_y_loc, -lat_sign * lat_r_tbl))
            u_f_R_loc = u_f_L_loc
            right_catch_off, right_catch_ee = _claw_tip_pose(p_face_R_loc, _vscale(e_loc[2], -1.0), u_f_R_loc, side="right", d_face=0.072)
            left_midair_pos, left_midair_ori = left_table_pre_pos, left_table_ori
            right_pre_catch_pos, right_pre_catch_ori = right_pre_table_pos, right_pre_table_ori
            left_grasp_pose = "claw_grasp"
            right_grasp_pose = "claw_grasp"
            left_retreat_delta = [0.0, 0.10, 0.12]
            needs_right_flip2 = False
            handoff_mode = "table_relay"
    elif waybill_state == "side" and k_up != 2:
        n_in_L_loc = _vscale(e_loc[k_up], -sign_up)
        wb_base = _w2b_vec(cols[2])
        # Align 4 fingers with forward-bounded v_pref_L (never twist wrist backward toward wheel/baffle!):
        # +1 (4 fingers on waybill) when waybill points along v_pref_L; -1 (thumb on waybill) otherwise.
        sign_z_L = 1.0 if _vdot(wb_base, v_pref_L) >= 0.0 else -1.0
        u_f_L_loc = _vscale(e_loc[2], sign_z_L)
        hb_y_loc = _vnorm(_vcross(u_f_L_loc, n_in_L_loc))
        left_grasp_pose = "claw_pinch"
        if sign_z_L < 0.0:
            # Thumb on waybill (+Z_box): chest-front natural tilted-prayer handover (u_L pitched +30 deg forward
            # from straight down -> waybill upright! Zero overlap: Left at +lat_handoff, Right at -lat_handoff -> >=53mm gap!).
            tilt_r = math.radians(30.0)
            u_L_m = (math.sin(tilt_r), 0.0, -math.cos(tilt_r))
            if k_up == k_narrow:
                # Verified Pinocchio + 3D Xhand1 URDF: c=(0.58, 0.00, 1.15), yaw=-115, tilt=+30 -> pe=1.8mm, sc=+39.3mm, hand_gap>=53mm!
                p_mid_flat = (0.58, 0.00, 1.15)
                yaw_f = math.radians(-115.0)
                raw_n = (math.cos(yaw_f), math.sin(yaw_f), 0.0)
                proj_n = _vdot(raw_n, u_L_m)
                n_L_m = _vnorm(_vadd(raw_n, _vscale(u_L_m, -proj_n)))
                hby_m = _vnorm(_vcross(u_L_m, n_L_m))
                lat_s = lat_handoff
                p_face_L_loc = _vadd(_vscale(e_loc[k_up], sign_up * half_ext[k_up]), _vscale(hb_y_loc, +lat_s))
                left_single_pick_off, left_single_pick_ee = _claw_tip_pose(
                    p_face_L_loc, n_in_L_loc, u_f_L_loc, side="left", d_face=d_face_L_pick
                )
                p_L_mid_face = _vadd(_vadd(p_mid_flat, _vscale(n_L_m, -half_narrow)), _vscale(hby_m, +lat_s))
                left_midair_pos, left_midair_ori = _claw_tip_pose(p_L_mid_face, n_L_m, u_L_m, side="left", d_face=d_face_L_pick)
                p_face_R_loc = _vadd(_vscale(e_loc[2], +half_thick), _vscale(hb_y_loc, -lat_s))
                u_f_R_loc = _vscale(n_in_L_loc, -1.0)
                right_catch_off, right_catch_ee = _claw_tip_pose(p_face_R_loc, _vscale(e_loc[2], -1.0), u_f_R_loc, side="right", d_face=0.074)
                p_R_mid_face = _vadd(_vadd(p_mid_flat, _vscale(u_L_m, -half_thick)), _vscale(hby_m, -lat_s))
                right_pre_catch_pos, right_pre_catch_ori = _claw_tip_pose(
                    _vadd(p_R_mid_face, _vscale(u_L_m, -0.12)), u_L_m, _vscale(n_L_m, -1.0), side="right", d_face=0.074
                )
                left_retreat_delta = [round(-0.12 * n_L_m[0], 4), round(-0.12 * n_L_m[1] + 0.12, 4), 0.10]
                needs_left_rotate_out = False
                needs_right_flip2 = False
                handoff_mode = "side_flat_up"
            else:
                # Tall standing box (k_up == k_long) with thumb on waybill:
                # Verified continuous OCS2 IK: c=(0.58, 0.0, 1.14), yaw=-85, tilt=+25 -> min_sc=+43.7mm, max_pe=5.4mm, hand_gap>=50mm!
                p_mid_tf = (0.58, 0.00, 1.14)
                tilt_tf = math.radians(25.0)
                u_L_tf = (math.sin(tilt_tf), 0.0, -math.cos(tilt_tf))
                yaw_tf = math.radians(-85.0)
                raw_n = (math.cos(yaw_tf), math.sin(yaw_tf), 0.0)
                proj_n = _vdot(raw_n, u_L_tf)
                n_L_m = _vnorm(_vadd(raw_n, _vscale(u_L_tf, -proj_n)))
                hby_m = _vnorm(_vcross(u_L_tf, n_L_m))
                p_face_L_loc = _vscale(e_loc[k_up], sign_up * half_ext[k_up])
                left_single_pick_off, left_single_pick_ee = _claw_tip_pose(
                    p_face_L_loc, n_in_L_loc, u_f_L_loc, side="left", d_face=d_face_L_pick
                )
                p_L_mid_face = _vadd(p_mid_tf, _vscale(n_L_m, -half_long))
                left_midair_pos, left_midair_ori = _claw_tip_pose(p_L_mid_face, n_L_m, u_L_tf, side="left", d_face=d_face_L_pick)
                p_face_R_loc = _vadd(_vscale(e_loc[2], +half_thick), _vscale(e_loc[k_long], -sign_up * 0.022))
                u_f_R_loc = _vscale(hb_y_loc, -1.0)
                right_catch_off, right_catch_ee = _claw_tip_pose(p_face_R_loc, _vscale(e_loc[2], -1.0), u_f_R_loc, side="right", d_face=0.074)
                p_R_mid_face = _vadd(_vadd(p_mid_tf, _vscale(u_L_tf, -half_thick)), _vscale(n_L_m, 0.022))
                right_pre_catch_pos, right_pre_catch_ori = _claw_tip_pose(
                    _vadd(p_R_mid_face, _vscale(u_L_tf, -0.12)), u_L_tf, _vscale(hby_m, -1.0), side="right", d_face=0.074
                )
                left_retreat_delta = [round(-0.12 * n_L_m[0], 4), round(-0.12 * n_L_m[1] + 0.12, 4), 0.10]
                needs_left_rotate_out = False
                needs_right_flip2 = False
                handoff_mode = "side_tall_flat_up"
        else:
            # 4 fingers on waybill (+Z_box): chest-front natural prayer handover!
            if k_up == k_narrow:
                # Zero-overlap chest-front prayer handover (c=(0.60, -0.02, 1.15), pit=-65):
                # Left holds the -hb_y (back) half and Right catches the +hb_y (front) half with thumbs
                # facing OUTWARD away from each other! Verified: hand_gap>=65mm (open) / 58mm (pinch),
                # pe=1.6mm, sc=+46.8mm, dLR=242mm — completely eliminates Left-palm/Right-thumb collision!
                p_mid_s = (0.60, -0.02, 1.15)
                pit_s = math.radians(-65.0)
                n_L_s = (math.cos(pit_s), 0.0, math.sin(pit_s))
                hby_s = (-math.sin(pit_s), 0.0, math.cos(pit_s))  # u_L=(0,-1,0) x n_L_s -> (+0.906, 0, +0.423)
                lat_s = lat_handoff
                p_face_L_loc = _vadd(_vscale(e_loc[k_up], sign_up * half_ext[k_up]), _vscale(hb_y_loc, -lat_s))
                left_single_pick_off, left_single_pick_ee = _claw_tip_pose(
                    p_face_L_loc, n_in_L_loc, u_f_L_loc, side="left", d_face=d_face_L_pick
                )
                p_L_mid_face_s = _vadd(_vadd(p_mid_s, _vscale(n_L_s, -half_narrow)), _vscale(hby_s, -lat_s))
                left_midair_pos, left_midair_ori = _claw_tip_pose(p_L_mid_face_s, n_L_s, (0.0, -1.0, 0.0), side="left", d_face=d_face_L_pick)
                p_face_R_loc = _vadd(_vscale(e_loc[2], +half_thick), _vscale(hb_y_loc, +lat_s))
                u_f_R_loc = n_in_L_loc
                right_catch_off, right_catch_ee = _claw_tip_pose(p_face_R_loc, _vscale(e_loc[2], -1.0), u_f_R_loc, side="right", d_face=0.074)
                p_R_mid_face_s = _vadd(_vadd(p_mid_s, (0.0, -half_thick, 0.0)), _vscale(hby_s, +lat_s))
                right_pre_catch_pos, right_pre_catch_ori = _claw_tip_pose(
                    _vadd(p_R_mid_face_s, (0.0, -0.11, 0.0)), (0.0, 1.0, 0.0), n_L_s, side="right", d_face=0.074
                )
                left_retreat_delta = [round(-0.12 * n_L_s[0], 4), 0.14, round(-0.12 * n_L_s[2], 4)]
                needs_right_flip2 = True
                handoff_mode = "side_zsep"
            else:
                # Tall standing box (k_up == k_long) with 4 fingers on waybill:
                # Chest-front prayer handover (c=(0.56, 0.0, 1.17), pit=-55): firm over-top hold, zero sag!
                p_mid_tb = (0.56, 0.00, 1.17)
                pit_tb = math.radians(-55.0)
                n_L_tb = (math.cos(pit_tb), 0.0, math.sin(pit_tb))
                hby_tb = (-math.sin(pit_tb), 0.0, math.cos(pit_tb))  # (0,-1,0) x n_L_tb
                p_face_L_loc = _vscale(e_loc[k_up], sign_up * half_ext[k_up])
                left_single_pick_off, left_single_pick_ee = _claw_tip_pose(
                    p_face_L_loc, n_in_L_loc, u_f_L_loc, side="left", d_face=d_face_L_pick
                )
                p_L_mid_face = _vadd(p_mid_tb, _vscale(n_L_tb, -half_long))
                left_midair_pos, left_midair_ori = _claw_tip_pose(p_L_mid_face, n_L_tb, (0.0, -1.0, 0.0), side="left", d_face=d_face_L_pick)
                p_face_R_loc = _vadd(_vscale(e_loc[2], +half_thick), _vscale(e_loc[k_long], -sign_up * 0.022))
                u_f_R_loc = hb_y_loc
                right_catch_off, right_catch_ee = _claw_tip_pose(p_face_R_loc, _vscale(e_loc[2], -1.0), u_f_R_loc, side="right", d_face=0.074)
                p_R_mid_face = _vadd(_vadd(p_mid_tb, _vscale(n_L_tb, 0.022)), (0.0, -half_thick, 0.0))
                right_pre_catch_pos, right_pre_catch_ori = _claw_tip_pose(
                    _vadd(p_R_mid_face, (0.0, -0.11, 0.0)), (0.0, 1.0, 0.0), hby_tb, side="right", d_face=0.074
                )
                left_retreat_delta = [round(-0.12 * n_L_tb[0], 4), 0.14, round(-0.12 * n_L_tb[2], 4)]
                needs_right_flip2 = True
                handoff_mode = "side_tall_zsep"
    else:
        # waybill_down (180 deg flip): chest-front 'prayer / wringing-towel' handover at c=(0.58, 0.0, 1.16), pit=+20!
        # Full lat_handoff (~54-56mm) on BOTH sides (never shrink near conveyor lip — instead choose lat_sign
        # away from the north lip/left baffle!): hand_gap>=62mm (open) / 50mm (pinch), pe=1.4mm, sc>=+32mm!
        n_in_L_loc = e_loc[2]
        n_narrow_base = _w2b_vec(cols[k_narrow])
        sign_n_L = 1.0 if _vdot(n_narrow_base, v_pref_L) >= 0.0 else -1.0
        u_f_L_loc = _vscale(e_loc[k_narrow], sign_n_L)
        hb_y_loc = _vnorm(_vcross(u_f_L_loc, n_in_L_loc))
        u_f_L_base = _vscale(n_narrow_base, sign_n_L)
        hb_y_base = _vcross(u_f_L_base, (0.0, 0.0, -1.0))
        hb_y_world = _vnorm(_vcross(_vscale(cols[k_narrow], sign_n_L), (0.0, 0.0, -1.0)))
        if float(item.position[1]) > -0.32 and abs(hb_y_world[1]) > 0.25:
            # Near north lifting_conveyo exit lip: shift Left south (-Y_world) away from belt lip!
            lat_sign = -1.0 if hb_y_world[1] > 0.0 else 1.0
        elif float(item.position[0]) < -1.25 and abs(hb_y_world[0]) > 0.25:
            # Near west baffle: shift Left east (+X_world) away from baffle!
            lat_sign = 1.0 if hb_y_world[0] > 0.0 else -1.0
        else:
            lat_sign = 1.0 if hb_y_base[1] >= 0.0 else -1.0
        lat_d = lat_handoff
        p_face_L_loc = _vadd(_vscale(e_loc[2], -half_thick), _vscale(hb_y_loc, lat_sign * lat_d))
        left_single_pick_off, left_single_pick_ee = _claw_tip_pose(
            p_face_L_loc, n_in_L_loc, u_f_L_loc, side="left", d_face=d_face_L_pick
        )
        p_mid_down = (0.58, 0.00, 1.16)
        pit_d = math.radians(20.0)
        u_d = (math.cos(pit_d), 0.0, -math.sin(pit_d))
        hby_d = (-math.sin(pit_d), 0.0, -math.cos(pit_d))  # u_d x (0,-1,0)
        p_L_mid_d = _vadd(_vadd(p_mid_down, (0.0, +half_thick, 0.0)), _vscale(hby_d, lat_sign * lat_d))
        left_midair_pos, left_midair_ori = _claw_tip_pose(p_L_mid_d, (0.0, -1.0, 0.0), u_d, side="left", d_face=d_face_L_pick)
        p_face_R_loc = _vadd(_vscale(e_loc[2], +half_thick), _vscale(hb_y_loc, -lat_sign * lat_d))
        u_f_R_loc = u_f_L_loc
        right_catch_off, right_catch_ee = _claw_tip_pose(p_face_R_loc, _vscale(e_loc[2], -1.0), u_f_R_loc, side="right", d_face=0.074)
        p_R_mid_d = _vadd(_vadd(p_mid_down, (0.0, -half_thick - 0.11, 0.0)), _vscale(hby_d, -lat_sign * lat_d))
        right_pre_catch_pos, right_pre_catch_ori = _claw_tip_pose(p_R_mid_d, (0.0, 1.0, 0.0), u_d, side="right", d_face=0.074)
        left_grasp_pose = "claw_grasp"
        left_retreat_delta = [0.0, 0.14, 0.0]
        needs_right_flip2 = True
        handoff_mode = "down_zsep"

    # Compute exact yaw in outfeed_place_target frame so u_f_R aligns with right_place_u_yaw_base (waybill +Z strictly UP!)
    ang_r_loc = math.atan2(u_f_R_loc[1], u_f_R_loc[0])
    right_place_yaw_in_outfeed = round(
        _wrap_pi(float(robot_yaw) + right_place_u_yaw_base - float(wz.outfeed_yaw_rad) - ang_r_loc), 6
    )
    placed_half_z_clear = round(half_thick + 0.014, 4)

    # Deterministic, sag-immune Right-hand palm-down poses in base_footprint for flip2 midpoint & outfeed drop
    # (pe=1.6mm, sc=+110..+155mm! Immune to 15-30 deg in-finger sag because gravity levels the box flat on release.)
    u_out_b = (math.cos(right_place_u_yaw_base), math.sin(right_place_u_yaw_base), 0.0)
    right_flip2_pos, right_outfeed_ori = _claw_tip_pose((0.60, -0.30, 1.13), (0.0, 0.0, -1.0), u_out_b, side="right")
    p_out_top_w = (float(wz.outfeed_world_xy[0]), float(wz.outfeed_world_xy[1]), 0.8166 + 2.0 * half_thick + 0.025)
    p_out_top_b = tuple(_w2b_pos(p_out_top_w))
    right_outfeed_put_pos, _ = _claw_tip_pose(p_out_top_b, (0.0, 0.0, -1.0), u_out_b, side="right")
    right_outfeed_pre_pos, _ = _claw_tip_pose(
        (p_out_top_b[0], p_out_top_b[1], p_out_top_b[2] + 0.08), (0.0, 0.0, -1.0), u_out_b, side="right"
    )

    return {
        "item_key": item.key,
        "item_prim_path": item.prim_path,
        "item_category": item.category,
        "source_object_key": wz.object_key,
        "sink_object_key": wz.sink_object_key,
        "needs_init": True,
        "waybill_cos_z": round(cos_z, 4),
        "waybill_state": waybill_state,
        "waybill_up": waybill_state == "up",
        "waybill_side": waybill_state == "side",
        "waybill_down": waybill_state == "down",
        "side_needs_yaw": side_needs_yaw,
        "side_direct_pitch": (waybill_state == "side" and not side_needs_yaw),
        "flip_pos_90": flip_pos_90,
        "flip_neg_90": flip_neg_90,
        "needs_flip": waybill_state != "up",
        "placed_half_z": round(half_ext[2], 4),
        "placed_half_z_clear": placed_half_z_clear,
        "current_half_z": round(half_ext[k_up], 4),
        "flip1_edge_half_z": round(flip1_edge_half_z, 4),
        "side_yaw_half_z": round(side_yaw_half_z, 4),
        "grasp_half_width": round(half_ext[k_lat], 4),
        # v2 Direct Single-Hand Sweep (waybill_up)
        "sweep_hover_pos": _w2b_pos(p_sw_hover_w),
        "sweep_start_pos": _w2b_pos(p_sw_start_w),
        "sweep_end_pos": _w2b_pos(p_sw_end_w),
        "sweep_lift_pos": _w2b_pos(p_sw_lift_w),
        "sweep_start_ori": sweep_start_ori_base,
        "sweep_end_ori": sweep_end_ori_base,
        "sweep_ee_ori": sweep_end_ori_base,
        # v2/v3/v4 Center-Table Relay (waybill_up), Right Direct Pick, & Chest-Front Prayer Handoff (side/down)
        "handoff_mode": handoff_mode,
        "right_direct": right_direct,
        "needs_left": not right_direct,
        "waybill_up_relay": bool(handoff_mode == "table_relay"),
        "left_grasp_pose": left_grasp_pose,
        "right_grasp_pose": right_grasp_pose,
        "left_single_pick_offset": left_single_pick_off,
        "left_single_pick_ee_in_parcel": left_single_pick_ee,
        "left_table_pre_pos": left_table_pre_pos,
        "left_table_put_pos": left_table_put_pos,
        "left_table_ori": left_table_ori,
        "right_pre_table_pos": right_pre_table_pos,
        "right_pre_table_ori": right_pre_table_ori,
        "left_midair_pos": left_midair_pos,
        "left_midair_ori": left_midair_ori,
        "needs_left_rotate_out": needs_left_rotate_out,
        "left_rotate_out_pos": left_rotate_out_pos,
        "right_pre_catch_pos": right_pre_catch_pos,
        "right_pre_catch_ori": right_pre_catch_ori,
        "right_catch_offset": right_catch_off,
        "right_catch_ee_in_parcel": right_catch_ee,
        "left_retreat_delta": left_retreat_delta,
        "left_ready_pos": left_ready_pos,
        "left_ready_ori": left_ready_ori,
        "right_ready_pos": right_ready_pos,
        "right_ready_ori": right_ready_ori,
        "right_flip2_pos": right_flip2_pos,
        "right_outfeed_pre_pos": right_outfeed_pre_pos,
        "right_outfeed_put_pos": right_outfeed_put_pos,
        "right_outfeed_ori": right_outfeed_ori,
        "needs_right_flip2": needs_right_flip2,
        "skip_right_flip2": bool(waybill_state != "up" and not needs_right_flip2),
        "right_place_yaw_in_outfeed": right_place_yaw_in_outfeed,
        # Stage A (waybill_down)
        "down_pick_left_offset": [round(v, 4) for v in down_pick_left_off],
        "down_pick_right_offset": [round(v, 4) for v in down_pick_right_off],
        "down_pick_ee_in_parcel": [round(v, 6) for v in down_pick_ee_in_parcel],
        "flip1_target_orientation_xyzw": [round(v, 6) for v in flip1_target_ori_xyzw],
        # Stage A' (side_needs_yaw)
        "yaw_pick_left_offset": [round(v, 4) for v in yaw_pick_left_off],
        "yaw_pick_right_offset": [round(v, 4) for v in yaw_pick_right_off],
        "yaw_pick_ee_in_parcel": [round(v, 6) for v in yaw_pick_ee_in_parcel],
        "side_yaw_target_orientation_xyzw": [round(v, 6) for v in side_yaw_target_ori_xyzw],
        # Stage B (flip_pos_90)
        "edge_pos_pick_left_offset": [round(v, 4) for v in edge_pos_pick_left_off],
        "edge_pos_pick_right_offset": [round(v, 4) for v in edge_pos_pick_right_off],
        "edge_pos_pick_ee_in_parcel": [round(v, 6) for v in edge_pos_pick_ee_in_parcel],
        # Stage B' (flip_neg_90)
        "edge_neg_pick_left_offset": [round(v, 4) for v in edge_neg_pick_left_off],
        "edge_neg_pick_right_offset": [round(v, 4) for v in edge_neg_pick_right_off],
        "edge_neg_pick_ee_in_parcel": [round(v, 6) for v in edge_neg_pick_ee_in_parcel],
        "flat_up_target_orientation_xyzw": [round(v, 6) for v in flat_up_target_ori_xyzw],
        # Stage C (transfer flat UP -> outfeed)
        "transfer_pick_left_offset": [round(v, 4) for v in transfer_pick_left_off],
        "transfer_pick_right_offset": [round(v, 4) for v in transfer_pick_right_off],
        "transfer_pick_ee_in_parcel": [round(v, 6) for v in transfer_pick_ee_in_parcel],
        "transit_target_orientation_xyzw": [round(v, 6) for v in transit_target_ori_xyzw],
        "place_target_orientation_xyzw": [round(v, 6) for v in place_target_ori_xyzw],
        # Legacy aliases kept for backwards compatibility
        "pick_left_offset": [round(v, 4) for v in transfer_pick_left_off],
        "pick_right_offset": [round(v, 4) for v in transfer_pick_right_off],
        "pick_ee_base_orientation": [round(v, 6) for v in q_ee_pick_base],
        "pick_ee_in_parcel": [round(v, 6) for v in transfer_pick_ee_in_parcel],
        "re_pick_left_offset": [round(v, 4) for v in edge_pos_pick_left_off],
        "re_pick_right_offset": [round(v, 4) for v in edge_pos_pick_right_off],
        "wb_pick_ee_base_orientation": [round(v, 6) for v in wb_pick_ee_ori_base],
        "re_pick_edge_ee_in_parcel": [round(v, 6) for v in edge_pos_pick_ee_in_parcel],
        "re_pick_yaw_ee_in_parcel": [round(v, 6) for v in edge_pos_pick_ee_in_parcel],
    }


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


def _outer_rows_clear(
    occ: PalletOccupancy,
    row: int,
    layer: int,
    side: str,
) -> bool:
    """Return True if every row between ``row`` and the approached pallet edge is empty at ``layer``."""
    cols, rows = occ.geometry.zone.layout
    if side == "+y":
        outer_rows = range(row + 1, rows)
    elif side == "-y":
        outer_rows = range(0, row)
    else:
        return True
    for r in outer_rows:
        for c in range(cols):
            if len(occ.stacks.get((c, r)) or []) > layer:
                return False
    return True


def _choose_pick_side(
    zone: PalletZoneSpec,
    occ: PalletOccupancy,
    slot: tuple[int, int],
    layer: int,
) -> str | None:
    """Select an unblocked approach side for picking ``slot`` at ``layer`` (supports 2x2, 3x3, NxM)."""
    _cols, rows = zone.layout
    _col, row = slot
    if rows <= 2:
        return _choose_approach_side(zone, slot)
    if row >= rows - 1:
        return "+y" if "+y" in zone.approach_sides else _choose_approach_side(zone, slot)
    if row == 0:
        return "-y" if "-y" in zone.approach_sides else _choose_approach_side(zone, slot)
    # Interior row (e.g., row=1 in 3x3): only pickable once an outer row on an allowed side is clear at `layer`.
    # Prefer the configured approach_sides order (default ["+y", "-y"] keeps row=1 on +y right after row=2).
    for side in zone.approach_sides:
        if side in ("+y", "-y") and _outer_rows_clear(occ, row, layer, side):
            return side
    return None


def _choose_place_side(
    zone: PalletZoneSpec,
    occ: PalletOccupancy,
    slot: tuple[int, int],
    layer: int,
) -> str:
    """Select an unblocked approach side for placing ``slot`` at ``layer``."""
    _cols, rows = zone.layout
    _col, row = slot
    if rows <= 2:
        return _choose_approach_side(zone, slot)
    if row >= rows - 1:
        return "+y" if "+y" in zone.approach_sides else _choose_approach_side(zone, slot)
    if row == 0:
        return "-y" if "-y" in zone.approach_sides else _choose_approach_side(zone, slot)
    for side in zone.approach_sides:
        if side in ("-y", "+y") and _outer_rows_clear(occ, row, layer, side):
            return side
    return _choose_approach_side(zone, slot)


def _neighbor_occupancy(
    occ: PalletOccupancy,
    slot: tuple[int, int],
    layer: int,
    side: str,
) -> tuple[bool, bool]:
    """Return ``(right_occupied, left_occupied)`` in the robot's frame when facing the pallet from ``side``."""
    cols, _rows = occ.geometry.zone.layout
    col, row = slot
    neg_x_occ = col > 0 and len(occ.stacks.get((col - 1, row)) or []) > layer
    pos_x_occ = col < cols - 1 and len(occ.stacks.get((col + 1, row)) or []) > layer
    if side == "+y":
        # Facing -Y: world -X is robot right, world +X is robot left.
        return neg_x_occ, pos_x_occ
    if side == "-y":
        # Facing +Y: world +X is robot right, world -X is robot left.
        return pos_x_occ, neg_x_occ
    return False, False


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
            zone, occ, item = entry
            assert item.slot is not None and item.layer is not None
            _cols, rows = zone.layout
            col, row = item.slot
            if pol.pick_order == "nearest_top_layer":
                dist = math.hypot(
                    float(item.position[0]) - snapshot.robot_xy[0],
                    float(item.position[1]) - snapshot.robot_xy[1],
                )
                return (-int(item.layer), dist, item.key)
            # Default: top_layer_first -> higher layer first, +Y outer row (0), interior rows (+Y -> -Y),
            # then -Y outer row last. Keeps 3x3 row=2 -> row=1 on +y before switching to -y for row=0.
            if row >= rows - 1:
                row_pri = 0
            elif row == 0:
                row_pri = rows
            else:
                row_pri = (rows - 1) - row
            side = _choose_pick_side(zone, occ, item.slot, item.layer) or _choose_approach_side(zone, item.slot)
            # right_first: -y approach faces +y (world +X is robot right -> col desc); +y faces -y (col asc).
            col_pri = -col if (pol.pick_col_order == "right_first" and side == "-y") else col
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

    def _next_workzone_job(
        self,
        snapshot: WorldSnapshot,
        job_index: int,
        *,
        attempt_counter: int,
        exclude_keys: frozenset[str] | set[str] | None = None,
    ) -> StreamJob | None:
        wz = self._config.workzone
        assert wz is not None
        settled_max = self._config.items.settled_speed_max
        excluded = exclude_keys or ()
        candidates: list[ItemState] = []
        for item in snapshot.items.values():
            if item.key in excluded:
                continue
            if item.zone_id != wz.zone_id:
                continue
            if item.linear_speed > settled_max:
                continue
            if item.settled_s < wz.settle_s:
                continue
            if self._cooldown_until.get(item.key, 0) > attempt_counter:
                continue
            candidates.append(item)
        if not candidates:
            return None
        # Among already-settled parcels, pick the nearest parcel to the robot first so the left
        # arm handles nearby items without reaching past them, tie-breaking by longest settled.
        candidates.sort(
            key=lambda it: (
                math.hypot(float(it.position[0]) - snapshot.robot_xy[0], float(it.position[1]) - snapshot.robot_xy[1]),
                -float(it.settled_s),
                it.key,
            )
        )
        chosen = candidates[0]
        bindings = compute_workzone_parcel_bindings(
            item=chosen,
            wz=wz,
            robot_xy=snapshot.robot_xy,
            robot_yaw=snapshot.robot_yaw,
        )
        for var_name, table in self._config.binding_variants.items():
            extra = table.get(str(bindings.get(var_name)))
            if extra:
                bindings.update(copy.deepcopy(extra))
        return StreamJob(
            job_index=int(job_index),
            item=chosen,
            source_zone=self._config.sources[0],
            sink_zone=self._config.sinks[0],
            pick_slot=(0, 0),
            pick_layer=0,
            place_slot=(0, 0),
            place_layer=0,
            bindings=bindings,
        )

    def next_job(
        self,
        snapshot: WorldSnapshot,
        job_index: int,
        *,
        attempt_counter: int = 0,
        exclude_keys: frozenset[str] | set[str] | None = None,
    ) -> StreamJob | None:
        """Choose the next feasible `(item, destination)` job, or ``None`` if blocked/empty."""
        if self._config.mode == "workzone":
            return self._next_workzone_job(
                snapshot,
                job_index,
                attempt_counter=attempt_counter,
                exclude_keys=exclude_keys,
            )
        for src_zone, src_occ, item in self._source_candidates(snapshot, attempt_counter):
            sink_choice = self._select_sink(snapshot, item)
            if sink_choice is None:
                continue
            sink_occ, place_slot, place_layer = sink_choice
            sink_zone = sink_occ.geometry.zone
            assert item.slot is not None and item.layer is not None
            pick_slot = item.slot
            pick_layer = item.layer
            pick_side = _choose_pick_side(src_zone, src_occ, pick_slot, pick_layer)
            if pick_side is None:
                # Interior row still blocked by outer rows on this layer.
                continue
            place_side = _choose_place_side(sink_zone, sink_occ, place_slot, place_layer)

            src_right_occ, src_left_occ = _neighbor_occupancy(src_occ, pick_slot, pick_layer, pick_side)
            if src_right_occ and src_left_occ:
                # Sandwiched on both sides in a >=3-column row; wait for an adjacent column to clear.
                continue
            adjacent_occupied = src_right_occ or src_left_occ
            if src_left_occ and not src_right_occ:
                first_arm_override: str | None = "right"
            elif src_right_occ and not src_left_occ:
                first_arm_override = "left"
            else:
                first_arm_override = None

            sink_right_occ, sink_left_occ = _neighbor_occupancy(sink_occ, place_slot, place_layer, place_side)
            if sink_right_occ and not sink_left_occ:
                place_adjacent_occupied = True
                place_outer_override: str | None = "left"
            elif sink_left_occ and not sink_right_occ:
                place_adjacent_occupied = True
                place_outer_override = "right"
            else:
                place_adjacent_occupied = False
                place_outer_override = None

            pick_is_inner_row = 0 < pick_slot[1] < src_zone.layout[1] - 1
            place_is_inner_row = 0 < place_slot[1] < sink_zone.layout[1] - 1

            src_cx, src_cy = src_occ.geometry.frame.center
            sink_cx, sink_cy = sink_occ.geometry.frame.center
            src_half_y = float(src_occ.geometry.frame.half_y)
            sink_half_y = float(sink_occ.geometry.frame.half_y)
            aisle_x = min(float(src_cx), float(sink_cx)) - 1.85
            src_clear_y = src_half_y + 1.25
            sink_clear_y = sink_half_y + 1.25
            mid_corridor_y = 0.5 * (float(src_cy) + float(sink_cy))
            if sink_cy > src_cy + 0.5:
                if pick_side == "-y" and place_side == "-y":
                    place_via_waypoints = [
                        [aisle_x, float(src_cy) - src_clear_y, math.pi * 0.5],
                        [aisle_x, mid_corridor_y, 0.0],
                    ]
                elif pick_side == "+y" and place_side == "+y":
                    place_via_waypoints = [
                        [aisle_x, mid_corridor_y, math.pi * 0.5],
                        [aisle_x, float(sink_cy) + sink_clear_y, 0.0],
                    ]
                elif pick_side == "-y" and place_side == "+y":
                    place_via_waypoints = [
                        [aisle_x, float(src_cy) - src_clear_y, math.pi * 0.5],
                        [aisle_x, float(sink_cy) + sink_clear_y, 0.0],
                    ]
                else:
                    place_via_waypoints = []
            elif sink_cy < src_cy - 0.5:
                if pick_side == "+y" and place_side == "+y":
                    place_via_waypoints = [
                        [aisle_x, float(src_cy) + src_clear_y, -math.pi * 0.5],
                        [aisle_x, mid_corridor_y, 0.0],
                    ]
                elif pick_side == "-y" and place_side == "-y":
                    place_via_waypoints = [
                        [aisle_x, mid_corridor_y, -math.pi * 0.5],
                        [aisle_x, float(sink_cy) - sink_clear_y, 0.0],
                    ]
                elif pick_side == "+y" and place_side == "-y":
                    place_via_waypoints = [
                        [aisle_x, float(src_cy) + src_clear_y, -math.pi * 0.5],
                        [aisle_x, float(sink_cy) - sink_clear_y, 0.0],
                    ]
                else:
                    place_via_waypoints = []
            else:
                place_via_waypoints = []

            pick_via_waypoints = _compute_pick_via_waypoints(snapshot, src_occ, pick_side)
            pick_smooth_via_waypoints, pick_nav_single_arc = _compute_pick_smooth_via_waypoints(
                snapshot, src_occ, pick_side
            )
            sink_stack = sink_occ.stacks.get(place_slot) or []
            place_support_object_key = (
                sink_stack[place_layer - 1].key
                if (place_layer >= 1 and len(sink_stack) >= place_layer)
                else ""
            )
            place_support_prim_path = (
                sink_stack[place_layer - 1].prim_path
                if (place_layer >= 1 and len(sink_stack) >= place_layer)
                else ""
            )
            should_retract_after_place = self._should_retract_after_place(
                snapshot,
                job_index=job_index,
                sink_zone=sink_zone,
            )

            # First resolve pick/place distances & lateral offsets, then generate curved place_smooth_via_waypoints.
            prelim_bindings = compute_bimanual_crate_pick_binding(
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
                pick_smooth_via_waypoints=pick_smooth_via_waypoints,
                pick_nav_single_arc=pick_nav_single_arc,
                place_nav_single_arc=bool(place_via_waypoints),
                should_retract_after_place=should_retract_after_place,
                postures=self._postures,
                first_arm_override=first_arm_override,
                place_outer_override=place_outer_override,
                pick_is_inner_row=pick_is_inner_row,
                place_is_inner_row=place_is_inner_row,
                place_support_object_key=place_support_object_key,
                place_support_prim_path=place_support_prim_path,
            )
            place_smooth_via_waypoints, place_nav_single_arc = _compute_place_smooth_via_waypoints(
                src_occ=src_occ,
                sink_occ=sink_occ,
                pick_side=pick_side,
                place_side=place_side,
                pick_slot=pick_slot,
                pick_dist=float(prelim_bindings["pick_approach_distance"]),
                pick_lateral_offset=float(prelim_bindings["pick_lateral_offset"]),
                place_align_dist=float(prelim_bindings["place_align_distance"]),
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
                place_smooth_via_waypoints=place_smooth_via_waypoints,
                pick_smooth_via_waypoints=pick_smooth_via_waypoints,
                pick_nav_single_arc=pick_nav_single_arc,
                place_nav_single_arc=place_nav_single_arc,
                should_retract_after_place=should_retract_after_place,
                postures=self._postures,
                first_arm_override=first_arm_override,
                place_outer_override=place_outer_override,
                pick_is_inner_row=pick_is_inner_row,
                place_is_inner_row=place_is_inner_row,
                place_support_object_key=place_support_object_key,
                place_support_prim_path=place_support_prim_path,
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
