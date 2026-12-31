"""Unit tests for crate nesting precision, zero-wait barriers, continuous nav, CartesianTrajectory, and waist-yaw transfer."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from geometry_msgs.msg import Pose

import robot_action_composer.task_runtime.skills  # noqa: F401
import robot_action_composer.task_runtime.skills.dual_arm as dual_arm_mod
import robot_action_composer.task_runtime.skills.dual_slide_in as slide_mod
import robot_action_composer.task_runtime.skills.groove as groove_mod
import robot_action_composer.task_runtime.skills.navigation as nav_mod
from robot_action_composer.motion_generation.sequence.cartesian_stages import (
    ArmTarget,
    SendMode,
    StageTarget,
    build_bimanual_place_relative_sequence,
    build_bimanual_slide_in_sequence,
    execute_stage_sequence,
)
from robot_action_composer.task_runtime.stream.judge import StreamJobJudge
from robot_action_composer.task_runtime.stream.models import (
    ItemState,
    JudgePolicySpec,
    PalletGeometry,
    PalletOccupancy,
    PalletZoneSpec,
    RobotPosturesSpec,
    StreamJob,
    WorldSnapshot,
)
from robot_action_composer.task_runtime.stream.scheduler import compute_bimanual_crate_pick_binding
from robot_action_composer.task_runtime.pallet_grid import pallet_frame_from_edges


def _pose(x: float, y: float, z: float) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = x, y, z
    p.orientation.w = 1.0
    return p


def test_place_and_slide_retreat_stages_set_open_min_barrier() -> None:
    l0, r0 = _pose(0.6, 0.25, 0.8), _pose(0.6, -0.25, 0.8)
    plain = build_bimanual_place_relative_sequence(
        left_current=l0,
        right_current=r0,
        translation_xyz=(0.0, 0.0, -0.1),
        post_release_lower_xyz=None,
        spread_half=0.08,
        retreat_xyz=(-0.2, 0.0, 0.15),
        gripper_open=1.0,
        gripper_closed=0.0,
        release_unhook_drop_z=0.012,
    )
    unhook = next(s for s in plain if "UnhookDropOpen" in s.name)
    assert unhook.wait_gripper_settle is True
    assert unhook.wait_gripper_open_min == pytest.approx(0.98)

    slide = build_bimanual_slide_in_sequence(
        left_current=l0,
        right_current=r0,
        slide_in_arm="left",
        slide_in_offset=0.19,
        spread_half=0.095,
        retreat_xyz=(-0.2, 0.0, 0.15),
        gripper_open=1.0,
        gripper_closed=0.0,
        push_xy_delta=(0.005, -0.203),
        push_end_pose_tol_pos=0.006,
    )
    push_end = next(s for s in slide if "GraspPushEnd" in s.name)
    retreat = next(s for s in slide if "RetreatOuterOpen" in s.name)
    assert push_end.pose_tol_pos == pytest.approx(0.006)
    assert push_end.left.pose.position.x == pytest.approx(0.605)
    assert push_end.left.pose.position.y == pytest.approx(0.25 - 0.203)
    assert retreat.wait_gripper_open_min == pytest.approx(0.98)


def test_dual_groove_pick_no_close_sets_open_min_barrier(monkeypatch: pytest.MonkeyPatch) -> None:
    from robot_action_composer.task_runtime.types import ExecutionMeta

    meta = ExecutionMeta(send_mode=SendMode.STAMPED, frame_id="base_footprint")

    def fake_pick(_ctx, args):
        arm = args["arm"]
        t = ArmTarget(pose=_pose(0.5, 0.2 if arm == "left" else -0.2, 0.8), gripper=1.0)
        return [
            StageTarget(
                name=f"{arm}-grasp",
                left=t if arm == "left" else None,
                right=t if arm == "right" else None,
                wait_gripper_settle=True,
                hold_current_pose=True,
                skip_arrival_check=True,
            )
        ], meta

    monkeypatch.setattr(groove_mod, "skill_pick", fake_pick)
    ctx = SimpleNamespace(use_stamped=True, gripper_open=1.0, gripper_closed=0.0)
    stages, _ = groove_mod.dual_groove_pick(
        ctx,
        {
            "left": {"arm": "left", "object_key": "c", "grasp_prim_path": "/c/l", "close": False},
            "right": {"arm": "right", "object_key": "c", "grasp_prim_path": "/c/r", "close": False},
        },
    )
    assert stages[-1].wait_gripper_open_min == pytest.approx(0.98)


def test_judge_place_tilt_fail_deg_rejects_perched_crate() -> None:
    frame = pallet_frame_from_edges((0.6, 2.867), (-0.6, 2.867), (0.0, 3.367), (0.0, 2.367))
    zone = PalletZoneSpec(zone_id="pallet_01", object_key="pallet_01", role="sink", layout=(3, 3), max_layers=4)
    geom = PalletGeometry(zone=zone, prim_path="/World/default/pallet_01", frame=frame, top_z=0.145)
    # Crate perched +11mm high with 3.5 deg roll
    half_ang = math.radians(3.5) * 0.5
    perched = ItemState(
        key="crate_a",
        prim_path="/World/default/crates/crate_a",
        category="blue",
        position=(0.0, 2.867, 0.145 + 0.219 + 0.011),
        orientation=(math.sin(half_ang), 0.0, 0.0, math.cos(half_ang)),
        linear_speed=0.0,
        upright=True,
        zone_id="pallet_01",
        slot=(1, 1),
        layer=1,
    )
    occ = PalletOccupancy(geometry=geom, stacks={(1, 1): [perched]}, robot_distance_m=1.0)
    snap = WorldSnapshot(robot_xy=(0.0, 1.5), robot_yaw=0.0, items={"crate_a": perched}, pallets={"pallet_01": occ})
    src_zone = PalletZoneSpec(zone_id="pallet", object_key="pallet", role="source", layout=(3, 3), max_layers=4)
    job = StreamJob(
        job_index=1,
        item=perched,
        source_zone=src_zone,
        sink_zone=zone,
        pick_slot=(1, 1),
        pick_layer=1,
        place_slot=(1, 1),
        place_layer=1,
        bindings={},
    )
    cfg = JudgePolicySpec(place_tol_xy_m=0.035, place_tol_z_m=0.008, place_tilt_max_deg=2.0, place_tilt_fail_deg=3.0)
    judge = StreamJobJudge(job_idx=1, job=job, initial_snapshot=snap, observer=SimpleNamespace(), config=cfg, item_height_m=0.219)
    rep = judge.finalize(snap, execution_ok=True, execution_reason="ok")
    assert rep.status == "FAIL"
    assert any(c.failure_code == "PLACEMENT_OUT_OF_TOLERANCE" for c in rep.checks)


def test_execute_stage_sequence_fuses_cartesian_trajectory_and_falls_back() -> None:
    calls: list[dict[str, Any]] = []
    stage_ends: list[str] = []

    class _Handler:
        def __init__(self, pose: Pose) -> None:
            self._pose = pose
            self.latest_target_pose = None

        def get_pose(self) -> Pose:
            return self._pose

        def get_frame_id(self) -> str:
            return "base_footprint"

        def send_target_stamped(self, *_a, **_k) -> None:
            pass

    lh = _Handler(_pose(0.4, 0.2, 0.8))
    rh = _Handler(_pose(0.4, -0.2, 0.8))

    def _exec_traj(**kw: Any) -> Any:
        calls.append(kw)
        if kw["left_poses"]:
            lh._pose = kw["left_poses"][-1]
        if kw["right_poses"]:
            rh._pose = kw["right_poses"][-1]
        return SimpleNamespace(success=True, message="ok")

    iface = SimpleNamespace(
        left_arm_handler=lh,
        right_arm_handler=rh,
        left_gripper_handler=None,
        right_gripper_handler=None,
        cartesian_trajectory_action_client=object(),
        execute_cartesian_trajectory_action=_exec_traj,
    )
    seq = [
        StageTarget(name="S1", left=ArmTarget(pose=_pose(0.5, 0.2, 0.9), gripper=1.0), frame_id="base_footprint"),
        StageTarget(name="S2", left=ArmTarget(pose=_pose(0.6, 0.2, 0.8), gripper=1.0), frame_id="base_footprint"),
        StageTarget(name="S3", left=ArmTarget(pose=_pose(0.6, 0.2, 0.8), gripper=0.0), skip_arrival_check=True, frame_id="base_footprint"),
    ]
    t = [0.0]
    execute_stage_sequence(
        interface=iface,  # type: ignore[arg-type]
        sequence=seq,
        send_mode=SendMode.STAMPED,
        frame_id="base_footprint",
        arrival_timeout=5.0,
        arrival_poll=0.02,
        time_now_fn=lambda: t[0],
        sleep_fn=lambda dt: t.__setitem__(0, t[0] + dt),
        gripper_action_wait=0.0,
        cartesian_trajectory=True,
        trajectory_blend_ratio=0.35,
        on_stage_end=lambda name, _l, _r: stage_ends.append(name),
    )
    assert len(calls) == 1
    assert len(calls[0]["left_poses"]) == 2
    assert calls[0]["blend_ratio_percent"] == [pytest.approx(0.35), pytest.approx(0.0)]
    assert stage_ends == ["S1", "S2", "S3"]


def test_slide_in_partition_never_merges_inner_retreat_with_outer_push() -> None:
    from robot_action_composer.motion_generation.sequence.cartesian_stages import _partition_cartesian_runs

    l0, r0 = _pose(0.6, 0.25, 0.8), _pose(0.6, -0.25, 0.8)
    stages = build_bimanual_slide_in_sequence(
        left_current=l0,
        right_current=r0,
        slide_in_arm="left",
        slide_in_offset=0.19,
        spread_half=0.095,
        retreat_xyz=(-0.2, 0.0, 0.15),
        gripper_open=1.0,
        gripper_closed=0.0,
        slide_in_push_lift_z=0.026,
        output_frame_id="base_footprint",
    )
    runs = _partition_cartesian_runs(stages, default_frame_id="base_footprint")
    run_names = [[s.name.split("-", 1)[1] for s in r] for r in runs]
    assert ["4-InnerRetreatOpen"] in run_names
    assert ["5-GraspPushMid", "6-GraspPushEnd"] in run_names
    assert ["6b-SeatLowerClosed"] in run_names
    assert ["8-OuterClearOpen", "9-RetreatOuterOpen"] in run_names
    push_mid = next(s for s in stages if "5-GraspPushMid" in s.name)
    push_end = next(s for s in stages if "6-GraspPushEnd" in s.name)
    seat_lower = next(s for s in stages if "6b-SeatLowerClosed" in s.name)
    assert push_mid.left.pose.position.y == pytest.approx(l0.position.y - 0.15 * 0.19)
    assert push_mid.left.pose.position.z == pytest.approx(l0.position.z + 0.026)
    assert seat_lower.hold_current_pose is False
    assert seat_lower.no_trajectory_merge is True
    assert seat_lower.left.pose.position.x == pytest.approx(push_end.left.pose.position.x)
    assert seat_lower.left.pose.position.y == pytest.approx(push_end.left.pose.position.y)
    assert seat_lower.left.pose.position.z == pytest.approx(l0.position.z - 0.020)


def test_continuous_waypoint_follower_blends_without_stopping_at_via(monkeypatch: pytest.MonkeyPatch) -> None:
    published: list[tuple[float, float, float]] = []
    pos = [0.0, 0.0, 0.0]

    class _Pub:
        def publish(self, msg: Any) -> None:
            vx, vy, wz = float(msg.linear.x), float(msg.linear.y), float(msg.angular.z)
            published.append((vx, vy, wz))
            c, s = math.cos(pos[2]), math.sin(pos[2])
            pos[0] += (c * vx - s * vy) * 0.05
            pos[1] += (s * vx + c * vy) * 0.05
            pos[2] += wz * 0.05

    class _Node:
        def count_subscribers(self, _t: str) -> int:
            return 1

        def create_publisher(self, *_a) -> _Pub:
            return _Pub()

    def _fake_pose(_path: str):
        return ((pos[0], pos[1], 0.0), (0.0, 0.0, math.sin(pos[2] * 0.5), math.cos(pos[2] * 0.5)))

    monkeypatch.setattr(nav_mod, "get_entity_pose_world_service", _fake_pose)
    clock = {"t": 0.0}
    ctx = SimpleNamespace(
        base_link_entity_path="/World/base",
        base_world_pos=(0.0, 0.0, 0.0),
        base_world_quat=(0.0, 0.0, 0.0, 1.0),
        interface=SimpleNamespace(robot_node=_Node()),
        sim_time=SimpleNamespace(
            now_seconds=lambda: clock["t"],
            sleep=lambda dt: clock.__setitem__("t", clock["t"] + dt),
        ),
    )
    nav_mod._servo_waypoints_direct(
        ctx,  # type: ignore[arg-type]
        [(1.0, 0.0, 0.0), (1.0, 1.0, 0.0)],
        params={"max_v_xy": 0.4, "pos_tol_m": 0.03, "via_blend_radius_m": 0.25, "direct_settle_timeout_s": 0.0},
        timeout=20.0,
        label="test",
        log_context="cont",
    )
    assert math.hypot(pos[0] - 1.0, pos[1] - 1.0) <= 0.04
    # No zero-velocity stop in the middle of the path (only the final stop command).
    mid_speeds = [math.hypot(vx, vy) for vx, vy, _ in published[5:-3]]
    assert min(mid_speeds) > 0.05


def test_waist_turn_middle_aisle_bindings_and_approach_yaw_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    postures = RobotPosturesSpec(
        layer_body_positions={0: (-1.3, -2.6, -1.3, 0.0), 2: (-0.65, -1.3, -0.65, 0.0)},
        retract_body_positions=(-1.3, -2.6, -1.3, 0.0),
        retract_left_arm_positions=(0.0,) * 7,
        retract_right_arm_positions=(0.0,) * 7,
        pre_pick_left_arm_positions=(0.0,) * 7,
        pre_pick_right_arm_positions=(0.0,) * 7,
        pre_pick_head_positions=(0.0, 0.18),
        retract_head_positions=(0.0, 0.0),
        place_approach_distance=0.52,
        place_approach_distance_inner=0.38,
        waist_turn_place_enabled=True,
        waist_turn_yaw_rad=3.10,
        waist_turn_min_layer=1,
        waist_turn_layer_body_positions={2: (-0.97, -0.91, 0.06, 3.10)},
        waist_turn_approach_distance_by_layer={2: 0.57},
        waist_turn_approach_distance_inner_by_layer={2: 0.43},
    )
    # L2 middle-aisle outer row (+y -> -y, no via waypoints): waist turn active!
    b2 = compute_bimanual_crate_pick_binding(
        pick_side="+y",
        pick_slot=(0, 2),
        source_layout=(3, 3),
        pick_layer=2,
        place_side="-y",
        place_slot=(1, 0),
        place_layer=2,
        item_key="crate_a",
        source_object_key="pallet",
        sink_object_key="pallet_01",
        source_layout_str="3x3",
        sink_layout_str="3x3",
        item_height=0.219,
        sink_layout=(3, 3),
        place_via_waypoints=[],
        postures=postures,
        place_is_inner_row=False,
        place_support_object_key="crate_below",
    )
    assert b2["place_waist_turn"] is True
    assert b2["place_fold_waist_positions"] == [-0.97, -0.91, 0.06, 3.10]
    assert b2["place_approach_yaw_offset"] == pytest.approx(math.pi)
    assert b2["place_approach_distance"] == pytest.approx(0.57)
    assert b2["place_retreat_xyz"] == [0.18, 0.0, 0.22]
    assert b2["post_place_back_out_rel"] == [0.50, 0.0, 0.0]
    assert b2["place_support_object_key"] == "crate_below"

    # L2 inner row (3x3 row=1) stays forward-facing to avoid front-row torso contact / rear-axle tip!
    b2_inner = compute_bimanual_crate_pick_binding(
        pick_side="+y",
        pick_slot=(0, 2),
        source_layout=(3, 3),
        pick_layer=2,
        place_side="-y",
        place_slot=(1, 1),
        place_layer=2,
        item_key="crate_a",
        source_object_key="pallet",
        sink_object_key="pallet_01",
        source_layout_str="3x3",
        sink_layout_str="3x3",
        item_height=0.219,
        sink_layout=(3, 3),
        place_via_waypoints=[],
        postures=postures,
        place_is_inner_row=True,
    )
    assert b2_inner["place_waist_turn"] is False
    assert b2_inner["place_approach_yaw_offset"] == pytest.approx(0.0)

    # L0 below waist_turn_min_layer=1: stays standard forward-facing!
    b0 = compute_bimanual_crate_pick_binding(
        pick_side="+y",
        pick_slot=(0, 2),
        source_layout=(3, 3),
        pick_layer=0,
        place_side="-y",
        place_slot=(1, 0),
        place_layer=0,
        item_key="crate_a",
        source_object_key="pallet",
        sink_object_key="pallet_01",
        source_layout_str="3x3",
        sink_layout_str="3x3",
        item_height=0.219,
        sink_layout=(3, 3),
        place_via_waypoints=[],
        postures=postures,
    )
    assert b0["place_waist_turn"] is False
    assert b0["place_approach_yaw_offset"] == pytest.approx(0.0)
    assert b0["place_retreat_xyz"] == [-0.18, 0.0, 0.22]
    assert b0["post_place_back_out_rel"] == [-0.50, 0.0, 0.0]

    # Verify navigate_to_pallet keeps lateral_offset_m along facing frame when approach_yaw_offset=pi
    def _p(x: float, y: float):
        return SimpleNamespace(position=SimpleNamespace(x=x, y=y, z=0.0))

    edges = {
        "/World/p/edge_mid_pos_x": _p(0.6, 2.867),
        "/World/p/edge_mid_neg_x": _p(-0.6, 2.867),
        "/World/p/edge_mid_pos_y": _p(0.0, 3.367),
        "/World/p/edge_mid_neg_y": _p(0.0, 2.367),
    }
    monkeypatch.setattr(nav_mod, "resolve_nav_object_pose_for_task", lambda _c, *, object_prim_path, **_k: edges[object_prim_path])
    captured: list[tuple[float, float, float]] = []
    monkeypatch.setattr(nav_mod, "_servo_waypoints_direct", lambda _c, wps, **_k: (captured.extend(wps), ([], nav_mod._default_meta(_c)))[1])
    ctx = SimpleNamespace(
        base_link_entity_path="/World/base",
        objects={"pallet_01": {"object_prim_path": "/World/p"}},
        interface=SimpleNamespace(),
    )
    nav_mod.skill_navigate_to_pallet(
        ctx,  # type: ignore[arg-type]
        {
            "object_key": "pallet_01",
            "approach_side": "-y",
            "approach_distance": 0.57,
            "layout": "3x3",
            "slot": [1, 0],
            "lateral_offset_m": 0.09,
            "approach_yaw_offset": math.pi,
            "mode": "direct",
        },
    )
    assert len(captured) == 1
    tx, ty, tyaw = captured[0]
    # Facing +Y -> torso left is -X, so lateral_offset_m=+0.09 shifts X to -0.09 while chassis faces -pi/2!
    assert tx == pytest.approx(-0.09, abs=1e-6)
    assert ty == pytest.approx(2.367 - 0.57, abs=1e-6)
    assert abs(abs(tyaw) - math.pi * 0.5) < 1e-6 and tyaw < 0.0


def test_smooth_curved_waypoints_and_per_waypoint_blend_radius(monkeypatch: pytest.MonkeyPatch) -> None:
    from robot_action_composer.task_runtime.stream.scheduler import (
        _compute_pick_smooth_via_waypoints,
        _compute_place_smooth_via_waypoints,
    )

    src_frame = pallet_frame_from_edges((0.6, 0.0), (-0.6, 0.0), (0.0, 0.45), (0.0, -0.45))
    sink_frame = pallet_frame_from_edges((0.6, 2.867), (-0.6, 2.867), (0.0, 3.367), (0.0, 2.367))
    src_zone = PalletZoneSpec(zone_id="pallet", object_key="pallet", role="source", layout=(3, 3), max_layers=4)
    sink_zone = PalletZoneSpec(zone_id="pallet_01", object_key="pallet_01", role="sink", layout=(3, 3), max_layers=4)
    src_occ = PalletOccupancy(geometry=PalletGeometry(zone=src_zone, prim_path="/p", frame=src_frame, top_z=0.15), stacks={}, robot_distance_m=1.0)
    sink_occ = PalletOccupancy(geometry=PalletGeometry(zone=sink_zone, prim_path="/p1", frame=sink_frame, top_z=0.14), stacks={}, robot_distance_m=1.0)

    snap = WorldSnapshot(robot_xy=(0.4, 3.89), robot_yaw=-math.pi / 2.0, items={}, pallets={"pallet": src_occ, "pallet_01": sink_occ})
    pick_vias, pick_single = _compute_pick_smooth_via_waypoints(snap, src_occ, "-y")
    assert pick_single is True
    assert len(pick_vias) == 4
    assert pick_vias[0][0] == pytest.approx(0.4, abs=1e-3)
    assert pick_vias[0][1] > 4.25
    assert pick_vias[0][3] == pytest.approx(0.14)
    assert pick_vias[2][0] < -1.65

    mid_vias, mid_single = _compute_place_smooth_via_waypoints(
        src_occ=src_occ, sink_occ=sink_occ, pick_side="+y", place_side="-y",
        pick_slot=(0, 2), pick_dist=0.52, pick_lateral_offset=0.0, place_align_dist=0.95,
    )
    assert mid_single is False
    assert len(mid_vias) == 1
    assert mid_vias[0][3] == pytest.approx(0.14)

    out_vias, out_single = _compute_place_smooth_via_waypoints(
        src_occ=src_occ, sink_occ=sink_occ, pick_side="-y", place_side="+y",
        pick_slot=(2, 0), pick_dist=0.52, pick_lateral_offset=0.0, place_align_dist=1.12,
    )
    assert out_single is True
    assert len(out_vias) == 5
    assert out_vias[0][3] == pytest.approx(0.15)
    assert out_vias[-1][1] >= 3.367 + 1.20

    def _p(x: float, y: float):
        return SimpleNamespace(position=SimpleNamespace(x=x, y=y, z=0.0))

    edges = {
        "/World/p/edge_mid_pos_x": _p(0.6, 2.867),
        "/World/p/edge_mid_neg_x": _p(-0.6, 2.867),
        "/World/p/edge_mid_pos_y": _p(0.0, 3.367),
        "/World/p/edge_mid_neg_y": _p(0.0, 2.367),
    }
    monkeypatch.setattr(nav_mod, "resolve_nav_object_pose_for_task", lambda _c, *, object_prim_path, **_k: edges[object_prim_path])
    captured_radii: list[Any] = []
    monkeypatch.setattr(
        nav_mod,
        "_servo_waypoints_direct",
        lambda _c, wps, **kw: (captured_radii.extend(kw.get("waypoint_blend_radii") or []), ([], nav_mod._default_meta(_c)))[1],
    )
    ctx = SimpleNamespace(
        base_link_entity_path="/World/base",
        objects={"pallet_01": {"object_prim_path": "/World/p"}},
        interface=SimpleNamespace(),
    )
    nav_mod.skill_navigate_to_pallet(
        ctx,  # type: ignore[arg-type]
        {
            "object_key": "pallet_01",
            "approach_side": "+y",
            "align_distance": 1.12,
            "approach_distance": 0.52,
            "layout": "3x3",
            "slot": [2, 2],
            "via_world_waypoints": [[-0.4, -1.6, 1.57, 0.15], [-1.76, 1.4, 2.1, 0.44]],
            "mode": "direct",
        },
    )
    assert captured_radii == [pytest.approx(0.15), pytest.approx(0.44), pytest.approx(0.20), None]


def test_inner_row_body_lock_bindings() -> None:
    postures = RobotPosturesSpec(
        layer_body_positions={0: (-1.3, -2.6, -1.3, 0.0), 1: (-1.0, -2.0, -1.0, 0.0), 2: (-0.65, -1.3, -0.65, 0.0)},
        retract_body_positions=(-1.3, -2.6, -1.3, 0.0),
        retract_left_arm_positions=(0.0,) * 7,
        retract_right_arm_positions=(0.0,) * 7,
        pre_pick_left_arm_positions=(0.0,) * 7,
        pre_pick_right_arm_positions=(0.0,) * 7,
        pre_pick_head_positions=(0.0, 0.18),
        retract_head_positions=(0.0, 0.0),
        waist_turn_place_enabled=True,
        waist_turn_min_layer=1,
        inner_row_body_lock_min_layer=1,
        inner_row_layer_body_positions={1: (-0.98, -2.55, -1.33, 0.0), 2: (-0.66, -2.19, -1.53, 0.0)},
    )
    common = dict(
        pick_side="+y", pick_slot=(0, 2), source_layout=(3, 3), pick_layer=2,
        place_side="-y", item_key="crate_1", source_object_key="pallet", sink_object_key="pallet_01",
        source_layout_str="3x3", sink_layout_str="3x3", item_height=0.23,
        adjacent_occupied=False, sink_layout=(3, 3), postures=postures,
    )
    l0_inner = compute_bimanual_crate_pick_binding(**common, place_slot=(2, 1), place_layer=0, place_is_inner_row=True)
    assert l0_inner["place_body_mode"] == "BODY_FREE"
    assert l0_inner["place_arm_mode_commands"] == ["ARMS_INDEPENDENT", "BODY_FREE"]

    l1_inner = compute_bimanual_crate_pick_binding(**common, place_slot=(2, 1), place_layer=1, place_is_inner_row=True)
    assert l1_inner["place_waist_turn"] is False
    assert l1_inner["place_body_mode"] == "BODY_LOCK"
    assert l1_inner["place_arm_mode_commands"] == ["ARMS_INDEPENDENT", "BODY_LOCK"]
    assert l1_inner["place_fold_waist_positions"] == pytest.approx([-0.98, -2.55, -1.33, 0.0])

    l1_outer = compute_bimanual_crate_pick_binding(**common, place_slot=(2, 0), place_layer=1, place_is_inner_row=False)
    assert l1_outer["place_waist_turn"] is True
    assert l1_outer["place_body_mode"] == "BODY_FREE"
    assert l1_outer["place_arm_mode_commands"] == ["ARMS_INDEPENDENT", "BODY_FREE"]


def test_slide_in_live_trim_pre_execute_fn_skip_and_shift() -> None:
    from robot_action_composer.motion_generation.sequence.cartesian_stages import _partition_cartesian_runs

    l0, r0 = _pose(0.6, 0.25, 0.8), _pose(0.6, -0.25, 0.8)
    called: list[str] = []
    stages = build_bimanual_slide_in_sequence(
        left_current=l0,
        right_current=r0,
        slide_in_arm="left",
        slide_in_offset=0.19,
        spread_half=0.095,
        retreat_xyz=(-0.2, 0.0, 0.15),
        gripper_open=1.0,
        gripper_closed=0.0,
        slide_in_push_lift_z=0.026,
        live_trim_fn=lambda st: (called.append(st.name), False)[1],
        output_frame_id="base_footprint",
    )
    runs = _partition_cartesian_runs(stages, default_frame_id="base_footprint")
    run_names = [[s.name.split("-", 1)[1] for s in r] for r in runs]
    assert ["5-GraspPushMid", "6-GraspPushEnd"] in run_names
    assert ["6a-LiveTrimClosed"] in run_names
    assert ["6b-SeatLowerClosed"] in run_names
    assert not called


def test_place_full_3d_level_and_yaw_square_and_support_pull() -> None:
    from ros2_robot_interface.utils.quat_pose import (
        quat_multiply,
        quat_normalize,
        rotate_vector_by_quat,
    )
    from robot_action_composer.task_runtime.skills.dual_arm import (
        _level_full_quaternion,
        _shrink_support_xy_offset,
        _square_yaw_quaternion,
    )

    # 1. Support XY shrink pulls <= 4mm back to exact nominal (0, 0) and shrinks larger offsets by 4mm.
    assert _shrink_support_xy_offset(0.003, -0.002, pull_m=0.004, max_shift_m=0.03) == (0.0, 0.0)
    ox, oy = _shrink_support_xy_offset(0.010, 0.0, pull_m=0.004, max_shift_m=0.03)
    assert ox == pytest.approx(0.006, abs=1e-9)
    assert oy == pytest.approx(0.0, abs=1e-9)

    # 2. Full 3D level eliminates BOTH pitch (around Y) and roll (around X).
    # Create a crate tilted 2.5 deg in roll and 3.0 deg in pitch, plus 2.4 deg yaw off pallet X.
    def _q_axis(ax: tuple[float, float, float], deg: float) -> tuple[float, float, float, float]:
        r = math.radians(deg) * 0.5
        s, c = math.sin(r), math.cos(r)
        return (ax[0] * s, ax[1] * s, ax[2] * s, c)

    bot_q = quat_normalize(
        quat_multiply(
            _q_axis((0.0, 0.0, 1.0), 2.4),
            quat_multiply(_q_axis((0.0, 1.0, 0.0), 3.0), _q_axis((1.0, 0.0, 0.0), -2.5)),
        )
    )
    n_crate = rotate_vector_by_quat((0.0, 0.0, 1.0), bot_q)
    q_lvl = _level_full_quaternion(n_crate, (0.0, 0.0, 1.0))
    assert q_lvl is not None
    bot_q_lvl = quat_normalize(quat_multiply(q_lvl, bot_q))
    n_after = rotate_vector_by_quat((0.0, 0.0, 1.0), bot_q_lvl)
    assert n_after[0] == pytest.approx(0.0, abs=1e-6)
    assert n_after[1] == pytest.approx(0.0, abs=1e-6)
    assert n_after[2] == pytest.approx(1.0, abs=1e-6)

    # 3. Yaw squaring rotates 2.4 deg off pallet X back to 0.0 deg.
    q_yaw = _square_yaw_quaternion(bot_q_lvl, (0.0, 0.0, 1.0), (1.0, 0.0), (0.0, 1.0))
    assert q_yaw is not None
    bot_q_sq = quat_normalize(quat_multiply(q_yaw, bot_q_lvl))
    bx_after = rotate_vector_by_quat((1.0, 0.0, 0.0), bot_q_sq)
    assert bx_after[0] == pytest.approx(1.0, abs=1e-6)
    assert bx_after[1] == pytest.approx(0.0, abs=1e-6)




