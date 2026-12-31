"""Unit tests for ``stream.mode: workzone`` ground-truth parcel sorting loop."""

from __future__ import annotations

import math
from typing import Any

import pytest

from robot_action_composer.task_runtime.stream.models import parse_stream_config
from robot_action_composer.task_runtime.stream.runner import run_stream_task
from robot_action_composer.task_runtime.stream.scheduler import (
    StreamScheduler,
    compute_workzone_parcel_bindings,
)
from robot_action_composer.task_runtime.stream.world_state import (
    WorldStateObserver,
    waybill_world_normal,
)


def _quat_from_axis_angle(axis: tuple[float, float, float], rad: float) -> tuple[float, float, float, float]:
    n = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
    ax, ay, az = axis[0] / n, axis[1] / n, axis[2] / n
    s = math.sin(0.5 * rad)
    return (ax * s, ay * s, az * s, math.cos(0.5 * rad))


def _quat_mul(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


class _FakeSimBackend:
    def __init__(self, base_pose: tuple[tuple[float, float, float], tuple[float, float, float, float]]) -> None:
        self.base_pose = base_pose
        self.items: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float], float]] = {}

    def get_entity_pose_world(self, path: str, **_kwargs: Any) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        if path.endswith("base_link"):
            return self.base_pose
        p, q, _s = self.items[path]
        return p, q

    def get_entity_poses_world(self, paths: list[str], **_kwargs: Any) -> dict[str, Any]:
        return {p: self.items[p] for p in paths if p in self.items}

    def list_prims(self, prefix: str, **_kwargs: Any) -> dict[str, list[str]]:
        return {"links": [p for p in self.items if p.startswith(prefix)]}


def _make_workzone_task_entry() -> dict[str, Any]:
    return {
        "task_key": "parcel_waybill_sort_loop",
        "runtime_defaults": {
            "base_link_entity_path": "/World/FiveAges_W2/base_link",
            "frame_id": "base_link",
        },
        "objects": {
            "workbench": {"object_prim_path": "/World/scene/discharge_port/workbench_center"},
            "outfeed_belt": {"object_prim_path": "/World/scene/discharge_port/outfeed_place_target"},
            "parcel_01": {"object_prim_path": "/World/scene/parcels/parcel_01", "size": [0.212, 0.224, 0.086]},
            "parcel_02": {"object_prim_path": "/World/scene/parcels/parcel_02", "size": [0.214, 0.164, 0.103]},
        },
        "stream": {
            "mode": "workzone",
            "items": {
                "explicit_items": [
                    {"key": "parcel_01", "prim_path": "/World/scene/parcels/parcel_01"},
                    {"key": "parcel_02", "prim_path": "/World/scene/parcels/parcel_02"},
                ],
                "settled_speed_max": 0.05,
            },
            "workzone": {
                "zone_id": "workbench",
                "object_key": "workbench",
                "sink_object_key": "outfeed_belt",
                "roi_x": [-1.45, -0.35],
                "roi_y": [-0.92, -0.10],
                "roi_z": [0.80, 1.25],
                "exclude_oriented_box": [-0.27875, -0.87572, -0.2818, -0.28, 0.48, -0.33, 0.33],
                "settle_s": 0.5,
                "outfeed_world_xy": [-0.35, -0.855],
                "outfeed_yaw_rad": -0.2818,
                "workbench_flip_world_xy": [-0.92, -0.42],
            },
            "policy": {
                "max_jobs": 2,
                "idle_poll_s": 0.1,
                "verify_placement": True,
            },
        },
        "task_queue": [
            {"skill": "dex_hand.set_pose", "params": {"pose": "open_flat", "wait_s": 0.0}},
            {"skill": "wait.sleep", "when": "${waybill_down}", "params": {"seconds": 0.0}},
        ],
    }


def test_workzone_bindings_up_side_down() -> None:
    entry = _make_workzone_task_entry()
    cfg = parse_stream_config(entry)
    assert cfg.mode == "workzone" and cfg.workzone is not None
    wz = cfg.workzone

    robot_xy = (-1.10, -1.12)
    robot_yaw = math.radians(50.0)
    q_ref_out = _quat_from_axis_angle((0.0, 0.0, 1.0), wz.outfeed_yaw_rad)

    from robot_action_composer.task_runtime.stream.models import ItemState

    # 1. Waybill UP
    it_up = ItemState(
        key="parcel_01", prim_path="/World/scene/parcels/parcel_01", category="flat",
        position=(-0.98, -0.36, 0.90), orientation=(0.0, 0.0, 0.0, 1.0),
        linear_speed=0.0, upright=True, zone_id="workbench", settled_s=1.0, size=(0.212, 0.224, 0.086),
    )
    b_up = compute_workzone_parcel_bindings(item=it_up, wz=wz, robot_xy=robot_xy, robot_yaw=robot_yaw)
    assert b_up["waybill_state"] == "up"
    assert b_up["waybill_up"] is True and b_up["needs_flip"] is False
    q_world_place = _quat_mul(q_ref_out, tuple(b_up["place_target_orientation_xyzw"]))
    assert waybill_world_normal(q_world_place)[2] == pytest.approx(1.0, abs=1e-4)

    # 2. Waybill SIDE (90 deg around X -> +Z points -Y, facing roughly toward robot -> direct pitch!)
    q_side = _quat_from_axis_angle((1.0, 0.0, 0.0), math.pi / 2.0)
    it_side = ItemState(
        key="parcel_02", prim_path="/World/scene/parcels/parcel_02", category="cb",
        position=(-0.98, -0.36, 0.94), orientation=q_side,
        linear_speed=0.0, upright=False, zone_id="workbench", settled_s=1.0, size=(0.214, 0.164, 0.103),
    )
    b_side = compute_workzone_parcel_bindings(item=it_side, wz=wz, robot_xy=robot_xy, robot_yaw=robot_yaw)
    assert b_side["waybill_state"] == "side"
    assert b_side["waybill_side"] is True
    assert b_side["side_direct_pitch"] is True
    q_world_side_place = _quat_mul(q_ref_out, tuple(b_side["place_target_orientation_xyzw"]))
    assert waybill_world_normal(q_world_side_place)[2] == pytest.approx(1.0, abs=1e-4)

    # 3. Waybill DOWN (180 deg around X -> +Z points -Z)
    q_down = _quat_from_axis_angle((1.0, 0.0, 0.0), math.pi)
    it_down = ItemState(
        key="parcel_01", prim_path="/World/scene/parcels/parcel_01", category="flat",
        position=(-0.98, -0.36, 0.90), orientation=q_down,
        linear_speed=0.0, upright=False, zone_id="workbench", settled_s=1.0, size=(0.212, 0.224, 0.086),
    )
    b_down = compute_workzone_parcel_bindings(item=it_down, wz=wz, robot_xy=robot_xy, robot_yaw=robot_yaw)
    assert b_down["waybill_state"] == "down"
    assert b_down["waybill_down"] is True
    # Step 1 flips waybill from -Z -> horizontal forward (z component ~ 0)
    wn_f1 = waybill_world_normal(tuple(b_down["flip1_target_orientation_xyzw"]))
    assert abs(wn_f1[2]) < 1e-4
    # Step 2 lands waybill strictly UP (+Z)
    q_world_down_place = _quat_mul(q_ref_out, tuple(b_down["place_target_orientation_xyzw"]))
    assert waybill_world_normal(q_world_down_place)[2] == pytest.approx(1.0, abs=1e-4)
    q_world_down_transit = _quat_mul(q_ref_out, tuple(b_down["transit_target_orientation_xyzw"]))
    assert waybill_world_normal(q_world_down_transit)[2] == pytest.approx(1.0, abs=1e-4)
    # Xhand1 clearance invariants: -20mm behind box center on down_pick, -10mm below CoM on tall
    # standing edge_pos_pick (half_ext_y = 0.112 > 0.095), and +16mm Z clearance on transfer_pick.
    assert b_down["down_pick_left_offset"][1] == pytest.approx(0.020, abs=1e-4)
    assert b_down["edge_pos_pick_left_offset"][1] == pytest.approx(-0.010, abs=1e-4)
    assert b_down["transfer_pick_left_offset"][2] == pytest.approx(0.016, abs=1e-4)
    assert b_down["transfer_pick_right_offset"][2] == pytest.approx(0.016, abs=1e-4)

    # 4. Waybill SIDE facing left (-X -> side_needs_yaw=True, +65deg CCW -> flip_pos_90)
    q_side_left = _quat_from_axis_angle((0.0, 1.0, 0.0), -math.pi / 2.0)
    it_side_left = ItemState(
        key="parcel_02", prim_path="/World/scene/parcels/parcel_02", category="cb",
        position=(-0.90, -0.37, 0.966), orientation=q_side_left,
        linear_speed=0.0, upright=False, zone_id="workbench", settled_s=1.0, size=(0.214, 0.164, 0.103),
    )
    b_sl = compute_workzone_parcel_bindings(item=it_side_left, wz=wz, robot_xy=robot_xy, robot_yaw=robot_yaw)
    assert b_sl["waybill_state"] == "side"
    assert b_sl["side_needs_yaw"] is True
    assert b_sl["flip_pos_90"] is True and b_sl["flip_neg_90"] is False
    # Tall standing parcel (half_ext_x = 0.107 > 0.095) grasps 15mm below CoM to prevent tipping
    assert b_sl["yaw_pick_left_offset"][0] == pytest.approx(-0.015, abs=1e-4)
    assert b_sl["yaw_pick_right_offset"][0] == pytest.approx(-0.015, abs=1e-4)
    assert abs(waybill_world_normal(tuple(b_sl["side_yaw_target_orientation_xyzw"]))[2]) < 1e-4
    assert waybill_world_normal(tuple(b_sl["flat_up_target_orientation_xyzw"]))[2] == pytest.approx(1.0, abs=1e-4)
    q_world_sl_place = _quat_mul(q_ref_out, tuple(b_sl["place_target_orientation_xyzw"]))
    assert waybill_world_normal(q_world_sl_place)[2] == pytest.approx(1.0, abs=1e-4)

    # 5. Waybill SIDE facing right (+X -> side_needs_yaw=True, +65deg CCW -> flip_neg_90)
    q_side_right = _quat_from_axis_angle((0.0, 1.0, 0.0), math.pi / 2.0)
    it_side_right = ItemState(
        key="parcel_02", prim_path="/World/scene/parcels/parcel_02", category="cb",
        position=(-0.90, -0.37, 0.966), orientation=q_side_right,
        linear_speed=0.0, upright=False, zone_id="workbench", settled_s=1.0, size=(0.214, 0.164, 0.103),
    )
    b_sr = compute_workzone_parcel_bindings(item=it_side_right, wz=wz, robot_xy=robot_xy, robot_yaw=robot_yaw)
    assert b_sr["waybill_state"] == "side"
    assert b_sr["side_needs_yaw"] is True
    assert b_sr["flip_neg_90"] is True and b_sr["flip_pos_90"] is False
    assert waybill_world_normal(tuple(b_sr["flat_up_target_orientation_xyzw"]))[2] == pytest.approx(1.0, abs=1e-4)


def test_run_stream_workzone_skips_nav2_and_loops() -> None:
    entry = _make_workzone_task_entry()
    cfg = parse_stream_config(entry)
    q_robot = _quat_from_axis_angle((0.0, 0.0, 1.0), math.radians(50.0))
    sim = _FakeSimBackend(base_pose=((-1.10, -1.12, 0.0), q_robot))
    # parcel_01 starts on workbench upside down; parcel_02 starts on lifting conveyor
    sim.items["/World/scene/parcels/parcel_01"] = ((-0.98, -0.36, 0.90), (1.0, 0.0, 0.0, 0.0), 0.0)
    sim.items["/World/scene/parcels/parcel_02"] = ((-1.00, 0.36, 1.03), (0.0, 0.0, 0.0, 1.0), 0.0)

    fake_clock = [0.0]

    class _FakeSimTime:
        def sleep(self, dt: float) -> None:
            fake_clock[0] += dt

    class _NoNavInterface:
        nav_enabled = False  # Must NOT block on Nav2!

    obs = WorldStateObserver(
        cfg,
        objects=entry["objects"],
        base_link_entity_path="/World/FiveAges_W2/base_link",
        backend=sim,
        clock_fn=lambda: fake_clock[0],
    )

    executed: list[tuple[str, bool]] = []

    def _fake_exec(**kwargs: Any) -> None:
        item_key = kwargs["runtime"].active_object
        # Verify needs_init is True on Job #1 and False on Job #2 (persistent OCS2!)
        has_init = any(
            (b.get("id") if isinstance(b, dict) else getattr(b, "id", None)) == "init_once"
            for b in kwargs["blocks"]
        )
        executed.append((item_key, has_init))
        prim = f"/World/scene/parcels/{item_key}"
        # Move processed item onto outfeed belt with waybill UP!
        sim.items[prim] = ((-0.35, -0.855, 0.86), (0.0, 0.0, 0.0, 1.0), 0.3)
        # Simulate IndexedFeedController delivering parcel_02 onto workbench after job #1
        if item_key == "parcel_01":
            sim.items["/World/scene/parcels/parcel_02"] = ((-0.96, -0.34, 0.91), (0.0, 0.0, 0.0, 1.0), 0.0)

    entry["task_queue"].insert(0, {"skill": "wait.sleep", "id": "init_once", "when": "${needs_init}", "params": {"seconds": 0.0}})
    summary = run_stream_task(
        robot_cfg=type("Cfg", (), {"base_link_entity_path": "/World/FiveAges_W2/base_link", "post_reset_wait": 0.0})(),
        task_entry=entry,
        scene="default",
        reset_env=False,
        interface=_NoNavInterface(),
        sim_time=_FakeSimTime(),
        observer=obs,
        job_executor=_fake_exec,
    )
    assert summary.completed_jobs == 2
    assert summary.failed_jobs == 0
    assert summary.stop_reason == "max_jobs"
    assert executed == [("parcel_01", True), ("parcel_02", False)]


def test_workzone_v2_sweep_and_midair_handoff_bindings() -> None:
    from robot_action_composer.task_runtime.stream.models import ItemState

    entry = _make_workzone_task_entry()
    cfg = parse_stream_config(entry)
    assert cfg.workzone is not None
    wz = cfg.workzone
    robot_xy = (-1.13, -1.14)
    robot_yaw = math.radians(50.0)
    size_flat = (0.132, 0.205, 0.0856)

    def _quat_conj(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        return (-q[0], -q[1], -q[2], q[3])

    # 1. Waybill UP -> Center-Table Relay (Left picks +Y half -> places center wooden bench -> Right picks -Y half -> outfeed)
    it_up = ItemState(
        key="parcel_03", prim_path="/World/scene/parcels/parcel_03", category="printer",
        position=(-0.94, -0.35, 0.905), orientation=(0.0, 0.0, 0.0, 1.0),
        linear_speed=0.0, upright=True, zone_id="workbench", settled_s=1.0, size=(0.132, 0.240, 0.091),
    )
    b_up = compute_workzone_parcel_bindings(item=it_up, wz=wz, robot_xy=robot_xy, robot_yaw=robot_yaw)
    assert b_up["handoff_mode"] == "table_relay"
    assert b_up["needs_right_flip2"] is False
    assert b_up["left_table_pre_pos"][2] > b_up["left_table_put_pos"][2] + 0.06
    assert b_up["left_table_put_pos"][1] > b_up["right_pre_table_pos"][1] + 0.12

    # 2. Waybill DOWN -> single-hand Left (+Y_base LEFT half!) claw_grasp + mid-air alternating flip (down_zsep)
    def _rot_vec(q: tuple[float, float, float, float], v: tuple[float, float, float]) -> tuple[float, float, float]:
        qv = (v[0], v[1], v[2], 0.0)
        r = _quat_mul(_quat_mul(q, qv), _quat_conj(q))
        return (r[0], r[1], r[2])

    for yaw_deg in (0.0, 45.0, 90.0, -45.0, 135.0):
        q_down = _quat_mul(_quat_from_axis_angle((0.0, 0.0, 1.0), math.radians(yaw_deg)), _quat_from_axis_angle((1.0, 0.0, 0.0), math.pi))
        it_down = ItemState(
            key="parcel_02", prim_path="/World/scene/parcels/parcel_02", category="cb",
            position=(-0.96, -0.36, 0.910), orientation=q_down,
            linear_speed=0.0, upright=False, zone_id="workbench", settled_s=1.0, size=(0.2138, 0.132, 0.103),
        )
        b_down = compute_workzone_parcel_bindings(item=it_down, wz=wz, robot_xy=robot_xy, robot_yaw=robot_yaw)
        assert b_down["handoff_mode"] == "down_zsep"
        assert b_down["left_grasp_pose"] == "claw_grasp"
        assert b_down["needs_right_flip2"] is True
        assert "right_pre_catch_pos" in b_down and "left_ready_pos" in b_down
        # Verify Left pick stays strictly on LEFT (+Y_base) side of parcel center (along long axis)
        q_base_box = _quat_mul(_quat_from_axis_angle((0.0, 0.0, 1.0), -robot_yaw), q_down)
        # Project Left-vs-Right offset difference into base Y: Left must be >= Right in +Y_base!
        dl_b = _rot_vec(q_base_box, tuple(b_down["left_single_pick_offset"]))
        dr_b = _rot_vec(q_base_box, tuple(b_down["right_catch_offset"]))
        assert dl_b[1] >= dr_b[1] - 1e-3, f"Left grasped right of center at yaw={yaw_deg}: dl_y={dl_b[1]} dr_y={dr_b[1]}"
        # Mid-air presented parcel must have waybill pointing RIGHT (-Y_base, cos_z ~ 0)
        q_box_mid_down = _quat_mul(
            tuple(b_down["left_midair_ori"]),
            _quat_conj(tuple(b_down["left_single_pick_ee_in_parcel"])),
        )
        wn_mid_down = waybill_world_normal(q_box_mid_down)
        assert abs(wn_mid_down[2]) < 1e-3
        assert wn_mid_down[1] == pytest.approx(-1.0, abs=1e-3)

    # 3. Waybill SIDE facing robot (sign_z_L < 0) -> side_flat_up (Left on +Y_base half, waybill already +Z_base!)
    q_side_a = _quat_mul(_quat_from_axis_angle((0.0, 0.0, 1.0), robot_yaw), _quat_from_axis_angle((0.0, 1.0, 0.0), -math.pi / 2.0))
    it_side_a = ItemState(
        key="parcel_01", prim_path="/World/scene/parcels/parcel_01", category="flat",
        position=(-0.98, -0.36, 0.926), orientation=q_side_a,
        linear_speed=0.0, upright=False, zone_id="workbench", settled_s=1.0, size=size_flat,
    )
    b_sa = compute_workzone_parcel_bindings(item=it_side_a, wz=wz, robot_xy=robot_xy, robot_yaw=robot_yaw)
    assert b_sa["handoff_mode"] == "side_flat_up"
    assert b_sa["left_grasp_pose"] == "claw_pinch"
    assert b_sa["needs_right_flip2"] is False
    q_box_mid_sa = _quat_mul(
        tuple(b_sa["left_midair_ori"]),
        _quat_conj(tuple(b_sa["left_single_pick_ee_in_parcel"])),
    )
    # Natural chest-front tilted-prayer handover: u_L pitched +25 deg forward -> waybill cos_z = cos(25 deg) = 0.9063
    assert b_sa["needs_left_rotate_out"] is False
    assert waybill_world_normal(q_box_mid_sa)[2] == pytest.approx(math.cos(math.radians(25.0)), abs=1e-3)

    # 4. Waybill SIDE facing away from robot (sign_z_L > 0) -> side_zsep (Left on +Y_base half, B_wbR p=-75!)
    q_side_b = _quat_mul(_quat_from_axis_angle((0.0, 0.0, 1.0), robot_yaw), _quat_from_axis_angle((0.0, 1.0, 0.0), +math.pi / 2.0))
    it_side_b = ItemState(
        key="parcel_01", prim_path="/World/scene/parcels/parcel_01", category="flat",
        position=(-0.98, -0.36, 0.926), orientation=q_side_b,
        linear_speed=0.0, upright=False, zone_id="workbench", settled_s=1.0, size=size_flat,
    )
    b_sb = compute_workzone_parcel_bindings(item=it_side_b, wz=wz, robot_xy=robot_xy, robot_yaw=robot_yaw)
    assert b_sb["handoff_mode"] == "side_zsep"
    assert b_sb["left_grasp_pose"] == "claw_pinch"
    assert b_sb["needs_right_flip2"] is True
    q_base_sb = _quat_mul(_quat_from_axis_angle((0.0, 0.0, 1.0), -robot_yaw), q_side_b)
    dl_sb = _rot_vec(q_base_sb, tuple(b_sb["left_single_pick_offset"]))
    dr_sb = _rot_vec(q_base_sb, tuple(b_sb["right_catch_offset"]))
    assert dl_sb[1] > dr_sb[1], f"Left must grasp strictly LEFT (+Y_base) of Right: dl_y={dl_sb[1]} dr_y={dr_sb[1]}"
    q_box_mid_sb = _quat_mul(
        tuple(b_sb["left_midair_ori"]),
        _quat_conj(tuple(b_sb["left_single_pick_ee_in_parcel"])),
    )
    wn_mid_sb = waybill_world_normal(q_box_mid_sb)
    assert abs(wn_mid_sb[2]) < 1e-3
    assert wn_mid_sb[1] == pytest.approx(-1.0, abs=1e-3)

    # 5a. Waybill SIDE standing TALL on short end (k_up == k_long, sign_z_L > 0) -> side_tall_zsep!
    q_tall = _quat_mul(_quat_from_axis_angle((0.0, 0.0, 1.0), robot_yaw), _quat_from_axis_angle((1.0, 0.0, 0.0), -math.pi / 2.0))
    it_tall = ItemState(
        key="parcel_01", prim_path="/World/scene/parcels/parcel_01", category="flat",
        position=(-1.00, -0.35, 0.962), orientation=q_tall,
        linear_speed=0.0, upright=False, zone_id="workbench", settled_s=1.0, size=size_flat,
    )
    b_tall = compute_workzone_parcel_bindings(item=it_tall, wz=wz, robot_xy=robot_xy, robot_yaw=robot_yaw)
    assert b_tall["handoff_mode"] == "side_tall_zsep"
    assert b_tall["needs_right_flip2"] is True
    q_box_mid_tall = _quat_mul(
        tuple(b_tall["left_midair_ori"]),
        _quat_conj(tuple(b_tall["left_single_pick_ee_in_parcel"])),
    )
    wn_mid_tall = waybill_world_normal(q_box_mid_tall)
    assert abs(wn_mid_tall[2]) < 1e-3
    assert wn_mid_tall[1] == pytest.approx(-1.0, abs=1e-3)

    # 5b. Far-left tall standing box with waybill facing right (-Y_base) -> sign_z_L < 0 pulls left_tcp inward -> side_tall_flat_up!
    q_tall_r = _quat_mul(_quat_from_axis_angle((0.0, 0.0, 1.0), robot_yaw), _quat_from_axis_angle((1.0, 0.0, 0.0), +math.pi / 2.0))
    it_tall_r = ItemState(
        key="parcel_05", prim_path="/World/scene/parcels/parcel_05", category="flat",
        position=(-1.16, -0.25, 0.962), orientation=q_tall_r,
        linear_speed=0.0, upright=False, zone_id="workbench", settled_s=1.0, size=size_flat,
    )
    b_tall_r = compute_workzone_parcel_bindings(item=it_tall_r, wz=wz, robot_xy=robot_xy, robot_yaw=robot_yaw)
    assert b_tall_r["handoff_mode"] == "side_tall_flat_up"
    assert b_tall_r["needs_right_flip2"] is False
    q_box_mid_tr = _quat_mul(
        tuple(b_tall_r["left_midair_ori"]),
        _quat_conj(tuple(b_tall_r["left_single_pick_ee_in_parcel"])),
    )
    assert b_tall_r["needs_left_rotate_out"] is False
    assert waybill_world_normal(q_box_mid_tr)[2] == pytest.approx(math.cos(math.radians(25.0)), abs=1e-3)
