"""Unit tests for P0 offline preflight (OCS2 .info parser, report, state export) and P1 world_state."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from robot_action_composer.preflight.dry_run import Issue, PreflightConfig, SegmentResult, StageRecord
from robot_action_composer.preflight.info_file import info_diag, info_get, info_list, parse_info_text
from robot_action_composer.preflight.robot_model import OcsModelSettings
from robot_action_composer.preflight.runner import PreflightReport, default_report_path, write_segment_states
from robot_action_composer.task_runtime.world_state import (
    WORLD_STATE_SCHEMA_VERSION,
    apply_world_state,
    capture_world_state,
    collect_task_body_prims,
    load_world_state,
    save_world_state,
)


def test_parse_info_text_and_ocs_settings(tmp_path: Path) -> None:
    sample = """
    ; comment line
    model_information
    {
        manipulatorModelType 1
        baseFrame "base_footprint"
        eeFrame "left_tcp"
        eeFrame1 "right_tcp"
        bodyFrame "body_link4"
    }
    inputCost
    {
        R
        {
            base
            {
                wheelBasedMobileManipulator
                {
                    scaling 1e-1
                    (0,0) 0.8
                    (1,1) 0.5
                }
            }
            arm
            {
                scaling 1e-3
                (0,0) 5.0
                (4,4) 0.5
            }
        }
    }
    bodyRelative
    {
        activate true
        xLowerBound 0.00
        xUpperBound 0.25
    }
    joint67Coupling
    {
        activate true
        j6LimitDeg 58.0
        j7LimitDeg 78.0
        diagonalLimitDeg 110.5
        slope 1.025
        safetyMarginDeg 1.0
        left { j6Index 9 j7Index 10 }
        right { j6Index 16 j7Index 17 }
    }
    homeJointReference
    {
        activate true
        activateDefault true
    }
    selfCollision
    {
        collisionLinkPairs
        {
            [0] "body_link4, left_link3",
            [1] "body_link4, right_link7",
        }
    }
    """
    parsed = parse_info_text(sample)
    assert info_get(parsed, "model_information.baseFrame") == "base_footprint"
    assert info_diag(info_get(parsed, "inputCost.R.arm")) == {0: 5.0, 4: 0.5}
    assert len(info_list(info_get(parsed, "selfCollision.collisionLinkPairs"))) == 2

    info_path = tmp_path / "mobile_base_tcp.info"
    info_path.write_text(sample, encoding="utf-8")
    settings = OcsModelSettings.from_info(info_path)
    assert settings.mobile_base is True
    assert settings.base_weights == pytest.approx((0.08, 0.05))
    assert settings.joint_weights[0] == pytest.approx(0.005)
    assert settings.body_relative_bounds == (0.0, 0.25)
    assert settings.home_joint_reference_default is True
    assert settings.j67 is not None
    assert settings.j67["left"] == (9, 10)
    assert settings.self_collision_pairs == [("body_link4", "left_link3"), ("body_link4", "right_link7")]


def test_preflight_report_write_json_and_emit_states(tmp_path: Path) -> None:
    seg = SegmentResult(
        task="rotate_blade",
        scene="angle180",
        records=[
            StageRecord(
                task="rotate_blade",
                scene="angle180",
                block="rotate_90",
                skill="single_arm.move_relative",
                stage="TaskQ-MoveRelative",
                base=[0.06, -0.60, -1.5708],
                modes={"fsm": "OCS2", "base_locked": False},
                ik_pos_err_mm=0.2,
                j67_margin_deg=42.0,
                joint_margin_deg=18.0,
                body_x=0.11,
                base_shift_m=-0.12,
                min_clearance={"object:blade": 0.08},
                worst="INFO",
            )
        ],
        issues=[Issue("WARN", "WRIST_J67_LIMIT", "margin 2.5deg", "rotate_blade", "angle180", "rotate_90", "s1", 2.5)],
        start_state={
            "bodies": [{"prim": "/World/blade", "position": [0.1, -1.2, 0.85], "orientation": [0.0, 0.0, 0.0, 1.0]}],
            "robot_base": [0.06, -0.60, -1.5708],
        },
    )
    report = PreflightReport(
        robot="fiveages_w2",
        task_key="transfer_and_rotate_blade",
        scene="default",
        env_scene=str(tmp_path / "env/env1.usda"),
        planning_urdf="/tmp/fake.urdf",
        ocs2_info="/tmp/fake.info",
        segments=[seg],
        elapsed_s=1.2,
    )
    assert report.status == "WARN"
    out_json = default_report_path(tmp_path, report.task_key, report.scene)
    report.write_json(out_json)
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["status"] == "WARN"
    assert data["segments"][0]["status"] == "WARN"

    state_files = write_segment_states(report, tmp_path)
    assert len(state_files) == 1
    loaded = load_world_state(state_files[0])
    assert loaded["schema_version"] == WORLD_STATE_SCHEMA_VERSION
    assert loaded["bodies"][0]["prim"] == "/World/blade"


def test_preflight_config_from_mapping_rejects_unknown() -> None:
    cfg = PreflightConfig.from_mapping({"fast": True, "planning_urdf": "/ignored.urdf", "j67_warn_deg": 5.0})
    assert cfg.fast is True
    assert cfg.j67_warn_deg == 5.0
    with pytest.raises(ValueError, match="unknown preflight option"):
        PreflightConfig.from_mapping({"not_a_real_field": 123})


class _FakeSimBackend:
    def __init__(self) -> None:
        self.poses: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = {
            "/World/blade": ((0.05, -1.20, 0.86), (0.0, 0.0, 0.0, 1.0)),
            "/World/base": ((0.06, -0.60, 0.0), (0.0, 0.0, -math.sin(math.pi / 4), math.cos(math.pi / 4))),
        }
        self.applied_calls: list[list[dict[str, Any]]] = []

    def get_entity_pose_world(self, entity: str) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        return self.poses[entity]

    def set_body_poses_world(
        self,
        bodies: list[dict[str, Any]],
        *,
        zero_velocity: bool = True,
        settle_seconds: float = 0.1,
    ) -> dict[str, Any]:
        del zero_velocity, settle_seconds
        self.applied_calls.append(list(bodies))
        for b in bodies:
            self.poses[b["prim"]] = (tuple(b["position"]), tuple(b["orientation"]))
        return {"ok": True, "updated": len(bodies)}


def test_world_state_capture_save_load_and_perturbed_restore(tmp_path: Path) -> None:
    sim = _FakeSimBackend()
    prims = collect_task_body_prims(
        objects={
            "bg_cube": {"object_prim_path": "/World/table"},
            "wind_turbo_blade": {"object_prim_path": "/World/blade"},
        },
        active_object="wind_turbo_blade",
    )
    assert prims == ["/World/blade", "/World/table"]

    snap = capture_world_state(
        sim,
        body_prims=["/World/blade"],
        base_prim="/World/base",
        task_key="rotate_blade",
        scene="angle180",
    )
    assert snap["robot_base"][2] == pytest.approx(-math.pi / 2, abs=1e-3)
    saved = save_world_state(tmp_path / "state.json", snap)
    loaded = load_world_state(saved)

    res1 = apply_world_state(sim, loaded, perturb_xy_m=0.015, perturb_yaw_deg=4.0, perturb_seed=42, settle_seconds=0.0)
    res2 = apply_world_state(sim, loaded, perturb_xy_m=0.015, perturb_yaw_deg=4.0, perturb_seed=42, settle_seconds=0.0)
    assert res1["ok"] is True
    assert res1["updated"] == 1
    assert res1["perturbations"] == res2["perturbations"]
    pert = res1["perturbations"][0]
    assert abs(pert["dx_m"]) <= 0.015
    assert abs(pert["dy_m"]) <= 0.015
    assert abs(pert["dyaw_deg"]) <= 4.0
    assert (pert["dx_m"], pert["dy_m"], pert["dyaw_deg"]) != (0.0, 0.0, 0.0)


def test_preflight_dry_run_honors_run_on_segment_context() -> None:
    from types import SimpleNamespace
    import numpy as np

    from robot_action_composer.preflight.dry_run import DryRun
    from robot_action_composer.task_runtime.context import SegmentContext
    from robot_action_composer.task_runtime.types import block_spec_from_mapping

    model = SimpleNamespace(
        nq=1,
        lower=np.zeros(1),
        upper=np.ones(1),
        settings=OcsModelSettings(),
        ee_pose_world=lambda _q, _base, _side: (np.zeros(3), np.eye(3)),
    )
    world = SimpleNamespace(
        bodies={},
        grippers={},
        ee_tip={},
        chassis_box=None,
        robot_pose_fn=None,
        T0=lambda _path: np.eye(4),
        snapshot=lambda: {},
    )
    robot_cfg = SimpleNamespace(
        base_link_entity_path="/World/base",
        gripper_control_mode="target_command",
        arm_controller="",
        body_controller="",
        head_controller="",
    )
    dry = DryRun(world=world, model=model, robot_cfg=robot_cfg, cfg=PreflightConfig(fast=True))
    runtime = SimpleNamespace(
        single_arm=SimpleNamespace(
            common=SimpleNamespace(arm="left", gripper_open=1.0, gripper_closed=0.0)
        ),
        carry=None,
        place=None,
        handover=None,
        drawer=None,
        objects={},
        active_object=None,
        base_link_entity_path="/World/base",
        frame_id="world",
        nav_goal_profile=None,
    )
    queue = [
        block_spec_from_mapping({"skill": "robot.fsm_command", "id": "only_first", "params": {"state": "HOLD"}, "run_on": "first"}),
        block_spec_from_mapping({"skill": "robot.fsm_command", "id": "first_of_task", "params": {"state": "HOLD"}, "run_on": "first_of_task"}),
        block_spec_from_mapping({"skill": "robot.fsm_command", "id": "always_run", "params": {"state": "OCS2"}}),
    ]

    seg0 = dry.run_segment(
        task_entry={"task_key": "rotate_blade"},
        scene="default",
        runtime=runtime,
        merged_queue=queue,
        segment=SegmentContext(index=0, total=3, same_task_as_prev=False, same_task_as_next=False, mode="chain"),
    )
    seg1 = dry.run_segment(
        task_entry={"task_key": "rotate_blade"},
        scene="angle180",
        runtime=runtime,
        merged_queue=queue,
        segment=SegmentContext(index=1, total=3, same_task_as_prev=False, same_task_as_next=True, mode="chain"),
    )
    seg2 = dry.run_segment(
        task_entry={"task_key": "rotate_blade"},
        scene="angle270",
        runtime=runtime,
        merged_queue=queue,
        segment=SegmentContext(index=2, total=3, same_task_as_prev=True, same_task_as_next=False, mode="chain"),
    )
    assert [r.block for r in seg0.records] == ["only_first", "first_of_task", "always_run"]
    assert [r.block for r in seg1.records] == ["first_of_task", "always_run"]
    assert [r.block for r in seg2.records] == ["always_run"]


def test_world_state_load_from_report_json_and_filter_active(tmp_path: Path) -> None:
    report = {
        "task_key": "rotate_blade",
        "scene": "default",
        "status": "PASS",
        "world_state_start": {
            "schema_version": WORLD_STATE_SCHEMA_VERSION,
            "source": "live",
            "bodies": [{"prim": "/World/blade", "position": [0.1, -1.0, 0.9], "orientation": [0, 0, 0, 1]}],
        },
        "world_state_end": {
            "schema_version": WORLD_STATE_SCHEMA_VERSION,
            "source": "live",
            "bodies": [
                {"prim": "/World/blade", "position": [0.28, -1.20, 0.75], "orientation": [0, 0, 0, 1]},
                {"prim": "/World/table", "position": [0.06, -1.56, 0.70], "orientation": [0, 0, 0, 1]},
            ],
        },
    }
    rp = tmp_path / "report.json"
    rp.write_text(json.dumps(report), encoding="utf-8")

    st_end = load_world_state(rp)
    assert st_end["bodies"][0]["position"] == [0.28, -1.20, 0.75]
    assert st_end["source"] == "live"

    st_start = load_world_state(rp, state_field="start")
    assert st_start["bodies"][0]["position"] == [0.1, -1.0, 0.9]

    # Verify runner restores ONLY active movable prim when loading a live snapshot containing static table
    from types import SimpleNamespace
    from robot_action_composer.sim_backend.base import use_sim_backend
    from robot_action_composer.task_runtime.runner import _apply_restore_state_if_needed

    sim = _FakeSimBackend()
    runtime = SimpleNamespace(
        active_object="blade",
        objects={
            "blade": {"object_prim_path": "/World/blade"},
            "table": {"object_prim_path": "/World/table"},
        },
    )
    with use_sim_backend(sim):
        res = _apply_restore_state_if_needed(st_end, runtime=runtime, perturb_xy_m=0.01, perturb_seed=7)
    assert res is not None
    assert res["updated"] == 1
    assert [b["prim"] for b in res["bodies"]] == ["/World/blade"]


def test_p2_verify_summarize_aggregate_and_dry_run(tmp_path: Path) -> None:
    from robot_action_composer.cli.verify_main import (
        VERIFY_SCHEMA_VERSION,
        aggregate_verify_trials,
        main as verify_main,
        summarize_trial,
    )

    rep_pass = {
        "task_key": "rotate_blade",
        "scene": "angle180",
        "status": "PASS",
        "checks": [
            {"phase": "rotate_blade_90", "status": "PASS", "metrics": {"in_hand_slip_pos_m": 0.004, "in_hand_slip_ori_deg": 0.5}},
        ],
        "block_telemetry": [
            {
                "block": "place_on_cube",
                "skill": "dual_arm.place",
                "min_j67_margin_deg": 6.2,
                "saturated_joints": [],
                "base_travel_xy_m": 0.002,
                "body_x_min_m": -0.02,
                "body_x_max_m": 0.14,
                "body_x_span_m": 0.16,
                "body_back_lean_ever": False,
            },
        ],
    }
    rep_fail = {
        "task_key": "rotate_blade",
        "scene": "angle180",
        "status": "FAIL",
        "primary_failure_code": "ROTATION_GRIP_LOST",
        "checks": [
            {
                "phase": "rotate_blade_90",
                "status": "FAIL",
                "failure_code": "ROTATION_GRIP_LOST",
                "summary": "[left] grip lost",
                "metrics": {"in_hand_slip_pos_m": 0.021, "in_hand_slip_ori_deg": 2.6},
            },
        ],
        "block_telemetry": [
            {
                "block": "rotate_90",
                "skill": "single_arm.move_relative",
                "min_j67_margin_deg": 4.1,
                "saturated_joints": ["left_joint6"],
                "base_travel_xy_m": 0.001,
                "body_x_min_m": -0.12,
                "body_x_max_m": 0.10,
                "body_x_span_m": 0.22,
                "body_back_lean_ever": True,
            },
        ],
    }

    t1 = summarize_trial(trial_index=1, seed=0, returncode=0, duration_s=12.4, reports=[rep_pass])
    t2 = summarize_trial(trial_index=2, seed=1, returncode=1, duration_s=10.8, reports=[rep_fail])
    assert t1["status"] == "PASS"
    assert t2["status"] == "FAIL"
    assert t2["body_back_lean_blocks"] == ["rotate_blade[angle180].rotate_90"]

    agg = aggregate_verify_trials([t1, t2], task_key="rotate_blade", scene="angle180", min_pass_rate=1.0)
    assert agg["schema_version"] == VERIFY_SCHEMA_VERSION
    assert agg["status"] == "FAIL"
    assert agg["trials_passed"] == 1
    assert agg["pass_rate"] == pytest.approx(0.5)
    assert agg["metrics_summary"]["max_slip_pos_mm"] == pytest.approx(21.0)
    assert agg["metrics_summary"]["min_j67_margin_deg"] == pytest.approx(4.1)
    assert agg["metrics_summary"]["min_body_x_m"] == pytest.approx(-0.12)
    assert agg["metrics_summary"]["saturated_joints_seen"] == ["left_joint6"]
    assert agg["failure_counts"] == {"rotate_blade[angle180].rotate_blade_90:ROTATION_GRIP_LOST": 1}

    # Dry-run CLI test with report.json as restore-state
    rp = tmp_path / "prev_report.json"
    rp.write_text(
        json.dumps({"world_state_end": {"bodies": [{"prim": "/World/blade", "position": [0, 0, 1], "orientation": [0, 0, 0, 1]}]}}),
        encoding="utf-8",
    )
    rc = verify_main([
        "--workspace", str(tmp_path),
        "--task-key", "rotate_blade",
        "--scene", "angle180",
        "--trials", "2",
        "--restore-state", str(rp),
        "--perturb-xy", "0.01",
        "--perturb-yaw", "3.0",
        "--dry-run-cmd",
    ])
    assert rc == 0


def test_probe_sample_body_pose_transforms_world_to_base_footprint() -> None:
    from types import SimpleNamespace
    from robot_action_composer.task_runtime.stream.probes import DeterministicProbeCollector

    def _pose(x: float, y: float, z: float) -> SimpleNamespace:
        return SimpleNamespace(
            position=SimpleNamespace(x=x, y=y, z=z),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        )

    # Case 1: world frame transformed cleanly to base_footprint
    iface_tf = SimpleNamespace(
        body_current_pose_frame_id="world",
        get_body_current_pose=lambda: _pose(-0.45, -0.60, 0.95),
        transform_pose=lambda pose, src, dst, timeout=0.05: _pose(0.12, 0.0, 0.95)
        if (src == "world" and dst == "base_footprint")
        else None,
    )
    probe_tf = DeterministicProbeCollector(interface=iface_tf)
    bp = probe_tf._sample_body_pose()
    assert bp is not None
    assert bp["frame_id"] == "base_footprint"
    assert bp["x_m"] == pytest.approx(0.12)

    # Case 2: world frame without TF must not misreport world X as torso back-lean
    iface_no_tf = SimpleNamespace(
        body_current_pose_frame_id="world",
        get_body_current_pose=lambda: _pose(-0.45, -0.60, 0.95),
        transform_pose=lambda pose, src, dst, timeout=0.05: None,
    )
    assert DeterministicProbeCollector(interface=iface_no_tf)._sample_body_pose() is None

    # Case 3: base_footprint frame used directly
    iface_base = SimpleNamespace(
        body_current_pose_frame_id="base_footprint",
        get_body_current_pose=lambda: _pose(-0.08, 0.0, 0.92),
    )
    bp_base = DeterministicProbeCollector(interface=iface_base)._sample_body_pose()
    assert bp_base is not None
    assert bp_base["x_m"] == pytest.approx(-0.08)


def test_mesh_surface_obstacle_hollow_bin_clearance_and_support() -> None:
    import numpy as np
    from robot_action_composer.preflight.usd_world import MeshSurfaceObstacle

    # Open-top U-shaped hopper: floor at z=0.80, back wall at y=0.0 up to z=1.40
    xs = np.linspace(-0.20, 0.20, 21)
    ys = np.linspace(0.0, 0.40, 21)
    zs = np.linspace(0.80, 1.40, 31)
    gx, gy = np.meshgrid(xs, ys)
    floor = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.80)])
    wx, wz = np.meshgrid(xs, zs)
    back_wall = np.column_stack([wx.ravel(), np.zeros(wx.size), wz.ravel()])
    obs = MeshSurfaceObstacle("/World/hopper/Mesh_12", np.vstack([floor, back_wall]), thickness=0.005)

    # Point floating inside the open top (well above floor, clear of back wall) must be positive
    inside_open = np.array([[0.0, 0.25, 1.20]])
    assert float(obs.signed_distance(inside_open)[0]) > 0.20

    # Point touching the back wall must be negative
    hitting_wall = np.array([[0.0, 0.002, 1.20]])
    assert float(obs.signed_distance(hitting_wall)[0]) < 0.0

    # Support surface under a point above the hopper floor must report z=0.80
    sup = obs.support_z_under(np.array([[0.0, 0.20, 1.00]]), z_tol=0.01)
    assert sup[0] == pytest.approx(0.80, abs=1e-3)
