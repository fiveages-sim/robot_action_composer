"""Unit tests for DeterministicProbeCollector and 3-way Stream Judge attribution."""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import SimpleNamespace
from typing import Any

import pytest

from robot_action_composer.task_runtime.pallet_grid import PalletFrame
from robot_action_composer.task_runtime.stream import (
    JUDGE_SCHEMA_VERSION,
    DeterministicProbeCollector,
    ItemState,
    JudgeAbortError,
    JudgePolicySpec,
    PalletGeometry,
    PalletOccupancy,
    PalletZoneSpec,
    ProbeThresholds,
    RunJudgeReport,
    StreamJob,
    StreamJobJudge,
    WorldSnapshot,
    classify_failure,
    parse_urdf_joint_limits,
)

_SAMPLE_URDF = """<?xml version="1.0"?>
<robot name="test_robot">
  <link name="base_link"/>
  <joint name="waist_pitch" type="revolute">
    <parent link="base_link"/><child link="torso"/>
    <limit lower="-0.5" upper="0.8" effort="80.0" velocity="2.0"/>
  </joint>
  <joint name="waist_lift" type="prismatic">
    <parent link="torso"/><child link="chest"/>
    <limit lower="0.0" upper="0.4" effort="200.0" velocity="0.5"/>
  </joint>
  <joint name="right_elbow" type="revolute">
    <parent link="r1"/><child link="r2"/>
    <limit lower="-2.0" upper="0.1" effort="40.0" velocity="2.0"/>
  </joint>
  <joint name="left_gripper_joint" type="prismatic">
    <parent link="l_palm"/><child link="l_pad"/>
    <limit lower="0.0" upper="0.038" effort="20.0" velocity="0.2"/>
  </joint>
  <joint name="right_gripper_joint" type="prismatic">
    <parent link="r_palm"/><child link="r_pad"/>
    <limit lower="0.0" upper="0.038" effort="20.0" velocity="0.2"/>
  </joint>
  <joint name="left_wheel_joint" type="continuous">
    <parent link="base_link"/><child link="lw"/>
  </joint>
</robot>
"""


def _make_pose(x: float, y: float, z: float, qx: float = 0.0, qy: float = 0.0, qz: float = 0.0, qw: float = 1.0) -> Any:
    return SimpleNamespace(
        position=SimpleNamespace(x=x, y=y, z=z),
        orientation=SimpleNamespace(x=qx, y=qy, z=qz, w=qw),
    )


class _ProbeArmHandler:
    def __init__(self, cur: Any, tgt: Any) -> None:
        self._cur = cur
        self._tgt = tgt

    def get_pose(self) -> Any:
        return self._cur

    def get_target_pose(self) -> Any:
        return self._tgt


class _ProbeGripperHandler:
    def __init__(self, *, target_position: float, is_open: bool, lo: float = 0.0, hi: float = 0.038) -> None:
        self.target_position = target_position
        self.is_open = is_open
        self.config = SimpleNamespace(gripper_min_position=lo, gripper_max_position=hi)
        self.position_history = [target_position]


class _ProbeInterface:
    def __init__(self) -> None:
        self.latest_robot_description = _SAMPLE_URDF
        self._current_fsm_state = 3  # OCS2
        self.wbc_state = SimpleNamespace(
            base_state=0,  # BASE_LOCKED
            body_state=1,
            bimanual_state=1,
            left_arm_state=1,
            right_arm_state=1,
        )
        self.left_arm_handler = _ProbeArmHandler(_make_pose(0.4, 0.2, 0.5), _make_pose(0.4, 0.2, 0.5))
        self.right_arm_handler = _ProbeArmHandler(_make_pose(0.4, -0.2, 0.5), _make_pose(0.4, -0.2, 0.5))
        self.left_gripper_handler = _ProbeGripperHandler(target_position=0.038, is_open=True)
        self.right_gripper_handler = _ProbeGripperHandler(target_position=0.038, is_open=True)
        self.latest_joint_state: dict[str, Any] = {
            "names": ["waist_pitch", "waist_lift", "right_elbow", "left_gripper_joint", "right_gripper_joint"],
            "positions": [0.0, 0.2, -0.8, 0.038, 0.038],
            "velocities": [0.0, 0.0, 0.0, 0.0, 0.0],
            "efforts": [1.0, 5.0, 1.0, 0.5, 0.5],
        }

    def get_fsm_state(self) -> int:
        return self._current_fsm_state


class _ProbeSimBackend:
    def __init__(self) -> None:
        self.contact_result: dict[str, Any] = {
            "available": True,
            "target_link": "/World/crates/crate_a",
            "in_contact": False,
            "contacting_links": [],
            "contacting_geoms": [],
            "matched_links": [],
            "num_world_contacts": 0,
            "target_net_contact_force_n": [0.0, 0.0, 0.0],
            "target_net_contact_force_norm_n": 0.0,
        }
        self.velocities: dict[str, dict[str, Any]] = {
            "/World/crates/crate_a": {"linear_velocity": [0.0, 0.0, 0.0], "linear_speed": 0.0},
            "/World/robot/left_gripper_pad": {"linear_velocity": [0.0, 0.0, 0.0], "linear_speed": 0.0},
        }
        self.poses: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float], float]] = {
            "/World/crates/crate_a": ((0.0, 2.867, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0),
            "/World/crates/crate_b": ((-0.3, 0.2, 0.38), (0.0, 0.0, 0.0, 1.0), 0.0),
        }

    def query_contacts(
        self,
        target_prim: str,
        *,
        other_prims: Any = None,
        other_substrings: Any = None,
        timeout: float = 4.0,
    ) -> dict[str, Any]:
        del target_prim, other_prims, other_substrings, timeout
        return dict(self.contact_result)

    def get_body_velocities(
        self,
        entities: Any = None,
        *,
        substrings: Any = None,
        timeout: float = 4.0,
    ) -> dict[str, dict[str, Any]]:
        del timeout
        out: dict[str, dict[str, Any]] = {}
        if entities:
            for e in entities:
                if e in self.velocities:
                    out[e] = dict(self.velocities[e])
        if substrings:
            toks = [str(s).lower() for s in substrings]
            for k, v in self.velocities.items():
                if any(t in k.lower() for t in toks):
                    out[k] = dict(v)
        return out

    def get_entity_poses_world(self, entities: Any = None, **_kw: Any) -> dict[str, Any]:
        if entities is None:
            return dict(self.poses)
        return {e: self.poses[e] for e in entities if e in self.poses}


@dataclass
class _StubObserver:
    sim: _ProbeSimBackend
    snap: WorldSnapshot

    def _sim(self) -> _ProbeSimBackend:
        return self.sim

    def observe(self) -> WorldSnapshot:
        return self.snap


def _make_job_context(sim: _ProbeSimBackend) -> tuple[StreamJob, _StubObserver, WorldSnapshot]:
    src_zone = PalletZoneSpec(zone_id="pallet", object_key="pallet", role="source", layout=(2, 2))
    sink_zone = PalletZoneSpec(zone_id="pallet_01", object_key="pallet_01", role="sink", layout=(2, 2))
    src_frame = PalletFrame(center=(0.0, 0.0), x_axis=(1.0, 0.0), y_axis=(0.0, 1.0), half_x=0.6, half_y=0.4)
    sink_frame = PalletFrame(center=(0.0, 2.867), x_axis=(1.0, 0.0), y_axis=(0.0, 1.0), half_x=0.6, half_y=0.4)

    item_a = ItemState(
        key="crate_a",
        prim_path="/World/crates/crate_a",
        category="crate",
        position=(0.3, 0.2, 0.38),
        orientation=(0.0, 0.0, 0.0, 1.0),
        linear_speed=0.0,
        upright=True,
        zone_id="pallet",
        slot=(1, 1),
        layer=0,
    )
    item_b = ItemState(
        key="crate_b",
        prim_path="/World/crates/crate_b",
        category="crate",
        position=(-0.3, 0.2, 0.38),
        orientation=(0.0, 0.0, 0.0, 1.0),
        linear_speed=0.0,
        upright=True,
        zone_id="pallet",
        slot=(0, 1),
        layer=0,
    )
    src_occ = PalletOccupancy(
        geometry=PalletGeometry(zone=src_zone, prim_path="/World/pallet", frame=src_frame, top_z=0.15),
        stacks={(1, 1): [item_a], (0, 1): [item_b]},
        robot_distance_m=1.2,
    )
    sink_occ = PalletOccupancy(
        geometry=PalletGeometry(zone=sink_zone, prim_path="/World/pallet_01", frame=sink_frame, top_z=0.15),
        stacks={},
        robot_distance_m=1.2,
    )
    snap = WorldSnapshot(
        robot_xy=(-1.8, 1.4),
        robot_yaw=0.0,
        items={"crate_a": item_a, "crate_b": item_b},
        pallets={"pallet": src_occ, "pallet_01": sink_occ},
    )
    job = StreamJob(
        job_index=1,
        item=item_a,
        source_zone=src_zone,
        sink_zone=sink_zone,
        pick_slot=(1, 1),
        pick_layer=0,
        place_slot=(1, 0),
        place_layer=0,
        bindings={"can_bimanual_pick": True, "place_slide_in_arm": None},
    )
    return job, _StubObserver(sim=sim, snap=snap), snap


def test_parse_urdf_joint_limits() -> None:
    limits = parse_urdf_joint_limits(_SAMPLE_URDF)
    assert "waist_pitch" in limits
    assert limits["waist_pitch"]["type"] == "revolute"
    assert limits["waist_pitch"]["lower"] == pytest.approx(-0.5)
    assert limits["waist_pitch"]["upper"] == pytest.approx(0.8)
    assert limits["waist_pitch"]["effort"] == pytest.approx(80.0)
    assert limits["waist_lift"]["type"] == "prismatic"
    assert limits["waist_lift"]["upper"] == pytest.approx(0.4)
    assert "left_wheel_joint" not in limits

    assert parse_urdf_joint_limits("") == {}
    assert parse_urdf_joint_limits("<not-xml") == {}


def test_probe_collector_ee_saturation_gripper_interlock_and_drag(capsys: pytest.CaptureFixture[str]) -> None:
    iface = _ProbeInterface()
    sim = _ProbeSimBackend()
    probe = DeterministicProbeCollector(iface, sim, thresholds=ProbeThresholds())

    # 1. Right EE 9.2cm behind target + waist_pitch/waist_lift/right_elbow saturated + gripper 3-way interlock
    s90 = math.sin(math.pi / 4.0)
    c90 = math.cos(math.pi / 4.0)
    iface.right_arm_handler = _ProbeArmHandler(
        _make_pose(0.4, -0.2, 0.5, 0.0, 0.0, 0.0, 1.0),
        _make_pose(0.492, -0.2, 0.5, 0.0, 0.0, s90, c90),
    )
    iface.latest_joint_state["positions"] = [0.785, 0.399, 0.085, 0.038, 0.004]
    iface.latest_joint_state["velocities"] = [0.0, 0.0, 0.0, 0.0, 0.0]
    iface.latest_joint_state["efforts"] = [1.0, 5.0, 1.0, 0.5, 18.0]  # right gripper 18/20 = 0.90 >= 0.80

    sim.contact_result.update(
        {
            "in_contact": True,
            "contacting_links": ["/World/robot/left_gripper_pad"],
            "matched_links": ["/World/robot/left_gripper_pad"],
        }
    )
    sim.velocities["/World/crates/crate_a"] = {"linear_velocity": [-0.08, 0.0, 0.0], "linear_speed": 0.08}
    sim.velocities["/World/robot/left_gripper_pad"] = {"linear_velocity": [-0.09, 0.0, 0.0], "linear_speed": 0.09}

    ev = probe.sample(target_prim="/World/crates/crate_a", step_context="place")
    captured = capsys.readouterr()
    assert captured.out == ""  # Silent: must never call verbose check_pose_arrival

    assert ev["ee_pos_error_m"] == pytest.approx(0.092, abs=1e-4)
    assert ev["ee_orient_error_rad"] == pytest.approx(math.pi / 2.0, abs=1e-3)
    assert set(ev["saturated_joints"]) == {"waist_pitch", "waist_lift", "right_elbow"}
    assert ev["grippers"]["right"]["stalled_interlock"] is True
    assert ev["grippers"]["right"]["kinematic_stalled"] is True
    assert ev["grippers"]["left"]["stalled_interlock"] is False
    assert ev["gripper_stalled_interlock"] is True
    assert ev["gripper_contact_active"] is True
    assert ev["velocity_coupled_drag"] is True

    # 2. Opposite-direction velocity must NOT be flagged as coupled drag
    sim.velocities["/World/crates/crate_a"] = {"linear_velocity": [0.08, 0.0, 0.0], "linear_speed": 0.08}
    ev_opp = probe.sample(target_prim="/World/crates/crate_a")
    assert ev_opp["velocity_coupled_drag"] is False


def test_classify_failure_three_way_attribution() -> None:
    cfg = JudgePolicySpec()

    # Way 1: AGENT_LOGIC_ERROR (uncommanded open / logic error -> retry or replan)
    cat1, route1, fb1 = classify_failure(
        phase="stage:PlaceRel-3-SpreadOpen",
        failure_code="GRIPPER_NOT_OPEN_BEFORE_SPREAD",
        evidence={
            "grippers": {"right": {"cmd_open_fraction": 0.0, "is_open_cmd": False, "stalled_interlock": False}},
            "gripper_contact_active": False,
            "velocity_coupled_drag": False,
        },
        metrics={},
        default_advice="补发松爪指令后再外张",
        cfg=cfg,
    )
    assert cat1 == "AGENT_LOGIC_ERROR"
    assert route1 == "RETRY_OR_REPLAN"
    assert "补发松爪" in fb1

    # Way 2: WBC_OPT_CONFLICT (saturated joints + 9.2cm EE tracking error -> adjust nav or waist)
    cat2, route2, fb2 = classify_failure(
        phase="place",
        failure_code="WBC_TRACKING_CONFLICT",
        evidence={
            "ee_pos_error_m": 0.092,
            "saturated_joints": ["waist_pitch", "right_elbow"],
            "fsm_in_hold": False,
            "wbc_state": {"base_state": 0},
        },
        metrics={"left_ok": True, "right_ok": False},
        default_advice=None,
        cfg=cfg,
    )
    assert cat2 == "WBC_OPT_CONFLICT"
    assert route2 == "ADJUST_NAV_OR_WAIST"
    assert "9.2cm" in fb2
    assert "waist_pitch" in fb2
    assert "nav" in fb2

    # Way 3: SIM_PHYSICS_ARTIFACT (gripper open-commanded, 3-way interlock + contact + drag -> short-circuit blacklist)
    cat3, route3, fb3 = classify_failure(
        phase="retract",
        failure_code="GRIPPER_STICKING_ARTIFACT",
        evidence={
            "grippers": {"left": {"cmd_open_fraction": 1.0, "is_open_cmd": True, "stalled_interlock": True}},
            "gripper_contact_active": True,
            "velocity_coupled_drag": True,
        },
        metrics={},
        default_advice=None,
        cfg=cfg,
    )
    assert cat3 == "SIM_PHYSICS_ARTIFACT"
    assert route3 == "ABORT_EPISODE_BLACKLIST_DR"
    assert "丢弃" in fb3 or "短路" in fb3


def test_stream_judge_short_circuits_sim_artifact_and_aggregates_report() -> None:
    sim = _ProbeSimBackend()
    iface = _ProbeInterface()
    job, obs, snap = _make_job_context(sim)

    judge = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=snap,
        observer=obs,
        config=JudgePolicySpec(fail_fast_on_phase_fail=False, short_circuit_sim_artifact=True),
        item_height_m=0.23,
        interface=iface,
    )

    # Normal ReleaseOpen then retract with gripper physically stuck & dragging crate
    sim.poses["/World/crates/crate_a"] = ((0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    judge.on_block_end("place_on_pallet_01")

    iface.left_gripper_handler = _ProbeGripperHandler(target_position=0.038, is_open=True)
    iface.latest_joint_state["positions"] = [0.0, 0.2, -0.8, 0.002, 0.038]
    iface.latest_joint_state["efforts"] = [1.0, 5.0, 1.0, 19.0, 0.2]
    sim.contact_result.update(
        {
            "in_contact": True,
            "contacting_links": ["/World/robot/left_gripper_pad"],
            "matched_links": ["/World/robot/left_gripper_pad"],
        }
    )
    sim.velocities["/World/crates/crate_a"] = {"linear_velocity": [-0.1, 0.0, 0.0], "linear_speed": 0.1}
    sim.velocities["/World/robot/left_gripper_pad"] = {"linear_velocity": [-0.1, 0.0, 0.0], "linear_speed": 0.1}
    sim.poses["/World/crates/crate_a"] = ((0.2, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.1)

    with pytest.raises(JudgeAbortError) as exc_info:
        judge.on_block_end("retract_after_place")

    assert exc_info.value.failure_category == "SIM_PHYSICS_ARTIFACT"
    assert exc_info.value.failure_code == "GRIPPER_STICKING_ARTIFACT"
    assert exc_info.value.route_action == "ABORT_EPISODE_BLACKLIST_DR"

    job_rep = judge.finalize(snap, execution_ok=False, execution_reason=str(exc_info.value))
    assert job_rep.primary_failure_category == "SIM_PHYSICS_ARTIFACT"
    assert job_rep.recommended_route == "ABORT_EPISODE_BLACKLIST_DR"
    assert len(job_rep.step_feedback) >= 3

    run_rep = RunJudgeReport.from_jobs([job_rep])
    assert run_rep.schema_version == JUDGE_SCHEMA_VERSION
    assert run_rep.failure_counts_by_category["SIM_PHYSICS_ARTIFACT"] == 1
    assert len(run_rep.sim_artifact_events) == 1
    assert run_rep.sim_artifact_events[0]["failure_code"] == "GRIPPER_STICKING_ARTIFACT"


def test_stream_judge_routes_wbc_opt_conflict_and_agent_logic() -> None:
    sim = _ProbeSimBackend()
    iface = _ProbeInterface()
    job, obs, snap = _make_job_context(sim)

    judge = StreamJobJudge(
        job_idx=2,
        job=job,
        initial_snapshot=snap,
        observer=obs,
        config=JudgePolicySpec(fail_fast_on_phase_fail=False),
        item_height_m=0.23,
        interface=iface,
    )

    # 1. Stage arrival failed with saturated joints & 9.2cm EE tracking error -> WBC_OPT_CONFLICT
    iface.right_arm_handler = _ProbeArmHandler(
        _make_pose(0.4, -0.2, 0.5),
        _make_pose(0.492, -0.2, 0.5),
    )
    iface.latest_joint_state["positions"] = [0.785, 0.2, 0.085, 0.038, 0.038]
    judge.on_stage_end("PlaceRel-3-SpreadOpen", {"ok": True}, {"ok": False})

    # 2. Unexpected FSM_HOLD during pick -> WBC_TRACKING_CONFLICT
    iface._current_fsm_state = 2
    judge.on_block_end("coupled_hands_lift")

    rep = judge.finalize(snap, execution_ok=False, execution_reason="wbc_conflict")
    assert rep.primary_failure_category == "WBC_OPT_CONFLICT"
    assert rep.recommended_route == "ADJUST_NAV_OR_WAIST"
    wbc_checks = [c for c in rep.checks if c.failure_category == "WBC_OPT_CONFLICT"]
    assert len(wbc_checks) >= 2
