"""Unit tests for the Stream Judge evaluation framework."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import pytest

from robot_action_composer.sim_backend.base import QuatXyzw, Vec3
from robot_action_composer.task_runtime.pallet_grid import PalletFrame
from robot_action_composer.task_runtime.stream import (
    ItemState,
    JudgeAbortError,
    JudgePolicySpec,
    PalletGeometry,
    PalletOccupancy,
    PalletZoneSpec,
    StreamJob,
    StreamJobJudge,
    WorldFlowController,
    WorldSnapshot,
    WorldStateObserver,
    format_job_report,
    parse_stream_config,
    run_stream_task,
)


@dataclass
class _FakeArmPose:
    position: Any


class _FakeArmHandler:
    def __init__(self, z: float = 0.45) -> None:
        self.z = z

    def get_pose(self) -> _FakeArmPose:
        return _FakeArmPose(position=SimpleNamespace(x=0.0, y=0.0, z=self.z))


class _FakeGripperHandler:
    def __init__(self, lo: float = 0.0, hi: float = 0.0365, last: float = 0.0) -> None:
        self.config = SimpleNamespace(gripper_min_position=lo, gripper_max_position=hi)
        self.position_history = [last]


class _FakeInterface:
    def __init__(self) -> None:
        self.latest_joint_state: dict[str, Any] = {
            "names": ["left_gripper_joint", "right_gripper_joint"],
            "positions": [0.0, 0.0],
        }
        self.left_gripper_handler = _FakeGripperHandler(0.0, 0.0365, 0.0)
        self.right_gripper_handler = _FakeGripperHandler(0.0, 0.0365, 0.0)
        self.left_arm_handler = _FakeArmHandler(0.45)
        self.right_arm_handler = _FakeArmHandler(0.45)

    def set_grippers(self, left_frac: float, right_frac: float) -> None:
        self.latest_joint_state["positions"] = [
            left_frac * 0.0365,
            right_frac * 0.0365,
        ]


class _JudgeSimBackend:
    """Minimal in-memory mock SimBackend for Judge tests."""

    name = "fake_judge"

    def __init__(self) -> None:
        self.poses: dict[str, tuple[Vec3, QuatXyzw, float]] = {}
        self.static_prims: dict[str, tuple[Vec3, QuatXyzw]] = {}
        self.robot_prim = "/World/robot/base_footprint"
        self.poses[self.robot_prim] = ((-1.8, 1.4, 0.0), (0.0, 0.0, 0.0, 1.0), 0.0)

        self._add_pallet("/World/pallet", (0.0, 0.0, 0.15))
        self._add_pallet("/World/pallet_01", (0.0, 2.867, 0.15))

        self.crate_links = [
            "/World/crates/crate_a",
            "/World/crates/crate_b",
            "/World/crates/crate_c",
        ]
        self.poses["/World/crates/crate_a"] = ((0.3, 0.2, 0.38), (0.0, 0.0, 0.0, 1.0), 0.0)
        self.poses["/World/crates/crate_b"] = ((-0.3, 0.2, 0.38), (0.0, 0.0, 0.0, 1.0), 0.0)
        self.poses["/World/crates/crate_c"] = ((0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)

    def _add_pallet(self, root: str, center_top: Vec3) -> None:
        cx, cy, tz = center_top
        q: QuatXyzw = (0.0, 0.0, 0.0, 1.0)
        self.static_prims[f"{root}/edge_mid_pos_x"] = ((cx + 0.6, cy, tz), q)
        self.static_prims[f"{root}/edge_mid_neg_x"] = ((cx - 0.6, cy, tz), q)
        self.static_prims[f"{root}/edge_mid_pos_y"] = ((cx, cy + 0.4, tz), q)
        self.static_prims[f"{root}/edge_mid_neg_y"] = ((cx, cy - 0.4, tz), q)
        self.static_prims[f"{root}/top"] = ((cx, cy, tz), q)

    def get_entity_pose_world(self, entity: str, **_kw: Any) -> tuple[Vec3, QuatXyzw]:
        if entity in self.static_prims:
            return self.static_prims[entity]
        p, q, _ = self.poses[entity]
        return p, q

    def list_prims(self, prefix: str = "/World", **_kw: Any) -> dict[str, list[str]]:
        links = [p for p in self.crate_links if p.startswith(prefix)]
        return {"links": links, "prims": list(links)}

    def get_entity_poses_world(
        self,
        entities: Sequence[str] | None = None,
        *,
        prefix: str | None = None,
        **_kw: Any,
    ) -> dict[str, tuple[Vec3, QuatXyzw, float]]:
        targets = list(entities) if entities is not None else [
            p for p in self.crate_links if not prefix or p.startswith(prefix)
        ]
        return {p: self.poses[p] for p in targets}

    def set_body_poses_world(self, bodies: Sequence[Mapping[str, Any]], **_kw: Any) -> dict[str, Any]:
        return {"ok": True, "updated": len(list(bodies))}


def _sample_task_entry(extra_judge: dict[str, Any] | None = None) -> dict[str, Any]:
    stream_block: dict[str, Any] = {
        "items": {
            "prim_prefix": "/World/crates",
            "name_pattern": "crate_*",
            "grasps": {"handle_01": "handle_01", "handle_02": "handle_02"},
            "item_height": 0.23,
        },
        "sources": [
            {"zone_id": "pallet", "object_key": "pallet", "layout": "2x2", "max_layers": 2},
        ],
        "sinks": [
            {
                "zone_id": "pallet_01",
                "object_key": "pallet_01",
                "layout": "2x2",
                "max_layers": 2,
                "slot_order": [[0, 0], [1, 0]],
            },
        ],
        "policy": {"max_jobs": 1, "verify_placement": True},
        "world_flow": {"enabled": False},
    }
    if extra_judge is not None:
        stream_block["judge"] = extra_judge
    return {
        "task_key": "stream_pallet_transfer",
        "runtime_defaults": {"base_link_entity_path": "/World/robot/base_footprint"},
        "objects": {
            "pallet": {"object_prim_path": "/World/pallet"},
            "pallet_01": {"object_prim_path": "/World/pallet_01"},
        },
        "task_queue": [
            {"skill": "nav.navigate_to_pallet", "id": "nav_to_pallet"},
            {"skill": "dual_arm.bimanual_pick_handles", "id": "bimanual_pick"},
            {"skill": "nav.navigate_to_pallet", "id": "nav_to_place"},
            {"skill": "dual_arm.place_on_pallet", "id": "place_on_pallet_01"},
            {"skill": "dual_arm.move_relative", "id": "retract_after_place"},
        ],
        "skill_defaults": {
            "nav_to_pallet": {
                "object_key": "${source_object_key}",
                "approach_side": "${pick_side}",
                "slot": "${pick_slot}",
                "layout": "${source_layout}",
            },
            "bimanual_pick": {
                "object_key": "${item_key}",
            },
            "nav_to_place": {
                "object_key": "${sink_object_key}",
                "approach_side": "${place_side}",
                "slot": "${place_slot}",
                "layout": "${sink_layout}",
            },
            "place_on_pallet_01": {
                "object_key": "${sink_object_key}",
                "crate_object_key": "${item_key}",
                "layout": "${sink_layout}",
                "slot": "${place_slot}",
                "layer": "${place_layer}",
            },
            "retract_after_place": {},
        },
        "stream": stream_block,
    }


def _make_job_and_snapshot(
    sim: _JudgeSimBackend,
    *,
    slide_in_arm: str | None = None,
) -> tuple[StreamJob, WorldStateObserver, WorldSnapshot]:
    cfg = parse_stream_config(_sample_task_entry())
    entry = _sample_task_entry()
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    snap = obs.observe()
    src = cfg.sources[0]
    sink = cfg.sinks[0]
    job = StreamJob(
        job_index=1,
        item=snap.items["crate_a"],
        source_zone=src,
        sink_zone=sink,
        pick_slot=(1, 1),
        pick_layer=1,
        place_slot=(0, 0),
        place_layer=0,
        bindings={
            "pick_side": "+y",
            "place_side": "-y",
            "bimanual_direct_pick": True,
            "place_slide_in_arm": slide_in_arm,
        },
    )
    return job, obs, snap


def test_parse_judge_config_defaults_and_overrides() -> None:
    cfg_def = parse_stream_config(_sample_task_entry())
    assert cfg_def.judge.enabled is True
    assert cfg_def.judge.fail_fast_on_phase_fail is False
    assert cfg_def.judge.grip_open_warn_min == pytest.approx(0.70)

    cfg_custom = parse_stream_config(
        _sample_task_entry(
            {
                "enabled": False,
                "fail_fast_on_phase_fail": True,
                "disturbance_warn_xy_m": 0.02,
                "place_tol_xy_m": 0.05,
                "report_path": "/tmp/custom_judge.json",
            }
        )
    )
    assert cfg_custom.judge.enabled is False
    assert cfg_custom.judge.fail_fast_on_phase_fail is True
    assert cfg_custom.judge.disturbance_warn_xy_m == pytest.approx(0.02)
    assert cfg_custom.judge.place_tol_xy_m == pytest.approx(0.05)
    assert cfg_custom.judge.report_path == "/tmp/custom_judge.json"


def test_judge_clean_job_pass() -> None:
    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    job, obs, init_snap = _make_job_and_snapshot(sim)
    judge = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(),
        item_height_m=0.23,
        interface=iface,
    )

    judge.on_block_end("nav_to_pallet")

    sim.poses["/World/crates/crate_a"] = ((0.3, 0.2, 0.62), (0.0, 0.0, 0.0, 1.0), 0.0)
    judge.on_block_end("bimanual_pick")

    sim.poses["/World/crates/crate_a"] = ((-0.3, 2.667, 0.60), (0.0, 0.0, 0.0, 1.0), 0.0)
    judge.on_block_end("nav_to_place")

    iface.left_arm_handler.z = 0.42
    iface.right_arm_handler.z = 0.42
    sim.poses["/World/crates/crate_a"] = ((-0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    judge.on_stage_end("PlaceRel-2c-ReleaseUnclamp3", {"ok": True}, {"ok": True})

    iface.set_grippers(1.0, 0.96)
    judge.on_stage_end("PlaceRel-3-SpreadClearOpen", {"ok": True}, {"ok": True})
    judge.on_block_end("place_on_pallet_01")
    judge.on_block_end("retract_after_place")

    report = judge.finalize(None, execution_ok=True, execution_reason="executed")
    assert report.status == "PASS"
    assert report.max_non_target_shift_xy_m == pytest.approx(0.0)
    assert [c.phase for c in report.checks] == ["approach", "pick", "transit", "place", "retract", "final"]
    text = format_job_report(report)
    assert "PASS" in text
    assert "crate_a" in text


def test_judge_detects_non_target_disturbance_in_approach_and_pick() -> None:
    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    job, obs, init_snap = _make_job_and_snapshot(sim)
    judge = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(),
        item_height_m=0.23,
        interface=iface,
    )

    # Bump crate_b by 20mm during approach -> WARN
    sim.poses["/World/crates/crate_b"] = ((-0.28, 0.2, 0.38), (0.0, 0.0, 0.0, 1.0), 0.0)
    chk_app = judge.on_block_end("nav_to_pallet")
    assert chk_app.status == "WARN"
    assert chk_app.offenders[0]["item"] == "crate_b"

    # Knock crate_c by 60mm during pick -> FAIL
    sim.poses["/World/crates/crate_a"] = ((0.3, 0.2, 0.62), (0.0, 0.0, 0.0, 1.0), 0.0)
    sim.poses["/World/crates/crate_c"] = ((0.36, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    chk_pick = judge.on_block_end("bimanual_pick")
    assert chk_pick.status == "FAIL"
    assert chk_pick.offenders[0]["item"] == "crate_c"
    assert chk_pick.offenders[0]["dxy_m"] == pytest.approx(0.06, abs=1e-4)


def test_judge_detects_stalled_gripper_and_spread_drag_z_plunge() -> None:
    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    job, obs, init_snap = _make_job_and_snapshot(sim)
    judge = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(),
        item_height_m=0.23,
        interface=iface,
    )

    sim.poses["/World/crates/crate_a"] = ((-0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    iface.left_arm_handler.z = 0.427
    iface.right_arm_handler.z = 0.427
    judge.on_stage_end("PlaceRel-2c-ReleaseUnclamp3", {"ok": True}, {"ok": True})

    # Stalled right gripper + -9mm Z plunge + 18mm crate drag during SpreadClearOpen
    iface.set_grippers(1.0, 0.05)
    iface.left_arm_handler.z = 0.418
    iface.right_arm_handler.z = 0.418
    sim.poses["/World/crates/crate_a"] = ((-0.282, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    judge.on_stage_end("PlaceRel-3-SpreadClearOpen", {"ok": True}, {"ok": True})

    chk_place = judge.on_block_end("place_on_pallet_01")
    assert chk_place.status == "FAIL"
    assert chk_place.metrics["r_grip"] == pytest.approx(0.05, abs=1e-3)
    assert chk_place.metrics["spread_drag_xy_m"] == pytest.approx(0.018, abs=1e-4)
    assert chk_place.metrics["spread_ee_dz_m"] == pytest.approx(-0.009, abs=1e-4)


def test_judge_slide_in_arm_allows_held_push_hand_until_4d_pull() -> None:
    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    job, obs, init_snap = _make_job_and_snapshot(sim, slide_in_arm="right")
    judge = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(),
        item_height_m=0.23,
        interface=iface,
    )

    sim.poses["/World/crates/crate_a"] = ((-0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    iface.left_arm_handler.z = 0.427
    iface.right_arm_handler.z = 0.427
    judge.on_stage_end("PlaceRel-2c-ReleaseUnclamp3", {"ok": True}, {"ok": True})

    # Right arm is slide_in_arm so R_grip remains 0.0 at SpreadClearOpen cleanly
    iface.set_grippers(1.0, 0.0)
    judge.on_stage_end("PlaceRel-3-SpreadClearOpen", {"ok": True}, {"ok": True})

    # Right arm opens at 4d-SlideOpenPull
    iface.set_grippers(1.0, 0.95)
    judge.on_stage_end("PlaceRel-4d-SlideOpenPull", {"ok": True}, {"ok": True})
    chk_place = judge.on_block_end("place_on_pallet_01")
    assert chk_place.status == "PASS"


def test_judge_fail_fast_raises_abort_error() -> None:
    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    job, obs, init_snap = _make_job_and_snapshot(sim)
    judge = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(fail_fast_on_phase_fail=True),
        item_height_m=0.23,
        interface=iface,
    )

    sim.poses["/World/crates/crate_b"] = ((-0.20, 0.2, 0.38), (0.0, 0.0, 0.0, 1.0), 0.0)
    with pytest.raises(JudgeAbortError):
        judge.on_block_end("nav_to_pallet")


def test_judge_placement_accuracy_xy_z_and_tilt() -> None:
    sim = _JudgeSimBackend()
    job, obs, init_snap = _make_job_and_snapshot(sim)

    # Case 1: XY off by 100mm (> 80mm tol) -> FAIL
    judge_xy = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(),
        item_height_m=0.23,
    )
    sim.poses["/World/crates/crate_a"] = ((-0.20, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    rep_xy = judge_xy.finalize(None, execution_ok=True, execution_reason="executed")
    assert rep_xy.checks[-1].status == "FAIL"
    assert rep_xy.final_placement["err_xy_m"] == pytest.approx(0.10, abs=1e-4)

    # Case 2: XY/Z ok, tilt ~15deg (> 12deg, still upright cos~0.966) -> WARN
    judge_tilt = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(),
        item_height_m=0.23,
    )
    half_angle = math.radians(15.0) / 2.0
    q_15 = (math.sin(half_angle), 0.0, 0.0, math.cos(half_angle))
    sim.poses["/World/crates/crate_a"] = ((-0.30, 2.667, 0.15), q_15, 0.0)
    rep_tilt = judge_tilt.finalize(None, execution_ok=True, execution_reason="executed")
    assert rep_tilt.checks[-1].status == "WARN"
    assert rep_tilt.final_placement["tilt_deg"] == pytest.approx(15.0, abs=0.2)


def test_run_stream_task_with_judge_writes_json_report(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report_file = tmp_path / "judge_report.json"
    monkeypatch.setenv("RAC_JUDGE_REPORT", str(report_file))

    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    entry = _sample_task_entry()
    cfg = parse_stream_config(entry)
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    wf = WorldFlowController(cfg, backend=sim)

    def _exec(*, runtime: Any, blocks: Any, post_block_hook: Any = None, execute_stage_kwargs: Any = None, **_kw: Any) -> None:
        item_key = runtime.active_object
        prim = f"/World/crates/{item_key}"
        place_params = blocks[3]["params"]
        slot = tuple(place_params["slot"])
        sink_occ = obs.observe().pallets["pallet_01"]
        from robot_action_composer.task_runtime.pallet_grid import cell_center, parent_xy

        cx, cy = parent_xy(sink_occ.geometry.frame, cell_center(sink_occ.geometry.frame, (2, 2), slot))
        tz = sink_occ.geometry.top_z

        if post_block_hook is not None:
            post_block_hook(SimpleNamespace(interface=iface), SimpleNamespace(id="nav_to_pallet"))
            sim.poses[prim] = ((cx, cy, 0.62), (0.0, 0.0, 0.0, 1.0), 0.0)
            post_block_hook(SimpleNamespace(interface=iface), SimpleNamespace(id="bimanual_pick"))
            post_block_hook(SimpleNamespace(interface=iface), SimpleNamespace(id="nav_to_place"))
            sim.poses[prim] = ((cx, cy, tz), (0.0, 0.0, 0.0, 1.0), 0.0)
            iface.set_grippers(1.0, 1.0)
            if execute_stage_kwargs and "on_stage_end" in execute_stage_kwargs:
                execute_stage_kwargs["on_stage_end"]("PlaceRel-3-SpreadClearOpen", {"ok": True}, {"ok": True})
            post_block_hook(SimpleNamespace(interface=iface), SimpleNamespace(id="place_on_pallet_01"))
            post_block_hook(SimpleNamespace(interface=iface), SimpleNamespace(id="retract_after_place"))

    summary = run_stream_task(
        robot_cfg=SimpleNamespace(base_link_entity_path=sim.robot_prim, post_reset_wait=0.0),
        task_entry=entry,
        scene="default",
        interface=iface,
        sim_time=SimpleNamespace(now_seconds=lambda: 0.0, sleep=lambda _s: None, shutdown=lambda: None),
        observer=obs,
        world_flow=wf,
        job_executor=_exec,
        reset_env=False,
    )

    assert summary.completed_jobs == 1
    assert summary.failed_jobs == 0
    assert summary.judge_report is not None
    assert summary.judge_report.total_jobs == 1
    assert summary.judge_report.passed_jobs == 1
    assert report_file.is_file()
    loaded = json.loads(report_file.read_text(encoding="utf-8"))
    assert loaded["total_jobs"] == 1
    assert loaded["jobs"][0]["status"] == "PASS"


def test_judge_phase_classification_l3_transit_and_spread_open() -> None:
    sim = _JudgeSimBackend()
    # Put crate_a on L3 height (0.832m) to verify transit checks absolute z>=0.25m, not delta vs initial.
    sim.poses["/World/crates/crate_a"] = ((0.3, 0.2, 0.832), (0.0, 0.0, 0.0, 1.0), 0.0)
    iface = _FakeInterface()
    job, obs, init_snap = _make_job_and_snapshot(sim)
    # Test can_bimanual_pick -> pick_mode == "bimanual"
    job = StreamJob(
        job_index=job.job_index,
        item=job.item,
        source_zone=job.source_zone,
        sink_zone=job.sink_zone,
        pick_slot=job.pick_slot,
        pick_layer=3,
        place_slot=job.place_slot,
        place_layer=0,
        bindings={"can_bimanual_pick": True, "place_slide_in_arm": ""},
    )
    judge = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(),
        item_height_m=0.23,
        interface=iface,
    )

    assert judge.on_block_end("retract_for_nav").phase == "pre_nav"
    assert judge.on_block_end("pre_pick_movej").phase == "pre_pick"
    iface.set_grippers(0.30, 0.30)
    chk_grasp = judge.on_block_end("bimanual_pick_handles")
    assert chk_grasp.phase == "grasp"
    assert chk_grasp.status == "PASS"

    sim.poses["/World/crates/crate_a"] = ((0.3, 0.2, 0.96), (0.0, 0.0, 0.0, 1.0), 0.0)
    chk_lift = judge.on_block_end("coupled_hands_lift")
    assert chk_lift.phase == "pick"
    assert chk_lift.status == "PASS"

    # Carry crate at waist height (0.59m < L3 initial 0.832m) -> transit must still PASS
    sim.poses["/World/crates/crate_a"] = ((-0.3, 2.667, 0.59), (0.0, 0.0, 0.0, 1.0), 0.0)
    chk_transit = judge.on_block_end("nav_to_place")
    assert chk_transit.phase == "transit"
    assert chk_transit.status == "PASS"
    assert chk_transit.metrics["target_z_m"] == pytest.approx(0.59, abs=1e-4)

    # Non-slide PlaceRel-3-SpreadOpen should trigger spread drag & Z-plunge check
    sim.poses["/World/crates/crate_a"] = ((-0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    iface.left_arm_handler.z = 0.422
    iface.right_arm_handler.z = 0.422
    judge.on_stage_end("PlaceRel-2c-ReleaseUnclamp3", {"ok": True}, {"ok": True})

    iface.set_grippers(1.0, 1.0)
    iface.left_arm_handler.z = 0.415  # -7mm plunge (> 4mm threshold)
    sim.poses["/World/crates/crate_a"] = ((-0.285, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    judge.on_stage_end("PlaceRel-3-SpreadOpen", {"ok": True}, {"ok": True})

    chk_place = judge.on_block_end("place_on_pallet_01")
    assert chk_place.status == "WARN"
    assert chk_place.metrics["spread_drag_xy_m"] == pytest.approx(0.015, abs=1e-4)
    assert chk_place.metrics["spread_ee_dz_m"] == pytest.approx(-0.007, abs=1e-4)

    rep = judge.finalize(None, execution_ok=True, execution_reason="executed")
    assert rep.pick_mode == "bimanual"


def test_judge_detects_gripper_reclose_before_spread_and_aborts() -> None:
    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    job, obs, init_snap = _make_job_and_snapshot(sim)
    judge = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(fail_fast_on_phase_fail=True),
        item_height_m=0.23,
        interface=iface,
    )

    sim.poses["/World/crates/crate_a"] = ((-0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    iface.left_arm_handler.z = 0.425
    iface.right_arm_handler.z = 0.425
    iface.set_grippers(0.89, 1.0)
    judge.on_stage_end("PlaceRel-2-ReleaseOpen", {"ok": True}, {"ok": True})

    # Re-close left gripper from 0.89 -> 0.37 before spreading outward -> immediate abort
    iface.left_arm_handler.z = 0.403
    iface.set_grippers(0.37, 1.0)
    with pytest.raises(JudgeAbortError, match="GRIPPER_RECLOSED_BEFORE_SPREAD"):
        judge.on_stage_end("PlaceRel-2d-UnhookDropOpen", {"ok": True}, {"ok": True})

    rep = judge.finalize(None, execution_ok=False, execution_reason="aborted")
    assert rep.status == "FAIL"
    assert len(rep.diagnosis) >= 1
    assert rep.diagnosis[0]["code"] == "GRIPPER_RECLOSED_BEFORE_SPREAD"
    assert "PlaceRel-2" in rep.diagnosis[0]["advice"]
    rendered = format_job_report(rep)
    assert "GRIPPER_RECLOSED_BEFORE_SPREAD" in rendered
    assert "[Next-Round Advice]" in rendered


def test_judge_stage_spread_drag_fail_fast_with_advice() -> None:
    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    job, obs, init_snap = _make_job_and_snapshot(sim)
    judge = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(fail_fast_on_phase_fail=True),
        item_height_m=0.23,
        interface=iface,
    )

    sim.poses["/World/crates/crate_a"] = ((-0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    iface.set_grippers(1.0, 0.20)
    judge.on_stage_end("PlaceRel-2-ReleaseOpen", {"ok": True}, {"ok": True})

    sim.poses["/World/crates/crate_a"] = ((-0.25, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    with pytest.raises(JudgeAbortError, match="GRIPPER_NOT_OPEN_BEFORE_SPREAD"):
        judge.on_stage_end("PlaceRel-3-SpreadOpen", {"ok": True}, {"ok": True})


def test_run_stream_task_stops_immediately_on_judge_abort(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report_file = tmp_path / "judge_abort.json"
    monkeypatch.setenv("RAC_JUDGE_REPORT", str(report_file))

    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    entry = _sample_task_entry(
        {
            "enabled": True,
            "fail_fast_on_phase_fail": True,
        }
    )
    entry["stream"]["policy"]["max_jobs"] = 3
    cfg = parse_stream_config(entry)
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    wf = WorldFlowController(cfg, backend=sim)
    exec_calls = 0

    def _exec(*, execute_stage_kwargs: Any = None, **_kw: Any) -> None:
        nonlocal exec_calls
        exec_calls += 1
        sim.poses["/World/crates/crate_a"] = ((-0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
        iface.set_grippers(0.90, 1.0)
        cb = execute_stage_kwargs["on_stage_end"]
        cb("PlaceRel-2-ReleaseOpen", {"ok": True}, {"ok": True})
        iface.set_grippers(0.30, 1.0)
        cb("PlaceRel-2d-UnhookDropOpen", {"ok": True}, {"ok": True})

    summary = run_stream_task(
        robot_cfg=SimpleNamespace(base_link_entity_path=sim.robot_prim, post_reset_wait=0.0),
        task_entry=entry,
        scene="default",
        interface=iface,
        sim_time=SimpleNamespace(now_seconds=lambda: 0.0, sleep=lambda _s: None, shutdown=lambda: None),
        observer=obs,
        world_flow=wf,
        job_executor=_exec,
        reset_env=False,
    )

    assert exec_calls == 1
    assert summary.completed_jobs == 0
    assert summary.failed_jobs == 1
    assert summary.stop_reason == "judge_abort"
    loaded = json.loads(report_file.read_text(encoding="utf-8"))
    assert loaded["failed_jobs"] == 1
    assert loaded["jobs"][0]["diagnosis"][0]["code"] == "GRIPPER_RECLOSED_BEFORE_SPREAD"
    assert loaded["jobs"][0]["diagnosis"][0]["advice"]


def test_judge_hold_outer_two_phase_slide_in_placement() -> None:
    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    job, obs, init_snap = _make_job_and_snapshot(sim)
    job_slide = StreamJob(
        job_index=2,
        item=job.item,
        source_zone=job.source_zone,
        sink_zone=job.sink_zone,
        pick_slot=(1, 1),
        pick_layer=3,
        place_slot=(0, 0),
        place_layer=0,
        bindings={
            "can_bimanual_pick": True,
            "place_slide_in_arm": "left",
            "place_slide_hold_outer": True,
        },
    )
    judge = StreamJobJudge(
        job_idx=2,
        job=job_slide,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(fail_fast_on_phase_fail=True),
        item_height_m=0.23,
        interface=iface,
    )

    sim.poses["/World/crates/crate_a"] = ((-0.52, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    # Place phase releases ONLY right (inner) gripper while keeping left (outer) closed (0.15).
    iface.set_grippers(0.15, 1.0)
    judge.on_stage_end("PlaceRel-2-ReleaseOpen", {"ok": True}, {"ok": True})
    judge.on_stage_end("PlaceRel-3-SpreadClearOpen", {"ok": True}, {"ok": True})
    chk_place = judge.on_block_end("place_on_pallet_01")
    assert chk_place.phase == "place"
    assert chk_place.status == "PASS"

    # Slide-in phase: slow push (left still closed), then release left -> spread -> retreat.
    # Passive -20mm ee_dz on disabled tucked right arm under BODY_FREE must NOT trigger plunge WARN.
    iface.set_grippers(0.15, 1.0)
    iface.left_arm_handler.z = 0.430
    iface.right_arm_handler.z = 0.480
    judge.on_stage_end("SlideIn-1-PushSlow", {"ok": True}, {"ok": True})
    sim.poses["/World/crates/crate_a"] = ((-0.30, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    iface.set_grippers(1.0, 1.0)
    judge.on_stage_end("SlideIn-2-ReleaseOpen", {"ok": True}, {"ok": True})
    iface.left_arm_handler.z = 0.431
    iface.right_arm_handler.z = 0.460
    judge.on_stage_end("SlideIn-3-SpreadOpen", {"ok": True}, {"ok": True})
    chk_slide = judge.on_block_end("slide_in_push_on_pallet")
    assert chk_slide.phase == "slide_in_push"
    assert chk_slide.status == "PASS"
    assert chk_slide.metrics["spread_ee_dz_m"] == pytest.approx(0.001)

    # Also verify SlideIn-3-SpreadOpen catches stuck sliding gripper (left=0.20 from PushSlow)
    judge2 = StreamJobJudge(
        job_idx=3,
        job=job_slide,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(fail_fast_on_phase_fail=True),
        item_height_m=0.23,
        interface=iface,
    )
    iface.set_grippers(0.20, 1.0)
    judge2.on_stage_end("SlideIn-2-ReleaseOpen", {"ok": True}, {"ok": True})
    with pytest.raises(JudgeAbortError, match="GRIPPER_NOT_OPEN_BEFORE_SPREAD"):
        judge2.on_stage_end("SlideIn-3-SpreadOpen", {"ok": True}, {"ok": True})


def _make_lateral_pull_job(
    sim: _JudgeSimBackend,
    *,
    first_arm: str = "right",
    pull_delta: tuple[float, float, float] = (0.0, -0.16, 0.0),
) -> tuple[StreamJob, WorldStateObserver, WorldSnapshot]:
    job, obs, init_snap = _make_job_and_snapshot(sim)
    pull_job = StreamJob(
        job_index=job.job_index,
        item=job.item,
        source_zone=job.source_zone,
        sink_zone=job.sink_zone,
        pick_slot=job.pick_slot,
        pick_layer=job.pick_layer,
        place_slot=job.place_slot,
        place_layer=job.place_layer,
        bindings={
            "pick_side": "+y",
            "place_side": "-y",
            "can_bimanual_pick": False,
            "first_arm": first_arm,
            "second_arm": "left" if first_arm == "right" else "right",
            "needs_lateral_pull": True,
            "first_pull_delta": list(pull_delta),
            "place_slide_in_arm": "",
        },
    )
    return pull_job, obs, init_snap


def test_judge_grasp_missed_empty_aborts_first_pull_handle() -> None:
    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    job, obs, init_snap = _make_lateral_pull_job(sim, first_arm="right")
    judge = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(fail_fast_on_phase_fail=True),
        item_height_m=0.23,
        interface=iface,
    )

    iface.set_grippers(1.0, 0.02)  # right closed empty
    with pytest.raises(JudgeAbortError) as exc_info:
        judge.on_block_end("first_pull_handle")
    err = exc_info.value
    assert err.failure_code == "GRASP_MISSED_EMPTY"
    assert err.failure_category == "AGENT_LOGIC_ERROR"
    assert err.route_action == "RETRY_OR_REPLAN"
    assert judge.finalize(None, execution_ok=False, execution_reason="aborted").checks[0].metrics["missed_arms"] == [
        "right"
    ]


def test_judge_grasp_gripper_not_closed_fails() -> None:
    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    job, obs, init_snap = _make_lateral_pull_job(sim, first_arm="right")
    judge = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(fail_fast_on_phase_fail=False),
        item_height_m=0.23,
        interface=iface,
    )

    iface.set_grippers(1.0, 0.95)
    chk = judge.on_block_end("first_pull_handle")
    assert chk.status == "FAIL"
    assert chk.failure_code == "GRASP_GRIPPER_NOT_CLOSED"
    assert chk.metrics["unclosed_arms"] == ["right"]


def test_judge_grasp_no_contact_fails_and_ignores_finger_side_token() -> None:
    sim = _JudgeSimBackend()
    contact_payload: dict[str, Any] = {"available": True, "in_contact": False, "matched_links": []}
    sim.query_contacts = lambda _prim, **_kw: dict(contact_payload)  # type: ignore[attr-defined]
    iface = _FakeInterface()
    job, obs, init_snap = _make_lateral_pull_job(sim, first_arm="right")

    # Case 1: contact_available=True and in_contact=False -> GRASP_NO_CONTACT
    judge1 = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(fail_fast_on_phase_fail=False),
        item_height_m=0.23,
        interface=iface,
    )
    iface.set_grippers(1.0, 0.30)
    chk1 = judge1.on_block_end("first_pull_handle")
    assert chk1.status == "FAIL"
    assert chk1.failure_code == "GRASP_NO_CONTACT"
    assert chk1.metrics["no_contact_arms"] == ["right"]

    # Case 2: second_grasp_handle with matched_links=["right_gripper_left_finger"]
    # Must recognize ONLY right arm, NOT falsely treat "left_finger" as left arm contact.
    contact_payload.update({"in_contact": True, "matched_links": ["right_gripper_left_finger"]})
    judge2 = StreamJobJudge(
        job_idx=2,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(fail_fast_on_phase_fail=False),
        item_height_m=0.23,
        interface=iface,
    )
    iface.set_grippers(0.28, 0.30)
    chk2 = judge2.on_block_end("second_grasp_handle")
    assert chk2.status == "FAIL"
    assert chk2.failure_code == "GRASP_NO_CONTACT"
    assert chk2.metrics["no_contact_arms"] == ["left"]


def test_judge_first_pull_out_missed_grasp_aborts_before_second_arm() -> None:
    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    job, obs, init_snap = _make_lateral_pull_job(sim, first_arm="right", pull_delta=(0.0, -0.16, 0.0))
    judge = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(fail_fast_on_phase_fail=True),
        item_height_m=0.23,
        interface=iface,
    )

    iface.set_grippers(1.0, 0.28)
    assert judge.on_block_end("first_pull_handle").status == "PASS"

    # Crate moves only 2mm despite 160mm pull command -> FIRST_PULL_MISSED_GRASP
    sim.poses["/World/crates/crate_a"] = ((0.3, 0.198, 0.38), (0.0, 0.0, 0.0, 1.0), 0.0)
    with pytest.raises(JudgeAbortError) as exc_info:
        judge.on_block_end("first_pull_out")
    assert exc_info.value.failure_code == "FIRST_PULL_MISSED_GRASP"


def test_judge_second_grasp_and_bimanual_detect_single_empty_arm() -> None:
    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    job, obs, init_snap = _make_lateral_pull_job(sim, first_arm="right")

    judge_seq = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(fail_fast_on_phase_fail=False),
        item_height_m=0.23,
        interface=iface,
    )
    iface.set_grippers(0.03, 0.28)
    chk_sec = judge_seq.on_block_end("second_grasp_handle")
    assert chk_sec.status == "FAIL"
    assert chk_sec.failure_code == "GRASP_MISSED_EMPTY"
    assert chk_sec.metrics["missed_arms"] == ["left"]

    chk_bi = judge_seq.on_block_end("bimanual_pick_handles")
    assert chk_bi.status == "FAIL"
    assert chk_bi.failure_code == "GRASP_MISSED_EMPTY"
    assert chk_bi.metrics["missed_arms"] == ["left"]


def test_judge_coupled_lift_asymmetric_one_handed_empty_grip_fails() -> None:
    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    job, obs, init_snap = _make_job_and_snapshot(sim)
    judge = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(fail_fast_on_phase_fail=False),
        item_height_m=0.23,
        interface=iface,
    )

    sim.poses["/World/crates/crate_a"] = ((0.3, 0.2, 0.52), (0.0, 0.0, 0.0, 1.0), 0.0)
    iface.set_grippers(0.02, 0.30)
    chk = judge.on_block_end("coupled_hands_lift")
    assert chk.status == "FAIL"
    assert chk.failure_code == "GRASP_MISSED_EMPTY"
    assert chk.metrics["missed_arms"] == ["left"]


def test_judge_lateral_pull_sequence_clean_pass() -> None:
    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    job, obs, init_snap = _make_lateral_pull_job(sim, first_arm="right", pull_delta=(0.0, -0.16, 0.0))
    judge = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(fail_fast_on_phase_fail=True),
        item_height_m=0.23,
        interface=iface,
    )

    iface.set_grippers(1.0, 0.28)
    assert judge.on_block_end("first_pull_handle").status == "PASS"

    sim.poses["/World/crates/crate_a"] = ((0.3, 0.05, 0.38), (0.0, 0.0, 0.0, 1.0), 0.0)
    chk_pull = judge.on_block_end("first_pull_out")
    assert chk_pull.status == "PASS"
    assert chk_pull.metrics["target_pull_dxy_m"] == pytest.approx(0.15, abs=1e-4)

    iface.set_grippers(0.27, 0.28)
    assert judge.on_block_end("second_grasp_handle").status == "PASS"

    sim.poses["/World/crates/crate_a"] = ((0.3, 0.05, 0.52), (0.0, 0.0, 0.0, 1.0), 0.0)
    assert judge.on_block_end("coupled_hands_lift").status == "PASS"


def test_judge_pick_stage_end_wbc_conflict() -> None:
    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    job, obs, init_snap = _make_job_and_snapshot(sim)
    probe = SimpleNamespace(
        sample=lambda **_kw: {
            "ee_pos_error_m": 0.09,
            "saturated_joints": ["left_arm_joint4"],
            "fsm_in_hold": False,
            "gripper_contact_active": None,
            "sim_physics": {"contact_available": False},
        }
    )
    judge = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(fail_fast_on_phase_fail=True),
        item_height_m=0.23,
        interface=iface,
        probe_collector=probe,  # type: ignore[arg-type]
    )

    iface.set_grippers(1.0, 0.30)
    with pytest.raises(JudgeAbortError) as exc_info:
        judge.on_stage_end("02-ParallelPickL-2-CloseIn|ParallelPickR-2-CloseIn", {"ok": False}, {"ok": True})
    err = exc_info.value
    assert err.failure_code == "WBC_TRACKING_CONFLICT"
    assert err.failure_category == "WBC_OPT_CONFLICT"
    assert err.route_action == "ADJUST_NAV_OR_WAIST"
    assert judge._spread_drag_status == "PASS"


def test_judge_hook_before_close_allows_open_pull_and_checks_bimanual_close() -> None:
    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    iface.set_grippers(1.0, 1.0)
    job, obs, init_snap = _make_job_and_snapshot(sim)
    job = SimpleNamespace(
        **{
            **job.__dict__,
            "bindings": {**job.bindings, "first_arm": "right", "first_pull_delta": [0.0, -0.16, 0.0]},
        }
    )
    judge = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(fail_fast_on_phase_fail=False),
        item_height_m=0.23,
        interface=iface,
        hook_before_close=True,
    )

    assert judge.on_block_end("first_pull_handle").status == "PASS"
    sim.poses["/World/crates/crate_a"] = ((0.15, 0.2, 0.41), (0.0, 0.0, 0.0, 1.0), 0.0)
    assert judge.on_block_end("first_pull_out").status == "PASS"
    assert judge.on_block_end("second_grasp_handle").status == "PASS"
    assert judge.on_block_end("bimanual_pick_handles").status == "PASS"

    iface.set_grippers(0.35, 0.35)
    chk_close = judge.on_block_end("bimanual_close_grippers")
    assert chk_close.phase == "grasp"
    assert chk_close.status == "PASS"

