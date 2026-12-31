"""Unit tests for the Stream Judge evaluation framework."""

from __future__ import annotations

import dataclasses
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


def test_judge_ignores_parked_pool_crates() -> None:
    sim = _JudgeSimBackend()
    job, obs, init_snap = _make_job_and_snapshot(sim)
    init_snap.items["crate_b"] = dataclasses.replace(init_snap.items["crate_b"], in_parking=True)
    judge = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(),
        item_height_m=0.23,
        interface=_FakeInterface(),
    )
    sim.poses["/World/crates/crate_b"] = ((-0.3, 0.25, 0.44), (0.0, 0.0, 0.0, 1.0), 0.0)
    assert judge.on_block_end("retract_for_nav").status == "PASS"
    sim.poses["/World/crates/crate_c"] = ((0.3, 2.71, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    assert judge.on_block_end("nav_to_pallet").status == "FAIL"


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


def test_judge_slide_in_bumper_hand_closed_is_expected_until_finish() -> None:
    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    job, obs, init_snap = _make_job_and_snapshot(sim, slide_in_arm="left")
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

    # Left hand is the closed bumper plate during slide_in / push_by_base.
    iface.set_grippers(0.0, 1.0)
    assert judge.on_block_end("slide_in").status == "PASS"
    assert judge.on_block_end("slide_in_push_by_base").status == "PASS"
    # A closed *non*-bumper hand is still a failure.
    iface.set_grippers(0.0, 0.0)
    assert judge.on_block_end("slide_in").status == "FAIL"
    # slide_in_finish must have re-opened everything.
    iface.set_grippers(0.0, 1.0)
    assert judge.on_block_end("slide_in_finish").status == "FAIL"
    iface.set_grippers(1.0, 1.0)
    assert judge.on_block_end("slide_in_finish").status == "PASS"
    # Slide place ends with the outer hand still holding the crate.
    iface.set_grippers(0.0, 1.0)
    assert judge.on_block_end("place_on_pallet_slide").status == "PASS"
    # Inner jaw may still be in the groove and only partly open; full open is checked after slide_pushin.
    iface.set_grippers(0.05, 0.35)
    assert judge.on_block_end("place_on_pallet_slide").status == "WARN"
    iface.set_grippers(0.0, 0.0)
    assert judge.on_block_end("place_on_pallet_slide").status == "FAIL"
    # The combined arm-push skill releases the outer hand before it finishes.
    iface.set_grippers(0.0, 1.0)
    assert judge.on_block_end("slide_pushin").status == "FAIL"
    iface.set_grippers(1.0, 1.0)
    assert judge.on_block_end("slide_pushin").status == "PASS"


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
    assert judge.on_block_end("bimanual_pick_handles").phase == "grasp"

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


def test_judge_slide_in_clamping_outer_arm_not_flagged_as_reclosed() -> None:
    """During slide-in GraspPush, jaw flex on the closed outer slide_in_arm is not a release re-close."""
    sim = _JudgeSimBackend()
    iface = _FakeInterface()
    job, obs, init_snap = _make_job_and_snapshot(sim)
    job.bindings["place_slide_in_arm"] = "left"
    job.bindings["place_adjacent_occupied"] = True
    judge = StreamJobJudge(
        job_idx=1,
        job=job,
        initial_snapshot=init_snap,
        observer=obs,
        config=JudgePolicySpec(fail_fast_on_phase_fail=True),
        item_height_m=0.28,
        interface=iface,
    )

    sim.poses["/World/crates/crate_a"] = ((-0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    iface.left_arm_handler.z = 0.425
    iface.right_arm_handler.z = 0.425
    iface.set_grippers(0.16, 0.99)
    judge.on_stage_end("PlaceRel-2-ReleaseOpen", {"ok": True}, {"ok": True})
    judge.on_stage_end("PlaceRel-3-InnerClearOpen", {"ok": True}, {"ok": True})
    judge.on_stage_end("PlaceRel-4-InnerRetreatOpen", {"ok": True}, {"ok": True})
    # Outer left arm stays clamped closed; lifting crate briefly flexes jaw 0.40 -> 0.23
    iface.set_grippers(0.40, 1.0)
    judge.on_stage_end("PlaceRel-5-GraspPushMid", {"ok": True}, {"ok": True})
    iface.set_grippers(0.23, 1.0)
    judge.on_stage_end("PlaceRel-6-GraspPushEnd", {"ok": True}, {"ok": True})
    assert all(c.failure_code != "GRIPPER_RECLOSED_BEFORE_SPREAD" for c in judge._checks)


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


@pytest.fixture(autouse=True)
def _skip_nav2_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake backends have no Nav2 stack; the readiness gate would otherwise wait ~120 s."""
    import robot_action_composer.task_runtime.stream.runner as stream_runner

    monkeypatch.setattr(stream_runner, "_require_nav2_ready_for_stream", lambda *_a, **_k: None)
