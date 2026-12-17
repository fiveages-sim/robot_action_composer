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
