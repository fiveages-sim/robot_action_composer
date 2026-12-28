"""Unit tests for Judge door-closure yaw, undisturbed collision guard, and base_motion bounds."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from robot_action_composer.task_runtime import judge as judge_mod
from robot_action_composer.task_runtime.judge import (
    TaskJudgeRule,
    TaskQueueJudge,
    evaluate_place_predicate,
    parse_task_judge_config,
)


def _quat_z(deg: float) -> tuple[float, float, float, float]:
    rad = math.radians(deg) * 0.5
    return (0.0, 0.0, math.sin(rad), math.cos(rad))


class _FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def now_seconds(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += dt


class _FakeProbe:
    def __init__(self) -> None:
        self._sim = None
        self.body_x = 0.08

    def sample_fast(self, *, step_context: str = "") -> dict:
        del step_context
        return {"body_pose": {"x_m": self.body_x, "pitch_deg": 0.0}, "grippers": {}}

    def sample(self, *, target_prim=None, step_context="", base_fast=None, sim_physics_override=None) -> dict:
        del target_prim, step_context, sim_physics_override
        return dict(base_fast or self.sample_fast())


def test_place_expected_rel_yaw_passes_and_fails():
    rule = TaskJudgeRule(
        name="door_closed",
        after_block="push_door_r_retreat",
        check="place",
        object_key="door_right",
        arms=("right",),
        params={
            "reference_object_key": "myd_01",
            "expected_rel_yaw_deg": 0.0,
            "rel_yaw_tol_deg": 1.0,
            "require_grippers_open": False,
        },
    )
    ref_pose = ((1.55, 0.0, 0.0), _quat_z(0.0))

    metrics_ok, code_ok, _ = evaluate_place_predicate(
        rule, (0.914, -0.565, 1.262), _quat_z(0.4), ref_pose, 0.0, 0.0
    )
    assert code_ok is None
    assert metrics_ok["rel_yaw_deg"] == pytest.approx(0.4, abs=0.02)

    metrics_bad, code_bad, advice_bad = evaluate_place_predicate(
        rule, (0.914, -0.565, 1.262), _quat_z(3.1), ref_pose, 0.0, 0.0
    )
    assert code_bad == "PLACE_WRONG_ORIENTATION"
    assert metrics_bad["rel_yaw_err_deg"] == pytest.approx(3.1, abs=0.02)
    assert "3.10deg" in (advice_bad or "")


@pytest.mark.parametrize("mode", ["blocking", "async"])
def test_undisturbed_and_base_motion_pass_and_fail(monkeypatch: pytest.MonkeyPatch, mode: str):
    poses: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = {
        "/World/door_right": ((0.914, -0.565, 1.262), _quat_z(110.0)),
        "/World/base": ((0.0, 0.0, 0.0), _quat_z(0.0)),
    }

    monkeypatch.setattr(judge_mod, "_read_prim_pose_world", lambda prim, timeout=1.0: poses[prim])
    monkeypatch.setattr(judge_mod, "_gripper_open_fractions", lambda iface: (1.0, 1.0))

    spec = parse_task_judge_config(
        {
            "enabled": True,
            "mode": mode,
            "fail_fast": False,
            "monitor_hz": 0.0,
            "rules": [
                {
                    "name": "no_bump_door_r",
                    "check": "undisturbed",
                    "object_key": "door_right",
                    "from_block": "nav_to_station1",
                    "after_block": "tuck_out",
                    "max_yaw_delta_deg": 1.0,
                },
                {
                    "name": "controlled_open_r",
                    "check": "base_motion",
                    "from_block": "open_step1",
                    "after_block": "open_step2",
                    "max_base_travel_m": 0.50,
                    "max_base_yaw_deg": 25.0,
                    "max_body_back_lean_m": 0.02,
                },
            ],
        }
    )
    probe = _FakeProbe()
    clock = _FakeClock()
    ctx = SimpleNamespace(
        interface=object(),
        sim_time=clock,
        base_link_entity_path="/World/base",
        objects={"door_right": {"object_prim_path": "/World/door_right"}},
        active_object="door_right",
    )
    j = TaskQueueJudge(spec, task_key="t", scene="default", interface=ctx.interface, probe_collector=probe)

    def _sync() -> None:
        if j._worker is not None:
            j._worker.wait_tasks(2.0)

    # Controlled open span: moves 0.30m and 12 deg -> PASS
    b1 = SimpleNamespace(id="open_step1", skill="single_arm.move_circle", params={})
    b2 = SimpleNamespace(id="open_step2", skill="single_arm.move_circle", params={})
    j.pre_block_hook(ctx, b1)
    _sync()
    clock.sleep(1.0)
    poses["/World/base"] = ((0.20, 0.0, 0.0), _quat_z(8.0))
    j.post_block_hook(ctx, b1)
    _sync()
    j.pre_block_hook(ctx, b2)
    _sync()
    clock.sleep(1.0)
    poses["/World/base"] = ((0.30, 0.0, 0.0), _quat_z(12.0))
    j.post_block_hook(ctx, b2)
    _sync()

    # Undisturbed span: door gets bumped mid-span by +5.2 deg during place_s1 -> FAIL
    b3 = SimpleNamespace(id="nav_to_station1", skill="nav.navigate_to_object", params={})
    b4 = SimpleNamespace(id="place_s1", skill="single_arm.place", params={})
    b5 = SimpleNamespace(id="tuck_out", skill="joint.movej_to_config", params={})
    j.pre_block_hook(ctx, b3)
    _sync()
    clock.sleep(1.0)
    j.post_block_hook(ctx, b3)
    _sync()
    j.pre_block_hook(ctx, b4)
    _sync()
    clock.sleep(1.0)
    poses["/World/door_right"] = ((0.914, -0.565, 1.262), _quat_z(115.2))
    j.post_block_hook(ctx, b4)
    _sync()
    j.pre_block_hook(ctx, b5)
    _sync()
    clock.sleep(1.0)
    j.post_block_hook(ctx, b5)
    _sync()

    rep = j.finalize()
    by_name = {c.phase: c for c in rep.checks}
    assert by_name["controlled_open_r"].status == "PASS"
    assert by_name["controlled_open_r"].metrics["cum_base_travel_m"] == pytest.approx(0.30, abs=0.01)
    assert by_name["controlled_open_r"].metrics["cum_base_yaw_deg"] == pytest.approx(12.0, abs=0.2)
    assert by_name["no_bump_door_r"].status == "FAIL"
    assert by_name["no_bump_door_r"].failure_code == "UNINTENDED_OBJECT_COLLISION"
    assert by_name["no_bump_door_r"].metrics["peak_yaw_delta_deg"] == pytest.approx(5.2, abs=0.1)
    assert by_name["no_bump_door_r"].metrics["worst_block"] == "place_s1"
