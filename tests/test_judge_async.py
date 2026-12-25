"""Async (non-blocking) TaskQueueJudge: observation windows, deferred fail_fast, offline rejudge."""

from __future__ import annotations

import json
import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from robot_action_composer.motion_generation.sequence.cartesian_stages import SendMode
from robot_action_composer.sim_backend import base as sim_backend_base
from robot_action_composer.task_runtime import judge as judge_mod
from robot_action_composer.task_runtime import runner as runner_mod
from robot_action_composer.task_runtime.judge import TaskQueueJudge, resolve_task_judge_spec
from robot_action_composer.task_runtime.judge_observer import (
    NOT_SETTLED_CODE,
    ObservationWindow,
    SettleParams,
    apply_settle_policy,
)
from robot_action_composer.task_runtime.judge_rejudge import rejudge_take
from robot_action_composer.task_runtime.stream.judge import JudgeAbortError
from robot_action_composer.task_runtime.types import ExecutionMeta

IDENT = (0.0, 0.0, 0.0, 1.0)


@pytest.fixture(autouse=True)
def _async_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sim_backend_base, "get_sim_backend", lambda: None)
    monkeypatch.delenv("RAC_JUDGE_MODE", raising=False)


class _Clock:
    """Sim clock advancing with wall time (scaled) so the worker thread sees progress."""

    def __init__(self, scale: float = 10.0) -> None:
        self._t0 = time.monotonic()
        self._scale = scale

    def now_seconds(self) -> float:
        return (time.monotonic() - self._t0) * self._scale

    def sleep(self, dur: float) -> None:
        time.sleep(max(0.0, dur) / self._scale)


class _Grip:
    def __init__(self) -> None:
        self.config = SimpleNamespace(gripper_min_position=0.0, gripper_max_position=0.04)
        self.position_history = [0.0]


class _Iface:
    def __init__(self, l_frac: float = 1.0, r_frac: float = 1.0) -> None:
        self.left_gripper_handler = _Grip()
        self.right_gripper_handler = _Grip()
        self.latest_joint_state: dict[str, Any] = {
            "names": ["left_gripper_joint", "right_gripper_joint"],
            "positions": [l_frac * 0.04, r_frac * 0.04],
        }

    def send_fsm_command(self, _cmd: Any) -> None:
        return None


def _ctx(iface: _Iface, clock: _Clock) -> SimpleNamespace:
    return SimpleNamespace(
        interface=iface,
        sim_time=clock,
        active_object="box",
        objects={"box": {"object_prim_path": "/World/box"}, "table": {"object_prim_path": "/World/table"}},
    )


def _blk(skill: str, block_id: str = "", **params: Any) -> SimpleNamespace:
    return SimpleNamespace(id=block_id or skill, skill=skill, params=params)


def _spec(rules: list[dict[str, Any]], *, fail_fast: bool = False) -> Any:
    return resolve_task_judge_spec(
        {"judge": {"enabled": True, "fail_fast": fail_fast, "monitor_hz": 0.0, "rules": rules}},
        scene="default",
    )


def _place_rule(**extra: Any) -> dict[str, Any]:
    rule = {
        "name": "placed_box",
        "after_block": "place_box",
        "check": "place",
        "object_key": "box",
        "world_box_min_xyz": [-0.5, -0.5, 0.0],
        "world_box_max_xyz": [0.5, 0.5, 1.0],
        "require_grippers_open": False,
    }
    rule.update(extra)
    return rule


# ---------------------------------------------------------------- window state machine
def test_window_settles_after_stable_samples() -> None:
    w = ObservationWindow(key="k", prim_path="/p", t0=0.0, params=SettleParams(timeout_s=3.0, stable_samples=2))
    assert w.update(0.1, ((0.0, 0.0, 0.5), IDENT)) is None
    assert w.update(0.2, ((0.0, 0.0, 0.4), IDENT)) is None  # moving 1 m/s
    assert w.update(0.3, ((0.0, 0.0, 0.4), IDENT)) is None  # stable 1
    assert w.update(0.4, ((0.0, 0.0, 0.4), IDENT)) == "settled"
    info = w.settle_info()
    assert info["settled"] is True and info["waited_s"] == pytest.approx(0.4)


def test_window_timeout_and_truncate() -> None:
    w = ObservationWindow(key="k", prim_path="/p", t0=0.0, params=SettleParams(timeout_s=0.5))
    t = 0.0
    reason = None
    while reason is None:
        t += 0.1
        reason = w.update(t, ((t, 0.0, 0.0), IDENT))
    assert reason == "timeout"
    w2 = ObservationWindow(key="k2", prim_path="/p", t0=0.0, params=SettleParams())
    w2.update(0.1, ((0.0, 0.0, 0.0), IDENT))
    assert w2.truncate(0.15, ((0.05, 0.0, 0.0), IDENT)) == "truncated"


def test_settle_policy_matrix() -> None:
    unsettled = {"settled": False, "reason": "timeout", "waited_s": 3.0, "on_not_settled": "warn"}
    assert apply_settle_policy("PASS", None, None, "ok", unsettled)[:2] == ("WARN", NOT_SETTLED_CODE)
    assert apply_settle_policy("PASS", None, None, "ok", {**unsettled, "on_not_settled": "fail"})[0] == "FAIL"
    assert apply_settle_policy("PASS", None, None, "ok", {**unsettled, "on_not_settled": "ignore"})[0] == "PASS"
    # Predicate failure is never masked
    assert apply_settle_policy("FAIL", "X", "a", "s", unsettled)[:2] == ("FAIL", "X")
    assert apply_settle_policy("PASS", None, None, "ok", {"settled": True, "reason": "settled"})[0] == "PASS"


# ---------------------------------------------------------------- async judge
def _moving_world(monkeypatch: pytest.MonkeyPatch, clock: _Clock, *, settle_at: float, spin: bool = False) -> None:
    def _pose(prim: str) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        if prim == "/World/table":
            return (0.0, 0.0, 0.0), IDENT
        t = clock.now_seconds()
        if spin:
            ang = math.radians(90.0 * t)
            return (0.0, 0.0, 0.5), (0.0, 0.0, math.sin(ang / 2), math.cos(ang / 2))
        z = 0.5 + max(0.0, settle_at - t) * 0.5
        return (0.0, 0.0, z), IDENT

    monkeypatch.setattr(judge_mod, "get_entity_pose_world_service", _pose)


def test_post_hook_never_blocks_and_window_resolves_later(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock(scale=10.0)
    _moving_world(monkeypatch, clock, settle_at=1.0)
    ctx = _ctx(_Iface(), clock)
    judge = TaskQueueJudge(_spec([_place_rule()]), task_key="t", scene="default", interface=ctx.interface)
    blk = _blk("dual_arm.place", "place_box")
    judge.pre_block_hook(ctx, blk)
    t_wall = time.monotonic()
    judge.post_block_hook(ctx, blk)
    assert time.monotonic() - t_wall < 0.05  # no settle sleep in the queue thread
    rep = judge.finalize()
    assert rep.status == "PASS"
    chk = rep.checks[0]
    assert chk.metrics["settle"]["settled"] is True
    assert chk.metrics["settle"]["waited_s"] >= 0.9  # had to wait for the drop to finish
    assert rep.judge_mode == "async" and rep.judge_trace[0]["windowed"] is True
    assert rep.async_stats["post_hook_wall_ms_max"] < 50.0


@pytest.mark.parametrize(
    ("policy", "expected"),
    [("warn", "WARN"), ("ignore", "PASS"), ("fail", "FAIL")],
)
def test_on_not_settled_policies(monkeypatch: pytest.MonkeyPatch, policy: str, expected: str) -> None:
    clock = _Clock(scale=20.0)
    _moving_world(monkeypatch, clock, settle_at=0.0, spin=True)
    ctx = _ctx(_Iface(), clock)
    rule = _place_rule(on_not_settled=policy, settle_timeout_s=0.6)
    judge = TaskQueueJudge(_spec([rule]), task_key="t", scene="default", interface=ctx.interface)
    blk = _blk("dual_arm.place", "place_box")
    judge.pre_block_hook(ctx, blk)
    judge.post_block_hook(ctx, blk)
    rep = judge.finalize()
    assert rep.checks[0].status == expected
    assert rep.checks[0].metrics["settle"]["reason"] == "timeout"


def test_fail_fast_is_deferred_to_next_block_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock(scale=10.0)
    monkeypatch.setattr(judge_mod, "get_entity_pose_world_service", lambda _p: ((2.0, 0.0, 0.5), IDENT))
    ctx = _ctx(_Iface(), clock)
    judge = TaskQueueJudge(_spec([_place_rule()], fail_fast=True), task_key="t", scene="default", interface=ctx.interface)
    blk = _blk("dual_arm.place", "place_box")
    judge.pre_block_hook(ctx, blk)
    judge.post_block_hook(ctx, blk)  # must not raise
    deadline = time.monotonic() + 3.0
    while judge.pending_abort() is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert judge.pending_abort() is not None
    with pytest.raises(JudgeAbortError) as exc:
        judge.pre_block_hook(ctx, _blk("nav.navigate_relative", "exit"))
    assert exc.value.failure_code == "OBJECT_OUTSIDE_TARGET_REGION"
    assert judge.finalize().status == "FAIL"


def test_window_truncated_when_next_block_manipulates_object(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock(scale=1.0)
    _moving_world(monkeypatch, clock, settle_at=0.9)  # still sliding (inside region) when truncated
    ctx = _ctx(_Iface(), clock)
    judge = TaskQueueJudge(_spec([_place_rule(settle_timeout_s=50.0)]), task_key="t", scene="default", interface=ctx.interface)
    blk = _blk("dual_arm.place", "place_box")
    judge.pre_block_hook(ctx, blk)
    judge.post_block_hook(ctx, blk)
    time.sleep(0.25)
    judge.pre_block_hook(ctx, _blk("dual_arm.carry", "carry_again", held_object_key="box"))
    rep = judge.finalize()
    assert rep.checks[0].metrics["settle"]["reason"] == "truncated"
    assert rep.checks[0].status == "WARN"


def test_instant_grasp_rule_evaluated_async(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock(scale=10.0)
    monkeypatch.setattr(judge_mod, "get_entity_pose_world_service", lambda _p: ((0.0, 0.0, 0.5), IDENT))
    iface = _Iface(0.01, 0.4)  # left closed on nothing
    ctx = _ctx(iface, clock)
    rule = {"name": "grasp_box", "after_block": "dual_arm.carry", "check": "grasp", "object_key": "box"}
    judge = TaskQueueJudge(_spec([rule], fail_fast=True), task_key="t", scene="default", interface=iface)
    blk = _blk("dual_arm.carry")
    judge.pre_block_hook(ctx, blk)
    judge.post_block_hook(ctx, blk)
    iface.latest_joint_state["positions"] = [0.04, 0.04]  # gripper changes after t0 must not matter
    rep = judge.finalize()
    assert rep.checks[0].failure_code == "GRASP_MISSED_EMPTY"


def test_runner_raises_async_abort_on_following_block(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock(scale=10.0)
    monkeypatch.setattr(judge_mod, "get_entity_pose_world_service", lambda _p: ((0.0, 0.0, 0.5), IDENT))
    iface = _Iface(0.01, 0.35)
    ctx = _ctx(iface, clock)
    ctx.robot_cfg = SimpleNamespace(arrival_timeout=3.0, arrival_poll=0.05, gripper_action_wait=0.2)
    ctx.task_cfg = None
    ctx.current_block = None
    executed: list[str] = []

    def _skill(name: str):
        def _fn(_ctx: Any, _p: Any):
            executed.append(name)
            time.sleep(0.15)  # give the worker time to evaluate the previous block
            return [], ExecutionMeta(send_mode=SendMode.UNSTAMPED, frame_id="base_link")

        return _fn

    monkeypatch.setattr(runner_mod, "build_queue_runtime_context", lambda **_kw: ctx)
    monkeypatch.setattr(runner_mod, "get_skill", _skill)
    rule = {"name": "grasp_box", "after_block": "dual_arm.carry", "check": "grasp", "object_key": "box"}

    with pytest.raises(JudgeAbortError):
        runner_mod.run_task_queue_on_connected_interface(
            interface=iface,
            sim_time=clock,
            robot_cfg=ctx.robot_cfg,
            runtime=SimpleNamespace(single_arm=None),
            blocks=[
                {"skill": "dual_arm.carry"},
                {"skill": "joint.movej_to_config", "id": "lift"},
                {"skill": "joint.movej_to_config", "id": "never"},
            ],
            reset_env=False,
            judge_spec=_spec([rule], fail_fast=True),
            task_key="t",
            scene="default",
        )
    runner_mod.wait_background_judge_finalizers(timeout=10.0)
    assert executed[0] == "dual_arm.carry"
    # The FAIL verdict of block 1 aborts at the next block boundary (block 2 at the latest).
    assert len(executed) <= 2


def test_env_mode_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAC_JUDGE_MODE", "off")
    assert _spec([_place_rule()]).enabled is False
    monkeypatch.setenv("RAC_JUDGE_MODE", "blocking")
    assert _spec([_place_rule()]).mode == "blocking"
    monkeypatch.delenv("RAC_JUDGE_MODE")
    assert _spec([_place_rule()]).mode == "async"


# ---------------------------------------------------------------- offline rejudge
def _write_take(tmp_path: Path, *, settle_at: float, ros_offset: float = 5.0) -> Path:
    take = tmp_path / "take"
    take.mkdir()
    times = np.arange(0.0, 6.0, 1.0 / 60.0)
    paths = np.array(["/World/box"], dtype=object)
    tf = np.zeros((len(times), 1, 7), dtype=np.float32)
    for i, t in enumerate(times):
        z = 0.5 + max(0.0, settle_at - t) * 0.5
        tf[i, 0] = (0.0, 0.0, z, 0.0, 0.0, 0.0, 1.0)
    np.savez(take / "stage_track.npz", paths=paths, sim_times=times, transforms=tf)
    cues = {
        "meta": {"total_sim_s": float(times[-1])},
        "cues": [
            {"sim_time": 1.0, "ros_sim_time": 1.0 + ros_offset, "block_id": "place_box", "skill": "dual_arm.place", "phase": "post", "segment": 0},
        ],
    }
    (take / "cues.json").write_text(json.dumps(cues), encoding="utf-8")
    return take


def test_rejudge_offline_matches_and_retunes(tmp_path: Path) -> None:
    take = _write_take(tmp_path, settle_at=2.0)
    report = {
        "task_key": "t",
        "scene": "default",
        "status": "PASS",
        "judge_trace": [
            {
                "rule": "placed_box",
                "check": "place",
                "after_block": "place_box",
                "block": "place_box",
                "t0_sim": 6.0,  # ros time -> take time 1.0
                "object_prim": "/World/box",
                "grips": [1.0, 1.0],
                "arms": ["left", "right"],
                "windowed": True,
                "params": _place_rule(),
                "status": "PASS",
            }
        ],
    }
    out = rejudge_take(take, [report])
    entry = out["rules"][0]
    assert entry["offline_status"] == "PASS"
    assert entry["settle"]["settled"] is True and entry["settle"]["waited_s"] >= 0.9
    # Retune: a short window no longer reaches settle -> WARN under default policy.
    out2 = rejudge_take(take, [report], rule_overrides={"placed_box": {"settle_timeout_s": 0.5}})
    assert out2["rules"][0]["offline_status"] == "WARN"
    assert out2["rules"][0]["changed"] is True
