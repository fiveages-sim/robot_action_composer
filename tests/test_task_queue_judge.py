"""Unit tests for declarative TaskQueueJudge and Siemens blade judge rules."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from robot_action_composer.motion_generation.sequence.cartesian_stages import SendMode
from robot_action_composer.sim_backend import base as sim_backend_base
from robot_action_composer.task_runtime import judge as judge_mod
from robot_action_composer.task_runtime import runner as runner_mod
from robot_action_composer.task_runtime.judge import (
    TaskQueueJudge,
    resolve_task_judge_spec,
)
from robot_action_composer.task_runtime.stream.judge import JudgeAbortError
from robot_action_composer.task_runtime.types import ExecutionMeta


@pytest.fixture(autouse=True)
def _isolate_sim_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent unit tests from blocking on live ROS2 sim_control services.

    This module pins the legacy synchronous judge (``mode: blocking``); the async
    observer semantics are covered by ``test_judge_async.py``.
    """
    monkeypatch.setattr(sim_backend_base, "get_sim_backend", lambda: None)
    monkeypatch.setenv("RAC_JUDGE_MODE", "blocking")


def _q_axis(axis: tuple[float, float, float], deg: float) -> tuple[float, float, float, float]:
    rad = math.radians(deg) * 0.5
    s = math.sin(rad)
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(rad))


def _q_mul(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


class _FakeGripperHandler:
    def __init__(self, lo: float = 0.0, hi: float = 0.038372) -> None:
        self.config = SimpleNamespace(gripper_min_position=lo, gripper_max_position=hi)
        self.position_history = [0.0]


class _FakeInterface:
    def __init__(self, l_frac: float = 0.35, r_frac: float = 0.40) -> None:
        self.left_gripper_handler = _FakeGripperHandler()
        self.right_gripper_handler = _FakeGripperHandler()
        self.latest_joint_state: dict[str, Any] = {
            "names": ["left_gripper_joint", "right_gripper_joint"],
            "positions": [l_frac * 0.038372, r_frac * 0.038372],
        }
        self.fsm_commands: list[Any] = []

    def set_grippers(self, l_frac: float, r_frac: float) -> None:
        self.latest_joint_state["positions"] = [l_frac * 0.038372, r_frac * 0.038372]

    def send_fsm_command(self, cmd: Any) -> None:
        self.fsm_commands.append(cmd)


def _make_ctx(iface: _FakeInterface) -> SimpleNamespace:
    return SimpleNamespace(
        interface=iface,
        active_object="wind_turbo_blade",
        objects={
            "wind_turbo_blade": {"object_prim_path": "/World/blade"},
            "bg_cube": {"object_prim_path": "/World/table"},
        },
    )


def _block(skill: str, block_id: str = "") -> SimpleNamespace:
    return SimpleNamespace(id=block_id or skill, skill=skill)


def test_resolve_task_judge_spec_merges_preset_rule_overrides() -> None:
    task_entry = {
        "judge": {
            "enabled": True,
            "fail_fast": True,
            "rules": [
                {
                    "name": "grasp_blade",
                    "after_block": "dual_arm.parallel_pick",
                    "check": "grasp",
                    "lift_min_m": 0.10,
                },
                {
                    "name": "place_on_workbench",
                    "after_block": "place_on_cube",
                    "check": "place",
                    "expected_object_up_axis": "-z",
                },
            ],
        },
        "scene_presets": {
            "default": {},
            "angle180": {
                "judge": {
                    "fail_fast": False,
                    "rule_overrides": {
                        "place_on_workbench": {"expected_object_up_axis": "-y"},
                    },
                }
            },
        },
    }

    spec_def = resolve_task_judge_spec(task_entry, scene="default")
    assert spec_def.enabled is True
    assert spec_def.fail_fast is True
    assert spec_def.rules[1].params["expected_object_up_axis"] == "-z"

    spec_180 = resolve_task_judge_spec(task_entry, scene="angle180")
    assert spec_180.fail_fast is False
    assert spec_180.rules[0].params["lift_min_m"] == 0.10
    assert spec_180.rules[1].params["expected_object_up_axis"] == "-y"


def test_task_judge_grasp_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    world_poses: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = {
        "/World/blade": ((-0.79, 0.81, 0.86), (0.0, 0.0, 0.0, 1.0)),
    }
    monkeypatch.setattr(judge_mod, "get_entity_pose_world_service", lambda p: world_poses[p])
    iface = _FakeInterface()
    ctx = _make_ctx(iface)

    spec = resolve_task_judge_spec(
        {
            "judge": {
                "enabled": True,
                "fail_fast": True,
                "rules": [
                    {
                        "name": "bimanual_grasp_blade",
                        "after_block": "dual_arm.parallel_pick",
                        "check": "grasp",
                        "arms": ["left", "right"],
                        "grip_min_closed": 0.04,
                        "grip_max_closed": 0.75,
                        "lift_min_m": 0.15,
                        "max_orient_drift_deg": 25.0,
                    }
                ],
            }
        },
        scene="default",
    )

    # 1. PASS when both arms closed on object, lifted >= 0.15m, small drift
    judge = TaskQueueJudge(spec, task_key="transfer_blade", scene="default", interface=iface)
    blk = _block("dual_arm.parallel_pick")
    judge.pre_block_hook(ctx, blk)
    world_poses["/World/blade"] = ((-0.79, 0.81, 1.12), _q_axis((1.0, 0.0, 0.0), 5.0))
    iface.set_grippers(0.30, 0.42)
    judge.post_block_hook(ctx, blk)
    rep = judge.finalize()
    assert rep.status == "PASS"

    # 2. FAIL GRASP_MISSED_EMPTY when left gripper closes completely empty (0.0)
    judge_empty = TaskQueueJudge(spec, interface=iface)
    world_poses["/World/blade"] = ((-0.79, 0.81, 0.86), (0.0, 0.0, 0.0, 1.0))
    judge_empty.pre_block_hook(ctx, blk)
    world_poses["/World/blade"] = ((-0.79, 0.81, 1.10), (0.0, 0.0, 0.0, 1.0))
    iface.set_grippers(0.01, 0.40)
    with pytest.raises(JudgeAbortError) as exc_info:
        judge_empty.post_block_hook(ctx, blk)
    assert exc_info.value.failure_code == "GRASP_MISSED_EMPTY"

    # 3. FAIL TARGET_NOT_LIFTED when blade stays on box
    judge_nolift = TaskQueueJudge(spec, interface=iface)
    world_poses["/World/blade"] = ((-0.79, 0.81, 0.86), (0.0, 0.0, 0.0, 1.0))
    judge_nolift.pre_block_hook(ctx, blk)
    iface.set_grippers(0.30, 0.40)
    world_poses["/World/blade"] = ((-0.79, 0.81, 0.89), (0.0, 0.0, 0.0, 1.0))
    with pytest.raises(JudgeAbortError) as exc_nolift:
        judge_nolift.post_block_hook(ctx, blk)
    assert exc_nolift.value.failure_code == "TARGET_NOT_LIFTED"

    # 4. FAIL GRASP_UNSTABLE_TILT when one arm drops end and blade tilts 45 deg
    judge_tilt = TaskQueueJudge(spec, interface=iface)
    world_poses["/World/blade"] = ((-0.79, 0.81, 0.86), (0.0, 0.0, 0.0, 1.0))
    judge_tilt.pre_block_hook(ctx, blk)
    iface.set_grippers(0.30, 0.40)
    world_poses["/World/blade"] = ((-0.79, 0.81, 1.10), _q_axis((0.0, 1.0, 0.0), 45.0))
    with pytest.raises(JudgeAbortError) as exc_tilt:
        judge_tilt.post_block_hook(ctx, blk)
    assert exc_tilt.value.failure_code == "GRASP_UNSTABLE_TILT"


def test_task_judge_rotation_and_held_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    q_start = _q_mul(_q_axis((0.0, 0.0, 1.0), 180.0), _q_axis((1.0, 0.0, 0.0), 90.0))
    world_poses: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = {
        "/World/blade": ((0.06, -1.25, 1.05), q_start),
    }
    monkeypatch.setattr(judge_mod, "get_entity_pose_world_service", lambda p: world_poses[p])
    iface = _FakeInterface(0.28, 0.35)
    ctx = _make_ctx(iface)

    spec = resolve_task_judge_spec(
        {
            "judge": {
                "enabled": True,
                "fail_fast": True,
                "rules": [
                    {
                        "name": "rotate_blade_90",
                        "after_block": "rotate_90",
                        "check": "rotation",
                        "axis_in_object": [1.0, 0.0, 0.0],
                        "expected_delta_deg": 90.0,
                        "angle_tol_deg": 22.0,
                        "axis_tol_deg": 25.0,
                        "signed": True,
                        "require_held": True,
                    },
                    {
                        "name": "held_after_nav",
                        "after_block": "nav_to_bg_cube",
                        "check": "held",
                        "min_z_m": 0.85,
                    },
                ],
            }
        },
        scene="default",
    )

    rot_blk = _block("single_arm.move_relative", "rotate_90")
    nav_blk = _block("nav.navigate_to_object", "nav_to_bg_cube")

    # 1. PASS: +90 deg about blade +X, followed by held check at z=1.10m
    judge = TaskQueueJudge(spec, interface=iface)
    judge.pre_block_hook(ctx, rot_blk)
    world_poses["/World/blade"] = ((0.06, -1.25, 1.12), _q_mul(q_start, _q_axis((1.0, 0.0, 0.0), 90.0)))
    judge.post_block_hook(ctx, rot_blk)
    judge.pre_block_hook(ctx, nav_blk)
    judge.post_block_hook(ctx, nav_blk)
    assert judge.finalize().status == "PASS"

    # 2. FAIL ROTATION_FAILED: under-rotated (40 deg)
    judge_short = TaskQueueJudge(spec, interface=iface)
    world_poses["/World/blade"] = ((0.06, -1.25, 1.05), q_start)
    judge_short.pre_block_hook(ctx, rot_blk)
    world_poses["/World/blade"] = ((0.06, -1.25, 1.10), _q_mul(q_start, _q_axis((1.0, 0.0, 0.0), 40.0)))
    with pytest.raises(JudgeAbortError) as exc_short:
        judge_short.post_block_hook(ctx, rot_blk)
    assert exc_short.value.failure_code == "ROTATION_FAILED"

    # 3. FAIL ROTATION_FAILED: rotated around wrong axis (Z instead of X)
    judge_axis = TaskQueueJudge(spec, interface=iface)
    world_poses["/World/blade"] = ((0.06, -1.25, 1.05), q_start)
    judge_axis.pre_block_hook(ctx, rot_blk)
    world_poses["/World/blade"] = ((0.06, -1.25, 1.10), _q_mul(q_start, _q_axis((0.0, 0.0, 1.0), 90.0)))
    with pytest.raises(JudgeAbortError) as exc_axis:
        judge_axis.post_block_hook(ctx, rot_blk)
    assert exc_axis.value.failure_code == "ROTATION_FAILED"

    # 4. FAIL TARGET_DROPPED on held check if blade falls to floor (z=0.10m)
    judge_drop = TaskQueueJudge(spec, interface=iface)
    judge_drop.pre_block_hook(ctx, nav_blk)
    world_poses["/World/blade"] = ((0.06, -1.25, 0.10), q_start)
    with pytest.raises(JudgeAbortError) as exc_drop:
        judge_drop.post_block_hook(ctx, nav_blk)
    assert exc_drop.value.failure_code == "TARGET_DROPPED"


def test_task_judge_rotation_with_expected_up_axis_accepts_pre_tilted_flip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Blade stands near 270 deg (-y up: q_yaw180 * Rx(270)) and gets pre-tilted +32 deg during pick,
    # then finishes flip near 360 deg (+z up) with delta=+58 deg.
    q_270 = _q_mul(_q_axis((0.0, 0.0, 1.0), 180.0), _q_axis((1.0, 0.0, 0.0), 270.0))
    q_360 = _q_axis((0.0, 0.0, 1.0), 180.0)
    q_pre_tilted = _q_mul(q_270, _q_axis((1.0, 0.0, 0.0), 32.0))
    q_after_ok = _q_mul(q_360, _q_axis((1.0, 0.0, 0.0), 4.0))

    world_poses: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = {
        "/World/blade": ((0.30, -1.43, 0.91), q_pre_tilted),
    }
    monkeypatch.setattr(judge_mod, "get_entity_pose_world_service", lambda p: world_poses[p])
    iface = _FakeInterface(0.30, 0.45)
    ctx = _make_ctx(iface)
    rot_blk = _block("single_arm.move_relative", "rotate_90")

    spec = resolve_task_judge_spec(
        {
            "judge": {
                "enabled": True,
                "fail_fast": True,
                "rules": [
                    {
                        "name": "rotate_blade_90",
                        "after_block": "rotate_90",
                        "check": "rotation",
                        "axis_in_object": [1.0, 0.0, 0.0],
                        "expected_delta_deg": 90.0,
                        "angle_tol_deg": 22.0,
                        "axis_tol_deg": 25.0,
                        "expected_object_up_axis": "+z",
                        "up_axis_tol_deg": 22.0,
                        "min_delta_deg": 35.0,
                        "signed": True,
                    }
                ],
            }
        },
        scene="default",
    )

    # 1. PASS: pre-tilted +32 deg -> lands within 4 deg of +z up with delta=+62 deg (>= 35 deg)
    judge_ok = TaskQueueJudge(spec, interface=iface)
    judge_ok.pre_block_hook(ctx, rot_blk)
    world_poses["/World/blade"] = ((0.30, -1.43, 0.91), q_after_ok)
    judge_ok.post_block_hook(ctx, rot_blk)
    report = judge_ok.finalize()
    assert report.status == "PASS"
    assert report.checks[0].metrics["up_axis_err_deg"] <= 22.0

    # 2. FAIL: real stall at 142 deg (from 90 deg, delta=+52 deg, target +z up_err=38 deg > 22 deg)
    q_90 = _q_mul(_q_axis((0.0, 0.0, 1.0), 180.0), _q_axis((1.0, 0.0, 0.0), 90.0))
    world_poses["/World/blade"] = ((0.30, -1.43, 0.91), q_90)
    judge_stall = TaskQueueJudge(spec, interface=iface)
    judge_stall.pre_block_hook(ctx, rot_blk)
    world_poses["/World/blade"] = ((0.30, -1.43, 0.91), _q_mul(q_90, _q_axis((1.0, 0.0, 0.0), 52.0)))
    with pytest.raises(JudgeAbortError) as exc_stall:
        judge_stall.post_block_hook(ctx, rot_blk)
    assert exc_stall.value.failure_code == "ROTATION_FAILED"

    # 3. FAIL: delta=+5 deg (< min_delta_deg=35 deg) even if near +z up
    world_poses["/World/blade"] = ((0.30, -1.43, 0.91), _q_mul(q_360, _q_axis((1.0, 0.0, 0.0), -2.0)))
    judge_tiny = TaskQueueJudge(spec, interface=iface)
    judge_tiny.pre_block_hook(ctx, rot_blk)
    world_poses["/World/blade"] = ((0.30, -1.43, 0.91), _q_mul(q_360, _q_axis((1.0, 0.0, 0.0), 3.0)))
    with pytest.raises(JudgeAbortError) as exc_tiny:
        judge_tiny.post_block_hook(ctx, rot_blk)
    assert exc_tiny.value.failure_code == "ROTATION_FAILED"


def test_task_judge_place_checks_up_axis_offset_and_grippers_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    q_up_pos_y = _q_mul(_q_axis((0.0, 0.0, 1.0), 180.0), _q_axis((1.0, 0.0, 0.0), 90.0))
    world_poses: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = {
        "/World/blade": ((0.06, -1.25, 0.93), q_up_pos_y),
        "/World/table": ((0.06, -1.55, 0.70), (0.0, 0.0, 0.0, 1.0)),
    }
    monkeypatch.setattr(judge_mod, "get_entity_pose_world_service", lambda p: world_poses[p])
    iface = _FakeInterface(1.0, 1.0)
    ctx = _make_ctx(iface)

    spec = resolve_task_judge_spec(
        {
            "judge": {
                "enabled": True,
                "fail_fast": True,
                "rules": [
                    {
                        "name": "place_on_workbench",
                        "after_block": "place_on_cube",
                        "check": "place",
                        "reference_object_key": "bg_cube",
                        "target_offset_xyz": [0.0, 0.30, 0.20],
                        "tol_xy_m": 0.45,
                        "min_z_offset_m": 0.05,
                        "max_z_offset_m": 0.35,
                        "expected_object_up_axis": "+y",
                        "up_axis_tol_deg": 22.0,
                        "require_grippers_open": True,
                        "grip_open_min": 0.70,
                    }
                ],
            }
        },
        scene="default",
    )
    place_blk = _block("dual_arm.place", "place_on_cube")

    # 1. PASS on workbench with +y up and grippers open
    judge = TaskQueueJudge(spec, interface=iface)
    judge.post_block_hook(ctx, place_blk)
    assert judge.finalize().status == "PASS"

    # 2. FAIL PLACE_WRONG_ORIENTATION when still flat (+z up instead of +y up)
    world_poses["/World/blade"] = ((0.06, -1.25, 0.93), (0.0, 0.0, 0.0, 1.0))
    judge_ori = TaskQueueJudge(spec, interface=iface)
    with pytest.raises(JudgeAbortError) as exc_ori:
        judge_ori.post_block_hook(ctx, place_blk)
    assert exc_ori.value.failure_code == "PLACE_WRONG_ORIENTATION"

    # 3. FAIL PLACEMENT_OUT_OF_TOLERANCE when dropped off workbench
    world_poses["/World/blade"] = ((0.06, -1.25, 0.12), q_up_pos_y)
    judge_pos = TaskQueueJudge(spec, interface=iface)
    with pytest.raises(JudgeAbortError) as exc_pos:
        judge_pos.post_block_hook(ctx, place_blk)
    assert exc_pos.value.failure_code == "PLACEMENT_OUT_OF_TOLERANCE"

    # 4. FAIL GRIPPER_NOT_OPEN_AFTER_PLACE when one gripper fails to open
    world_poses["/World/blade"] = ((0.06, -1.25, 0.93), q_up_pos_y)
    iface.set_grippers(1.0, 0.20)
    judge_grip = TaskQueueJudge(spec, interface=iface)
    with pytest.raises(JudgeAbortError) as exc_grip:
        judge_grip.post_block_hook(ctx, place_blk)
    assert exc_grip.value.failure_code == "GRIPPER_NOT_OPEN_AFTER_PLACE"


def test_runner_executes_task_queue_judge_and_aborts_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world_poses: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = {
        "/World/blade": ((-0.79, 0.81, 0.86), (0.0, 0.0, 0.0, 1.0)),
    }
    monkeypatch.setattr(judge_mod, "get_entity_pose_world_service", lambda p: world_poses[p])
    iface = _FakeInterface(0.01, 0.35)  # left gripper closed empty -> triggers GRASP_MISSED_EMPTY

    fake_ctx = _make_ctx(iface)
    fake_ctx.sim_time = SimpleNamespace(sleep=lambda _s: None, now_seconds=lambda: 0.0)
    fake_ctx.robot_cfg = SimpleNamespace(arrival_timeout=3.0, arrival_poll=0.05, gripper_action_wait=0.2)
    fake_ctx.task_cfg = None
    fake_ctx.current_block = None
    monkeypatch.setattr(runner_mod, "build_queue_runtime_context", lambda **_kw: fake_ctx)
    monkeypatch.setattr(runner_mod, "get_skill", lambda _name: (lambda _ctx, _p: ([], ExecutionMeta(send_mode=SendMode.UNSTAMPED, frame_id="base_link"))))

    spec = resolve_task_judge_spec(
        {
            "judge": {
                "enabled": True,
                "fail_fast": True,
                "rules": [
                    {
                        "name": "bimanual_grasp_blade",
                        "after_block": "dual_arm.parallel_pick",
                        "check": "grasp",
                        "lift_min_m": 0.15,
                    }
                ],
            }
        },
        scene="default",
    )

    with pytest.raises(JudgeAbortError) as exc_info:
        runner_mod.run_task_queue_on_connected_interface(
            interface=iface,
            sim_time=fake_ctx.sim_time,
            robot_cfg=fake_ctx.robot_cfg,
            runtime=SimpleNamespace(single_arm=None),
            blocks=[{"skill": "dual_arm.parallel_pick"}],
            reset_env=False,
            judge_spec=spec,
            task_key="transfer_blade",
            scene="default",
        )
    assert exc_info.value.failure_code == "GRASP_MISSED_EMPTY"


def test_task_judge_waits_for_motion_settle_before_eval_rotation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    q_270 = _q_mul(_q_axis((0.0, 0.0, 1.0), 180.0), _q_axis((1.0, 0.0, 0.0), 270.0))
    now_t = {"t": 0.0}

    def fake_sleep(dt: float) -> None:
        now_t["t"] += float(dt)

    # Simulate live trajectory: at t=0.0, mid-rotation (59.6 deg); finishes 90 deg at t=0.45s
    iface = _FakeInterface(0.30, 0.45)
    iface.latest_joint_state["names"] = ["left_joint4", "right_joint4", "left_gripper_joint", "right_gripper_joint"]
    iface.latest_joint_state["positions"] = [0.0, 0.0, 0.30 * 0.038372, 0.45 * 0.038372]

    def fake_get_pose(prim: str) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        del prim
        t = now_t["t"]
        if t < 0.01:
            ang = 0.0 if now_t["t"] == 0.0 and not pre_done["ok"] else 59.6
        elif t < 0.45:
            ang = 59.6 + (90.0 - 59.6) * (t / 0.45)
        else:
            ang = 90.0
        arm_v = 0.35 if t < 0.45 else 0.01
        iface.latest_joint_state["velocities"] = [arm_v, arm_v, 0.0, 0.0]
        return ((0.30, -1.43, 0.91), _q_mul(q_270, _q_axis((1.0, 0.0, 0.0), ang)))

    pre_done = {"ok": False}
    monkeypatch.setattr(judge_mod, "get_entity_pose_world_service", fake_get_pose)

    ctx = _make_ctx(iface)
    ctx.sim_time = SimpleNamespace(sleep=fake_sleep, now_seconds=lambda: now_t["t"])
    rot_blk = _block("single_arm.move_relative", "rotate_90")

    spec = resolve_task_judge_spec(
        {
            "judge": {
                "enabled": True,
                "fail_fast": True,
                "rules": [
                    {
                        "name": "rotate_blade_90",
                        "after_block": "rotate_90",
                        "check": "rotation",
                        "axis_in_object": [1.0, 0.0, 0.0],
                        "expected_delta_deg": 90.0,
                        "angle_tol_deg": 22.0,
                        "axis_tol_deg": 25.0,
                        "expected_object_up_axis": "+z",
                        "up_axis_tol_deg": 22.0,
                        "min_delta_deg": 35.0,
                        "signed": True,
                    }
                ],
            }
        },
        scene="default",
    )

    # 1. Mid-motion timeout recovery: post_block_hook starts while moving at +59.6deg, waits -> PASS at +90deg
    judge = TaskQueueJudge(spec, interface=iface)
    judge.pre_block_hook(ctx, rot_blk)
    pre_done["ok"] = True
    judge.post_block_hook(ctx, rot_blk)
    report = judge.finalize()
    assert report.status == "PASS"
    assert now_t["t"] >= 0.45

    # 2. True stall: already settled at +36deg -> exits settle quickly (not burning 6.0s) and FAILS
    now_stall = {"t": 0.0}
    iface.latest_joint_state["velocities"] = [0.01, 0.01, 0.0, 0.0]
    stall_pre = {"ok": False}

    def fake_pose_stall(prim: str) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        del prim
        ang = 0.0 if not stall_pre["ok"] else 36.0
        return ((0.30, -1.43, 0.91), _q_mul(q_270, _q_axis((1.0, 0.0, 0.0), ang)))

    monkeypatch.setattr(judge_mod, "get_entity_pose_world_service", fake_pose_stall)
    ctx_stall = _make_ctx(iface)
    ctx_stall.sim_time = SimpleNamespace(
        sleep=lambda dt: now_stall.__setitem__("t", now_stall["t"] + float(dt)),
        now_seconds=lambda: now_stall["t"],
    )
    judge_stall = TaskQueueJudge(spec, interface=iface)
    judge_stall.pre_block_hook(ctx_stall, rot_blk)
    stall_pre["ok"] = True
    with pytest.raises(JudgeAbortError) as exc_stall:
        judge_stall.post_block_hook(ctx_stall, rot_blk)
    assert exc_stall.value.failure_code == "ROTATION_FAILED"
    assert now_stall["t"] < 1.0  # settled in 2 polls (~0.30s), did not wait 6.0s timeout

    # 3. Constant mock clock safety: now_seconds always returns 0.0 -> exits without looping
    sleep_calls = {"n": 0}
    ctx_const = _make_ctx(iface)
    ctx_const.sim_time = SimpleNamespace(
        sleep=lambda _dt: sleep_calls.__setitem__("n", sleep_calls["n"] + 1),
        now_seconds=lambda: 0.0,
    )
    stall_pre["ok"] = False
    judge_const = TaskQueueJudge(spec, interface=iface)
    judge_const.pre_block_hook(ctx_const, rot_blk)
    stall_pre["ok"] = True
    with pytest.raises(JudgeAbortError):
        judge_const.post_block_hook(ctx_const, rot_blk)
    assert sleep_calls["n"] == 1


class _FakeArmPoseHandler:
    def __init__(self, pos: tuple[float, float, float], quat: tuple[float, float, float, float]) -> None:
        self._pos = pos
        self._quat = quat
        self._target = (pos, quat)

    def set_pose(self, pos: tuple[float, float, float], quat: tuple[float, float, float, float]) -> None:
        self._pos = pos
        self._quat = quat

    def set_target(self, pos: tuple[float, float, float], quat: tuple[float, float, float, float]) -> None:
        self._target = (pos, quat)

    def _to_msg(self, pos: tuple[float, float, float], quat: tuple[float, float, float, float]) -> SimpleNamespace:
        return SimpleNamespace(
            position=SimpleNamespace(x=pos[0], y=pos[1], z=pos[2]),
            orientation=SimpleNamespace(x=quat[0], y=quat[1], z=quat[2], w=quat[3]),
        )

    def get_pose(self) -> SimpleNamespace:
        return self._to_msg(self._pos, self._quat)

    def get_target_pose(self) -> SimpleNamespace:
        return self._to_msg(*self._target)

    def get_frame_id(self) -> str:
        return "world"


def test_in_hand_slip_warn_and_fail_and_block_telemetry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    iface = _FakeInterface(0.30, 0.35)
    iface.left_arm_handler = _FakeArmPoseHandler((0.20, -1.20, 1.00), (0.0, 0.0, 0.0, 1.0))
    iface.right_arm_handler = _FakeArmPoseHandler((-0.20, -1.20, 1.00), (0.0, 0.0, 0.0, 1.0))
    # Include W2 wrist joints near the j67 octagon boundary (|j6|=56deg, |j7|=53deg -> 1.025*56+53 = 110.4 -> margin 0.1deg)
    iface.latest_joint_state = {
        "names": ["left_gripper_joint", "right_gripper_joint", "left_joint6", "left_joint7", "right_joint6", "right_joint7"],
        "positions": [0.30 * 0.038372, 0.35 * 0.038372, math.radians(56.0), math.radians(53.0), math.radians(10.0), math.radians(10.0)],
    }

    poses = {
        "/World/blade": ((0.0, -1.20, 0.85), (0.0, 0.0, 0.0, 1.0)),
        "/World/base": ((0.06, -0.64, 0.0), (0.0, 0.0, 0.0, 1.0)),
    }
    monkeypatch.setattr(judge_mod, "get_entity_pose_world_service", lambda p: poses[p])

    ctx = _make_ctx(iface)
    ctx.base_link_entity_path = "/World/base"
    ctx.frame_id = "world"

    spec = resolve_task_judge_spec(
        {
            "judge": {
                "enabled": True,
                "fail_fast": False,
                "monitor_hz": 0.0,
                "diag_dir": str(tmp_path / "diag"),
                "rules": [
                    {"name": "grasp_blade", "after_block": "pick", "check": "grasp", "lift_min_m": 0.10},
                    {
                        "name": "held_warn",
                        "after_block": "carry_1",
                        "check": "held",
                        "warn_in_hand_slip_m": 0.010,
                        "max_in_hand_slip_m": 0.025,
                    },
                    {
                        "name": "slip_fail",
                        "after_block": "carry_2",
                        "check": "slip",
                        "max_in_hand_slip_m": 0.020,
                        "max_in_hand_slip_deg": 10.0,
                    },
                ],
            }
        },
        scene="default",
    )

    judge = TaskQueueJudge(spec, task_key="transfer_blade", scene="default", interface=iface)

    # 1. Pick block: lift blade by +0.15m -> PASS and capture grasp reference T_ee_obj
    pick_blk = _block("dual_arm.parallel_pick", "pick")
    judge.pre_block_hook(ctx, pick_blk)
    poses["/World/blade"] = ((0.0, -1.20, 1.00), (0.0, 0.0, 0.0, 1.0))
    judge.post_block_hook(ctx, pick_blk)

    # 2. Carry 1: hands move +0.10m in Z, blade lags by 15mm -> WARN (> 10mm, <= 25mm); base moves 0.05m
    carry1 = _block("dual_arm.bimanual_align", "carry_1")
    judge.pre_block_hook(ctx, carry1)
    iface.left_arm_handler.set_pose((0.20, -1.20, 1.10), (0.0, 0.0, 0.0, 1.0))
    iface.right_arm_handler.set_pose((-0.20, -1.20, 1.10), (0.0, 0.0, 0.0, 1.0))
    poses["/World/blade"] = ((0.0, -1.20, 1.085), (0.0, 0.0, 0.0, 1.0))
    poses["/World/base"] = ((0.06, -0.59, 0.0), (0.0, 0.0, 0.0, 1.0))
    judge.post_block_hook(ctx, carry1)

    # 3. Carry 2: blade slips 35mm and tilts 15deg relative to hands -> FAIL IN_HAND_SLIP_EXCEEDED
    carry2 = _block("dual_arm.bimanual_align", "carry_2")
    judge.pre_block_hook(ctx, carry2)
    poses["/World/blade"] = ((0.0, -1.20, 1.065), _q_axis((1.0, 0.0, 0.0), 15.0))
    judge.post_block_hook(ctx, carry2)

    report = judge.finalize()
    assert report.status == "FAIL"
    assert [c.status for c in report.checks] == ["PASS", "WARN", "FAIL"]
    assert report.checks[1].failure_code == "IN_HAND_SLIP_WARN"
    assert report.checks[1].metrics["in_hand_slip_pos_m"] == pytest.approx(0.015, abs=1e-4)
    assert report.checks[2].failure_code == "IN_HAND_SLIP_EXCEEDED"
    assert report.checks[2].metrics["in_hand_slip_ori_deg"] == pytest.approx(15.0, abs=0.2)
    assert report.primary_failure_code == "IN_HAND_SLIP_EXCEEDED"
    assert len(report.block_telemetry) == 3
    assert report.block_telemetry[1]["base_travel_xy_m"] == pytest.approx(0.05, abs=1e-4)
    assert report.block_telemetry[0]["min_j67_margin_deg"] == pytest.approx(0.1, abs=0.1)
    assert report.block_telemetry[0]["j67_saturated_ever"] is True

    # Auto diag report write through runner._finalize_task_judge
    runner_mod._finalize_task_judge(judge, spec)
    written = list((tmp_path / "diag").glob("*/report.json"))
    assert len(written) == 1
    assert "IN_HAND_SLIP_EXCEEDED" in written[0].read_text(encoding="utf-8")


def test_j67_saturated_triggers_wbc_opt_conflict_attribution(monkeypatch: pytest.MonkeyPatch) -> None:
    iface = _FakeInterface(0.30, 0.35)
    iface.left_arm_handler = _FakeArmPoseHandler((0.20, -1.20, 1.00), (0.0, 0.0, 0.0, 1.0))
    iface.left_arm_handler.set_target((0.20, -1.20, 1.08), (0.0, 0.0, 0.0, 1.0))  # 8cm tracking error
    iface.right_arm_handler = _FakeArmPoseHandler((-0.20, -1.20, 1.00), (0.0, 0.0, 0.0, 1.0))
    iface.latest_joint_state = {
        "names": ["left_gripper_joint", "right_gripper_joint", "left_joint6", "left_joint7"],
        "positions": [0.30 * 0.038372, 0.35 * 0.038372, math.radians(57.5), math.radians(52.0)],
    }
    monkeypatch.setattr(
        judge_mod,
        "get_entity_pose_world_service",
        lambda _p: ((0.0, -1.20, 0.85), (0.0, 0.0, 0.0, 1.0)),
    )
    spec = resolve_task_judge_spec(
        {
            "judge": {
                "enabled": True,
                "fail_fast": False,
                "monitor_hz": 0.0,
                "rules": [{"name": "grasp_blade", "after_block": "pick", "check": "grasp", "lift_min_m": 0.15}],
            }
        },
        scene="default",
    )
    ctx = _make_ctx(iface)
    judge = TaskQueueJudge(spec, interface=iface)
    blk = _block("dual_arm.parallel_pick", "pick")
    judge.pre_block_hook(ctx, blk)
    judge.post_block_hook(ctx, blk)
    report = judge.finalize()
    assert report.status == "FAIL"
    assert report.primary_failure_category == "WBC_OPT_CONFLICT"
    assert report.recommended_route == "ADJUST_NAV_OR_WAIST"


def test_place_rule_world_box_region_pass_and_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    iface = _FakeInterface(0.0, 0.40)
    pos_holder = {"p": (-1.60, 1.28, 0.79)}
    monkeypatch.setattr(
        judge_mod,
        "get_entity_pose_world_service",
        lambda _p: (pos_holder["p"], (0.0, 0.0, 0.0, 1.0)),
    )
    spec = resolve_task_judge_spec(
        {
            "judge": {
                "enabled": True,
                "fail_fast": False,
                "monitor_hz": 0.0,
                "rules": [
                    {
                        "name": "poured_mango",
                        "after_block": "pour_return",
                        "check": "place",
                        "object_key": "wind_turbo_blade",
                        "arms": ["right"],
                        "require_grippers_open": False,
                        "world_box_min_xyz": [-1.93, 1.05, 0.72],
                        "world_box_max_xyz": [-1.44, 1.43, 1.10],
                    }
                ],
            }
        },
        scene="default",
    )
    ctx = _make_ctx(iface)
    blk = _block("single_arm.move_held_to", "pour_return")

    # Inside hopper box -> PASS even while gripper stays closed on black_box
    judge_ok = TaskQueueJudge(spec, interface=iface)
    judge_ok.pre_block_hook(ctx, blk)
    judge_ok.post_block_hook(ctx, blk)
    rep_ok = judge_ok.finalize()
    assert rep_ok.status == "PASS"
    assert rep_ok.checks[0].metrics["in_world_box"] is True

    # Outside hopper box (still inside raised box) -> FAIL OBJECT_OUTSIDE_TARGET_REGION
    pos_holder["p"] = (-1.68, 1.32, 1.19)
    judge_bad = TaskQueueJudge(spec, interface=iface)
    judge_bad.pre_block_hook(ctx, blk)
    judge_bad.post_block_hook(ctx, blk)
    rep_bad = judge_bad.finalize()
    assert rep_bad.status == "FAIL"
    assert rep_bad.checks[0].failure_code == "OBJECT_OUTSIDE_TARGET_REGION"
    assert rep_bad.checks[0].metrics["in_world_box"] is False


def test_batched_multi_rule_settle_skips_arm_jitter_and_pre_rpcs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """10 poured-apple place rules on one block settle once in batch and ignore arm PD chatter."""
    now_t = {"t": 0.0}
    pose_calls = {"single": 0, "batch": 0, "vel": 0}

    class _FakeIsaacSim:
        name = "isaac"

        def query_contacts(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"available": False}

        def get_entity_poses_world(self, entities: Any) -> dict[str, Any]:
            pose_calls["batch"] += 1
            t = now_t["t"]
            out: dict[str, Any] = {}
            for idx, ent in enumerate(entities):
                # Apple 10 rolls until t=0.30s; apples 1..9 are already stationary.
                if ent.endswith("apple_10") and t < 0.30:
                    x = -0.30 + 0.15 * t
                    spd = 0.15
                else:
                    x = -0.30 + 0.01 * idx
                    spd = 0.0
                out[ent] = ((x, 1.40, 0.90), (0.0, 0.0, 0.0, 1.0), spd)
            return out

        def get_body_velocities(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            pose_calls["vel"] += 1
            return {}

    def _fail_if_single_called(prim: str) -> Any:
        pose_calls["single"] += 1
        return ((-0.30, 1.40, 0.90), (0.0, 0.0, 0.0, 1.0))

    # Keep default symbol identity so batch path is exercised when sim_backend is provided.
    fake_sim = _FakeIsaacSim()
    iface = _FakeInterface(0.60, 0.60)
    # Simulate noisy PhysX arm velocity chatter (0.12 rad/s) even though apples are decoupled
    iface.latest_joint_state = {
        "names": ["left_joint1", "right_joint1", "left_gripper_joint", "right_gripper_joint"],
        "positions": [0.1, -0.1, 0.60 * 0.038372, 0.60 * 0.038372],
        "velocities": [0.12, -0.11, 0.0, 0.0],
    }

    objects = {
        f"apple_{i:02d}": {"object_prim_path": f"/World/scene/bundle/apple_{i:02d}"}
        for i in range(1, 11)
    }
    ctx = SimpleNamespace(
        interface=iface,
        active_object="box1",
        objects=objects,
        sim_time=SimpleNamespace(
            sleep=lambda dt: now_t.__setitem__("t", now_t["t"] + float(dt)),
            now_seconds=lambda: now_t["t"],
        ),
    )

    rules = [
        {
            "name": f"poured_apple_{i:02d}",
            "after_block": "hold_before_end_nav",
            "check": "place",
            "object_key": f"apple_{i:02d}",
            "arms": ["left", "right"],
            "require_grippers_open": False,
            "world_box_min_xyz": [-0.55, 1.05, 0.72],
            "world_box_max_xyz": [0.08, 2.05, 1.15],
        }
        for i in range(1, 11)
    ]
    spec = resolve_task_judge_spec(
        {"judge": {"enabled": True, "fail_fast": False, "monitor_hz": 0.0, "rules": rules}},
        scene="default",
    )
    blk = _block("robot.fsm_command", "hold_before_end_nav")

    judge = TaskQueueJudge(spec, interface=iface, sim_backend=fake_sim)
    judge.pre_block_hook(ctx, blk)
    # `place` rules never use pre_entry -> zero pre-block entity RPCs!
    assert pose_calls["batch"] == 0
    assert pose_calls["single"] == 0

    judge.post_block_hook(ctx, blk)
    rep = judge.finalize()
    assert rep.status == "PASS"
    assert len(rep.checks) == 10
    # Waited until apple_10 stopped rolling at 0.30s + 2 stable polls (~0.50s), NOT 10 x 6.0s!
    assert 0.30 <= now_t["t"] < 1.0
    # Zero redundant single-entity or get_body_velocities RPCs on Isaac backend!
    assert pose_calls["single"] == 0
    assert pose_calls["vel"] == 0
    assert pose_calls["batch"] <= 8


def test_settle_ignores_physx_velocity_chatter_and_hold_fsm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stationary PhysX joints with noisy velocities settle fast; real motion still waits."""
    monkeypatch.setattr(
        judge_mod,
        "get_entity_pose_world_service",
        lambda _p: ((0.06, -1.25, 0.93), (0.0, 0.0, 0.0, 1.0)),
    )

    # Case 1: FSM in HOLD (state == 2) -> skips arm_v even with raw_vel = 0.15 rad/s
    now1 = {"t": 0.0}
    iface1 = _FakeInterface(1.0, 1.0)
    iface1._current_fsm_state = 2
    iface1.latest_joint_state = {
        "names": ["left_joint1", "right_joint1", "left_gripper_joint", "right_gripper_joint"],
        "positions": [0.0, 0.0, 0.038372, 0.038372],
        "velocities": [0.15, -0.14, 0.0, 0.0],
    }
    ctx1 = _make_ctx(iface1)
    ctx1.sim_time = SimpleNamespace(
        sleep=lambda dt: now1.__setitem__("t", now1["t"] + float(dt)),
        now_seconds=lambda: now1["t"],
    )
    spec = resolve_task_judge_spec(
        {
            "judge": {
                "enabled": True,
                "fail_fast": False,
                "monitor_hz": 0.0,
                "rules": [
                    {
                        "name": "place_check",
                        "after_block": "place_blk",
                        "check": "place",
                        "require_grippers_open": True,
                    }
                ],
            }
        },
        scene="default",
    )
    blk = _block("dual_arm.place", "place_blk")
    judge1 = TaskQueueJudge(spec, interface=iface1)
    judge1.post_block_hook(ctx1, blk)
    assert judge1.finalize().status == "PASS"
    assert now1["t"] < 0.5  # settled in 2 polls (~0.20s), did not time out

    # Case 2: Not in HOLD, PhysX velocity chatter (0.12 rad/s) while positions jitter by 1e-5 rad
    now2 = {"t": 0.0}
    poll_idx = {"n": 0}
    iface2 = _FakeInterface(1.0, 1.0)
    iface2._current_fsm_state = 3  # OCS2 active

    def _sleep2(dt: float) -> None:
        now2["t"] += float(dt)
        poll_idx["n"] += 1
        # Tiny 1e-5 rad position jitter (0.0001 rad/s), noisy 0.12 rad/s raw velocity
        jitter = 1e-5 * (1 if poll_idx["n"] % 2 else -1)
        iface2.latest_joint_state["positions"] = [0.5 + jitter, -0.5 - jitter, 0.038372, 0.038372]

    iface2.latest_joint_state = {
        "names": ["left_joint1", "right_joint1", "left_gripper_joint", "right_gripper_joint"],
        "positions": [0.5, -0.5, 0.038372, 0.038372],
        "velocities": [0.12, -0.12, 0.0, 0.0],
    }
    ctx2 = _make_ctx(iface2)
    ctx2.sim_time = SimpleNamespace(sleep=_sleep2, now_seconds=lambda: now2["t"])
    judge2 = TaskQueueJudge(spec, interface=iface2)
    judge2.post_block_hook(ctx2, blk)
    assert judge2.finalize().status == "PASS"
    assert now2["t"] < 0.5  # immune to PhysX velocity chatter, settled in ~0.20s
