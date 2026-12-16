"""Unit tests for declarative TaskQueueJudge and Siemens blade judge rules."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from robot_action_composer.motion_generation.sequence.cartesian_stages import SendMode
from robot_action_composer.task_runtime import judge as judge_mod
from robot_action_composer.task_runtime import runner as runner_mod
from robot_action_composer.task_runtime.judge import (
    TaskQueueJudge,
    resolve_task_judge_spec,
)
from robot_action_composer.task_runtime.stream.judge import JudgeAbortError
from robot_action_composer.task_runtime.types import ExecutionMeta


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
