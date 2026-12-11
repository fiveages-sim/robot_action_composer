"""Unit tests for concise-by-default task_runtime logging and timeout formatting."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
from geometry_msgs.msg import Pose

from robot_action_composer.motion_generation.sequence.cartesian_stages import (
    ArmTarget,
    SendMode,
    StageTarget,
    execute_stage_sequence,
)
from robot_action_composer.task_runtime.log_utils import (
    compact_idx_label,
    fmt_xyz,
    is_verbose,
    log_block_header,
    log_detail,
    set_verbose,
    short_prim,
)
from robot_action_composer.task_runtime.registry import get_skill, register_skill
from robot_action_composer.task_runtime.runner import _execute_block
from robot_action_composer.task_runtime.types import BlockSpec, ExecutionMeta


@pytest.fixture(autouse=True)
def _reset_verbose_flag():
    set_verbose(None)
    yield
    set_verbose(None)


def test_short_prim_fmt_xyz_and_compact_idx_label() -> None:
    assert short_prim("/World/default/crates/crate_gray_04/handle_02") == "crate_gray_04/handle_02"
    assert short_prim("/World/pallet") == "World/pallet"
    assert short_prim("") == ""
    assert fmt_xyz((1.23456, -0.5, 0.0)) == "(1.235, -0.500, 0.000)"
    assert compact_idx_label("block 5/18") == " 5/18"
    assert compact_idx_label("block 12/18") == "12/18"
    assert compact_idx_label("block 1/18[0]") == " 1/18[0]"


def test_verbose_modes_and_log_detail_gating(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("RAC_VERBOSE", raising=False)
    monkeypatch.delenv("RAC_LOG_LEVEL", raising=False)
    assert is_verbose() is False

    log_detail("hidden debug")
    assert capsys.readouterr().out == ""

    monkeypatch.setenv("RAC_VERBOSE", "1")
    assert is_verbose() is True
    log_detail("env debug")
    assert "[debug] env debug" in capsys.readouterr().out

    monkeypatch.delenv("RAC_VERBOSE", raising=False)
    monkeypatch.setenv("RAC_LOG_LEVEL", "debug")
    assert is_verbose() is True

    set_verbose(False)
    assert is_verbose() is False
    set_verbose(True)
    assert is_verbose() is True

    log_block_header("TaskQ", "block 5/18", block_id="arms_independent", skill="robot.send_mode_command")
    assert "[TaskQ  5/18] arms_independent (robot.send_mode_command)" in capsys.readouterr().out


def test_execute_block_prints_header_before_skill_and_gates_inline_only(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    skill_name = "_test_dummy.inline_log"
    monkeypatch.delenv("RAC_VERBOSE", raising=False)
    monkeypatch.delenv("RAC_LOG_LEVEL", raising=False)

    def _dummy_skill(_ctx: Any, _params: Any) -> tuple[list[Any], ExecutionMeta]:
        print("  sub-summary from skill")
        return [], ExecutionMeta(send_mode=SendMode.STAMPED, frame_id="base_footprint", warn_prefix="test")

    try:
        register_skill(skill_name, _dummy_skill)
    except ValueError:
        pass
    assert get_skill(skill_name) is not None

    ctx = SimpleNamespace(
        interface=SimpleNamespace(),
        robot_cfg=SimpleNamespace(arrival_timeout=1.0, arrival_poll=0.05, gripper_action_wait=0.0),
        sim_time=SimpleNamespace(now_seconds=lambda: 0.0, sleep=lambda _s: None),
        task_cfg=None,
        repeat_index=0,
    )
    spec = BlockSpec(id="demo_block", skill=skill_name, params={})

    # Concise mode: header precedes skill output; "(no stages / inline-only)" hidden
    _execute_block(ctx, spec, runner_prefix="TaskQ", idx_label="block 2/18")
    out_concise = capsys.readouterr().out.splitlines()
    assert out_concise[0] == "[TaskQ  2/18] demo_block (_test_dummy.inline_log)"
    assert out_concise[1] == "  sub-summary from skill"
    assert all("inline-only" not in line for line in out_concise)

    # Verbose mode: inline-only debug line appears after header
    set_verbose(True)
    _execute_block(ctx, spec, runner_prefix="TaskQ", idx_label="block 2/18")
    out_verbose = capsys.readouterr().out
    assert "[debug]" in out_verbose
    assert "inline-only" in out_verbose


def test_execute_stage_sequence_timeout_formats_mm_and_deg(
    capsys: pytest.CaptureFixture[str],
) -> None:
    class _TimeoutInterface:
        def __init__(self) -> None:
            self.right_arm_handler = SimpleNamespace(send_target_stamped=lambda *a, **k: None)
            self.right_gripper_handler = SimpleNamespace(send_target_command=lambda *a, **k: None)

        def wait_until_arrive(self, **_kw: Any) -> dict[str, Any]:
            return {
                "arrived": False,
                "elapsed": 6.03,
                "result": {
                    "position_distance": 0.0058,
                    "orientation_distance": 1.0 - math.cos(math.radians(2.5) * 0.5),
                    "orientation_angle_deg": 2.5,
                },
            }

    p = Pose()
    stage = StageTarget(
        name="TaskQ-Pick-2-CloseIn",
        right=ArmTarget(pose=p, gripper=1.0),
        skip_gripper_command=True,
    )
    execute_stage_sequence(
        interface=_TimeoutInterface(),  # type: ignore[arg-type]
        sequence=[stage],
        send_mode=SendMode.STAMPED,
        frame_id="base_footprint",
        arrival_timeout=1.0,
        arrival_poll=0.05,
        time_now_fn=lambda: 0.0,
        sleep_fn=lambda _s: None,
        gripper_action_wait=0.0,
    )
    out = capsys.readouterr().out
    assert "[WARN] timeout [TaskQ-Pick-2-CloseIn]:" in out
    assert "right_arm pos_err=5.8mm ori_err=2.5deg (6.03s)" in out
