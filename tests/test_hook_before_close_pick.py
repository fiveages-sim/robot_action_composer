"""Unit tests for open-gripper hook-and-micro-lift pick before bimanual close."""

from __future__ import annotations

from types import SimpleNamespace

from geometry_msgs.msg import Pose
import pytest

from robot_action_composer.motion_generation.sequence.cartesian_stages import (
    build_single_arm_pick_sequence,
)
from robot_action_composer.motion_generation.tasks.bimanual_parallel_pick import (
    BimanualParallelPickTaskConfig,
    ParallelPickArmConfig,
    build_bimanual_parallel_pick_record_sequence,
)
from robot_action_composer.task_runtime.context import QueueRuntimeContext
from robot_action_composer.task_runtime.skills.dual_arm import skill_bimanual_align


def _pose(x: float, y: float, z: float) -> Pose:
    p = Pose()
    p.position.x = float(x)
    p.position.y = float(y)
    p.position.z = float(z)
    p.orientation.w = 1.0
    return p


def test_single_arm_pick_open_hook_and_lift_skips_grasp_stage() -> None:
    stages = build_single_arm_pick_sequence(
        target_pose=_pose(0.72, -0.30, 1.01),
        ee_base_orientation=(0.0, 0.0, 0.0, 1.0),
        prepare_offset=(-0.10, 0.0, 0.08),
        pick_clearance=0.0,
        retreat_offset=(0.0, 0.0, 0.07),
        gripper_open=1.0,
        gripper_closed=0.0,
        stage_prefix="TaskQ-Pick",
        close_gripper=False,
    )
    assert [s.name for s in stages] == [
        "TaskQ-Pick-1-Approach",
        "TaskQ-Pick-2-CloseIn",
        "TaskQ-Pick-3-Lift",
    ]
    assert all(s.target.gripper == pytest.approx(1.0) for s in stages)
    assert stages[1].target.pose.position.z == pytest.approx(1.01)
    assert stages[2].target.pose.position.z == pytest.approx(1.08)


def test_bimanual_parallel_pick_open_hook_and_lift_keeps_both_open() -> None:
    def _arm(off_x: float) -> ParallelPickArmConfig:
        return ParallelPickArmConfig(
            object_prim_path="/World/crate",
            prepare_offset=(off_x, 0.0, 0.08),
            pick_clearance=0.0,
            ee_lift_offset=(0.0, 0.0, 0.07),
            ee_base_orientation=(0.0, 0.0, 0.0, 1.0),
            close_gripper=False,
        )

    cfg = BimanualParallelPickTaskConfig(
        left_pick=_arm(0.10),
        right_pick=_arm(-0.10),
        ee_orientation_frame="motion",
        object_orientation_mode="full",
    )
    stages = build_bimanual_parallel_pick_record_sequence(
        task_cfg=cfg,
        left_target_pose=_pose(0.72, 0.30, 1.01),
        right_target_pose=_pose(0.72, -0.30, 1.01),
        gripper_open=1.0,
        gripper_closed=0.0,
        left_ee_orientation_override=(0.0, 0.0, 0.0, 1.0),
        right_ee_orientation_override=(0.0, 0.0, 0.0, 1.0),
    )
    assert [s.name for s in stages] == [
        "01-ParallelPickL-1-Approach|ParallelPickR-1-Approach",
        "02-ParallelPickL-2-CloseIn|ParallelPickR-2-CloseIn",
        "03-ParallelPickL-3-Lift|ParallelPickR-3-Lift",
    ]
    for st in stages:
        assert st.left is not None and st.right is not None
        assert st.left.gripper == pytest.approx(1.0)
        assert st.right.gripper == pytest.approx(1.0)
    assert stages[2].left.pose.position.z == pytest.approx(1.08)
    assert stages[2].right.pose.position.z == pytest.approx(1.08)


def test_bimanual_align_synchronized_gripper_close_in_place() -> None:
    iface = SimpleNamespace(
        left_arm_handler=SimpleNamespace(get_pose=lambda: _pose(0.72, 0.30, 1.08), get_frame_id=lambda: "base_footprint"),
        right_arm_handler=SimpleNamespace(get_pose=lambda: _pose(0.72, -0.30, 1.08), get_frame_id=lambda: "base_footprint"),
    )
    ctx = QueueRuntimeContext(
        interface=iface,
        robot_cfg=SimpleNamespace(),
        sim_time=SimpleNamespace(),
        task_cfg=SimpleNamespace(),
        frame_id="base_footprint",
        use_stamped=True,
        base_link_entity_path="",
        base_world_pos=(0.0, 0.0, 0.0),
        base_world_quat=(0.0, 0.0, 0.0, 1.0),
        gripper_open=1.0,
        gripper_closed=0.0,
    )
    stages, meta = skill_bimanual_align(
        ctx,
        {
            "align_position": [None, None, None],
            "gripper": 0.0,
            "wait_gripper_settle": True,
            "motion_frame_id": "base_footprint",
        },
    )
    assert meta.frame_id == "base_footprint"
    assert len(stages) == 1
    st = stages[0]
    assert st.name == "BimanualAlign-1-Gripper"
    assert st.hold_current_pose is True
    assert st.skip_arrival_check is True
    assert st.wait_gripper_settle is True
    assert st.left is not None and st.right is not None
    assert st.left.skip_gripper_command is False
    assert st.right.skip_gripper_command is False
    assert st.left.gripper == pytest.approx(0.0)
    assert st.right.gripper == pytest.approx(0.0)

    stages_drop, _meta2 = skill_bimanual_align(
        ctx,
        {
            "align_position": [None, None, None],
            "position_delta": [0.0, 0.0, -0.035],
            "squeeze_half": 0.0025,
            "gripper": 0.0,
            "wait_gripper_settle": True,
            "motion_frame_id": "base_footprint",
        },
    )
    assert len(stages_drop) == 1
    st2 = stages_drop[0]
    assert st2.name == "BimanualAlign-1-Move"
    assert st2.hold_current_pose is False
    assert st2.skip_arrival_check is False
    assert st2.wait_gripper_settle is True
    assert st2.left is not None and st2.right is not None
    assert st2.left.skip_gripper_command is False
    assert st2.right.skip_gripper_command is False
    assert st2.left.gripper == pytest.approx(0.0)
    assert st2.right.gripper == pytest.approx(0.0)
    assert st2.left.pose.position.y == pytest.approx(0.30 - 0.0025)
    assert st2.right.pose.position.y == pytest.approx(-0.30 + 0.0025)
    assert st2.left.pose.position.z == pytest.approx(1.08 - 0.035)
    assert st2.right.pose.position.z == pytest.approx(1.08 - 0.035)


def test_bimanual_align_gripper_after_move_spreads_then_closes() -> None:
    iface = SimpleNamespace(
        left_arm_handler=SimpleNamespace(get_pose=lambda: _pose(0.72, 0.30, 1.08), get_frame_id=lambda: "base_footprint"),
        right_arm_handler=SimpleNamespace(get_pose=lambda: _pose(0.72, -0.30, 1.08), get_frame_id=lambda: "base_footprint"),
    )
    ctx = QueueRuntimeContext(
        interface=iface,
        robot_cfg=SimpleNamespace(),
        sim_time=SimpleNamespace(),
        task_cfg=SimpleNamespace(),
        frame_id="base_footprint",
        use_stamped=True,
        base_link_entity_path="",
        base_world_pos=(0.0, 0.0, 0.0),
        base_world_quat=(0.0, 0.0, 0.0, 1.0),
        gripper_open=1.0,
        gripper_closed=0.0,
    )
    stages, _meta = skill_bimanual_align(
        ctx,
        {
            "align_position": [None, None, None],
            "squeeze_half": -0.0035,
            "gripper": 0.0,
            "gripper_after_move": True,
            "wait_gripper_settle": True,
            "motion_frame_id": "base_footprint",
        },
    )
    assert [s.name for s in stages] == [
        "BimanualAlign-1-Move",
        "BimanualAlign-2-Gripper",
    ]
    st_move, st_grip = stages
    assert st_move.skip_gripper_command is True
    assert st_move.wait_gripper_settle is False
    assert st_move.hold_current_pose is False
    assert st_move.skip_arrival_check is False
    assert st_move.left is not None and st_move.right is not None
    assert st_move.left.pose.position.y == pytest.approx(0.30 + 0.0035)
    assert st_move.right.pose.position.y == pytest.approx(-0.30 - 0.0035)

    assert st_grip.skip_gripper_command is False
    assert st_grip.wait_gripper_settle is True
    assert st_grip.hold_current_pose is False
    assert st_grip.skip_arrival_check is True
    assert st_grip.left is not None and st_grip.right is not None
    assert st_grip.left.pose.position.y == pytest.approx(0.30 + 0.0035)
    assert st_grip.right.pose.position.y == pytest.approx(-0.30 - 0.0035)
    assert st_grip.left.gripper == pytest.approx(0.0)
    assert st_grip.right.gripper == pytest.approx(0.0)


def test_bimanual_align_gripper_after_move_with_post_close_reseat() -> None:
    iface = SimpleNamespace(
        left_arm_handler=SimpleNamespace(get_pose=lambda: _pose(0.55, 0.30, 1.00), get_frame_id=lambda: "base_footprint"),
        right_arm_handler=SimpleNamespace(get_pose=lambda: _pose(0.55, -0.30, 1.00), get_frame_id=lambda: "base_footprint"),
    )
    ctx = QueueRuntimeContext(
        interface=iface,
        robot_cfg=SimpleNamespace(),
        sim_time=SimpleNamespace(),
        task_cfg=SimpleNamespace(),
        frame_id="base_footprint",
        use_stamped=True,
        base_link_entity_path="",
        base_world_pos=(0.0, 0.0, 0.0),
        base_world_quat=(0.0, 0.0, 0.0, 1.0),
        gripper_open=1.0,
        gripper_closed=0.0,
    )
    stages, _meta = skill_bimanual_align(
        ctx,
        {
            "align_position": [None, None, None],
            "position_delta": [0.0, 0.0, 0.0],
            "squeeze_half": -0.0015,
            "post_close_squeeze_half": 0.0025,
            "gripper": 0.0,
            "gripper_after_move": True,
            "wait_gripper_settle": True,
            "motion_frame_id": "base_footprint",
        },
    )

    assert [s.name for s in stages] == [
        "BimanualAlign-1-Move",
        "BimanualAlign-2-Gripper",
        "BimanualAlign-3-Reseat",
    ]
    st_reseat = stages[2]
    assert st_reseat.skip_gripper_command is True
    assert st_reseat.wait_gripper_settle is False
    assert st_reseat.hold_current_pose is False
    assert st_reseat.skip_arrival_check is False
    assert st_reseat.left is not None and st_reseat.right is not None
    assert st_reseat.left.pose.position.y == pytest.approx(0.30 + 0.0015 - 0.0025)
    assert st_reseat.right.pose.position.y == pytest.approx(-0.30 - 0.0015 + 0.0025)
