"""Unit tests for ``dex_hand.set_pose`` skill."""

from __future__ import annotations

from types import SimpleNamespace
import pytest

from robot_action_composer.task_runtime.registry import get_skill
from robot_action_composer.task_runtime.skills import dex_hand  # noqa: F401


class _FakeInterface:
    def __init__(self) -> None:
        self.left_cmds: list[list[float]] = []
        self.right_cmds: list[list[float]] = []

    def send_left_hand_joint_positions(self, q: list[float]) -> None:
        self.left_cmds.append(list(q))

    def send_right_hand_joint_positions(self, q: list[float]) -> None:
        self.right_cmds.append(list(q))


class _FakeSimTime:
    def __init__(self) -> None:
        self.sleeps: list[float] = []

    def sleep(self, sec: float) -> None:
        self.sleeps.append(float(sec))


def _make_ctx() -> tuple[SimpleNamespace, _FakeInterface, _FakeSimTime]:
    iface = _FakeInterface()
    st = _FakeSimTime()
    scratch: dict[str, object] = {}
    ctx = SimpleNamespace(
        interface=iface,
        sim_time=st,
        use_stamped=True,
        frame_id="base_link",
        scratch_put=lambda k, v: scratch.__setitem__(k, v),
        scratch=scratch,
    )
    return ctx, iface, st


def test_dex_hand_set_pose_builtin_both() -> None:
    fn = get_skill("dex_hand.set_pose")
    ctx, iface, st = _make_ctx()

    stages, _meta = fn(ctx, {"arm": "both", "pose": "palm_clamp", "wait_s": 0.3})
    assert stages == []
    assert len(iface.left_cmds) == 1
    assert len(iface.right_cmds) == 1
    assert len(iface.left_cmds[0]) == 12
    assert iface.left_cmds[0] == list(dex_hand.XHAND1_POSE_PRESETS["palm_clamp"])
    assert st.sleeps == [0.3]


def test_dex_hand_set_pose_custom_and_per_side() -> None:
    fn = get_skill("dex_hand.set_pose")
    ctx, iface, st = _make_ctx()

    fn(
        ctx,
        {
            "arm": "both",
            "left_positions": [0.1] * 12,
            "right_pose": "soft_bag",
            "poses": {"soft_bag": [0.5] * 12},
            "wait_s": 0.0,
        },
    )
    assert iface.left_cmds == [[0.1] * 12]
    assert iface.right_cmds == [[0.5] * 12]
    assert st.sleeps == []


def test_dex_hand_set_pose_single_arm_and_validation() -> None:
    fn = get_skill("dex_hand.set_pose")
    ctx, iface, _st = _make_ctx()

    fn(ctx, {"arm": "left", "pose": "open_flat", "wait_s": 0.0})
    assert len(iface.left_cmds) == 1
    assert len(iface.right_cmds) == 0

    with pytest.raises(ValueError, match="unknown pose preset"):
        fn(ctx, {"arm": "right", "pose": "nonexistent"})

    with pytest.raises(ValueError, match="arm must be"):
        fn(ctx, {"arm": "middle", "pose": "open_flat"})


def test_dex_hand_v2_claw_and_sweep_presets() -> None:
    fn = get_skill("dex_hand.set_pose")
    ctx, iface, _st = _make_ctx()
    for name in ("claw_open", "claw_grasp", "claw_pinch", "sweep_blade"):
        assert name in dex_hand.XHAND1_POSE_PRESETS
        assert len(dex_hand.XHAND1_POSE_PRESETS[name]) == 12
        fn(ctx, {"arm": "left", "pose": name, "wait_s": 0.0})
        assert iface.left_cmds[-1] == list(dex_hand.XHAND1_POSE_PRESETS[name])


def test_dex_hand_set_pose_smooth_ramp_and_per_side_history() -> None:
    fn = get_skill("dex_hand.set_pose")
    ctx, iface, st = _make_ctx()

    # Ramp explicitly from claw_open -> claw_grasp in 5 steps
    fn(
        ctx,
        {
            "arm": "left",
            "pose": "claw_grasp",
            "from_pose": "claw_open",
            "ramp_s": 0.30,
            "ramp_steps": 5,
            "wait_s": 0.10,
        },
    )
    assert len(iface.left_cmds) == 5
    q0 = dex_hand.XHAND1_POSE_PRESETS["claw_open"]
    q1 = dex_hand.XHAND1_POSE_PRESETS["claw_grasp"]
    assert iface.left_cmds[0] == pytest.approx([q0[i] + 0.2 * (q1[i] - q0[i]) for i in range(12)])
    assert iface.left_cmds[-1] == pytest.approx(list(q1))
    assert st.sleeps == pytest.approx([0.06, 0.06, 0.06, 0.06, 0.06, 0.10])

    # Independent right-hand call must not overwrite left side history
    fn(ctx, {"arm": "right", "pose": "claw_open", "wait_s": 0.0})
    assert len(iface.right_cmds) == 1

    # Subsequent left-hand ramp without from_pose resumes smoothly from stored left claw_grasp
    iface.left_cmds.clear()
    st.sleeps.clear()
    fn(ctx, {"arm": "left", "pose": "claw_open", "ramp_s": 0.20, "ramp_steps": 4, "wait_s": 0.0})
    assert len(iface.left_cmds) == 4
    assert iface.left_cmds[0] == pytest.approx([q1[i] + 0.25 * (q0[i] - q1[i]) for i in range(12)])
    assert iface.left_cmds[-1] == pytest.approx(list(q0))
    assert st.sleeps == pytest.approx([0.05, 0.05, 0.05, 0.05])


def test_single_arm_pick_skip_gripper_command() -> None:
    from geometry_msgs.msg import Pose
    from robot_action_composer.motion_generation.sequence.cartesian_stages import (
        ArmSide,
        assign_to_arm,
        build_single_arm_pick_sequence,
    )

    p = Pose()
    p.orientation.w = 1.0
    stages_skip = build_single_arm_pick_sequence(
        target_pose=p,
        ee_base_orientation=(0.0, 0.0, 0.0, 1.0),
        prepare_offset=(0.0, 0.1, 0.0),
        gripper_open=1.0,
        gripper_closed=0.0,
        close_gripper=False,
        skip_gripper_command=True,
    )
    assert len(stages_skip) == 2
    for st in stages_skip:
        assert st.skip_gripper_command is True
    assigned = assign_to_arm(stages_skip, ArmSide.LEFT)
    for st_t in assigned:
        assert st_t.skip_gripper_command is True

    stages_default = build_single_arm_pick_sequence(
        target_pose=p,
        ee_base_orientation=(0.0, 0.0, 0.0, 1.0),
        prepare_offset=(0.0, 0.1, 0.0),
        gripper_open=1.0,
        gripper_closed=0.0,
        close_gripper=False,
        skip_gripper_command=False,
    )
    assert stages_default[0].skip_gripper_command is False
    assert stages_default[0].target.gripper == pytest.approx(1.0)


def test_robot_set_controller_params_skill() -> None:
    from robot_action_composer.task_runtime.skills import session  # noqa: F401

    calls: list[tuple[str, dict[str, object]]] = []

    class _ParamIface:
        arm_controller = "/ocs2_wbc_controller"

        def set_node_parameters(self, *, full_node_name: str, parameters: dict[str, object]) -> bool:
            calls.append((full_node_name, dict(parameters)))
            return True

    ctx = SimpleNamespace(interface=_ParamIface(), use_stamped=True, frame_id="base_footprint")
    fn = get_skill("robot.set_controller_params")
    stages, _meta = fn(ctx, {"parameters": {"movel_max_linear_velocity": 1.5}})
    assert stages == []
    assert calls == [("/ocs2_wbc_controller", {"movel_max_linear_velocity": 1.5})]

    fn(ctx, {"node": "left_hand_controller", "parameters": {"movej_duration": 0.12}})
    assert calls[-1] == ("/left_hand_controller", {"movej_duration": 0.12})
