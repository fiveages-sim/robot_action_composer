"""Unit tests for the ``robot.head_recenter`` task-queue skill."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from geometry_msgs.msg import Pose

import robot_action_composer.task_runtime.skills  # noqa: F401
from robot_action_composer.task_runtime.registry import get_skill


def _make_pose(x: float, y: float, z: float) -> Pose:
    p = Pose()
    p.position.x = x
    p.position.y = y
    p.position.z = z
    p.orientation.w = 1.0
    return p


class _FakeHeadInterface:
    def __init__(self, pose: Pose | None = None, frame_id: str = "base_footprint") -> None:
        self.head_current_target_pose = pose
        self.head_current_target_pose_frame_id = frame_id
        self.mode_commands: list[str] = []
        self.stamped_targets: list[tuple[str, Pose]] = []

    def send_mode_command(self, cmd: str) -> None:
        self.mode_commands.append(cmd)

    def wait_until_mode_commands_applied(self, _cmds, **_kwargs) -> bool:
        return True

    def send_head_target_stamped(self, *, frame_id: str, pose: Pose) -> None:
        self.stamped_targets.append((frame_id, pose))


def test_head_recenter_registered_and_preserves_latched_position() -> None:
    fn = get_skill("robot.head_recenter")
    iface = _FakeHeadInterface(pose=_make_pose(0.128, -0.003, 1.695), frame_id="base_footprint")
    ctx = SimpleNamespace(
        interface=iface,
        sim_time=None,
        scratch={},
        use_stamped=True,
        frame_id="base_footprint",
    )

    stages, _meta = fn(ctx, {"frame_id": "base_footprint", "wait_timeout": 5.0})

    assert stages == []
    assert iface.mode_commands == ["HEAD_TRACKING"]
    assert len(iface.stamped_targets) == 1
    frame, pose = iface.stamped_targets[0]
    assert frame == "base_footprint"
    assert (pose.position.x, pose.position.y, pose.position.z) == pytest.approx((0.128, -0.003, 1.695))
    assert (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w) == pytest.approx(
        (0.0, 0.0, 0.0, 1.0)
    )


def test_head_recenter_explicit_position_and_orientation() -> None:
    fn = get_skill("robot.head_recenter")
    iface = _FakeHeadInterface(pose=None, frame_id="")
    ctx = SimpleNamespace(
        interface=iface,
        sim_time=None,
        scratch={},
        use_stamped=True,
        frame_id="base_footprint",
    )

    fn(
        ctx,
        {
            "position": [0.1, 0.02, 1.65],
            "orientation_xyzw": [0.0, 0.1, 0.0, 0.995],
            "frame_id": "base_footprint",
        },
    )

    assert len(iface.stamped_targets) == 1
    frame, pose = iface.stamped_targets[0]
    assert frame == "base_footprint"
    assert (pose.position.x, pose.position.y, pose.position.z) == pytest.approx((0.1, 0.02, 1.65))
    assert (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w) == pytest.approx(
        (0.0, 0.1, 0.0, 0.995)
    )


def test_head_recenter_raises_when_head_pose_unavailable() -> None:
    fn = get_skill("robot.head_recenter")
    iface = _FakeHeadInterface(pose=None)
    ctx = SimpleNamespace(
        interface=iface,
        sim_time=None,
        scratch={},
        use_stamped=True,
        frame_id="base_footprint",
    )

    with pytest.raises(RuntimeError, match="head_current_target"):
        fn(ctx, {"wait_timeout": 0.0})


def test_send_mode_command_sets_head_gaze_auto_before_modes() -> None:
    fn = get_skill("robot.send_mode_command")
    events: list[tuple] = []

    class _FakeModeInterface:
        arm_controller = "/ocs2_wbc_controller"
        MODE_SWITCH_SETTLE_TIME_SEC = 0.0

        def set_node_parameters(self, *, full_node_name: str, parameters: dict) -> bool:
            events.append(("params", full_node_name, dict(parameters)))
            return True

        def send_mode_command(self, cmd: str) -> None:
            events.append(("mode", cmd))

        def wait_until_mode_commands_applied(self, cmds, **_kwargs) -> bool:
            events.append(("wait", list(cmds)))
            return True

    ctx = SimpleNamespace(
        interface=_FakeModeInterface(),
        sim_time=None,
        scratch={},
        use_stamped=True,
        frame_id="base_footprint",
    )
    stages, _meta = fn(
        ctx,
        {
            "commands": ["RIGHT_ARM_ENABLE", "LEFT_ARM_DISABLE", "HEAD_GAZE"],
            "head_gaze_auto": True,
            "head_gaze_ratio": 0.8,
            "require_confirmed": True,
        },
    )

    assert stages == []
    assert events == [
        ("params", "/ocs2_wbc_controller", {"head_gaze_auto": True, "head_gaze_ratio": 0.8}),
        ("mode", "RIGHT_ARM_ENABLE"),
        ("mode", "LEFT_ARM_DISABLE"),
        ("mode", "HEAD_GAZE"),
        ("wait", ["RIGHT_ARM_ENABLE", "LEFT_ARM_DISABLE", "HEAD_GAZE"]),
    ]

