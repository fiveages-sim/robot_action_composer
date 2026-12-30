"""Unit tests for ``env.step_joint_command`` skill."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from robot_action_composer.task_runtime.registry import get_skill
import robot_action_composer.task_runtime.skills  # noqa: F401
from robot_action_composer.task_runtime.skills.env import skill_step_joint_command


class _FakeSimTime:
    def __init__(self) -> None:
        self.t = 0.0

    def now_seconds(self) -> float:
        return self.t

    def sleep(self, duration: float) -> None:
        self.t += max(0.0, float(duration))


class _FakePublisher:
    def __init__(self) -> None:
        self.messages: list[object] = []

    def publish(self, msg: object) -> None:
        self.messages.append(msg)


class _FakeNode:
    def __init__(self, subscribers: int = 1) -> None:
        self.subscribers = subscribers
        self.publishers: dict[str, _FakePublisher] = {}

    def create_publisher(self, _msg_type: object, topic: str, _qos: int) -> _FakePublisher:
        pub = _FakePublisher()
        self.publishers[topic] = pub
        return pub

    def count_subscribers(self, _topic: str) -> int:
        return self.subscribers


def test_step_joint_command_registered() -> None:
    assert get_skill("env.step_joint_command") is skill_step_joint_command


def test_step_joint_command_smoothstep_ramp_and_settle() -> None:
    node = _FakeNode(subscribers=1)
    iface = SimpleNamespace(node=node)
    sim_time = _FakeSimTime()
    ctx = SimpleNamespace(interface=iface, sim_time=sim_time, frame_id="world")

    stages, meta = skill_step_joint_command(
        ctx,
        {
            "topic": "/bosch_conveyor/joint_command",
            "joint_name": "conveyor_slide_joint",
            "start_position": 0.0,
            "target_position": 0.50,
            "duration_s": 1.0,
            "rate_hz": 10.0,
            "settle_s": 0.3,
        },
    )
    assert stages == []
    assert meta.frame_id == "world"

    pub = node.publishers["/bosch_conveyor/joint_command"]
    assert len(pub.messages) >= 12
    positions = [m.position[0] for m in pub.messages]
    assert all(m.name == ["conveyor_slide_joint"] for m in pub.messages)
    assert positions[0] == pytest.approx(0.0, abs=1e-6)
    assert positions[-1] == pytest.approx(0.50, abs=1e-6)
    # Monotonic non-decreasing smoothstep ramp
    assert all(b >= a - 1e-9 for a, b in zip(positions, positions[1:]))
    # Publisher is cached across repeated calls
    skill_step_joint_command(
        ctx,
        {
            "topic": "/bosch_conveyor/joint_command",
            "joint_name": "conveyor_slide_joint",
            "target_position": 0.0,
            "duration_s": 0.0,
            "settle_s": 0.0,
        },
    )
    assert list(pub.messages[-1].position) == [0.0]


def test_step_joint_command_disabled_noop() -> None:
    ctx = SimpleNamespace(interface=None, sim_time=None, frame_id="world")
    stages, _ = skill_step_joint_command(
        ctx,
        {"enabled": False, "topic": "/unused", "joint_name": "j", "target_position": 1.0},
    )
    assert stages == []
