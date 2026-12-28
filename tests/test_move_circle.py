"""Unit tests for the ``single_arm.move_circle`` OCS2/WBC circular-arc skill."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("geometry_msgs.msg", reason="needs a sourced ROS 2 workspace")

from geometry_msgs.msg import Pose  # noqa: E402
from ros2_robot_interface.utils.quat_pose import (  # noqa: E402
    euler_rpy_to_quat_xyzw,
    pose_from_tuple,
)

from robot_action_composer.task_runtime.registry import get_skill  # noqa: E402
from robot_action_composer.task_runtime.skills import single_arm as sa  # noqa: E402


class _StubSimTime:
    def __init__(self) -> None:
        self.t = 0.0

    def now_seconds(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += max(0.0, float(dt))


class _StubArmHandler:
    def __init__(self, pose: Pose, frame_id: str = "world") -> None:
        self._pose = pose
        self._target = pose
        self._frame_id = frame_id

    def get_pose(self) -> Pose:
        return self._pose

    def get_target_pose(self) -> Pose:
        return self._target

    def get_frame_id(self) -> str:
        return self._frame_id


class _StubGripperHandler:
    def __init__(self) -> None:
        self.target_percent_pub = object()
        self.percents: list[float] = []

    def send_position_percent(self, percent: float) -> None:
        self.percents.append(float(percent))


class _StubInterface:
    def __init__(self, left_pose: Pose, right_pose: Pose) -> None:
        self.left_arm_handler = _StubArmHandler(left_pose)
        self.right_arm_handler = _StubArmHandler(right_pose)
        self.left_gripper_handler = _StubGripperHandler()
        self.right_gripper_handler = _StubGripperHandler()
        self.calls: list[dict[str, Any]] = []

    def execute_circle(self, arm: str, **kwargs: Any) -> tuple[bool, float, str]:
        self.calls.append({"arm": arm, **kwargs})
        handler = self.right_arm_handler if arm == "right" else self.left_arm_handler
        # Simulate instant teleport to the expected end pose once executed.
        if not kwargs.get("use_three_point"):
            c = kwargs["center"]
            ax = kwargs["axis"]
            ang = kwargs["rotate_angle"]
            p0 = (
                handler._target.position.x,
                handler._target.position.y,
                handler._target.position.z,
            )
            q0 = (
                handler._target.orientation.x,
                handler._target.orientation.y,
                handler._target.orientation.z,
                handler._target.orientation.w,
            )
            r0 = (p0[0] - c[0], p0[1] - c[1], p0[2] - c[2])
            r1 = sa._rodrigues_rotate(r0, ax, ang)
            p1 = (c[0] + r1[0], c[1] + r1[1], c[2] + r1[2])
            q1 = sa.quat_normalize(sa.quat_multiply(sa._axis_angle_to_quat_xyzw(ax, ang), q0))
            end_pose = pose_from_tuple(p1, q1)
            handler._pose = end_pose
            handler._target = end_pose
        dur = float(kwargs.get("duration", 2.0))
        return True, dur, "ok"


def _make_ctx(iface: _StubInterface, objects: dict[str, dict[str, Any]] | None = None) -> Any:
    return SimpleNamespace(
        interface=iface,
        sim_time=_StubSimTime(),
        frame_id="world",
        use_stamped=True,
        objects=objects or {},
        object_resolution=None,
        base_world_pos=(0.0, 0.0, 0.0),
        base_world_quat=(0.0, 0.0, 0.0, 1.0),
        base_link_entity_path="",
        task_cfg=SimpleNamespace(common=SimpleNamespace(arm="right")),
    )


def test_skill_registered() -> None:
    assert get_skill("single_arm.move_circle") is sa.skill_move_circle


def test_parametric_door_arc_projection_and_endpoint() -> None:
    # Door right at 0 deg: right_tcp at (0.681, -0.0985, 1.130), q=(0.707107, 0, 0.707107, 0)
    q0 = (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0)
    p0 = pose_from_tuple((0.681, -0.0985, 1.130), q0)
    iface = _StubInterface(p0, p0)
    ctx = _make_ctx(iface)

    stages, meta = sa.skill_move_circle(
        ctx,
        {
            "arm": "right",
            "center": [0.914, -0.565, 1.262],  # Hinge Z differs from TCP Z; must project to 1.130
            "axis": [0.0, 0.0, 1.0],
            "rotate_angle_deg": 60.0,
            "duration": 2.0,
            "settle_s": 0.1,
        },
    )
    assert stages == []
    assert meta.frame_id == "world"
    assert len(iface.calls) == 1
    call = iface.calls[0]
    assert call["arm"] == "right"
    assert call["center"] == pytest.approx((0.914, -0.565, 1.130), abs=1e-6)
    assert call["axis"] == pytest.approx((0.0, 0.0, 1.0), abs=1e-6)
    assert call["rotate_angle"] == pytest.approx(math.radians(60.0), abs=1e-6)
    # Check final pose matches exact 60 deg rotation around hinge
    end = iface.right_arm_handler.get_pose()
    assert end.position.x == pytest.approx(0.393496, abs=1e-4)
    assert end.position.y == pytest.approx(-0.533519, abs=1e-4)
    assert end.position.z == pytest.approx(1.130, abs=1e-6)
    assert (
        end.orientation.x,
        end.orientation.y,
        end.orientation.z,
        end.orientation.w,
    ) == pytest.approx((0.612372, 0.353553, 0.612372, -0.353553), abs=1e-4)


def test_negative_angle_flips_axis() -> None:
    p0 = pose_from_tuple((0.495, -0.875, 1.130), (0.0, 0.0, 0.0, 1.0))
    iface = _StubInterface(p0, p0)
    ctx = _make_ctx(iface)

    sa.skill_move_circle(
        ctx,
        {
            "arm": "right",
            "center": [0.914, -0.565, 1.130],
            "axis": [0.0, 0.0, 1.0],
            "rotate_angle_deg": -100.0,
            "duration": 2.5,
        },
    )
    call = iface.calls[0]
    assert call["axis"] == pytest.approx((0.0, 0.0, -1.0), abs=1e-6)
    assert call["rotate_angle"] == pytest.approx(math.radians(100.0), abs=1e-6)


def test_dynamic_object_yaw_closing_and_auto_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    p0 = pose_from_tuple((0.495, -0.875, 1.130), (0.0, 0.0, 0.0, 1.0))
    iface = _StubInterface(p0, p0)
    objects = {
        "hinge_right": {"object_prim_path": "/World/MYD_01/hinge_mount_right"},
        "door_right": {"object_prim_path": "/World/MYD_01/door_right"},
        "myd_01": {"object_prim_path": "/World/MYD_01"},
    }
    ctx = _make_ctx(iface, objects=objects)

    fake_world = {
        "/World/MYD_01/hinge_mount_right": pose_from_tuple((0.914, -0.565, 1.262), (0.0, 0.0, 0.0, 1.0)),
        "/World/MYD_01/door_right": pose_from_tuple(
            (0.914, -0.565, 1.262), euler_rpy_to_quat_xyzw(0.0, 0.0, math.radians(104.0))
        ),
        "/World/MYD_01": pose_from_tuple(
            (1.55, 0.0, 0.0), euler_rpy_to_quat_xyzw(0.0, 0.0, math.radians(2.0))
        ),
    }

    def _fake_get_obj(_bp: Any, _bq: Any, prim_path: str, include_orientation: bool = True) -> Pose:
        del include_orientation
        return fake_world[prim_path]

    monkeypatch.setattr(sa, "get_object_pose_from_service", _fake_get_obj)

    sa.skill_move_circle(
        ctx,
        {
            "arm": "right",
            "center_object_key": "hinge_right",
            "angle_object_key": "door_right",
            "reference_object_key": "myd_01",
            "target_object_yaw_deg": 0.0,
            "angular_speed_deg_s": 34.0,
            "min_duration": 1.0,
            "max_duration": 4.5,
        },
    )
    call = iface.calls[0]
    # Relative yaw is 104 - 2 = +102 deg; closing to 0 deg rotates -102 deg -> axis=(0,0,-1), angle=102 deg
    assert call["center"] == pytest.approx((0.914, -0.565, 1.130), abs=1e-6)
    assert call["axis"] == pytest.approx((0.0, 0.0, -1.0), abs=1e-6)
    assert call["rotate_angle"] == pytest.approx(math.radians(102.0), abs=1e-5)
    assert call["duration"] == pytest.approx(102.0 / 34.0, abs=1e-4)


def test_release_gripper_in_place() -> None:
    p0 = pose_from_tuple((0.681, -0.0985, 1.130), (0.0, 0.0, 0.0, 1.0))
    iface = _StubInterface(p0, p0)
    ctx = _make_ctx(iface)
    sa.skill_move_circle(
        ctx,
        {
            "arm": "right",
            "center": [0.914, -0.565, 1.130],
            "axis": [0.0, 0.0, 1.0],
            "rotate_angle_deg": 45.0,
            "duration": 1.5,
            "release_gripper": 1.0,
            "release_wait_s": 0.85,
        },
    )
    assert iface.right_gripper_handler.percents == [1.0]
    assert iface.left_gripper_handler.percents == []
