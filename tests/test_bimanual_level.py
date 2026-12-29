"""``dual_arm.bimanual_align`` 的 ``level_hands``：双手连线绕中点刚性转平。"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
from geometry_msgs.msg import Pose

import robot_action_composer.task_runtime.skills  # noqa: F401
from robot_action_composer.task_runtime.registry import get_skill


def _pose(x: float, y: float, z: float, q: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = x, y, z
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = q
    return p


class _Arm:
    def __init__(self, pose: Pose) -> None:
        self._pose = pose

    def get_pose(self) -> Pose:
        return self._pose

    def get_frame_id(self) -> str:
        return "base_footprint"


def _ctx(left: Pose, right: Pose) -> Any:
    iface = SimpleNamespace(
        left_arm_handler=_Arm(left),
        right_arm_handler=_Arm(right),
        arm_controller="",
    )
    return SimpleNamespace(
        interface=iface,
        sim_time=None,
        use_stamped=True,
        frame_id="base_footprint",
        gripper_open=1.0,
        gripper_closed=0.0,
        carry_task_cfg=None,
        objects={},
        active_object="",
    )


def _align(left: Pose, right: Pose, **params: Any) -> tuple[Pose, Pose] | None:
    fn = get_skill("dual_arm.bimanual_align")
    stages, _ = fn(_ctx(left, right), {"motion_frame_id": "base_footprint", **params})
    if not stages:
        return None
    return stages[0].left.pose, stages[0].right.pose


def _dist(a: Pose, b: Pose) -> float:
    return math.dist(
        (a.position.x, a.position.y, a.position.z), (b.position.x, b.position.y, b.position.z),
    )


def _rel_rot_angle(a: Pose, b: Pose) -> float:
    qa = (a.orientation.x, a.orientation.y, a.orientation.z, a.orientation.w)
    qb = (b.orientation.x, b.orientation.y, b.orientation.z, b.orientation.w)
    dot = abs(sum(x * y for x, y in zip(qa, qb)))
    return 2.0 * math.acos(min(1.0, dot))


def test_level_hands_equalizes_height_rigidly() -> None:
    left = _pose(0.60, 0.38, 0.80)
    right = _pose(0.60, -0.38, 0.857)
    out = _align(left, right, level_hands=True)
    assert out is not None
    l1, r1 = out
    assert l1.position.z == pytest.approx(r1.position.z, abs=1e-9)
    assert (l1.position.z + r1.position.z) * 0.5 == pytest.approx(0.8285, abs=1e-9)
    assert _dist(l1, r1) == pytest.approx(_dist(left, right), abs=1e-9)
    assert l1.position.x == pytest.approx(0.60, abs=1e-9)
    tilt = math.atan2(0.057, 0.76)
    assert _rel_rot_angle(left, l1) == pytest.approx(tilt, abs=1e-6)
    assert _rel_rot_angle(right, r1) == pytest.approx(tilt, abs=1e-6)


def test_level_hands_rotates_about_forward_axis() -> None:
    l1, _ = _align(_pose(0.60, 0.38, 0.80), _pose(0.60, -0.38, 0.857), level_hands=True)
    tilt = math.atan2(0.057, 0.76)
    assert l1.orientation.x == pytest.approx(math.sin(0.5 * tilt), abs=1e-9)
    assert l1.orientation.y == pytest.approx(0.0, abs=1e-9)
    assert l1.orientation.z == pytest.approx(0.0, abs=1e-9)


def test_level_hands_combines_with_lift_delta() -> None:
    l1, r1 = _align(
        _pose(0.70, 0.36, 0.80),
        _pose(0.70, -0.40, 0.83),
        level_hands=True,
        align_position=[None, 0.0, None],
        position_delta=[-0.10, 0.0, 0.20],
    )
    assert l1.position.z == pytest.approx(r1.position.z, abs=1e-9)
    assert (l1.position.z + r1.position.z) * 0.5 == pytest.approx(1.015, abs=1e-9)
    assert (l1.position.y + r1.position.y) * 0.5 == pytest.approx(0.0, abs=1e-9)
    assert (l1.position.x + r1.position.x) * 0.5 == pytest.approx(0.60, abs=1e-9)


def test_level_hands_skips_small_and_large_tilt() -> None:
    assert _align(_pose(0.6, 0.38, 0.80), _pose(0.6, -0.38, 0.802), level_hands=True) is None
    assert _align(_pose(0.6, 0.38, 0.80), _pose(0.6, -0.38, 0.95), level_hands=True) is None
