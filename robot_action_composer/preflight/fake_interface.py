"""Virtual robot state + a minimal ROS2RobotInterface stand-in for the dry-run.

Only what the Cartesian skills read is implemented (EE poses, frames, TF lookups,
body pose, parameter writes). Commands are not sent here: the dry-run executes the
returned stages itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from types import SimpleNamespace
from typing import Any

import numpy as np

from robot_action_composer.preflight.robot_model import WholeBodyModel, _rotz
from robot_action_composer.preflight.usd_world import mat_to_quat_xyzw, quat_xyzw_to_mat

_WORLD_FRAMES = frozenset({"world", "map", "odom"})


def make_pose(p: np.ndarray, R: np.ndarray) -> Any:
    from geometry_msgs.msg import Pose  # noqa: PLC0415

    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in p)
    q = mat_to_quat_xyzw(R)
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = q
    return pose


def pose_to_np(pose: Any) -> tuple[np.ndarray, np.ndarray]:
    pose = getattr(pose, "pose", pose)
    p = np.array([float(pose.position.x), float(pose.position.y), float(pose.position.z)])
    o = pose.orientation
    R = quat_xyzw_to_mat((float(o.x), float(o.y), float(o.z), float(o.w)))
    return p, R


@dataclass
class ModeState:
    fsm: str = "UNKNOWN"
    base_locked: bool = False
    arms_coupled: bool = False
    left_arm_active: bool = True
    right_arm_active: bool = True
    body_mode: str = "custom"  # relative | free | locked | custom | tracking
    home_joint_ref: bool = False
    head_mode: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "fsm": self.fsm,
            "base_locked": self.base_locked,
            "arms_coupled": self.arms_coupled,
            "left_arm_active": self.left_arm_active,
            "right_arm_active": self.right_arm_active,
            "body_mode": self.body_mode,
            "home_joint_ref": self.home_joint_ref,
        }


@dataclass
class VirtualRobot:
    model: WholeBodyModel
    q: np.ndarray
    base: np.ndarray  # x, y, yaw in world
    grip_open: dict[str, float] = field(default_factory=lambda: {"left": 1.0, "right": 1.0})
    modes: ModeState = field(default_factory=ModeState)
    targets: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    def ee_world(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        return self.model.ee_pose_world(self.q, self.base, side)

    def frame_world(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        if name in _WORLD_FRAMES:
            return np.zeros(3), np.eye(3)
        if name in ("base_footprint", self.model.settings.base_frame):
            return np.array([self.base[0], self.base[1], 0.0]), _rotz(float(self.base[2]))
        if self.model.has_frame(name):
            return self.model.frame_pose_world(self.q, self.base, name)
        raise KeyError(f"unknown TF frame {name!r} in preflight")

    def T_world_frame(self, name: str) -> np.ndarray:
        p, R = self.frame_world(name)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        return T

    def sync_targets(self) -> None:
        self.targets = {side: self.ee_world(side) for side in ("left", "right")}


class _FakeArmHandler:
    def __init__(self, robot: VirtualRobot, side: str) -> None:
        self._robot = robot
        self._side = side
        self.config = None

    def get_pose(self) -> Any:
        p, R = self._robot.ee_world(self._side)
        return make_pose(p, R)

    def get_target_pose(self) -> Any:
        p, R = self._robot.targets.get(self._side, self._robot.ee_world(self._side))
        return make_pose(p, R)

    def get_frame_id(self) -> str:
        return "world"


class _FakeGripperHandler:
    def __init__(self, robot: VirtualRobot, side: str) -> None:
        self._robot = robot
        self._side = side
        self.config = None
        self.position_history: list[float] = []


class FakeInterface:
    """Answers the read-side of ``ROS2RobotInterface`` from :class:`VirtualRobot`."""

    arm_controller = "/preflight_arm_controller"

    def __init__(self, robot: VirtualRobot) -> None:
        self.robot = robot
        self.left_arm_handler = _FakeArmHandler(robot, "left")
        self.right_arm_handler = _FakeArmHandler(robot, "right")
        self.left_gripper_handler = _FakeGripperHandler(robot, "left")
        self.right_gripper_handler = _FakeGripperHandler(robot, "right")
        self.body_current_pose_frame_id = "base_footprint"
        self.latest_joint_state: dict[str, Any] = {}

    # TF -----------------------------------------------------------------
    def transform_pose(self, pose: Any, source_frame: str, target_frame: str, timeout: float = 1.0) -> Any:
        del timeout
        p, R = pose_to_np(pose)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        T_w = self.robot.T_world_frame(str(source_frame).strip()) @ T
        T_t = np.linalg.inv(self.robot.T_world_frame(str(target_frame).strip())) @ T_w
        return make_pose(T_t[:3, 3], T_t[:3, :3])

    def lookup_transform(self, target_frame: str, source_frame: str, timeout: float = 1.0) -> Any:
        del timeout
        T = np.linalg.inv(self.robot.T_world_frame(target_frame)) @ self.robot.T_world_frame(source_frame)
        p = make_pose(T[:3, 3], T[:3, :3])
        return SimpleNamespace(
            transform=SimpleNamespace(translation=p.position, rotation=p.orientation)
        )

    def convert_ee_frame_pose(
        self,
        pose: Any,
        ee_frame: str,
        command_frame: str,
        timeout: float | None = None,
    ) -> Any:
        del timeout
        src = str(ee_frame).strip()
        dst = str(command_frame).strip()
        if src == dst:
            return pose
        p, R = pose_to_np(pose)
        T_ref_ee = np.eye(4)
        T_ref_ee[:3, :3], T_ref_ee[:3, 3] = R, p
        T_ee_cmd = np.linalg.inv(self.robot.T_world_frame(src)) @ self.robot.T_world_frame(dst)
        T_ref_cmd = T_ref_ee @ T_ee_cmd
        return make_pose(T_ref_cmd[:3, 3], T_ref_cmd[:3, :3])

    # body ---------------------------------------------------------------
    def get_body_current_pose(self) -> Any:
        name = self.robot.model.settings.body_frame
        if not name:
            return None
        p, R = self.robot.model.frame_pose_base(self.robot.q, name)
        return make_pose(p, R)

    def get_body_current_target(self) -> Any:
        return self.get_body_current_pose()

    # no-op writes ---------------------------------------------------------
    def set_node_parameters(self, *args: Any, **kwargs: Any) -> bool:
        del args, kwargs
        return True

    def list_node_parameters(self, *args: Any, **kwargs: Any) -> list[str]:
        del args, kwargs
        return []

    def get_joint_state(self, categorized: bool = False) -> dict[str, Any]:
        del categorized
        names = self.robot.model.joint_names
        return {"names": list(names), "positions": [float(v) for v in self.robot.q]}

    def get_fsm_state(self) -> None:
        return None

    def send_left_hand_joint_positions(self, positions: list[float]) -> None:
        self.left_hand_positions = [float(v) for v in positions]

    def send_right_hand_joint_positions(self, positions: list[float]) -> None:
        self.right_hand_positions = [float(v) for v in positions]

    def execute_circle(
        self,
        arm: str,
        *,
        duration: float = 3.0,
        **kwargs: Any,
    ) -> tuple[bool, float, str]:
        del arm, kwargs
        return True, float(duration), "preflight ok"

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(f"preflight FakeInterface does not implement {name!r}")


class FakeSimTime:
    def __init__(self) -> None:
        self._t = 0.0

    def now_seconds(self) -> float:
        return self._t

    def sleep(self, seconds: float) -> None:
        self._t += max(0.0, float(seconds))

    def shutdown(self) -> None:
        return None


def yaw_of(R: np.ndarray) -> float:
    return math.atan2(float(R[1, 0]), float(R[0, 0]))


__all__ = ["FakeInterface", "FakeSimTime", "ModeState", "VirtualRobot", "make_pose", "pose_to_np", "yaw_of"]
