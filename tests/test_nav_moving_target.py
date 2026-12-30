"""Unit tests for conveyor-relative moving-target direct approach and queue_requires_nav2."""

from __future__ import annotations

import math
from types import SimpleNamespace

from robot_action_composer.task_runtime.skills import navigation as nav_mod
from robot_action_composer.task_runtime.types import BlockSpec, ParallelSpec, queue_requires_nav2


class _FakeTwistPub:
    def __init__(self, on_publish):
        self.on_publish = on_publish
        self.messages = []

    def publish(self, msg):
        self.messages.append((float(msg.linear.x), float(msg.linear.y), float(msg.angular.z)))
        self.on_publish(msg)


class _FakeNode:
    def __init__(self, on_publish):
        self._pub = _FakeTwistPub(on_publish)

    def count_subscribers(self, _topic: str) -> int:
        return 0

    def create_publisher(self, _cls, _topic: str, _qos: int):
        return self._pub


def test_direct_approach_tracks_moving_car_relative_to_conveyor(monkeypatch):
    # Simulate a conveyor moving at +0.08 m/s along +X; car rides fixed on conveyor at (+1.0, +0.45).
    # Robot starts off-belt at (-2.0, -2.5, yaw=pi), boards belt at Y >= -2.0 (where belt adds +0.08 m/s).
    state = {
        "t": 0.0,
        "conv_x": 0.0,
        "robot_x": -2.0,
        "robot_y": -2.5,
        "robot_yaw": math.pi,
        "vx": 0.0,
        "vy": 0.0,
        "wz": 0.0,
    }
    belt_v = 0.08
    car_in_conv = (1.0, 0.45)

    def on_publish(msg):
        state["vx"] = float(msg.linear.x)
        state["vy"] = float(msg.linear.y)
        state["wz"] = float(msg.angular.z)

    def fake_sleep(dt: float):
        state["t"] += dt
        state["conv_x"] += belt_v * dt
        c, s = math.cos(state["robot_yaw"]), math.sin(state["robot_yaw"])
        wx = c * state["vx"] - s * state["vy"]
        wy = s * state["vx"] + c * state["vy"]
        if state["robot_y"] >= -2.0:
            wx += belt_v
        state["robot_x"] += wx * dt
        state["robot_y"] += wy * dt
        state["robot_yaw"] += state["wz"] * dt

    def fake_pose_world(prim_path: str):
        if prim_path == "/World/Conveyor":
            return (state["conv_x"], 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)
        if prim_path == "/World/Car":
            return (state["conv_x"] + car_in_conv[0], car_in_conv[1], 0.0), (0.0, 0.0, 0.0, 1.0)
        if prim_path == "/World/Robot/base_footprint":
            h = 0.5 * state["robot_yaw"]
            return (state["robot_x"], state["robot_y"], 0.0), (0.0, 0.0, math.sin(h), math.cos(h))
        raise KeyError(prim_path)

    def fake_resolve_nav_pose(_ctx, *, object_prim_path: str, frame_id: str = "map"):
        pos, quat = fake_pose_world(object_prim_path)
        return SimpleNamespace(
            position=SimpleNamespace(x=pos[0], y=pos[1], z=pos[2]),
            orientation=SimpleNamespace(x=quat[0], y=quat[1], z=quat[2], w=quat[3]),
        )

    monkeypatch.setattr(nav_mod, "get_entity_pose_world_service", fake_pose_world)
    monkeypatch.setattr(nav_mod, "resolve_nav_object_pose_for_task", fake_resolve_nav_pose)

    node = _FakeNode(on_publish)
    ctx = SimpleNamespace(
        interface=SimpleNamespace(robot_node=node),
        base_link_entity_path="/World/Robot/base_footprint",
        base_world_pos=(0.0, 0.0, 0.0),
        base_world_quat=(0.0, 0.0, 0.0, 1.0),
        objects={
            "car_01": {"object_prim_path": "/World/Car"},
            "conveyor_carriage": {"object_prim_path": "/World/Conveyor"},
        },
        sim_time=SimpleNamespace(now_seconds=lambda: state["t"], sleep=fake_sleep),
        use_stamped=True,
        frame_id="base_footprint",
    )

    desired_dx, desired_dy = -1.55, -1.80
    desired_yaw = math.pi / 2.0
    nav_mod.skill_navigate_to_object(
        ctx,
        {
            "object_key": "car_01",
            "reference_object_key": "conveyor_carriage",
            "approach_offset_x": desired_dx,
            "approach_offset_y": desired_dy,
            "yaw": desired_yaw,
            "direct_approach_max_dist_m": 6.5,
            "direct_approach_max_yaw_rad": 3.2,
            "direct_approach_max_v_xy": 0.45,
            "direct_approach_max_w_z": 0.55,
            "direct_approach_pos_tol_m": 0.025,
            "direct_approach_yaw_tol_rad": 0.04,
            "direct_approach_timeout": 18.0,
        },
    )

    # Verify robot landed at EXACT desired offset relative to live car in conveyor frame!
    final_car_x = state["conv_x"] + car_in_conv[0]
    final_car_y = car_in_conv[1]
    err_x = (final_car_x + desired_dx) - state["robot_x"]
    err_y = (final_car_y + desired_dy) - state["robot_y"]
    err_xy = math.hypot(err_x, err_y)
    err_yaw = abs(math.atan2(math.sin(desired_yaw - state["robot_yaw"]), math.cos(desired_yaw - state["robot_yaw"])))
    assert err_xy <= 0.026, f"expected <=26mm conveyor-relative error, got {err_xy*1000:.1f}mm"
    assert err_yaw <= 0.045, f"expected <=0.045rad yaw error, got {err_yaw:.3f}rad"
    assert state["t"] < 14.0, f"expected quick convergence & conveyor-frame settle, took {state['t']:.2f}s"


def test_queue_requires_nav2_skips_direct_only_queues():
    direct_only = [
        BlockSpec(
            skill="nav.navigate_to_object",
            params={"object_key": "car_01", "direct_approach_max_dist_m": 6.0},
        ),
        BlockSpec(
            skill="nav.navigate_relative",
            params={"relative_position": [0.5, 0.0, 0.0], "mode": "direct"},
        ),
    ]
    assert not queue_requires_nav2(direct_only)

    needs_nav2 = [
        ParallelSpec(
            skills=(
                BlockSpec(
                    skill="nav.navigate_to_object",
                    params={"object_key": "car_01", "via_offsets": [[-1.0, 0.0]]},
                ),
            )
        )
    ]
    assert queue_requires_nav2(needs_nav2)
