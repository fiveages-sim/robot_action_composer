"""Unit tests for smooth multi-waypoint navigation, direct servo approach, and direct relative move."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import robot_action_composer.task_runtime.skills.navigation as nav_mod


def _make_ctx(*, base_pos=(0.0, 0.0, 0.0), base_quat=(0.0, 0.0, 0.0, 1.0), node=None, iface=None):
    clock = {"t": 0.0}
    if iface is None:
        iface = SimpleNamespace(
            robot_node=node,
            navigate_to_pose=MagicMock(return_value=True),
            lookup_transform=None,
        )
    return SimpleNamespace(
        base_link_entity_path="/World/FiveAges_W2/Linkhou_S2/base_footprint",
        base_world_pos=base_pos,
        base_world_quat=base_quat,
        objects={
            "pallet_01": {"object_prim_path": "/World/default/pallet_01"},
        },
        interface=iface,
        sim_time=SimpleNamespace(
            now_seconds=lambda: clock["t"],
            sleep=lambda dt: clock.__setitem__("t", clock["t"] + dt),
        ),
    )


def test_servo_prefers_cmd_vel_nav_when_subscribed_and_falls_back_to_cmd_vel(monkeypatch) -> None:
    topics_created: list[str] = []
    published_nav: list[tuple[float, float, float]] = []
    published_raw: list[tuple[float, float, float]] = []

    class _FakePub:
        def __init__(self, sink: list[tuple[float, float, float]]) -> None:
            self._sink = sink

        def publish(self, msg) -> None:
            self._sink.append((msg.linear.x, msg.linear.y, msg.angular.z))

    class _FakeNodeSubscribed:
        def count_subscribers(self, topic: str) -> int:
            return 1 if "cmd_vel_nav" in topic else 0

        def create_publisher(self, _msg_t, topic: str, _qos: int):
            topics_created.append(topic)
            return _FakePub(published_nav if topic == "cmd_vel_nav" else published_raw)

    poses = iter(
        [
            ((0.0, 0.10, 0.0), (0.0, 0.0, 0.0, 1.0)),
            ((0.0, 0.01, 0.0), (0.0, 0.0, 0.0, 1.0)),
            ((0.0, 0.01, 0.0), (0.0, 0.0, 0.0, 1.0)),
            ((0.0, 0.01, 0.0), (0.0, 0.0, 0.0, 1.0)),
            ((0.0, 0.01, 0.0), (0.0, 0.0, 0.0, 1.0)),
            ((0.0, 0.01, 0.0), (0.0, 0.0, 0.0, 1.0)),
        ]
    )
    last_pose = ((0.0, 0.01, 0.0), (0.0, 0.0, 0.0, 1.0))

    def _fake_pose(_path: str):
        nonlocal last_pose
        try:
            last_pose = next(poses)
        except StopIteration:
            pass
        return last_pose

    monkeypatch.setattr(nav_mod, "get_entity_pose_world_service", _fake_pose)

    ctx = _make_ctx(node=_FakeNodeSubscribed())
    ok = nav_mod._servo_base_to_world_pose(ctx, target_x=0.0, target_y=0.0, target_yaw=0.0)
    assert ok is True
    assert topics_created == ["cmd_vel_nav"]
    assert len(published_nav) >= 2
    assert published_nav[-1] == (0.0, 0.0, 0.0)
    assert published_raw == []

    # Fallback to cmd_vel when no subscribers exist on cmd_vel_nav
    topics_created.clear()
    published_nav.clear()
    poses = iter(
        [
            ((0.0, 0.10, 0.0), (0.0, 0.0, 0.0, 1.0)),
            ((0.0, 0.01, 0.0), (0.0, 0.0, 0.0, 1.0)),
            ((0.0, 0.01, 0.0), (0.0, 0.0, 0.0, 1.0)),
            ((0.0, 0.01, 0.0), (0.0, 0.0, 0.0, 1.0)),
            ((0.0, 0.01, 0.0), (0.0, 0.0, 0.0, 1.0)),
            ((0.0, 0.01, 0.0), (0.0, 0.0, 0.0, 1.0)),
        ]
    )

    class _FakeNodeUnsubscribed:
        def count_subscribers(self, _topic: str) -> int:
            return 0

        def create_publisher(self, _msg_t, topic: str, _qos: int):
            topics_created.append(topic)
            return _FakePub(published_raw)

    ctx2 = _make_ctx(node=_FakeNodeUnsubscribed())
    ok2 = nav_mod._servo_base_to_world_pose(ctx2, target_x=0.0, target_y=0.0, target_yaw=0.0)
    assert ok2 is True
    assert topics_created == ["cmd_vel"]
    assert published_raw[-1] == (0.0, 0.0, 0.0)


def _mock_pallet_edges(monkeypatch, *, cx: float = 1.0, cy: float = 2.0, half: float = 0.6):
    def _pose(x: float, y: float):
        return SimpleNamespace(position=SimpleNamespace(x=float(x), y=float(y), z=0.0))

    edge_map = {
        "/World/default/pallet_01/edge_mid_pos_x": _pose(cx + half, cy),
        "/World/default/pallet_01/edge_mid_neg_x": _pose(cx - half, cy),
        "/World/default/pallet_01/edge_mid_pos_y": _pose(cx, cy + half),
        "/World/default/pallet_01/edge_mid_neg_y": _pose(cx, cy - half),
    }

    def _resolve_nav(_ctx, *, object_prim_path: str, **_kw):
        return edge_map[object_prim_path]

    monkeypatch.setattr(nav_mod, "resolve_nav_object_pose_for_task", _resolve_nav)


def test_navigate_to_pallet_uses_through_poses_and_direct_approach(monkeypatch) -> None:
    _mock_pallet_edges(monkeypatch, cx=1.0, cy=2.0, half=0.6)

    through_calls: list[list[tuple[float, float, float]]] = []
    world_nav_calls: list[tuple[float, float, float]] = []
    servo_calls: list[tuple[float, float, float]] = []
    fine_align_calls: list[tuple[float, float, float]] = []

    def _fake_through(_ctx, *, waypoints_world, **_kw):
        through_calls.append(list(waypoints_world))
        return [], nav_mod._default_meta(_ctx)

    def _fake_world(_ctx, *, nav_x, nav_y, yaw, **_kw):
        world_nav_calls.append((nav_x, nav_y, yaw))
        return [], nav_mod._default_meta(_ctx)

    def _fake_servo(_ctx, *, target_x, target_y, target_yaw, **_kw):
        servo_calls.append((target_x, target_y, target_yaw))
        return True

    def _fake_fine(_ctx, *, target_x, target_y, target_yaw, **_kw):
        fine_align_calls.append((target_x, target_y, target_yaw))

    monkeypatch.setattr(nav_mod, "_execute_world_nav_through_poses", _fake_through)
    monkeypatch.setattr(nav_mod, "_execute_world_nav", _fake_world)
    monkeypatch.setattr(nav_mod, "_servo_base_to_world_pose", _fake_servo)
    monkeypatch.setattr(nav_mod, "_fine_align_base_cmd_vel", _fake_fine)

    # Robot already arrived at align pose (1.3, 0.6, yaw=+pi/2) after through_poses
    # Approach pose for slot=[1,0], side=-y, approach_distance=0.54 is (1.3, 0.86, yaw=+pi/2) -> dist=0.26 <= 0.45
    q_plus_y = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
    monkeypatch.setattr(
        nav_mod,
        "get_entity_pose_world_service",
        lambda _p: ((1.3, 0.60, 0.0), q_plus_y),
    )

    ctx = _make_ctx()
    nav_mod.skill_navigate_to_pallet(
        ctx,
        {
            "object_key": "pallet_01",
            "approach_side": "-y",
            "align_distance": 0.80,
            "approach_distance": 0.54,
            "layout": "2x2",
            "slot": [1, 0],
            "via_world_waypoints": [[-0.5, 0.2, 1.57], [-0.5, 0.6, 0.0]],
            "direct_approach_max_dist_m": 0.45,
            "fine_align_tol_m": 0.025,
        },
    )

    assert len(through_calls) == 1
    assert len(through_calls[0]) == 3  # 2 via waypoints + align pose
    assert world_nav_calls == []
    assert len(servo_calls) == 1
    assert abs(servo_calls[0][0] - 1.3) < 1e-6
    assert abs(servo_calls[0][1] - 0.86) < 1e-6
    assert fine_align_calls == []  # skipped redundant fine align

    # When yaw or distance exceeds threshold, falls back to _execute_world_nav + fine_align
    through_calls.clear()
    world_nav_calls.clear()
    servo_calls.clear()
    fine_align_calls.clear()
    monkeypatch.setattr(
        nav_mod,
        "get_entity_pose_world_service",
        lambda _p: ((1.3, 0.0, 0.0), q_plus_y),  # dist=0.86 > 0.45
    )
    nav_mod.skill_navigate_to_pallet(
        ctx,
        {
            "object_key": "pallet_01",
            "approach_side": "-y",
            "align_distance": 0.80,
            "approach_distance": 0.54,
            "layout": "2x2",
            "slot": [1, 0],
            "direct_approach_max_dist_m": 0.45,
            "fine_align_tol_m": 0.025,
        },
    )
    assert len(world_nav_calls) == 2  # align + approach
    assert servo_calls == []
    assert len(fine_align_calls) == 1


def test_navigate_relative_direct_vs_nav2_fallback(monkeypatch) -> None:
    servo_calls: list[tuple[float, float, float]] = []

    def _fake_servo(_ctx, *, target_x, target_y, target_yaw, **_kw):
        servo_calls.append((target_x, target_y, target_yaw))
        return True

    monkeypatch.setattr(nav_mod, "_servo_base_to_world_pose", _fake_servo)
    monkeypatch.setattr(
        nav_mod,
        "get_entity_pose_world_service",
        lambda _p: ((1.0, 2.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
    )

    ctx = _make_ctx()
    # mode=direct within 1.0m
    nav_mod.skill_navigate_relative(
        ctx,
        {"relative_position": [-0.6, 0.0, 0.0], "mode": "direct"},
    )
    assert len(servo_calls) == 1
    assert abs(servo_calls[0][0] - 0.4) < 1e-6
    assert abs(servo_calls[0][1] - 2.0) < 1e-6
    assert ctx.interface.navigate_to_pose.call_count == 0

    # default mode=nav2 still uses navigate_to_pose
    servo_calls.clear()
    nav_mod.skill_navigate_relative(ctx, {"relative_position": [-0.6, 0.0, 0.0]})
    assert servo_calls == []
    assert ctx.interface.navigate_to_pose.call_count == 1

    # mode=direct exceeding direct_max_dist_m falls back to navigate_to_pose
    nav_mod.skill_navigate_relative(
        ctx,
        {"relative_position": [-1.5, 0.0, 0.0], "mode": "direct", "direct_max_dist_m": 1.0},
    )
    assert servo_calls == []
    assert ctx.interface.navigate_to_pose.call_count == 2


def test_world_nav_quick_reject_retries_at_250ms(monkeypatch) -> None:
    calls = {"n": 0}

    def _fake_nav(*_args, **_kwargs):
        calls["n"] += 1
        return calls["n"] >= 3

    warnings: list[str] = []
    monkeypatch.setattr(nav_mod, "log_warn", lambda msg: warnings.append(msg))
    monkeypatch.setattr(nav_mod, "_refresh_base_pose", lambda _ctx: None)

    ctx = _make_ctx()
    ctx.interface.navigate_to_pose = _fake_nav
    slept: list[float] = []
    ctx.sim_time = SimpleNamespace(
        now_seconds=lambda: 0.0,
        sleep=lambda dt: slept.append(dt),
    )

    nav_mod._execute_world_nav(
        ctx,
        nav_x=1.0,
        nav_y=2.0,
        yaw=0.0,
        frame_id="map",
        timeout=10.0,
        poll_period=0.1,
        label="test",
        log_context="pallet",
    )
    assert calls["n"] == 3
    assert slept == [0.25, 0.25]
    assert len(warnings) == 1
    assert "0.25s" in warnings[0]


def test_navigate_to_object_via_offsets_waypoints_and_through_modes(monkeypatch) -> None:
    obj_pose = SimpleNamespace(position=SimpleNamespace(x=-1.45, y=3.20, z=0.10))
    monkeypatch.setattr(nav_mod, "resolve_nav_object_pose_for_task", lambda *_a, **_kw: obj_pose)

    world_calls: list[tuple[float, float, float, str]] = []
    through_calls: list[list[tuple[float, float, float]]] = []

    def _fake_world(_ctx, *, nav_x, nav_y, yaw, log_context, **_kw):
        world_calls.append((nav_x, nav_y, yaw, log_context))
        return [], nav_mod._default_meta(_ctx)

    def _fake_through(_ctx, *, waypoints_world, **_kw):
        through_calls.append(list(waypoints_world))
        return [], nav_mod._default_meta(_ctx)

    monkeypatch.setattr(nav_mod, "_execute_world_nav", _fake_world)
    monkeypatch.setattr(nav_mod, "_execute_world_nav_through_poses", _fake_through)

    ctx = _make_ctx()
    base_params = {
        "object_prim_path": "/World/scene/scene/port3/shelf2/shelf2",
        "approach_offset_x": 1.55,
        "approach_offset_y": 0.0,
        "yaw": 3.1415,
    }

    # 1. Default via_mode="waypoints": sequential _execute_world_nav calls (turn in aisle, then approach)
    nav_mod.skill_navigate_to_object(
        ctx,
        {**base_params, "via_offsets": [[1.95, 0.0, 3.1415]]},
    )
    assert through_calls == []
    assert len(world_calls) == 2
    assert world_calls[0][0] == -1.45 + 1.95
    assert world_calls[0][1] == 3.20
    assert world_calls[0][2] == 3.1415
    assert "via[0]" in world_calls[0][3]
    assert world_calls[1][0] == -1.45 + 1.55
    assert world_calls[1][1] == 3.20
    assert world_calls[1][2] == 3.1415
    assert "via[" not in world_calls[1][3]

    # 2. via_mode="through": dispatches through _execute_world_nav_through_poses once with both poses
    world_calls.clear()
    nav_mod.skill_navigate_to_object(
        ctx,
        {**base_params, "via_offsets": [[1.95, 0.0, 3.1415]], "via_mode": "through"},
    )
    assert world_calls == []
    assert through_calls == [[(-1.45 + 1.95, 3.20, 3.1415), (-1.45 + 1.55, 3.20, 3.1415)]]

    # 3. No via waypoints: preserves single _execute_world_nav call
    through_calls.clear()
    nav_mod.skill_navigate_to_object(ctx, base_params)
    assert through_calls == []
    assert len(world_calls) == 1
    assert world_calls[0][:3] == (-1.45 + 1.55, 3.20, 3.1415)


def test_navigate_to_object_object_frame_and_direct_approach(monkeypatch) -> None:
    def _pose_xy_yaw(x: float, y: float, yaw: float):
        return SimpleNamespace(
            position=SimpleNamespace(x=x, y=y, z=0.9),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=math.sin(yaw / 2.0), w=math.cos(yaw / 2.0)),
        )

    world_calls: list[tuple[float, float, float]] = []
    servo_calls: list[tuple[float, float, float]] = []

    def _fake_world(_ctx, *, nav_x, nav_y, yaw, **_kw):
        world_calls.append((nav_x, nav_y, yaw))
        return [], nav_mod._default_meta(_ctx)

    def _fake_servo(_ctx, *, target_x, target_y, target_yaw, **_kw):
        servo_calls.append((target_x, target_y, target_yaw))
        return True

    monkeypatch.setattr(nav_mod, "_execute_world_nav", _fake_world)
    monkeypatch.setattr(nav_mod, "_servo_base_to_world_pose", _fake_servo)

    ctx = _make_ctx()
    obj_params = {
        "object_prim_path": "/World/scene/bundle/box1/box1",
        "offset_frame": "object",
        "approach_offset_x": -0.14,
        "approach_offset_y": -0.68,
        "yaw": math.pi / 2.0,
        "direct_approach_max_dist_m": 0.55,
    }

    # Case 1: box1 on port1 (yaw=pi), robot far away at origin -> Nav2 to (+1.898, +1.039, yaw=-pi/2)
    monkeypatch.setattr(
        nav_mod,
        "resolve_nav_object_pose_for_task",
        lambda *_a, **_kw: _pose_xy_yaw(1.758, 0.359, math.pi),
    )
    monkeypatch.setattr(
        nav_mod,
        "get_entity_pose_world_service",
        lambda _p: ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
    )
    nav_mod.skill_navigate_to_object(ctx, obj_params)
    assert servo_calls == []
    assert len(world_calls) == 1
    assert abs(world_calls[0][0] - 1.898) < 1e-6
    assert abs(world_calls[0][1] - 1.039) < 1e-6
    assert abs(world_calls[0][2] - (-math.pi / 2.0)) < 1e-6

    # Case 2: box1 moved to transfer (yaw=-pi/2), robot parked nearby at (0.925, -0.717, yaw=0)
    # -> direct servo to (+1.095, -0.580, yaw=0.0), dist=0.22m <= 0.55m
    world_calls.clear()
    monkeypatch.setattr(
        nav_mod,
        "resolve_nav_object_pose_for_task",
        lambda *_a, **_kw: _pose_xy_yaw(1.775, -0.720, -math.pi / 2.0),
    )
    monkeypatch.setattr(
        nav_mod,
        "get_entity_pose_world_service",
        lambda _p: ((0.925, -0.717, 0.0), (0.0, 0.0, 0.0, 1.0)),
    )
    nav_mod.skill_navigate_to_object(ctx, obj_params)
    assert world_calls == []
    assert len(servo_calls) == 1
    assert abs(servo_calls[0][0] - 1.095) < 1e-6
    assert abs(servo_calls[0][1] - (-0.580)) < 1e-6
    assert abs(servo_calls[0][2] - 0.0) < 1e-6


def test_navigate_to_pose_via_world_waypoints_uses_through_poses(monkeypatch) -> None:
    through_calls: list[list[tuple[float, float, float]]] = []

    def _fake_through(_ctx, *, waypoints_world, **_kw):
        through_calls.append(list(waypoints_world))
        return [], nav_mod._default_meta(_ctx)

    monkeypatch.setattr(nav_mod, "_execute_world_nav_through_poses", _fake_through)
    ctx = _make_ctx()
    nav_mod.skill_navigate_to_pose(
        ctx,
        {
            "x": 1.512,
            "y": 0.95,
            "yaw": 3.1415926,
            "via_world_waypoints": [[0.60, 0.30, 0.62], [1.20, 0.85]],
            "via_mode": "through",
        },
    )
    assert len(through_calls) == 1
    assert through_calls[0] == [
        (0.60, 0.30, 0.62),
        (1.20, 0.85, 3.1415926),
        (1.512, 0.95, 3.1415926),
    ]



