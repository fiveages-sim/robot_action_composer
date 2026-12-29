"""Unit tests for pluggable SimBackend, Motrix socket RPC, hardware detection, and optional robot.yaml."""

from __future__ import annotations

import json
import socket
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from robot_action_composer.discovery.registry_loader import load_motion_entries
from robot_action_composer.hardware_detection import (
    classify_motion_environment_from_plugins,
    classify_sim_backend_from_plugins,
)
from robot_action_composer.isaac_sim import (
    ensure_get_prim_attribute_service,
    get_entity_pose_world_service,
    get_prim_translate_local,
    randomize_object_xyz_after_reset,
    reset_simulation_state,
    try_get_prim_local_rotation_xyzw,
    try_get_prim_orient_local_xyzw,
    try_get_prim_translate_local,
)
from robot_action_composer.sim_backend import (
    IsaacSimBackend,
    MotrixSocketBackend,
    get_sim_backend,
    probe_motrix_socket,
    use_sim_backend,
)
from robot_action_composer.task_runtime import object_binding


def test_hardware_detection_classifies_motrix_isaac_and_real() -> None:
    assert classify_sim_backend_from_plugins(["motrix_ros2_control/MotrixSystem"]) == "motrix"
    assert classify_motion_environment_from_plugins(["motrix_ros2_control/MotrixSystem"]) == "sim"

    assert classify_sim_backend_from_plugins(["isaacsim_ros2_control/IsaacSimSystem"]) == "isaac"
    assert classify_motion_environment_from_plugins(["isaacsim_ros2_control/IsaacSimSystem"]) == "sim"

    assert classify_sim_backend_from_plugins(["topic_based_ros2_control/TopicBasedSystem"]) == "isaac"
    assert classify_sim_backend_from_plugins(["my_real_hw/RealSystem"]) == "real"
    assert classify_motion_environment_from_plugins(["my_real_hw/RealSystem"]) == "real"


def test_isaac_sim_does_not_eager_import_isaac_msgs() -> None:
    # Unload if present from unrelated run, then import isaac_sim freshly
    assert "isaac_ros2_messages" not in sys.modules
    assert "simulation_interfaces" not in sys.modules
    assert get_sim_backend().name == "isaac"


def _start_mock_scene_server(sock_path: Path):
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(4)
    srv.settimeout(0.1)
    stop = threading.Event()
    calls: list[dict[str, Any]] = []

    def _serve() -> None:
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                buf = bytearray()
                while not stop.is_set():
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    nl = chunk.find(b"\n")
                    if nl >= 0:
                        buf.extend(chunk[:nl])
                        break
                    buf.extend(chunk)
                if not buf:
                    continue
                req = json.loads(bytes(buf).decode("utf-8"))
                calls.append(req)
                op = req.get("op")
                if op == "ping":
                    resp = {"ok": True, "pid": 1234, "robot": "fiveages_w2", "sim_time": 2.5}
                elif op == "get_pose":
                    resp = {
                        "ok": True,
                        "position": [1.0, 2.0, 3.0],
                        "orientation": [0.0, 0.0, 0.0, 1.0],
                    }
                elif op == "get_relative_pose":
                    resp = {
                        "ok": True,
                        "position": [0.1, -0.2, 0.3],
                        "orientation": [0.0, 0.70710678, 0.0, 0.70710678],
                    }
                elif op == "get_local_xform":
                    resp = {
                        "ok": True,
                        "translate": [0.4, 0.5, 0.6],
                        "rotation": [0.0, 0.0, 0.0, 1.0],
                    }
                elif op == "list_prims":
                    resp = {
                        "ok": True,
                        "links": ["/World/crates/crate_gray_04"],
                        "prims": ["/World/crates", "/World/crates/crate_gray_04"],
                    }
                elif op == "get_poses":
                    targets = req.get("prims") or ["/World/crates/crate_gray_04"]
                    resp = {
                        "ok": True,
                        "poses": {
                            str(p): {
                                "position": [1.0, 2.0, 0.84],
                                "orientation": [0.0, 0.0, 0.0, 1.0],
                                "linear_speed": 0.01,
                            }
                            for p in targets
                        },
                    }
                elif op == "set_body_poses":
                    resp = {
                        "ok": True,
                        "updated": len(req.get("bodies") or []),
                        "sim_time": 2.9,
                        "settle_steps": 30,
                    }
                elif op == "randomize_local_xyz":
                    resp = {"ok": True, "before": [0.0, 0.0, 0.0], "after": [0.02, -0.01, 0.0]}
                elif op == "reset":
                    resp = {"ok": True, "sim_time": 2.8, "settle_steps": 60}
                else:
                    resp = {"ok": False, "error": f"unknown {op}"}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    return srv, stop, t, calls


def test_motrix_socket_backend_and_delegation(tmp_path: Path) -> None:
    sock_path = tmp_path / "scene.sock"
    assert probe_motrix_socket(sock_path) is None

    srv, stop, thread, calls = _start_mock_scene_server(sock_path)
    try:
        ping = probe_motrix_socket(sock_path)
        assert ping is not None
        assert ping["robot"] == "fiveages_w2"

        backend = MotrixSocketBackend(sock_path)
        with use_sim_backend(backend):
            assert get_sim_backend().name == "motrix"

            ensure_get_prim_attribute_service()
            pos, quat = get_entity_pose_world_service("/World/scene/crates/crate_gray_04")
            assert pos == pytest.approx((1.0, 2.0, 3.0))
            assert quat == pytest.approx((0.0, 0.0, 0.0, 1.0))

            assert get_prim_translate_local("/World/a") == pytest.approx((0.4, 0.5, 0.6))
            assert try_get_prim_translate_local("/World/a") == pytest.approx((0.4, 0.5, 0.6))
            assert try_get_prim_orient_local_xyzw("/World/a") == pytest.approx((0.0, 0.0, 0.0, 1.0))
            assert try_get_prim_local_rotation_xyzw("/World/a") == pytest.approx((0.0, 0.0, 0.0, 1.0))

            # object_binding fast paths use backend.get_prim_relative_pose without /get_prim_attribute
            relative_cache = {}
            rel_t, rel_q = object_binding.resolve_prim_relative_pose(
                "/World/link7", "/World/link7/tcp", cache=relative_cache
            )
            assert rel_t == pytest.approx((0.1, -0.2, 0.3))
            assert rel_q == pytest.approx((0.0, 0.70710678, 0.0, 0.70710678))
            object_binding.resolve_prim_relative_pose(
                "/World/link7", "/World/link7/tcp", cache=relative_cache, live=True
            )
            assert calls[-1]["live"] is True

            off = object_binding.resolve_object_local_offset_from_grasp_prim(
                "/World/crate", "/World/crate/handle_02"
            )
            assert off == pytest.approx((0.1, -0.2, 0.3))

            ori = object_binding.resolve_object_local_orient_from_grasp_prim(
                "/World/crate", "/World/crate/handle_02"
            )
            assert ori == pytest.approx((0.0, 0.70710678, 0.0, 0.70710678))

            randomize_object_xyz_after_reset("/World/crate", enabled=True, xyz_offset=0.04)

            listing = backend.list_prims("/World/crates")
            assert "/World/crates/crate_gray_04" in listing["links"]

            poses = backend.get_entity_poses_world(["/World/crates/crate_gray_04"])
            assert poses["/World/crates/crate_gray_04"][0] == pytest.approx((1.0, 2.0, 0.84))
            assert poses["/World/crates/crate_gray_04"][2] == pytest.approx(0.01)

            poses_pref = backend.get_entity_poses_world(prefix="/World/crates")
            assert "/World/crates/crate_gray_04" in poses_pref

            moved = backend.set_body_poses_world(
                [{"prim": "/World/crates/crate_gray_04", "position": [7.5, 8.0, 0.02], "orientation": [0.0, 0.0, 0.0, 1.0]}]
            )
            assert moved["ok"] is True
            assert moved["updated"] == 1

            reset_simulation_state(
                "/World/crate",
                post_reset_wait=0.0,
                enable_settle_wait=True,
                settle_max_wait=0.2,
                settle_sample_interval=0.01,
                settle_stable_samples=2,
            )

        # Restored back to default IsaacSimBackend
        assert isinstance(get_sim_backend(), IsaacSimBackend)
        ops = [c["op"] for c in calls]
        assert "get_pose" in ops
        assert "get_relative_pose" in ops
        assert "randomize_local_xyz" in ops
        assert "list_prims" in ops
        assert "get_poses" in ops
        assert "set_body_poses" in ops
        assert "reset" in ops
    finally:
        stop.set()
        thread.join(timeout=1.0)
        srv.close()


def test_usd_project_without_robot_yaml_loads_with_default_robot_key(tmp_path: Path) -> None:
    shared_robots = tmp_path / "shared" / "robots"
    bot_dir = shared_robots / "Vendor" / "Bot"
    (bot_dir / "task_configs").mkdir(parents=True)
    (bot_dir / "robot.yaml").write_text(
        "key: test_bot\nlabel: Test Bot\nbase_link_entity_path: /World/bot/base_link\n",
        encoding="utf-8",
    )
    (bot_dir / "task_configs" / "noop.yaml").write_text(
        "task_key: noop\nlabel: Noop\ntask_queue:\n  - skill: robot.snapshot_state\n",
        encoding="utf-8",
    )

    project = tmp_path / "usd_proj"
    (project / "env").mkdir(parents=True)
    (project / "task_configs").mkdir(parents=True)
    (project / "task_configs" / "move_box.yaml").write_text(
        "task_key: move_box\nlabel: Move Box\ntask_queue:\n  - skill: robot.snapshot_state\n",
        encoding="utf-8",
    )

    # Without default_robot_key, missing robot.yaml raises ValueError
    with pytest.raises(ValueError):
        load_motion_entries(project, robots_root=shared_robots)

    # With default_robot_key, project loads cleanly without robot.yaml
    entries = load_motion_entries(project, robots_root=shared_robots, default_robot_key="test_bot")
    assert "test_bot" in entries
    assert "move_box" in entries["test_bot"]["tasks"]
    assert entries["test_bot"]["project_robot_yaml"] is None


def test_isaac_sim_backend_stream_methods(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from simulation_interfaces.msg import Result

    backend = IsaacSimBackend()
    calls: list[tuple[str, Any]] = []

    def _make_state(xyz: tuple[float, float, float], xyzw: tuple[float, float, float, float], vxyz: tuple[float, float, float]):
        return SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=xyz[0], y=xyz[1], z=xyz[2]),
                orientation=SimpleNamespace(x=xyzw[0], y=xyzw[1], z=xyzw[2], w=xyzw[3]),
            ),
            twist=SimpleNamespace(
                linear=SimpleNamespace(x=vxyz[0], y=vxyz[1], z=vxyz[2]),
                angular=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            ),
        )

    set_state_result = Result(result=Result.RESULT_OK, error_message="Successfully set state for entity")

    def _fake_call_once(_srv_type: type, srv_name: str, request: Any, *, timeout: float = 8.0) -> Any:
        del timeout
        calls.append((srv_name, request))
        if srv_name == "/get_entities":
            return SimpleNamespace(
                result=Result(result=Result.RESULT_OK, error_message=""),
                entities=[
                    "/World/default/crates",
                    "/World/default/crates/crate_gray_01",
                    "/World/default/crates/crate_gray_01/handle_01",
                    "/World/default/crates/crate_gray_02",
                ],
            )
        if srv_name == "/get_entities_states":
            return SimpleNamespace(
                result=Result(result=Result.RESULT_OK, error_message=""),
                entities=["/World/default/crates/crate_gray_01"],
                states=[_make_state((1.0, 2.0, 0.8), (0.0, 0.0, 0.0, 1.0), (0.3, 0.4, 0.0))],
            )
        if srv_name == "/set_entity_state":
            return SimpleNamespace(result=set_state_result)
        raise AssertionError(f"Unexpected service call: {srv_name}")

    monkeypatch.setattr(backend, "_call_service_once", _fake_call_once)
    monkeypatch.setattr(
        backend,
        "get_entity_pose_world",
        lambda path, **_kw: ((9.0, 8.0, 0.5), (0.0, 0.0, 1.0, 0.0)),
    )

    listing = backend.list_prims("/World/default/crates")
    assert listing["links"] == [
        "/World/default/crates/crate_gray_01",
        "/World/default/crates/crate_gray_02",
    ]
    assert "/World/default/crates/crate_gray_01/handle_01" in listing["prims"]
    assert calls[-1][1].filters.filter == r"^/World/default/crates(?:/|$)"

    poses_pref = backend.get_entity_poses_world(prefix="/World/default/crates")
    assert poses_pref["/World/default/crates/crate_gray_01"][0] == pytest.approx((1.0, 2.0, 0.8))
    assert poses_pref["/World/default/crates/crate_gray_01"][2] == pytest.approx(0.5)

    poses_ent = backend.get_entity_poses_world(
        ["/World/default/crates/crate_gray_01", "/World/default/crates/crate_gray_02"]
    )
    assert poses_ent["/World/default/crates/crate_gray_01"][2] == pytest.approx(0.5)
    assert poses_ent["/World/default/crates/crate_gray_02"] == (
        (9.0, 8.0, 0.5),
        (0.0, 0.0, 1.0, 0.0),
        0.0,
    )

    # Succeeds on RESULT_OK even though Isaac populates error_message with "Successfully set state..."
    res = backend.set_body_poses_world(
        [{"prim": "/World/default/crates/crate_gray_01", "position": [7.5, 8.0, 0.02], "orientation": [0.0, 0.0, 0.0, 1.0]}],
        zero_velocity=True,
        settle_seconds=0.0,
    )
    assert res == {"ok": True, "updated": 1, "settle_seconds": 0.0}
    set_req = calls[-1][1]
    assert set_req.entity == "/World/default/crates/crate_gray_01"
    assert set_req.state.pose.position.x == pytest.approx(7.5)
    assert set_req.state.twist.linear.x == 0.0
    assert set_req.state.twist.angular.z == 0.0

    # Raises RuntimeError when Result != RESULT_OK
    set_state_result = Result(result=Result.RESULT_NOT_FOUND, error_message="Entity not found")
    with pytest.raises(RuntimeError, match="Entity not found"):
        backend.set_body_poses_world(
            [{"prim": "/World/missing", "position": [0.0, 0.0, 0.0]}],
            settle_seconds=0.0,
        )


def test_read_robot_description_returns_immediately_from_latched_topic(monkeypatch) -> None:
    import time as time_mod
    from types import SimpleNamespace
    from robot_action_composer.hardware_detection import read_robot_description_from_ros

    class _FakeNode:
        def __init__(self) -> None:
            self._cb = None
            self.destroyed = False

        def create_subscription(self, _msg_t, _topic, cb, _qos):
            self._cb = cb
            return "sub"

        def create_client(self, _srv_t, _srv_name):
            return SimpleNamespace(service_is_ready=lambda: False)

        def destroy_subscription(self, _sub) -> None:
            pass

        def destroy_client(self, _cli) -> None:
            pass

        def destroy_node(self) -> None:
            self.destroyed = True

    fake_node = _FakeNode()

    def _fake_spin_once(_node, timeout_sec=0.05):
        if fake_node._cb is not None:
            fake_node._cb(SimpleNamespace(data="<robot name='w2'/>"))

    fake_rclpy = SimpleNamespace(
        ok=lambda: True,
        init=lambda: None,
        create_node=lambda _name: fake_node,
        spin_once=_fake_spin_once,
    )
    fake_qos_mod = SimpleNamespace(
        DurabilityPolicy=SimpleNamespace(TRANSIENT_LOCAL=1),
        HistoryPolicy=SimpleNamespace(KEEP_LAST=1),
        QoSProfile=lambda **kw: kw,
        ReliabilityPolicy=SimpleNamespace(RELIABLE=1),
    )
    fake_get_params = SimpleNamespace(
        Request=lambda **kw: kw,
    )
    monkeypatch.setitem(sys.modules, "rclpy", fake_rclpy)
    monkeypatch.setitem(sys.modules, "rclpy.qos", fake_qos_mod)
    monkeypatch.setitem(sys.modules, "rcl_interfaces", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "rcl_interfaces.srv", SimpleNamespace(GetParameters=fake_get_params))
    monkeypatch.setitem(sys.modules, "std_msgs", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "std_msgs.msg", SimpleNamespace(String=object))

    t0 = time_mod.monotonic()
    xml = read_robot_description_from_ros(timeout_sec=2.0)
    assert time_mod.monotonic() - t0 < 0.3
    assert xml == "<robot name='w2'/>"
    assert fake_node.destroyed is True


def test_resolve_object_local_offset_zero_authored_vs_missing_warn(monkeypatch, capsys) -> None:
    """Explicitly authored (0,0,0) marker (e.g. box1/bottom) must not trigger missing-xformOp WARN."""
    from robot_action_composer import isaac_sim
    from robot_action_composer.sim_backend import IsaacSimBackend, use_sim_backend
    from robot_action_composer.task_runtime import object_binding

    monkeypatch.setattr(isaac_sim, "ensure_get_prim_attribute_service", lambda **kw: None)
    monkeypatch.setattr(isaac_sim, "try_get_prim_orient_local_xyzw", lambda _p, **kw: (0.0, 0.0, 0.0, 1.0))

    with use_sim_backend(IsaacSimBackend()):
        # Case 1: xformOp:translate explicitly authored as (0, 0, 0) -> no warning
        monkeypatch.setattr(isaac_sim, "try_get_prim_translate_local", lambda _p, **kw: (0.0, 0.0, 0.0))
        off_authored = object_binding.resolve_object_local_offset_from_grasp_prim(
            "/World/box1", "/World/box1/bottom", cache={}
        )
        assert off_authored == pytest.approx((0.0, 0.0, 0.0))
        out1 = capsys.readouterr().out
        assert "[WARN] [ObjectBind]" not in out1

        # Case 2: xformOp:translate missing (returns None) -> warning preserved
        monkeypatch.setattr(isaac_sim, "try_get_prim_translate_local", lambda _p, **kw: None)
        off_missing = object_binding.resolve_object_local_offset_from_grasp_prim(
            "/World/box1", "/World/box1/missing_marker", cache={}
        )
        assert off_missing == pytest.approx((0.0, 0.0, 0.0))
        out2 = capsys.readouterr().out
        assert "[WARN] [ObjectBind]" in out2
        assert "xformOp attributes may be missing" in out2
