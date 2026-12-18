"""Unit tests for motion-generation cinematography session, config discovery, and IPC."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import threading
from types import SimpleNamespace

import pytest
import yaml

from robot_action_composer.task_config_io import (
    discover_task_configs,
    validate_runtime_defaults_keys,
)
from robot_action_composer.task_runtime.cinematography import (
    CinemaOptions,
    CinematographySession,
    resolve_camera_script_source,
)


def test_camera_yaml_ignored_by_task_discovery_and_auto_resolved(tmp_path: Path) -> None:
    task_dir = tmp_path / "fiveages_w2"
    task_dir.mkdir(parents=True)
    task_yaml = task_dir / "demo_task.yaml"
    task_yaml.write_text(
        yaml.safe_dump(
            {
                "task_key": "demo_task",
                "default_scene": "default",
                "task_queue": [{"skill": "robot.fsm_command", "id": "step_1"}],
                "scene_presets": {"default": {"skill_params": {}}},
            }
        ),
        encoding="utf-8",
    )
    cam_yaml = task_dir / "demo_task.camera.yaml"
    cam_yaml.write_text(
        yaml.safe_dump(
            {
                "fps": 30,
                "shots": [
                    {
                        "name": "hero",
                        "mode": "static",
                        "trigger": {"block": "step_1", "on": "pre"},
                        "eye": [1.0, -2.0, 1.5],
                        "look_at": [0.0, 0.0, 1.0],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    disc = discover_task_configs(tmp_path, robot_dir_name="fiveages_w2")
    assert list(disc.tasks.keys()) == ["demo_task"]

    src_path, src_dict = resolve_camera_script_source(
        explicit_path=None,
        task_entry=disc.tasks["demo_task"],
        scene="default",
    )
    assert src_path == cam_yaml.resolve()
    assert src_dict is not None
    assert src_dict["fps"] == 30
    assert src_dict["shots"][0]["name"] == "hero"


def test_inline_cinematography_allowed_in_runtime_validation() -> None:
    stripped = validate_runtime_defaults_keys(
        {
            "frame_id": "world",
            "cinematography": {"fps": 30, "default_eye": (1.0, 2.0, 3.0)},
        },
        context="unit_test",
    )
    assert stripped == {"frame_id": "world"}


def test_cinematography_session_socket_lifecycle(tmp_path: Path) -> None:
    sock_path = tmp_path / "capture.sock"
    received: list[dict] = []

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(8)
    srv.settimeout(5.0)
    stop_flag = threading.Event()

    def _serve() -> None:
        while not stop_flag.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                data = b""
                while b"\n" not in data:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    data += chunk
                req = json.loads(data.decode("utf-8").strip())
                received.append(req)
                cmd = req.get("cmd")
                if cmd == "cinema_record_start":
                    resp = {"ok": True, "prim_count": 42, "take_dir": req.get("take_dir", "")}
                elif cmd == "cinema_record_cue":
                    resp = {"ok": True, "sim_time": 1.25, "cue_count": len(received)}
                elif cmd == "cinema_record_stop":
                    resp = {
                        "ok": True,
                        "take_dir": str(tmp_path / "take"),
                        "frames": 60,
                        "cue_count": 2,
                        "duration_sim_s": 2.0,
                        "effective_rtf": 0.9,
                        "size_mb": 0.12,
                    }
                else:
                    resp = {"ok": False, "error": f"unexpected {cmd}"}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    try:
        opts = CinemaOptions.from_cli(
            record_video=str(tmp_path / "demo.mp4"),
            cinema_mode="record-only",
            cinema_quality="balanced",
            cinema_fps=30,
            cinema_res="1280x720",
            cinema_take_dir=str(tmp_path / "take"),
            cinema_socket=str(sock_path),
        )
        session = CinematographySession(
            options=opts,
            project_root=tmp_path,
            robot_key="fiveages_w2",
            task_key="loading_and_unloading",
            scene_name="default",
            task_entry={"cinematography": {"fps": 30, "default_eye": (1.0, -2.0, 1.5)}},
            scene_usd=tmp_path / "room.usda",
        )
        runtime = SimpleNamespace(
            objects={"component": {"object_prim_path": "/World/scene/component"}},
            active_object="component",
            single_arm=SimpleNamespace(base_link_entity_path="/World/FiveAges_W2/base_link"),
        )
        session.prepare(runtime=runtime)
        # Lazy start: nothing sent until first block pre_block_hook
        assert received == []

        ctx = SimpleNamespace(
            runtime=runtime,
            segment=SimpleNamespace(index=0),
            sim_time=SimpleNamespace(now_seconds=lambda: 10.5),
            current_block=SimpleNamespace(task_key="loading_and_unloading", scene="default", block_key="open_door"),
        )
        spec = SimpleNamespace(id="open_door", skill="single_arm.pick")
        session.pre_block_hook(ctx, spec)
        session.post_block_hook(ctx, spec)
        res = session.stop()

        assert res is not None and res["ok"] is True
        cmds = [r["cmd"] for r in received]
        assert cmds == [
            "cinema_record_start",
            "cinema_record_cue",
            "cinema_record_cue",
            "cinema_record_stop",
        ]
        assert received[0]["objects"] == {"component": "/World/scene/component"}
        assert received[0]["camera_script"]["default_eye"] == [1.0, -2.0, 1.5]
        assert received[1]["phase"] == "pre"
        assert received[2]["phase"] == "post"
        assert session.render_offline() == 0
    finally:
        stop_flag.set()
        srv.close()
        t.join(timeout=2.0)
