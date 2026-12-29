"""Backend-independent renderer selection and OVRTX viewer lifecycle."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pytest
from test_motion_main_interactive import _make_registry, _patch_common_runtime

from robot_action_composer import sim_backend
from robot_action_composer.cli import motion_main
from robot_action_composer.sim_backend import isaac_launcher, renderer


@pytest.mark.parametrize(
    ("sim", "render", "default", "expected"),
    [
        ("isaac", None, "native", ("isaac", "native")),
        ("isaac", "ovrtx", "native", ("isaac", "ovrtx")),
        ("motrix-ovrtx", None, "native", ("motrix", "ovrtx")),
        ("isaac-newton", None, "ovrtx", ("isaac-newton", "ovrtx")),
        ("isaac-newton", "native", "ovrtx", ("isaac-newton", "native")),
        ("isaac-headless", None, "ovrtx", ("isaac-headless", "native")),
        ("auto", None, "ovrtx", ("auto", "native")),
        ("auto", "ovrtx", "native", ("auto", "ovrtx")),
    ],
)
def test_resolve_sim_render(sim, render, default, expected) -> None:
    assert motion_main._resolve_sim_render(sim, render, default_render=default) == expected


def test_conflicting_and_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit):
        motion_main._resolve_sim_render("isaac-ovrtx", "native")
    monkeypatch.setattr(sys, "argv", ["mg", "--sim", "isaac", "--render", "ovrtx", "--render-args=--fps 20"])
    args = motion_main._parse_args()
    assert (args.render, args.render_args) == ("ovrtx", "--fps 20")


def test_config_from_toml_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("FASIM_RENDER", "FASIM_OVRTX_VENV", "RAC_OVRTX_VIEWER_ARGS"):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / ".fa-env.toml").write_text('[render]\novrtx_venv = "rv"\ndefault = "ovrtx"\novrtx_args = "--fps 20"\n')
    monkeypatch.chdir(tmp_path)
    cfg = renderer.load_render_config()
    assert cfg == renderer.RenderConfig("ovrtx", str(tmp_path / "rv"), "--fps 20")
    monkeypatch.setenv("FASIM_RENDER", "native")
    assert renderer.load_render_config().default == "native"


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sim: str, **kw: Any) -> tuple[dict, list]:
    recorded = _patch_common_runtime(monkeypatch, tmp_path, _make_registry(include_regular=True, include_stream=False), **kw)
    events: list = []

    class FakeViewer:
        def __init__(self, **kwargs: Any) -> None:
            events.append(("start", Path(kwargs["socket_path"])))

        def wait_ready(self) -> bool:
            events.append("ready")
            return True

        def close(self) -> None:
            events.append("close")

    monkeypatch.setattr(sim_backend, "OvrtxViewerProcess", FakeViewer)
    monkeypatch.setattr(renderer, "resolve_ovrtx_viewer", lambda *_a: (tmp_path, tmp_path))
    motion_main.run_motion_generation(
        workspace_dir=tmp_path, robot_key="fiveages_w2", task_key="carry_crate",
        scene="default", sim=sim, render="ovrtx",
    )
    assert len(recorded["regular_calls"]) == 1
    return recorded, events


@pytest.mark.parametrize(("sim", "physics"), [("isaac", "physx"), ("isaac-newton", "newton")])
def test_isaac_with_ovrtx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sim: str, physics: str) -> None:
    monkeypatch.setenv("ROS_DOMAIN_ID", "88")
    recorded, events = _run(tmp_path, monkeypatch, sim)
    kind, kwargs = recorded["managed_launched"][0]
    assert kind == "isaac" and kwargs["headless"] and kwargs["physics"] == physics
    sock = Path("/tmp/fasim_isaac_live_d88.sock")
    assert kwargs["live_socket"] == sock
    assert events == [("start", sock), "ready", "close"]


def test_motrix_with_ovrtx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recorded, events = _run(tmp_path, monkeypatch, "motrix")
    assert recorded["managed_launched"][0][1]["external_render"] is True
    assert events[1:] == ["ready", "close"]
    recorded, events = _run(tmp_path, monkeypatch, "auto", motrix_running=True)
    assert recorded["managed_launched"] == [] and events[1:] == ["ready", "close"]


def test_running_isaac_without_stream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit, match="--live-socket"):
        _run(tmp_path, monkeypatch, "isaac", isaac_running=True)


def test_viewer_process_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = tmp_path / "viewer.sh"
    script.write_text('echo "$@"\necho "venv=$FASIM_OVRTX_VENV"\necho "first frame rendered"\nexec sleep 60\n')
    monkeypatch.setenv("FASIM_OVRTX_VIEWER", str(script))
    monkeypatch.setenv("FASIM_OVRTX_VENV", str(tmp_path / "rv"))
    monkeypatch.setenv("RAC_OVRTX_VIEWER_ARGS", "--fps 20")
    viewer = renderer.OvrtxViewerProcess(socket_path="/tmp/x.sock", extra_args="--width 640")
    proc = viewer._proc
    try:
        assert viewer.wait_ready(timeout_sec=5)
        log = viewer.log_path.read_text()
        assert "--socket /tmp/x.sock --fps 20 --width 640" in log and f"venv={tmp_path / 'rv'}" in log
    finally:
        viewer.close()
        viewer.log_path.unlink(missing_ok=True)
    assert proc.poll() is not None


def test_isaac_interrupt_during_startup_cleans_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = tmp_path / "launch_scene.sh"
    runner.write_text("# --live-socket\n")
    usd = tmp_path / "s.usda"
    usd.write_text("#usda 1.0\n")
    monkeypatch.setattr(isaac_launcher, "find_fasim_isaac_runner", lambda: runner)
    monkeypatch.setattr(isaac_launcher, "_default_ready_path", lambda: tmp_path / "r.json")
    monkeypatch.setattr(isaac_launcher, "_default_log_path", lambda: tmp_path / "i.log")
    seen: dict[str, Any] = {"closed": []}

    def fake_popen(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["env"] = kwargs["env"]
        return object()

    def interrupt(self, **_kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(isaac_launcher.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(isaac_launcher.ManagedIsaacProcess, "_wait_ready", interrupt)
    monkeypatch.setattr(isaac_launcher.ManagedIsaacProcess, "close", lambda self, force=False: seen["closed"].append(force))
    with pytest.raises(KeyboardInterrupt):
        isaac_launcher.ManagedIsaacProcess(usd_path=usd, live_socket="/tmp/l.sock")
    assert seen["closed"] == [True]
    assert "--headless" in seen["cmd"] and seen["cmd"][-2:] == ["--live-socket", "/tmp/l.sock"]
    assert "FASIM_OWNER_PID" in seen["env"]
