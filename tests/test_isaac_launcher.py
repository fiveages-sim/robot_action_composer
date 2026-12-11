"""Unit tests for ManagedIsaacProcess, FaSim-Isaac discovery, and motion_main Isaac CLI options."""

from __future__ import annotations

import json
import signal
import sys
from pathlib import Path
from typing import Any

import pytest

from robot_action_composer.cli import motion_main
from robot_action_composer.sim_backend import isaac_launcher


def _make_fake_isaac_root(root: Path) -> Path:
    runner = root / "tools" / "launch_scene.sh"
    runner.parent.mkdir(parents=True, exist_ok=True)
    runner.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    runner.chmod(0o755)
    return root


def test_find_fasim_isaac_root_env_and_fa_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_root = _make_fake_isaac_root(tmp_path / "env_isaac")
    monkeypatch.setenv("FASIM_ISAAC_ROOT", str(env_root))
    assert isaac_launcher.find_fasim_isaac_root() == env_root.resolve()

    # Without FASIM_ISAAC_ROOT, resolve from .fa-env.toml / .fa-env.local.toml in cwd ancestry
    monkeypatch.delenv("FASIM_ISAAC_ROOT", raising=False)
    proj = tmp_path / "proj" / "sub"
    proj.mkdir(parents=True)
    toml_isaac = _make_fake_isaac_root(tmp_path / "toml_isaac")
    local_isaac = _make_fake_isaac_root(tmp_path / "local_isaac")
    (tmp_path / "proj" / ".fa-env.toml").write_text(
        f'[fasim]\nisaac_root = "{toml_isaac}"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(proj)
    assert isaac_launcher.find_fasim_isaac_root() == toml_isaac.resolve()

    (tmp_path / "proj" / ".fa-env.local.toml").write_text(
        f'[fasim]\nisaac_root = "{local_isaac}"\n',
        encoding="utf-8",
    )
    assert isaac_launcher.find_fasim_isaac_root() == local_isaac.resolve()


def test_find_fasim_isaac_root_missing_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FASIM_ISAAC_ROOT", raising=False)
    isolated = tmp_path / "isolated"
    isolated.mkdir()
    monkeypatch.chdir(isolated)
    # Prevent fallback from hitting the real developer checkout or ~/libraries/FaSim-Isaac
    monkeypatch.setattr(isaac_launcher, "__file__", str(isolated / "a" / "b" / "isaac_launcher.py"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: isolated / "no_home"))
    with pytest.raises(FileNotFoundError, match=r"tools/launch_scene\.sh"):
        isaac_launcher.find_fasim_isaac_root()


def test_managed_isaac_process_lifecycle_and_keep_alive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_runner = tmp_path / "tools" / "launch_scene.sh"
    fake_runner.parent.mkdir(parents=True, exist_ok=True)
    fake_runner.write_text("#!/bin/bash\n", encoding="utf-8")
    fake_usd = tmp_path / "scene.usda"
    fake_usd.write_text("#usda 1.0\n", encoding="utf-8")
    ready_path = tmp_path / "ready.json"
    log_path = tmp_path / "isaac.log"

    monkeypatch.setattr(isaac_launcher, "find_fasim_isaac_runner", lambda: fake_runner)
    monkeypatch.setattr(isaac_launcher, "_default_ready_path", lambda: ready_path)
    monkeypatch.setattr(isaac_launcher, "_default_log_path", lambda: log_path)

    spawned_cmds: list[list[str]] = []
    killed: list[tuple[int, int]] = []

    class FakePopen:
        def __init__(self, cmd: list[str], **_kwargs: Any) -> None:
            spawned_cmds.append(list(cmd))
            self.pid = 42424
            self.returncode: int | None = None
            ready_path.write_text(
                json.dumps({"status": "playing", "pid": 51515}),
                encoding="utf-8",
            )

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            self.returncode = 0
            return 0

    monkeypatch.setattr(isaac_launcher.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(isaac_launcher, "probe_isaac_sim", lambda *, timeout_sec=0.5: True)
    monkeypatch.setattr(
        "robot_action_composer.hardware_detection.read_robot_description_from_ros",
        lambda *, timeout_sec=1.5: "<robot name='w2'/>",
    )
    monkeypatch.setattr(isaac_launcher, "_wait_for_joint_states", lambda *, timeout_sec=15.0: True)
    monkeypatch.setattr(
        isaac_launcher.os,
        "kill",
        lambda pid, sig: killed.append((pid, sig)),
    )

    # 1. Normal mode: graceful SIGTERM sent to runner_pid on close()
    proc = isaac_launcher.ManagedIsaacProcess(
        usd_path=fake_usd,
        headless=True,
        physics="newton",
        keep_alive=False,
    )
    assert spawned_cmds[-1] == [
        str(fake_runner),
        "--usd",
        str(fake_usd.resolve()),
        "--ready-file",
        str(ready_path),
        "--headless",
        "--physics",
        "newton",
    ]
    proc.close()
    assert (51515, signal.SIGTERM) in killed
    assert not ready_path.exists()

    # 2. keep_alive=True: close() leaves process running unless force=True
    killed.clear()
    proc_keep = isaac_launcher.ManagedIsaacProcess(
        usd_path=fake_usd,
        headless=False,
        keep_alive=True,
    )
    proc_keep.close()
    assert killed == []
    proc_keep.close(force=True)
    assert (51515, signal.SIGTERM) in killed


def test_managed_isaac_process_early_exit_includes_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_runner = tmp_path / "tools" / "launch_scene.sh"
    fake_runner.parent.mkdir(parents=True, exist_ok=True)
    fake_runner.write_text("#!/bin/bash\n", encoding="utf-8")
    fake_usd = tmp_path / "scene.usda"
    fake_usd.write_text("#usda 1.0\n", encoding="utf-8")
    ready_path = tmp_path / "ready_err.json"
    log_path = tmp_path / "isaac_err.log"

    monkeypatch.setattr(isaac_launcher, "find_fasim_isaac_runner", lambda: fake_runner)
    monkeypatch.setattr(isaac_launcher, "_default_ready_path", lambda: ready_path)
    monkeypatch.setattr(isaac_launcher, "_default_log_path", lambda: log_path)

    class DeadPopen:
        def __init__(self, _cmd: list[str], **kwargs: Any) -> None:
            self.pid = 99999
            self.returncode = 2
            stdout = kwargs["stdout"]
            stdout.write("[FaSim] ERROR: simulated failure line\n")
            stdout.flush()

        def poll(self) -> int | None:
            return self.returncode

    monkeypatch.setattr(isaac_launcher.subprocess, "Popen", DeadPopen)

    with pytest.raises(RuntimeError, match="simulated failure line"):
        isaac_launcher.ManagedIsaacProcess(usd_path=fake_usd, headless=True)


def test_motion_main_parses_isaac_headless_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "motion-generation",
            "--sim",
            "isaac-headless",
            "--keep-sim",
            "--isaac-physics",
            "newton",
        ],
    )
    args = motion_main._parse_args()
    assert args.sim == "isaac-headless"
    assert args.keep_sim is True
    assert args.isaac_physics == "newton"


@pytest.mark.parametrize("sim_choice", ["isaac-newton", "isaac-newton-headless"])
def test_motion_main_parses_isaac_newton_sim_choices(
    monkeypatch: pytest.MonkeyPatch,
    sim_choice: str,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["motion-generation", "--sim", sim_choice],
    )
    args = motion_main._parse_args()
    assert args.sim == sim_choice


def test_managed_isaac_process_asset_region_env_and_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_runner = tmp_path / "tools" / "launch_scene.sh"
    fake_runner.parent.mkdir(parents=True, exist_ok=True)
    fake_runner.write_text("#!/bin/bash\n", encoding="utf-8")
    fake_usd = tmp_path / "scene.usda"
    fake_usd.write_text("#usda 1.0\n", encoding="utf-8")
    ready_path = tmp_path / "ready.json"
    log_path = tmp_path / "isaac.log"

    monkeypatch.setattr(isaac_launcher, "find_fasim_isaac_runner", lambda: fake_runner)
    monkeypatch.setattr(isaac_launcher, "_default_ready_path", lambda: ready_path)
    monkeypatch.setattr(isaac_launcher, "_default_log_path", lambda: log_path)

    spawned_cmds: list[list[str]] = []

    class FakePopen:
        def __init__(self, cmd: list[str], **_kwargs: Any) -> None:
            spawned_cmds.append(list(cmd))
            self.pid = 42425
            self.returncode = None
            ready_path.write_text(json.dumps({"status": "playing", "pid": 51516}), encoding="utf-8")

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            self.returncode = 0
            return 0

    monkeypatch.setattr(isaac_launcher.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(isaac_launcher, "probe_isaac_sim", lambda *, timeout_sec=0.5: True)
    monkeypatch.setattr(
        "robot_action_composer.hardware_detection.read_robot_description_from_ros",
        lambda *, timeout_sec=1.5: "<robot name='w2'/>",
    )
    monkeypatch.setattr(isaac_launcher, "_wait_for_joint_states", lambda *, timeout_sec=15.0: True)
    monkeypatch.setattr(isaac_launcher.os, "kill", lambda _pid, _sig: None)

    monkeypatch.setenv("FASIM_ISAAC_ASSET_REGION", "us")
    proc_env = isaac_launcher.ManagedIsaacProcess(usd_path=fake_usd, headless=True)
    assert spawned_cmds[-1][-2:] == ["--asset-region", "us"]
    proc_env.close()

    proc_override = isaac_launcher.ManagedIsaacProcess(
        usd_path=fake_usd,
        headless=True,
        asset_region="china",
    )
    assert spawned_cmds[-1][-2:] == ["--asset-region", "china"]
    proc_override.close()
