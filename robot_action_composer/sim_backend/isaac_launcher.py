"""Managed standalone FaSim-Isaac subprocess launcher for single-terminal workflow."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import time
import tomllib
from typing import TextIO

from robot_action_composer.sim_backend.isaac import probe_isaac_sim


def _read_isaac_root_from_fa_env(directory: Path) -> Path | None:
    root_val: str | None = None
    for filename in (".fa-env.toml", ".fa-env.local.toml"):
        cfg_path = directory / filename
        if not cfg_path.is_file():
            continue
        try:
            data = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            continue
        fasim = data.get("fasim")
        if isinstance(fasim, dict):
            raw = fasim.get("isaac_root")
            if isinstance(raw, str) and raw.strip():
                root_val = raw.strip()
    if not root_val:
        return None
    return Path(root_val).expanduser()


def find_fasim_isaac_root() -> Path:
    """Locate the ``FaSim-Isaac`` repository root containing ``tools/launch_scene.sh``."""
    candidates: list[Path] = []

    env_root = os.environ.get("FASIM_ISAAC_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root).expanduser())

    for base in (Path.cwd(), Path(__file__).resolve()):
        for parent in (base, *base.parents):
            cand = _read_isaac_root_from_fa_env(parent)
            if cand is not None:
                candidates.append(cand)
            sibling = parent / "FaSim-Isaac"
            if sibling.is_dir():
                candidates.append(sibling)

    candidates.append(Path.home() / "libraries" / "FaSim-Isaac")

    seen: set[Path] = set()
    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            resolved = cand
        if resolved in seen:
            continue
        seen.add(resolved)
        if (resolved / "tools" / "launch_scene.sh").is_file():
            return resolved

    raise FileNotFoundError(
        "Could not locate 'FaSim-Isaac' (expected tools/launch_scene.sh). "
        "Configure it with './init.sh fasim-isaac' in lerobot_ros2 or set FASIM_ISAAC_ROOT."
    )


def find_fasim_isaac_runner() -> Path:
    """Return path to ``FaSim-Isaac/tools/launch_scene.sh``."""
    return find_fasim_isaac_root() / "tools" / "launch_scene.sh"


def find_fasim_isaac_full_runner() -> Path:
    """Return path to ``FaSim-Isaac/run.sh`` (full Isaac Sim editor)."""
    runner = find_fasim_isaac_root() / "run.sh"
    if not runner.is_file():
        raise FileNotFoundError(
            f"Could not locate full Isaac runner 'run.sh' under {runner.parent}."
        )
    return runner


def _default_log_path() -> Path:
    dom = os.environ.get("ROS_DOMAIN_ID", "0").strip() or "0"
    return Path(f"/tmp/rac_fasim_isaac_d{dom}_{os.getpid()}.log")


def _default_ready_path() -> Path:
    dom = os.environ.get("ROS_DOMAIN_ID", "0").strip() or "0"
    return Path(f"/tmp/rac_fasim_isaac_ready_d{dom}_{os.getpid()}.json")


def _tail_text(path: Path, max_lines: int = 30) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])
    except OSError:
        return ""


def _wait_for_joint_states(*, timeout_sec: float = 15.0) -> bool:
    import rclpy
    from sensor_msgs.msg import JointState

    if not rclpy.ok():
        rclpy.init()

    node = rclpy.create_node("rac_isaac_joint_states_probe")
    received = False

    def _on_msg(_msg: JointState) -> None:
        nonlocal received
        received = True

    sub = node.create_subscription(JointState, "/joint_states", _on_msg, 10)
    try:
        deadline = time.monotonic() + max(0.2, float(timeout_sec))
        while time.monotonic() < deadline and not received:
            rclpy.spin_once(node, timeout_sec=0.1)
        return received
    finally:
        node.destroy_subscription(sub)
        node.destroy_node()


class ManagedIsaacProcess:
    """Spawn ``FaSim-Isaac/tools/launch_scene.sh --usd ...`` and wait until ROS 2 is ready."""

    def __init__(
        self,
        *,
        usd_path: Path | str,
        headless: bool = False,
        physics: str | None = None,
        asset_region: str | None = None,
        no_atm: bool = False,
        startup_timeout_sec: float | None = None,
        keep_alive: bool = False,
        live_socket: Path | str | None = None,
    ) -> None:
        self.usd_path = Path(usd_path).expanduser().resolve()
        if not self.usd_path.is_file():
            raise FileNotFoundError(f"USD scene not found: {self.usd_path}")

        self.live_socket = Path(live_socket).expanduser() if live_socket else None
        # An external renderer replaces Isaac's own window.
        self.headless = bool(headless) or self.live_socket is not None
        self.physics = str(physics).strip().lower() if physics else None
        raw_region = (
            str(asset_region).strip().lower()
            if asset_region
            else os.environ.get("FASIM_ISAAC_ASSET_REGION", "").strip().lower()
        )
        self.asset_region = raw_region or None
        self.no_atm = bool(no_atm)
        self.keep_alive = bool(keep_alive)
        self._proc: subprocess.Popen | None = None
        self._log_file: TextIO | None = None
        self._runner_pid: int | None = None
        self.log_path: Path = _default_log_path()
        self.ready_file: Path = _default_ready_path()
        self.ready_file.unlink(missing_ok=True)
        self.sdg_socket_path: Path | None = None
        self._owned_sdg_runtime: Path | None = None

        proc_env = dict(os.environ)
        if not proc_env.get("FASIM_SDG_RUNTIME", "").strip():
            dom = proc_env.get("ROS_DOMAIN_ID", "0").strip() or "0"
            self._owned_sdg_runtime = Path(f"/tmp/rac_fasim_sdg_d{dom}_{os.getpid()}")
            self._owned_sdg_runtime.mkdir(parents=True, exist_ok=True)
            proc_env["FASIM_SDG_RUNTIME"] = str(self._owned_sdg_runtime)
            self.sdg_socket_path = self._owned_sdg_runtime / "capture.sock"
        else:
            self.sdg_socket_path = Path(proc_env["FASIM_SDG_RUNTIME"]).expanduser().resolve() / "capture.sock"

        runner = find_fasim_isaac_runner()
        if self.live_socket is not None and "--live-socket" not in runner.read_text(errors="replace"):
            raise RuntimeError(f"{runner} does not support --live-socket; update FaSim-Isaac.")
        cmd: list[str] = [
            str(runner),
            "--usd",
            str(self.usd_path),
            "--ready-file",
            str(self.ready_file),
        ]
        if self.headless:
            cmd.append("--headless")
        if self.physics:
            cmd.extend(["--physics", self.physics])
        if self.asset_region:
            cmd.extend(["--asset-region", self.asset_region])
        if self.no_atm:
            cmd.append("--no-atm")
        if self.live_socket is not None:
            cmd.extend(["--live-socket", str(self.live_socket)])

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(self.log_path, "w", encoding="utf-8", buffering=1)
        print(
            f"[Isaac] launching: {' '.join(cmd)} (log={self.log_path})",
            flush=True,
        )
        env = dict(os.environ)
        dom = env.get("ROS_DOMAIN_ID", "0").strip() or "0"
        if dom != "0" and not env.get("FASIM_SDG_RUNTIME", "").strip():
            # The SDG capture socket is shared by default; a domain-0 GUI Isaac would own it.
            env["FASIM_SDG_RUNTIME"] = f"/tmp/fasim_sdg_d{dom}"
        # Kit is a grandchild behind python.sh, so it watches this pid itself.
        env.pop("FASIM_LIVE_SOCKET", None)
        if self.keep_alive:
            env.pop("FASIM_OWNER_PID", None)
        else:
            env["FASIM_OWNER_PID"] = str(os.getpid())
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.usd_path.parent),
            env=proc_env,
            stdin=subprocess.DEVNULL,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            resolved_timeout = (
                float(startup_timeout_sec)
                if startup_timeout_sec is not None
                else float(os.environ.get("FASIM_ISAAC_STARTUP_TIMEOUT", "240.0") or "240.0")
            )
            self._wait_ready(timeout_sec=resolved_timeout)
        except BaseException:
            # Includes Ctrl+C during startup: the caller never gets the handle.
            self.close(force=True)
            raise

    def _check_alive(self) -> None:
        if self._proc is not None and self._proc.poll() is not None:
            tail = _tail_text(self.log_path)
            raise RuntimeError(
                f"FaSim-Isaac exited early (code={self._proc.returncode}). "
                f"Log: {self.log_path}\n{tail}"
            )

    def _wait_ready(self, *, timeout_sec: float) -> None:
        from robot_action_composer.hardware_detection import read_robot_description_from_ros

        deadline = time.monotonic() + max(10.0, float(timeout_sec))

        # Stage 1: Wait for launch_scene.py ready-file (stage opened + timeline playing)
        while True:
            self._check_alive()
            if self.ready_file.is_file():
                try:
                    data = json.loads(self.ready_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    data = None
                if isinstance(data, dict):
                    status = data.get("status")
                    if status == "error":
                        err = data.get("error") or "unknown error"
                        tail = _tail_text(self.log_path)
                        raise RuntimeError(
                            f"FaSim-Isaac failed during startup: {err}. "
                            f"Log: {self.log_path}\n{tail}"
                        )
                    if status == "playing":
                        pid_val = data.get("pid")
                        if isinstance(pid_val, int) and pid_val > 0:
                            self._runner_pid = pid_val
                        sock_val = str(data.get("sdg_socket") or "").strip()
                        if sock_val:
                            self.sdg_socket_path = Path(sock_val)
                        break
            if time.monotonic() >= deadline:
                tail = _tail_text(self.log_path)
                raise TimeoutError(
                    f"Timed out after {timeout_sec:.1f}s waiting for Isaac Sim ready file "
                    f"at {self.ready_file}. Log: {self.log_path}\n{tail}"
                )
            time.sleep(0.25)

        # Stage 2: Wait for ROS 2 sim_control service + /robot_description
        while True:
            self._check_alive()
            if probe_isaac_sim(timeout_sec=0.5):
                try:
                    desc = read_robot_description_from_ros(timeout_sec=1.5)
                    if desc.strip():
                        break
                except Exception:
                    pass
            if time.monotonic() >= deadline:
                tail = _tail_text(self.log_path)
                raise TimeoutError(
                    f"Timed out after {timeout_sec:.1f}s waiting for Isaac Sim ROS 2 "
                    f"services / robot_description. Log: {self.log_path}\n{tail}"
                )
            time.sleep(0.25)

        # Stage 3: Wait briefly for /joint_states so in-process controllers finish activating
        remaining = max(0.5, deadline - time.monotonic())
        js_timeout = min(25.0, remaining)
        if not _wait_for_joint_states(timeout_sec=js_timeout):
            print(
                f"[Isaac] WARN: /joint_states not seen within {js_timeout:.1f}s; continuing anyway",
                flush=True,
            )

        print(
            f"[Isaac] ready (pid={self._runner_pid or (self._proc.pid if self._proc else '?')})",
            flush=True,
        )

    def close(self, *, force: bool = False) -> None:
        from robot_action_composer.sim_backend.motrix_launcher import _ignore_sigint

        with _ignore_sigint():
            self._close(force=force)

    def _close(self, *, force: bool) -> None:
        proc = self._proc
        log_file = self._log_file
        runner_pid = self._runner_pid

        if self.keep_alive and not force:
            pid_display = runner_pid or (proc.pid if proc is not None else "?")
            print(
                f"[Isaac] --keep-sim enabled; leaving Isaac Sim running "
                f"(pid={pid_display}, log={self.log_path})",
                flush=True,
            )
            if log_file is not None:
                self._log_file = None
                try:
                    log_file.close()
                except Exception:
                    pass
            return

        self._proc = None
        self._log_file = None
        if proc is not None and proc.poll() is None:
            from robot_action_composer.sim_backend.motrix_launcher import (
                _descendant_pids,
                _kill_leftovers,
            )

            descendants = _descendant_pids(proc.pid)
            sent_graceful = False
            if runner_pid is not None and runner_pid > 0:
                try:
                    os.kill(runner_pid, signal.SIGTERM)
                    sent_graceful = True
                except (ProcessLookupError, PermissionError, OSError):
                    sent_graceful = False
            if not sent_graceful:
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                except (ProcessLookupError, PermissionError, OSError):
                    try:
                        proc.terminate()
                    except Exception:
                        pass

            try:
                proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
                try:
                    proc.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        try:
                            proc.kill()
                        except Exception:
                            pass
            # Nav2 / companion processes may live in their own sessions.
            _kill_leftovers(descendants, label="Isaac Sim child")

        try:
            self.ready_file.unlink(missing_ok=True)
        except Exception:
            pass
        if self._owned_sdg_runtime is not None:
            try:
                (self._owned_sdg_runtime / "capture.sock").unlink(missing_ok=True)
                self._owned_sdg_runtime.rmdir()
            except Exception:
                pass
            self._owned_sdg_runtime = None
        if log_file is not None:
            try:
                log_file.close()
            except Exception:
                pass
