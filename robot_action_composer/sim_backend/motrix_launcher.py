"""Managed ``fasim-motrix`` subprocess launcher for single-terminal workflow."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
from typing import TextIO

from robot_action_composer.sim_backend.motrix_socket import (
    default_motrix_scene_socket,
    probe_motrix_socket,
)


def find_fasim_motrix_bin() -> Path:
    """Locate the ``fasim-motrix`` CLI executable."""
    env_bin = os.environ.get("FASIM_MOTRIX_BIN", "").strip()
    if env_bin:
        cand = Path(env_bin).expanduser()
        if cand.is_file():
            return cand

    which = shutil.which("fasim-motrix")
    if which:
        return Path(which)

    for parent in Path(__file__).resolve().parents:
        sibling = parent / "fasim-motrix" / ".venv" / "bin" / "fasim-motrix"
        if sibling.is_file():
            return sibling

    raise FileNotFoundError(
        "Could not locate 'fasim-motrix'. Add it to PATH, install sibling ../fasim-motrix/.venv, "
        "or set FASIM_MOTRIX_BIN."
    )


def _default_log_path() -> Path:
    dom = os.environ.get("ROS_DOMAIN_ID", "0").strip() or "0"
    return Path(f"/tmp/rac_fasim_motrix_d{dom}_{os.getpid()}.log")


def _tail_text(path: Path, max_lines: int = 30) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])
    except OSError:
        return ""


class ManagedMotrixProcess:
    """Spawn ``fasim-motrix run --usd ... --ros2-control`` and wait until ROS 2 + RPC are ready."""

    def __init__(
        self,
        *,
        usd_path: Path | str,
        socket_path: Path | str | None = None,
        headless: bool = False,
        robot_key: str | None = None,
        no_atm: bool = False,
        startup_timeout_sec: float = 180.0,
    ) -> None:
        self.usd_path = Path(usd_path).expanduser().resolve()
        if not self.usd_path.is_file():
            raise FileNotFoundError(f"USD scene not found: {self.usd_path}")

        self.socket_path = (
            Path(socket_path).expanduser()
            if socket_path is not None
            else default_motrix_scene_socket()
        )
        self.headless = bool(headless)
        self.robot_key = str(robot_key or "").strip() or None
        self.no_atm = bool(no_atm)
        self._proc: subprocess.Popen | None = None
        self._log_file: TextIO | None = None
        self.log_path: Path = _default_log_path()

        bin_path = find_fasim_motrix_bin()
        cmd: list[str] = [
            str(bin_path),
            "run",
            "--usd",
            str(self.usd_path),
            "--ros2-control",
            "--scene-socket",
            str(self.socket_path),
        ]
        if self.robot_key:
            cmd.extend(["--robot", self.robot_key])
        if self.no_atm:
            cmd.append("--ros2-no-atm")
        if self.headless:
            cmd.append("--headless")

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(self.log_path, "w", encoding="utf-8", buffering=1)
        print(
            f"[Motrix] launching: {' '.join(cmd)} (log={self.log_path})",
            flush=True,
        )
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.usd_path.parent),
            stdin=subprocess.DEVNULL,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            self._wait_ready(timeout_sec=startup_timeout_sec)
        except Exception:
            self.close()
            raise

    def _wait_ready(self, *, timeout_sec: float) -> None:
        from robot_action_composer.hardware_detection import read_robot_description_from_ros

        t0 = time.monotonic()
        deadline = t0 + max(5.0, float(timeout_sec))
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                tail = _tail_text(self.log_path)
                raise RuntimeError(
                    f"fasim-motrix exited early (code={self._proc.returncode}). "
                    f"Log: {self.log_path}\n{tail}"
                )
            if probe_motrix_socket(self.socket_path, timeout=0.3) is not None:
                try:
                    desc = read_robot_description_from_ros(timeout_sec=0.5)
                    if desc.strip():
                        elapsed = time.monotonic() - t0
                        print(
                            f"[Motrix] ready (socket={self.socket_path}, {elapsed:.1f}s)",
                            flush=True,
                        )
                        return
                except Exception:
                    pass
            time.sleep(0.10)
        tail = _tail_text(self.log_path)
        raise TimeoutError(
            f"Timed out after {timeout_sec:.1f}s waiting for fasim-motrix at {self.socket_path}. "
            f"Log: {self.log_path}\n{tail}"
        )

    def close(self) -> None:
        proc = self._proc
        log_file = self._log_file
        self._proc = None
        self._log_file = None
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGINT)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.terminate()
                except Exception:
                    pass
            try:
                proc.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        try:
                            proc.kill()
                        except Exception:
                            pass
        if log_file is not None:
            try:
                log_file.close()
            except Exception:
                pass
