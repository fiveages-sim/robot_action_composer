"""External live renderer (OVRTX), independent of the physics backend.

Any backend that serves the SceneBridge pose protocol on a Unix socket (Motrix natively,
Isaac Sim through ``launch_scene.sh --live-socket``) can drive the same viewer.

Configuration: ``.fa-env.toml`` ``[render]`` (written by ``./init.sh ovrtx``), each key
overridable by an environment variable::

    default    = "native" | "ovrtx"   # FASIM_RENDER
    ovrtx_venv = "/path/.venv-ovrtx"  # FASIM_OVRTX_VENV
    ovrtx_args = "--fps 30"           # RAC_OVRTX_VIEWER_ARGS
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import functools
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time
import tomllib
from typing import TextIO

RENDERERS: tuple[str, ...] = ("native", "ovrtx")
_SCRIPTS = Path("exts") / "fasim.replicator.sdg" / "scripts"
_READY_MARK = "first frame rendered"
_SETUP_HINT = "Run './init.sh ovrtx' in lerobot_ros2 once to set it up."


@dataclass(frozen=True)
class RenderConfig:
    default: str = "native"
    ovrtx_venv: str = ""
    ovrtx_args: str = ""


@functools.lru_cache(maxsize=8)
def _read_toml(cwd: Path) -> dict[str, str]:
    for base in (cwd, Path(__file__).resolve().parent):
        for directory in (base, *base.parents):
            merged: dict[str, str] = {}
            for name in (".fa-env.toml", ".fa-env.local.toml"):
                try:
                    section = tomllib.loads((directory / name).read_text(encoding="utf-8")).get("render")
                except (OSError, tomllib.TOMLDecodeError):
                    continue
                if not isinstance(section, dict):
                    continue
                merged.update({k: str(v).strip() for k, v in section.items() if str(v).strip()})
                if str(section.get("ovrtx_venv", "")).strip():
                    venv = Path(merged["ovrtx_venv"]).expanduser()
                    merged["ovrtx_venv"] = str(venv if venv.is_absolute() else directory / venv)
            if merged:
                return merged
    return {}


def load_render_config() -> RenderConfig:
    cfg = _read_toml(Path.cwd())

    def pick(env: str, key: str, fallback: str = "") -> str:
        return os.environ.get(env, "").strip() or cfg.get(key, "") or fallback

    return RenderConfig(
        default=pick("FASIM_RENDER", "default", "native").lower(),
        ovrtx_venv=pick("FASIM_OVRTX_VENV", "ovrtx_venv"),
        ovrtx_args=pick("RAC_OVRTX_VIEWER_ARGS", "ovrtx_args"),
    )


def default_isaac_live_socket() -> Path:
    """Socket of the Isaac pose bridge; distinct from Motrix so probes never confuse them."""
    dom = os.environ.get("ROS_DOMAIN_ID", "0").strip() or "0"
    return Path(f"/tmp/fasim_isaac_live_d{dom}.sock")


def resolve_ovrtx_viewer(cfg: RenderConfig | None = None) -> tuple[Path, Path | None]:
    """Return ``(viewer_script, venv)`` or raise ``FileNotFoundError``."""
    cfg = cfg or load_render_config()
    explicit = os.environ.get("FASIM_OVRTX_VIEWER", "").strip()
    if explicit:
        script = Path(explicit).expanduser()
        if not script.is_file():
            raise FileNotFoundError(f"FASIM_OVRTX_VIEWER not found: {script}")
        return script, Path(cfg.ovrtx_venv).expanduser() if cfg.ovrtx_venv else None

    from robot_action_composer.sim_backend.isaac_launcher import find_fasim_isaac_root

    root = find_fasim_isaac_root()
    script = root / _SCRIPTS / "ovrtx_live_viewer.sh"
    if not script.is_file():
        raise FileNotFoundError(f"OVRTX viewer not found at {script}; update FaSim-Isaac.")
    venv = Path(cfg.ovrtx_venv).expanduser() if cfg.ovrtx_venv else root / ".venv-ovrtx"
    if not os.access(venv / "bin" / "python", os.X_OK):
        raise FileNotFoundError(f"OVRTX environment not found at {venv}. {_SETUP_HINT}")
    return script, venv


def _tail(path: Path, n: int = 20) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return ""


class OvrtxViewerProcess:
    """OVRTX window attached to one scene socket. It waits for the socket by itself."""

    def __init__(
        self,
        *,
        socket_path: Path | str,
        usd_path: Path | str | None = None,
        follow_link: str = "",
        extra_args: str = "",
        keep_alive: bool = False,
    ) -> None:
        from robot_action_composer.sim_backend.motrix_launcher import _die_with_parent_preexec

        cfg = load_render_config()
        script, venv = resolve_ovrtx_viewer(cfg)
        cmd = ["bash", str(script), "--socket", str(socket_path)]
        if usd_path:
            cmd += ["--usd", str(usd_path)]
        if follow_link:
            cmd += ["--preferred-follow-link", follow_link]
        cmd += [*shlex.split(cfg.ovrtx_args), *shlex.split(extra_args or "")]

        env = dict(os.environ)
        if venv is not None:
            env["FASIM_OVRTX_VENV"] = str(venv)
        dom = env.get("ROS_DOMAIN_ID", "0").strip() or "0"
        self.keep_alive = bool(keep_alive)
        self.log_path = Path(f"/tmp/rac_ovrtx_viewer_d{dom}_{os.getpid()}.log")
        self._log: TextIO | None = open(self.log_path, "w", encoding="utf-8", buffering=1)
        print(f"[Render] launching OVRTX viewer: {shlex.join(cmd)} (log={self.log_path})", flush=True)
        self._proc: subprocess.Popen | None = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            preexec_fn=None if self.keep_alive else _die_with_parent_preexec(),
        )

    def wait_ready(self, *, timeout_sec: float = 90.0) -> bool:
        """Block until the first frame is shown. A failed viewer only warns."""
        deadline = time.monotonic() + timeout_sec
        announced = False
        while self._proc is not None:
            exited = self._proc.poll() is not None
            with contextlib.suppress(OSError):
                if _READY_MARK in self.log_path.read_text(encoding="utf-8", errors="replace"):
                    print("[Render] OVRTX viewer ready", flush=True)
                    return True
            if exited:
                print(f"[Render] WARN: OVRTX viewer exited; continuing without it:\n{_tail(self.log_path)}", flush=True)
                return False
            if time.monotonic() >= deadline:
                print(f"[Render] WARN: OVRTX viewer not ready after {timeout_sec:.0f}s; see {self.log_path}", flush=True)
                return False
            if not announced:
                print("[Render] waiting for the OVRTX viewer...", flush=True)
                announced = True
            time.sleep(0.25)
        return False

    def close(self, *, force: bool = False) -> None:
        from robot_action_composer.sim_backend.motrix_launcher import (
            _descendant_pids,
            _ignore_sigint,
            _kill_leftovers,
        )

        proc = self._proc
        if self._log is not None:
            with contextlib.suppress(OSError):
                self._log.close()
            self._log = None
        if proc is None:
            return
        if self.keep_alive and not force:
            # The viewer exits by itself once the kept simulator closes its socket.
            self._proc = None
            return
        self._proc = None
        with _ignore_sigint():
            descendants = _descendant_pids(proc.pid)
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=5.0)
                except (OSError, subprocess.TimeoutExpired):
                    with contextlib.suppress(OSError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=2.0)
            _kill_leftovers(descendants, label="OVRTX viewer")
