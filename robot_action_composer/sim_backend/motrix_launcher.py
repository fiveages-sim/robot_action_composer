"""Managed ``fasim-motrix`` subprocess launcher for single-terminal workflow."""

from __future__ import annotations

import contextlib
import ctypes
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import threading
import time
from typing import Callable, Iterator, TextIO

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


def _motrix_ros2_setup() -> Path:
    """Return a ROS setup.bash whose install tree contains ``motrix_ros2_control``.

    ``fasim-motrix`` sources only this one file for ``emit_control``, so a
    workspace without the package (e.g. fa_w2_ws) fails with ModuleNotFoundError.
    """
    candidates: list[Path] = []
    env_setup = os.environ.get("MOTRIX_ROS2_SETUP", "").strip()
    if env_setup:
        candidates.append(Path(env_setup).expanduser())
    candidates.append(Path.home() / "ros2_ws" / "install" / "setup.bash")
    for cand in candidates:
        if cand.is_file() and (cand.parent / "motrix_ros2_control").is_dir():
            if env_setup and cand != candidates[0]:
                print(
                    f"[Motrix] MOTRIX_ROS2_SETUP={env_setup} has no motrix_ros2_control; "
                    f"using {cand}",
                    flush=True,
                )
            return cand
    return candidates[0]


def _default_log_path(stem: str = "rac_fasim_motrix") -> Path:
    dom = os.environ.get("ROS_DOMAIN_ID", "0").strip() or "0"
    return Path(f"/tmp/{stem}_d{dom}_{os.getpid()}.log")


_PR_SET_PDEATHSIG = 1


def _die_with_parent_preexec(arm: bool = True) -> Callable[[], None]:
    """``preexec_fn``: SIGTERM the child when this process dies (even on SIGKILL).

    Also restores SIGINT, which is inherited as ignored when motion-generation runs
    as a background job, so ``close()``'s SIGINT reaches fasim-motrix. PDEATHSIG
    fires when the forking *thread* exits, so it is only armed from the main thread.
    """
    arm_pdeathsig = arm and threading.current_thread() is threading.main_thread()
    parent = os.getpid()

    def _preexec() -> None:
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        if not arm_pdeathsig:
            return
        try:
            ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)
        except Exception:
            return
        if os.getppid() != parent:
            os.kill(os.getpid(), signal.SIGTERM)

    return _preexec


def _descendant_pids(root: int) -> list[int]:
    """All descendants of ``root``, read from ``/proc``."""
    children: dict[int, list[int]] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as fh:
                stat = fh.read().decode("utf-8", "replace")
            ppid = int(stat[stat.rindex(")") + 2 :].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(ppid, []).append(int(entry))
    out: list[int] = []
    stack = list(children.get(root, ()))
    while stack:
        pid = stack.pop()
        out.append(pid)
        stack.extend(children.get(pid, ()))
    return out


def _kill_leftovers(pids: list[int], *, label: str, grace_sec: float = 3.0) -> None:
    """TERM then KILL the process groups of ``pids`` that outlived their parent.

    fasim-motrix starts Nav2 / chassis bridge / robot_state_publisher in their own
    sessions, so a SIGKILLed Motrix would orphan them.
    """
    alive = [p for p in pids if _pid_alive(p)]
    if not alive:
        return
    groups: set[int] = set()
    for pid in alive:
        try:
            groups.add(os.getpgid(pid))
        except OSError:
            pass
    groups.discard(os.getpgid(0))
    tag = "Isaac" if label.startswith("Isaac") else "Render" if label.startswith("OVRTX") else "Motrix"
    print(f"[{tag}] stopping {len(alive)} leftover {label} process(es)", flush=True)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pgid in groups:
            with contextlib.suppress(OSError):
                os.killpg(pgid, sig)
        for pid in alive:
            with contextlib.suppress(OSError):
                os.kill(pid, sig)
        deadline = time.monotonic() + (grace_sec if sig == signal.SIGTERM else 1.0)
        while time.monotonic() < deadline and any(_pid_alive(p) for p in alive):
            time.sleep(0.1)
        alive = [p for p in alive if _pid_alive(p)]
        if not alive:
            return


def _pid_alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            stat = fh.read().decode("utf-8", "replace")
    except OSError:
        return False
    return stat[stat.rindex(")") + 2 :].split()[0] != "Z"


def _socket_in_use(path: Path) -> bool:
    return path.exists() and probe_motrix_socket(path, timeout=0.3) is not None


@contextlib.contextmanager
def _ignore_sigint() -> Iterator[None]:
    """Let a repeated Ctrl+C not abort teardown halfway (main thread only)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    prev = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, prev)


def _tail_text(path: Path, max_lines: int = 30) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])
    except OSError:
        return ""


def _controller_server_present() -> bool:
    """Best-effort check that Nav2 ``controller_server`` is on the ROS graph."""
    try:
        import rclpy
        from rclpy.node import Node
    except ImportError:
        return False
    created = False
    node = None
    try:
        if not rclpy.ok():
            rclpy.init()
            created = True
        node = Node("rac_motrix_nav_probe")
        names = [n for n, _ns in node.get_node_names_and_namespaces()]
        return any("controller_server" in str(n) for n in names)
    except Exception:
        return False
    finally:
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass
        if created:
            try:
                rclpy.shutdown()
            except Exception:
                pass


def _lifecycle_label_cli(node_name: str) -> str:
    """Return lifecycle label via ``ros2 lifecycle get`` (does not touch parent rclpy)."""
    setup = _motrix_ros2_setup()
    name = node_name.strip("/")
    # Prefer already-sourced env (fa-env); fall back to sourcing MOTRIX_ROS2_SETUP.
    if Path(setup).expanduser().is_file():
        cmd = (
            f"set +u; source {shlex.quote(str(Path(setup).expanduser()))} >/dev/null 2>&1; "
            f"ros2 lifecycle get /{name} 2>/dev/null || true"
        )
    else:
        cmd = f"ros2 lifecycle get /{name} 2>/dev/null || true"
    try:
        proc = subprocess.run(
            ["bash", "-lc", cmd],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    except Exception:
        return ""
    out = (proc.stdout or "").strip().lower()
    return out.split()[0] if out else ""


def _bt_navigator_active() -> bool:
    """True when both bt_navigator and controller_server are lifecycle-active.

    Orphan bt_navigator alone can report active while a freshly launched
    controller_server stays inactive and rejects goals (status=6).
    """
    return (
        _lifecycle_label_cli("bt_navigator") == "active"
        and _lifecycle_label_cli("controller_server") == "active"
    )


class ManagedMotrixProcess:
    """Spawn ``fasim-motrix run --usd ... --ros2-control`` and wait until ROS 2 + RPC are ready."""

    def __init__(
        self,
        *,
        usd_path: Path | str,
        socket_path: Path | str | None = None,
        headless: bool = False,
        external_render: bool = False,
        robot_key: str | None = None,
        startup_timeout_sec: float = 180.0,
        keep_alive: bool = False,
        no_atm: bool = False,
        wait_nav2: bool = False,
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
        self.external_render = bool(external_render)
        self.no_atm = bool(no_atm)
        self.wait_nav2 = bool(wait_nav2)
        self.robot_key = str(robot_key or "").strip() or None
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
        if self.external_render:
            # Physics paced to wall time without RenderApp; an external viewer renders instead.
            cmd.extend(["--headless", "--realtime"])
        elif self.headless:
            cmd.append("--headless")
        # Keep PiP cameras (user can close them in-UI like stock). Only lower the
        # RenderApp preset/FPS so mid GPUs stay near RTF≈1 instead of quality@60
        # (~0.22×). Default display rate is 20 fps. Override with
        # RAC_MOTRIX_EXTRA_ARGS or RAC_MOTRIX_RENDER_FPS.
        extra = os.environ.get("RAC_MOTRIX_EXTRA_ARGS", "").strip()
        if extra:
            cmd.extend(shlex.split(extra))
        elif not self.external_render:
            cmd.extend(
                [
                    "--render-quality",
                    "performance",
                    "--render-fps",
                    os.environ.get("RAC_MOTRIX_RENDER_FPS", "20").strip() or "20",
                ]
            )

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(self.log_path, "w", encoding="utf-8", buffering=1)
        print(
            f"[Motrix] launching: {' '.join(cmd)} (log={self.log_path})",
            flush=True,
        )
        # Ensure the child can load libmotrix_ros2_control.so even when the
        # parent shell only sourced fa_w2_ws (no motrix on AMENT_PREFIX_PATH).
        child_env = os.environ.copy()
        # libcudart is not on the default linker path; without it Motrix logs
        # "Failed to create CudaContext: Could not load cuda runtime library".
        try:
            from fasim_motrix.cuda_runtime import cuda_runtime_ld_path_for_env

            child_env = cuda_runtime_ld_path_for_env(child_env)
        except Exception:
            # Fallback: common uv/pip wheel location next to fasim-motrix.
            try:
                bin_resolved = Path(cmd[0]).resolve()
                # fasim-motrix requires CPython 3.12.
                cudart = (
                    bin_resolved.parent.parent
                    / "lib"
                    / "python3.12"
                    / "site-packages"
                    / "nvidia"
                    / "cuda_runtime"
                    / "lib"
                )
                if cudart.is_dir():
                    prev = [p for p in child_env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
                    d = str(cudart)
                    if d not in prev:
                        child_env["LD_LIBRARY_PATH"] = os.pathsep.join([d, *prev])
            except Exception:
                pass
        setup_path = _motrix_ros2_setup()
        if setup_path.is_file():
            child_env["MOTRIX_ROS2_SETUP"] = str(setup_path)
            so = setup_path.parent / "motrix_ros2_control" / "lib" / "libmotrix_ros2_control.so"
            if so.is_file():
                child_env["MOTRIX_R2C_LIB"] = str(so)
                prefix = str(so.parent.parent)
                ament = child_env.get("AMENT_PREFIX_PATH", "")
                parts = [p for p in ament.split(os.pathsep) if p]
                if prefix not in parts:
                    child_env["AMENT_PREFIX_PATH"] = os.pathsep.join([prefix, *parts])
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.usd_path.parent),
            stdin=subprocess.DEVNULL,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            preexec_fn=_die_with_parent_preexec(arm=not keep_alive),
            env=child_env,
        )
        try:
            self._wait_ready(timeout_sec=startup_timeout_sec)
        except BaseException:
            # Includes Ctrl+C while waiting for Nav2: the caller never gets the handle.
            self.close()
            raise

    def _wait_ready(self, *, timeout_sec: float) -> None:
        """Block until SceneBridge + ros2_control + Nav2 lifecycle are ready.

        Hard gate: never soft-start the stream while NavigateToPose is inactive.
        fasim-motrix keeps ticking ``/clock`` in its render loop during background
        Nav2 bringup/recovery — this wait only blocks the parent process.
        """
        from robot_action_composer.hardware_detection import read_robot_description_from_ros

        deadline = time.monotonic() + max(5.0, float(timeout_sec))
        desc_ready_at: float | None = None
        last_nav_wait_log = 0.0
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                tail = _tail_text(self.log_path)
                raise RuntimeError(
                    f"fasim-motrix exited early (code={self._proc.returncode}). "
                    f"Log: {self.log_path}\n{tail}"
                )
            if probe_motrix_socket(self.socket_path, timeout=0.3) is None:
                time.sleep(0.25)
                continue
            try:
                desc = read_robot_description_from_ros(timeout_sec=1.0)
            except Exception:
                time.sleep(0.25)
                continue
            if not desc.strip():
                time.sleep(0.25)
                continue
            if desc_ready_at is None:
                desc_ready_at = time.monotonic()
                if not self.wait_nav2:
                    print(
                        f"[Motrix] ready (socket={self.socket_path})",
                        flush=True,
                    )
                    return
                print(
                    f"[Motrix] ros2_control ready; waiting for Nav2 "
                    f"(socket={self.socket_path})",
                    flush=True,
                )

            if _bt_navigator_active():
                print(
                    f"[Motrix] ready (Nav2 active, socket={self.socket_path})",
                    flush=True,
                )
                return

            try:
                child_tail = self.log_path.read_text(
                    encoding="utf-8", errors="replace"
                )[-16000:]
            except OSError:
                child_tail = _tail_text(self.log_path, max_lines=120)
            if "bt_navigator active" in child_tail and _controller_server_present():
                # Give lifecycle graph a moment to reflect child recovery.
                time.sleep(0.5)
                if _bt_navigator_active():
                    print(
                        f"[Motrix] ready (Nav2 active, socket={self.socket_path})",
                        flush=True,
                    )
                    return

            elapsed = time.monotonic() - desc_ready_at
            recovering = "recovering lifecycle" in child_tail and (
                "bt_navigator active" not in child_tail
            )
            if elapsed - last_nav_wait_log >= 10.0:
                last_nav_wait_log = elapsed
                phase = "recovering" if recovering else "waiting"
                print(
                    f"[Motrix] still {phase} for Nav2 active "
                    f"({elapsed:.0f}s/{timeout_sec:.0f}s)...",
                    flush=True,
                )
            time.sleep(0.5)

        tail = _tail_text(self.log_path)
        raise TimeoutError(
            f"Timed out after {timeout_sec:.1f}s waiting for Nav2 "
            f"(bt_navigator+controller_server active) at {self.socket_path}. "
            f"Stream will not start until Nav2 is ready. Log: {self.log_path}\n{tail}"
        )

    def close(self) -> None:
        with _ignore_sigint():
            self._close()

    def _close(self) -> None:
        proc = self._proc
        log_file = self._log_file
        self._proc = None
        self._log_file = None
        if proc is not None:
            descendants = _descendant_pids(proc.pid)
            if proc.poll() is None:
                print("[Motrix] stopping fasim-motrix...", flush=True)
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                except (ProcessLookupError, PermissionError, OSError):
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                # Motrix stops Nav2 / chassis / companions itself (~3 s each worst case).
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except (ProcessLookupError, PermissionError, OSError):
                        pass
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except (ProcessLookupError, PermissionError, OSError):
                            try:
                                proc.kill()
                            except Exception:
                                pass
                        with contextlib.suppress(Exception):
                            proc.wait(timeout=2.0)
            _kill_leftovers(descendants + _descendant_pids(proc.pid), label="fasim-motrix child")
            with contextlib.suppress(OSError):
                if not _socket_in_use(self.socket_path):
                    self.socket_path.unlink()
        if log_file is not None:
            try:
                log_file.close()
            except Exception:
                pass
