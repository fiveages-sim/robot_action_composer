"""Pass 1 cinema takes for ``cinema_render.sh`` (``stage_track.npz`` + ``cues.json``).

Isaac: drives the ``fasim.replicator.sdg`` extension recorder over its Unix socket
(``cinema_record_*``). Motrix: samples SceneBridge ``get_poses`` on the sim-time grid
in a background thread and writes the same take layout.

The recorder is armed before the run and starts on the first block cue, so the
environment-reset teleport and connection idle time stay out of the take.
"""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
import shutil
import socket
import threading
import time
from typing import Any, Mapping

import numpy as np
import yaml

_ACTIVE: "CinemaTake | None" = None
_SEGMENT = 0
_SEGMENT_OBJECT = ""
_STATE_LOCK = threading.Lock()


def _log(msg: str) -> None:
    print(f"[Cinema] {msg}", flush=True)


def find_camera_script(task_entry: Mapping[str, Any] | None) -> Path | None:
    """``<task_stem>.camera.yaml`` beside the task YAML, if present."""
    cfg = (task_entry or {}).get("_config_path")
    if not cfg:
        return None
    path = Path(str(cfg))
    for suffix in (".camera.yaml", ".camera.yml"):
        cand = path.with_name(path.stem + suffix)
        if cand.is_file():
            return cand
    return None


def default_take_dir(task_key: str) -> Path:
    raw = os.environ.get("CINEMA_TAKE_DIR", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    data_root = os.environ.get("FASIM_SDG_DATA", "").strip()
    root = Path(data_root).expanduser() if data_root else Path.home() / "fasim_data"
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = (task_key or "take").replace("/", "_").strip()
    return (root / "cinema_takes" / f"{stamp}_{tag}").resolve()


def sdg_socket_path(ready_file: Path | None = None) -> Path:
    """SDG extension socket: launch ready-file first, then ``FASIM_SDG_RUNTIME`` / default."""
    if ready_file is not None and ready_file.is_file():
        try:
            sock = json.loads(ready_file.read_text(encoding="utf-8")).get("sdg_socket")
        except (OSError, json.JSONDecodeError):
            sock = None
        if sock:
            return Path(str(sock))
    runtime = os.environ.get("FASIM_SDG_RUNTIME", "").strip()
    if runtime:
        return Path(runtime).expanduser() / "capture.sock"
    data_root = os.environ.get("FASIM_SDG_DATA", "").strip()
    root = Path(data_root).expanduser() if data_root else Path.home() / "fasim_data"
    return root / ".runtime" / "capture.sock"


def _sdg_rpc(path: Path, payload: Mapping[str, Any], *, timeout: float = 10.0) -> dict[str, Any]:
    """One request per connection: the extension closes after each reply."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(str(path))
        sock.sendall((json.dumps(dict(payload), ensure_ascii=False) + "\n").encode("utf-8"))
        buf = bytearray()
        while b"\n" not in buf:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf.extend(chunk)
    finally:
        sock.close()
    line = bytes(buf).split(b"\n", 1)[0]
    if not line:
        raise RuntimeError(f"SDG socket {path} closed without reply (cmd={payload.get('cmd')})")
    res = json.loads(line.decode("utf-8"))
    if not isinstance(res, dict):
        raise RuntimeError(f"SDG socket {path} returned {res!r}")
    return res


class _IsaacSink:
    def __init__(self, socket_path: Path) -> None:
        self.socket_path = socket_path

    def start(self, take: "CinemaTake") -> None:
        res = _sdg_rpc(
            self.socket_path,
            {
                "cmd": "cinema_record_start",
                "take_dir": str(take.take_dir),
                "sample_fps": take.sample_fps,
                "robot_key": take.robot_key,
                "task_key": take.task_key,
                "scene_preset": take.scene,
                "objects": take.objects,
                "active_object_prim": take.active_object_prim,
                "base_link_prim": take.base_link_prim,
                "camera_script": str(take.camera_script) if take.camera_script else None,
            },
        )
        if not res.get("ok"):
            raise RuntimeError(f"cinema_record_start failed: {res.get('error')}")
        _log(f"Isaac recording {res.get('prim_count')} rigid bodies -> {res.get('take_dir')}")

    def cue(self, entry: dict[str, Any]) -> None:
        res = _sdg_rpc(self.socket_path, {"cmd": "cinema_record_cue", **entry}, timeout=3.0)
        if not res.get("ok"):
            raise RuntimeError(f"cinema_record_cue failed: {res.get('error')}")

    def stop(self) -> dict[str, Any]:
        return _sdg_rpc(self.socket_path, {"cmd": "cinema_record_stop"}, timeout=120.0)


class _MotrixSink:
    """Sim-time-grid sampler over one persistent SceneBridge connection."""

    def __init__(self, socket_path: Path) -> None:
        self.socket_path = socket_path
        self._sock: socket.socket | None = None
        self._buf = bytearray()
        self._io_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._take: CinemaTake | None = None
        self._paths: list[str] = []
        self._sim_times: list[float] = []
        self._transforms: list[np.ndarray] = []
        self._cues: list[dict[str, Any]] = []
        self._t0_sim = 0.0
        self._t0_wall = 0.0
        self._last_sim = 0.0
        self._errors = 0
        self._meta: dict[str, Any] = {}

    def _call(self, payload: Mapping[str, Any], *, timeout: float = 10.0) -> dict[str, Any]:
        with self._io_lock:
            if self._sock is None:
                self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                self._sock.connect(str(self.socket_path))
                self._buf.clear()
            self._sock.settimeout(timeout)
            self._sock.sendall((json.dumps(dict(payload)) + "\n").encode("utf-8"))
            while b"\n" not in self._buf:
                chunk = self._sock.recv(1 << 20)
                if not chunk:
                    raise RuntimeError(f"SceneBridge {self.socket_path} closed")
                self._buf.extend(chunk)
            nl = self._buf.index(b"\n")
            line = bytes(self._buf[:nl])
            del self._buf[: nl + 1]
        res = json.loads(line.decode("utf-8"))
        if not res.get("ok"):
            raise RuntimeError(f"SceneBridge {payload.get('op')} failed: {res.get('error')}")
        return res

    def start(self, take: "CinemaTake") -> None:
        self._take = take
        ping = self._call({"op": "ping"})
        links = self._call({"op": "list_prims", "prefix": "/World", "limit": 100000}).get("links") or []
        self._paths = sorted({str(p) for p in links})
        if not self._paths:
            raise RuntimeError("SceneBridge list_prims returned no links")
        first = self._call({"op": "get_poses", "prims": self._paths})
        if "sim_time" not in first:
            raise RuntimeError("SceneBridge get_poses has no sim_time; update fasim-motrix")
        self._t0_sim = float(first["sim_time"])
        self._t0_wall = time.monotonic()
        self._append(first)
        self._meta = {
            "schema_version": 1,
            "backend": "motrix",
            "scene_usd": str(ping.get("usd") or ""),
            "variants": {},
            "robot_key": take.robot_key,
            "task_key": take.task_key,
            "scene_preset": take.scene,
            "objects": dict(take.objects),
            "active_object_prim": take.active_object_prim,
            "base_link_prim": take.base_link_prim,
            "sample_fps": take.sample_fps,
            "prim_count": len(self._paths),
            "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        self._thread = threading.Thread(target=self._run, name="cinema-motrix-sampler", daemon=True)
        self._thread.start()
        _log(f"Motrix recording {len(self._paths)} links @ {take.sample_fps}Hz sim-time -> {take.take_dir}")

    def _append(self, res: Mapping[str, Any]) -> None:
        poses = res.get("poses") or {}
        row = np.empty((len(self._paths), 7), dtype=np.float32)
        for i, path in enumerate(self._paths):
            entry = poses.get(path)
            if entry is None:
                row[i] = self._transforms[-1][i] if self._transforms else (0, 0, 0, 0, 0, 0, 1)
                continue
            row[i, :3] = entry["position"]
            row[i, 3:] = entry["orientation"]
        t = float(res["sim_time"]) - self._t0_sim
        self._sim_times.append(t)
        self._transforms.append(row)
        self._last_sim = t

    def _run(self) -> None:
        assert self._take is not None
        period = 1.0 / float(self._take.sample_fps)
        next_t = self._sim_times[-1] + period
        while not self._stop.is_set():
            try:
                res = self._call({"op": "get_poses", "prims": self._paths})
            except Exception as exc:  # noqa: BLE001
                self._errors += 1
                if self._errors <= 3:
                    _log(f"WARN sample failed: {exc}")
                if self._stop.wait(0.2):
                    break
                continue
            t = float(res["sim_time"]) - self._t0_sim
            if t + 1e-9 >= next_t:
                self._append(res)
                next_t = (int(t / period) + 1) * period
            else:
                self._stop.wait(min(period * 0.5, 0.004))

    def cue(self, entry: dict[str, Any]) -> None:
        try:
            sim_t = float(self._call({"op": "sim_time"}, timeout=3.0)["sim_time"]) - self._t0_sim
        except Exception:  # noqa: BLE001
            sim_t = self._last_sim
        entry = dict(entry)
        entry["sim_time"] = sim_t
        entry["wall_time"] = time.monotonic() - self._t0_wall
        self._cues.append(entry)

    def stop(self) -> dict[str, Any]:
        assert self._take is not None
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        with self._io_lock:
            if self._sock is not None:
                self._sock.close()
                self._sock = None
        out_dir = self._take.take_dir
        if not self._transforms:
            return {"ok": False, "error": "no frames recorded", "take_dir": str(out_dir)}
        sim_times = np.asarray(self._sim_times, dtype=np.float64)
        transforms = np.stack(self._transforms, axis=0)
        track_path = out_dir / "stage_track.npz"
        np.savez_compressed(
            track_path,
            paths=np.array(self._paths, dtype=object),
            sim_times=sim_times,
            transforms=transforms,
        )
        wall_s = max(1e-6, time.monotonic() - self._t0_wall)
        duration = float(sim_times[-1] - sim_times[0]) if len(sim_times) > 1 else 0.0
        meta = dict(self._meta)
        meta.update(
            frames=int(transforms.shape[0]),
            duration_sim_s=round(duration, 4),
            total_sim_s=round(duration, 4),
            wall_s=round(wall_s, 3),
            effective_rtf=round(duration / wall_s, 3),
            cue_count=len(self._cues),
            errors=self._errors,
            finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
        )
        cues_path = out_dir / "cues.json"
        cues_path.write_text(
            json.dumps({"meta": meta, "cues": self._cues}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return {
            "ok": True,
            "take_dir": str(out_dir),
            "frames": meta["frames"],
            "prim_count": len(self._paths),
            "cue_count": len(self._cues),
            "duration_sim_s": meta["duration_sim_s"],
            "effective_rtf": meta["effective_rtf"],
            "size_mb": round(track_path.stat().st_size / (1024.0 * 1024.0), 2),
        }


class CinemaTake:
    """One armed Pass 1 take; the backend starts recording on the first cue."""

    def __init__(
        self,
        *,
        backend: str,
        take_dir: Path,
        task_key: str,
        scene: str = "",
        robot_key: str = "",
        camera_script: Path | None = None,
        sample_fps: int | None = None,
        objects: Mapping[str, str] | None = None,
        active_object_prim: str = "",
        base_link_prim: str = "",
        motrix_socket: Path | None = None,
        sdg_socket: Path | None = None,
    ) -> None:
        self.take_dir = Path(take_dir)
        self.task_key = task_key
        self.scene = scene
        self.robot_key = robot_key
        self.camera_script = camera_script
        self.objects = {str(k): str(v) for k, v in (objects or {}).items()}
        self.active_object_prim = active_object_prim
        self.base_link_prim = base_link_prim
        fps = sample_fps
        if fps is None and camera_script is not None:
            raw = yaml.safe_load(camera_script.read_text(encoding="utf-8")) or {}
            fps = raw.get("sample_fps") or raw.get("fps")
        self.sample_fps = max(1, int(fps or 60))
        if backend == "motrix":
            if motrix_socket is None:
                raise ValueError("Motrix cinema take needs the SceneBridge socket path")
            self._sink: _IsaacSink | _MotrixSink = _MotrixSink(motrix_socket)
        elif backend == "isaac":
            self._sink = _IsaacSink(sdg_socket or sdg_socket_path())
        else:
            raise ValueError(f"unsupported cinema backend {backend!r}")
        self.backend = backend
        self._started = False
        self._failed = False
        self._lock = threading.Lock()

    def _ensure_started(self) -> bool:
        if self._started or self._failed:
            return self._started
        try:
            self.take_dir.mkdir(parents=True, exist_ok=True)
            self._sink.start(self)
            if self.backend == "motrix" and self.camera_script is not None:
                shutil.copyfile(self.camera_script, self.take_dir / "camera_script.yaml")
            self._started = True
        except Exception as exc:  # noqa: BLE001
            self._failed = True
            _log(f"WARN recording disabled: {exc}")
        return self._started

    def cue(self, *, block_id: str, skill: str, phase: str, segment: int, active_object_prim: str = "") -> None:
        with self._lock:
            if not self._ensure_started():
                return
            entry = {
                "block_id": block_id,
                "skill": skill,
                "phase": phase,
                "segment": int(segment),
                "task_key": self.task_key,
                "scene": self.scene,
            }
            if active_object_prim:
                entry["active_object_prim"] = active_object_prim
            try:
                self._sink.cue(entry)
            except Exception as exc:  # noqa: BLE001
                _log(f"WARN cue {block_id}/{phase} dropped: {exc}")

    def stop(self) -> dict[str, Any] | None:
        with self._lock:
            if not self._started:
                return None
            self._started = False
            try:
                res = self._sink.stop()
            except Exception as exc:  # noqa: BLE001
                _log(f"WARN stop failed: {exc}")
                return None
        if res.get("ok"):
            _log(
                f"take saved: {res.get('take_dir')} ({res.get('frames')} frames, "
                f"{res.get('cue_count')} cues, sim={res.get('duration_sim_s')}s)"
            )
            script = self.camera_script
            if script is not None:
                _log(
                    "render: ISAACSIM_ASSET_REGION_PROFILE=china "
                    f"<FaSim-Isaac>/exts/fasim.replicator.sdg/scripts/cinema_render.sh {res.get('take_dir')} "
                    f"--backend ovrtx --camera-script '{script}'"
                )
        else:
            _log(f"WARN take not saved: {res.get('error')}")
        return res


def activate(take: CinemaTake | None) -> None:
    global _ACTIVE, _SEGMENT, _SEGMENT_OBJECT
    with _STATE_LOCK:
        _ACTIVE = take
        _SEGMENT = 0
        _SEGMENT_OBJECT = ""


def set_segment(index: int, active_object_prim: str = "") -> None:
    """Tag following cues with segment ``index``; ``active_object_prim`` feeds ``{active_object}`` shots."""
    global _SEGMENT, _SEGMENT_OBJECT
    with _STATE_LOCK:
        _SEGMENT = int(index)
        _SEGMENT_OBJECT = str(active_object_prim or "")


def emit_cue(block_id: str, skill: str, phase: str = "pre", *, segment: int | None = None) -> None:
    with _STATE_LOCK:
        take, default_segment, obj = _ACTIVE, _SEGMENT, _SEGMENT_OBJECT
    if take is not None:
        seg_val = default_segment if segment is None else int(segment)
        take.cue(block_id=block_id, skill=skill, phase=phase, segment=seg_val, active_object_prim=obj)


def stop_active() -> dict[str, Any] | None:
    global _ACTIVE
    with _STATE_LOCK:
        take, _ACTIVE = _ACTIVE, None
    return take.stop() if take is not None else None
