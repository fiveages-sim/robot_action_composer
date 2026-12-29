"""Motrix local Unix-domain JSON-lines RPC backend (zero ROS 2 truth services)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import threading
import time
from typing import Any, Mapping, Sequence

from robot_action_composer.sim_backend.base import QuatWxyz, QuatXyzw, Vec3


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except ValueError:
        return float(default)


# First-frame Motrix render.sync / physics catch-up often blocks SceneBridge >8s.
_DEFAULT_POSE_TIMEOUT_S = _env_float("RAC_MOTRIX_POSE_TIMEOUT", 45.0)
_DEFAULT_POSE_RETRIES = max(1, int(_env_float("RAC_MOTRIX_POSE_RETRIES", 5)))


def default_motrix_scene_socket(domain_id: int | None = None) -> Path:
    """Return the default Motrix SceneBridge Unix socket path for ``ROS_DOMAIN_ID``."""
    env = os.environ.get("FASIM_MOTRIX_SCENE_SOCKET", "").strip()
    if env:
        return Path(env).expanduser()
    if domain_id is not None:
        dom = str(int(domain_id))
    else:
        dom = os.environ.get("ROS_DOMAIN_ID", "0").strip() or "0"
    return Path(f"/tmp/fasim_motrix_scene_d{dom}.sock")


def probe_motrix_socket(
    socket_path: Path | str | None = None,
    *,
    timeout: float = 0.3,
) -> dict[str, Any] | None:
    """Ping ``socket_path`` and return ping metadata if alive, else ``None``."""
    path = Path(socket_path) if socket_path is not None else default_motrix_scene_socket()
    if not path.exists():
        return None
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(max(0.05, float(timeout)))
    try:
        sock.connect(str(path))
        sock.sendall(b'{"op":"ping"}\n')
        buf = bytearray()
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            nl = chunk.find(b"\n")
            if nl >= 0:
                buf.extend(chunk[:nl])
                break
            buf.extend(chunk)
        if not buf:
            return None
        res = json.loads(bytes(buf).decode("utf-8"))
        if isinstance(res, dict) and res.get("ok"):
            return res
        return None
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    finally:
        try:
            sock.close()
        except OSError:
            pass


class MotrixSocketBackend:
    """Pure-stdlib Unix socket RPC client talking to ``fasim_motrix.SceneBridgeServer``."""

    name: str = "motrix"

    def __init__(self, socket_path: Path | str | None = None) -> None:
        self.socket_path = (
            Path(socket_path).expanduser()
            if socket_path is not None
            else default_motrix_scene_socket()
        )
        self._lock = threading.Lock()

    def _rpc(self, payload: dict[str, Any], *, timeout: float = 8.0) -> dict[str, Any]:
        line = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(max(0.2, float(timeout)))
        try:
            with self._lock:
                sock.connect(str(self.socket_path))
                sock.sendall(line)
                buf = bytearray()
                while True:
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                    nl = chunk.find(b"\n")
                    if nl >= 0:
                        buf.extend(chunk[:nl])
                        break
                    buf.extend(chunk)
        except OSError as exc:
            raise RuntimeError(
                f"Motrix scene RPC failed on {self.socket_path} (op={payload.get('op')}): {exc}"
            ) from exc
        finally:
            try:
                sock.close()
            except OSError:
                pass

        if not buf:
            raise RuntimeError(
                f"Motrix scene RPC closed empty on {self.socket_path} (op={payload.get('op')})"
            )
        try:
            res = json.loads(bytes(buf).decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Motrix scene RPC returned invalid JSON: {exc}") from exc
        if not isinstance(res, dict) or not res.get("ok"):
            err = res.get("error") if isinstance(res, dict) else res
            raise RuntimeError(
                f"Motrix scene RPC error (op={payload.get('op')}): {err or 'unknown error'}"
            )
        return res

    def ping(self, *, timeout: float = 2.0) -> dict[str, Any]:
        return self._rpc({"op": "ping"}, timeout=timeout)

    def get_entity_pose_world(
        self,
        entity: str,
        *,
        timeout: float | None = None,
        retries: int | None = None,
        retry_delay: float = 0.4,
    ) -> tuple[Vec3, QuatXyzw]:
        rpc_timeout = float(timeout) if timeout is not None else _DEFAULT_POSE_TIMEOUT_S
        attempts = int(retries) if retries is not None else _DEFAULT_POSE_RETRIES
        last_exc: BaseException | None = None
        for attempt in range(max(1, attempts)):
            try:
                res = self._rpc({"op": "get_pose", "prim": entity}, timeout=rpc_timeout)
                pos = res["position"]
                quat = res["orientation"]
                return (
                    (float(pos[0]), float(pos[1]), float(pos[2])),
                    (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
                )
            except RuntimeError as exc:
                last_exc = exc
                msg = str(exc).lower()
                transient = "timed out" in msg or "timeout" in msg or "closed empty" in msg
                if not transient or attempt + 1 >= max(1, attempts):
                    raise
                time.sleep(max(0.05, float(retry_delay)) * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    def get_prim_relative_pose(
        self,
        parent_prim_path: str,
        tip_prim_path: str,
        *,
        timeout: float = 8.0,
        live: bool = False,
    ) -> tuple[Vec3, QuatXyzw]:
        res = self._rpc(
            {
                "op": "get_relative_pose",
                "parent": parent_prim_path,
                "tip": tip_prim_path,
                "live": bool(live),
            },
            timeout=timeout,
        )
        pos = res["position"]
        quat = res["orientation"]
        return (
            (float(pos[0]), float(pos[1]), float(pos[2])),
            (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
        )

    def ensure_get_prim_attribute_service(self, *, timeout: float = 2.0) -> None:
        self.ping(timeout=timeout)

    def try_get_prim_attribute(
        self,
        path: str,
        attribute: str,
        *,
        timeout: float = 2.0,
        retries: int = 1,
        retry_delay: float = 0.2,
    ) -> str | None:
        raise NotImplementedError(
            f"try_get_prim_attribute({path!r}, {attribute!r}) is Isaac-specific; "
            "Motrix uses get_local_xform / get_prim_relative_pose."
        )

    def get_prim_translate_local(
        self,
        path: str,
        *,
        timeout: float = 8.0,
        retries: int = 3,
        retry_delay: float = 0.2,
    ) -> Vec3:
        del retries, retry_delay
        tr = self.try_get_prim_translate_local(path, timeout=timeout)
        if tr is None:
            raise RuntimeError(f"Motrix prim {path!r} has no authored xformOp:translate")
        return tr

    def try_get_prim_translate_local(
        self,
        path: str,
        *,
        timeout: float = 2.0,
        retries: int = 1,
        retry_delay: float = 0.2,
    ) -> Vec3 | None:
        del retries, retry_delay
        res = self._rpc({"op": "get_local_xform", "prim": path}, timeout=timeout)
        tr = res.get("translate")
        if tr is None:
            return None
        return (float(tr[0]), float(tr[1]), float(tr[2]))

    def try_get_prim_orient_local_xyzw(
        self,
        path: str,
        *,
        timeout: float = 2.0,
        retries: int = 1,
        retry_delay: float = 0.2,
    ) -> QuatXyzw | None:
        del retries, retry_delay
        res = self._rpc({"op": "get_local_xform", "prim": path}, timeout=timeout)
        rot = res.get("rotation")
        if rot is None:
            return None
        return (float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3]))

    def try_get_prim_local_rotation_xyzw(
        self,
        path: str,
        *,
        timeout: float = 2.0,
        retries: int = 1,
        retry_delay: float = 0.2,
    ) -> QuatXyzw | None:
        return self.try_get_prim_orient_local_xyzw(
            path, timeout=timeout, retries=retries, retry_delay=retry_delay
        )

    def set_prim_translate_local(
        self,
        path: str,
        xyz: Vec3,
        *,
        timeout: float = 8.0,
        retries: int = 3,
        retry_delay: float = 0.2,
    ) -> None:
        raise NotImplementedError(
            f"set_prim_translate_local({path!r}, {xyz!r}) is Isaac-specific; "
            "Motrix supports randomize_object_local_xyz."
        )

    def set_prim_orientation_local(
        self,
        path: str,
        quat_wxyz: QuatWxyz,
        *,
        timeout: float = 8.0,
        retries: int = 3,
        retry_delay: float = 0.2,
    ) -> None:
        raise NotImplementedError(
            f"set_prim_orientation_local({path!r}, {quat_wxyz!r}) is not supported by Motrix SceneBridge."
        )

    def set_simulation_state(
        self,
        state: int,
        *,
        timeout: float = 8.0,
        retries: int = 3,
        retry_delay: float = 0.2,
    ) -> None:
        del retries, retry_delay
        if int(state) == 0:
            self.reset_simulation(timeout=max(timeout, 15.0))
        # PLAY / active state is continuous in Motrix SceneBridge.

    def reset_simulation(
        self,
        *,
        sim_state_reset: int = 0,
        sim_state_playing: int = 1,
        timeout: float = 8.0,
        retries: int = 3,
        retry_delay: float = 0.2,
    ) -> None:
        del sim_state_reset, sim_state_playing, retries, retry_delay
        rpc_timeout = max(15.0, float(timeout))
        self._rpc(
            {"op": "reset", "settle_seconds": 0.3, "timeout": rpc_timeout},
            timeout=rpc_timeout + 2.0,
        )

    def randomize_object_local_xyz(
        self,
        object_prim_path: str,
        *,
        xyz_offset: Vec3 | float = 0.04,
        timeout: float = 8.0,
        retries: int = 3,
        retry_delay: float = 0.2,
    ) -> None:
        del retries, retry_delay
        if isinstance(xyz_offset, tuple):
            if len(xyz_offset) != 3:
                raise ValueError(f"xyz_offset must be a 3-tuple, got: {xyz_offset}")
            ox, oy, oz = (float(xyz_offset[0]), float(xyz_offset[1]), float(xyz_offset[2]))
        else:
            ox, oy, oz = float(xyz_offset), float(xyz_offset), 0.0
        res = self._rpc(
            {
                "op": "randomize_local_xyz",
                "prim": object_prim_path,
                "xyz_offset": [ox, oy, oz],
                "timeout": max(2.0, float(timeout)),
            },
            timeout=max(4.0, float(timeout)),
        )
        before = res.get("before") or [0.0, 0.0, 0.0]
        after = res.get("after") or [0.0, 0.0, 0.0]
        print(
            "[OK] Randomized object local xyz (motrix): "
            f"({before[0]:.3f}, {before[1]:.3f}, {before[2]:.3f}) -> "
            f"({after[0]:.3f}, {after[1]:.3f}, {after[2]:.3f})"
        )

    def list_prims(
        self,
        prefix: str = "/World",
        *,
        limit: int = 200,
        timeout: float = 8.0,
    ) -> dict[str, list[str]]:
        res = self._rpc(
            {"op": "list_prims", "prefix": prefix, "limit": int(limit)},
            timeout=timeout,
        )
        return {
            "links": [str(x) for x in (res.get("links") or [])],
            "prims": [str(x) for x in (res.get("prims") or [])],
        }

    def get_entity_poses_world(
        self,
        entities: Sequence[str] | None = None,
        *,
        prefix: str | None = None,
        timeout: float | None = None,
        retries: int | None = None,
        retry_delay: float = 0.4,
    ) -> dict[str, tuple[Vec3, QuatXyzw, float]]:
        rpc_timeout = float(timeout) if timeout is not None else _DEFAULT_POSE_TIMEOUT_S
        attempts = int(retries) if retries is not None else _DEFAULT_POSE_RETRIES
        req: dict[str, Any] = {"op": "get_poses"}
        if entities is not None:
            req["prims"] = [str(e) for e in entities]
        elif prefix is not None:
            req["prefix"] = str(prefix)
        else:
            req["prefix"] = "/World"
        last_exc: BaseException | None = None
        res: dict[str, Any] | None = None
        for attempt in range(max(1, attempts)):
            try:
                res = self._rpc(req, timeout=rpc_timeout)
                break
            except RuntimeError as exc:
                last_exc = exc
                msg = str(exc).lower()
                transient = "timed out" in msg or "timeout" in msg or "closed empty" in msg
                if not transient or attempt + 1 >= max(1, attempts):
                    raise
                time.sleep(max(0.05, float(retry_delay)) * (attempt + 1))
        if res is None:
            assert last_exc is not None
            raise last_exc
        raw_poses = res.get("poses") or {}
        out: dict[str, tuple[Vec3, QuatXyzw, float]] = {}
        for prim, entry in raw_poses.items():
            pos = entry["position"]
            quat = entry["orientation"]
            speed = float(entry.get("linear_speed", 0.0))
            out[str(prim)] = (
                (float(pos[0]), float(pos[1]), float(pos[2])),
                (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
                speed,
            )
        return out

    def set_body_poses_world(
        self,
        bodies: Sequence[Mapping[str, Any]],
        *,
        zero_velocity: bool = True,
        settle_seconds: float = 0.1,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        rpc_timeout = max(5.0, float(timeout))
        return self._rpc(
            {
                "op": "set_body_poses",
                "bodies": [dict(b) for b in bodies],
                "zero_velocity": bool(zero_velocity),
                "settle_seconds": float(settle_seconds),
                "timeout": rpc_timeout,
            },
            timeout=rpc_timeout + 2.0,
        )

    def query_contacts(
        self,
        target_prim: str,
        *,
        other_prims: Sequence[str] | None = None,
        other_substrings: Sequence[str] | None = None,
        timeout: float = 4.0,
    ) -> dict[str, Any]:
        res = self._rpc(
            {
                "op": "query_contacts",
                "prim": str(target_prim),
                "other_prims": list(other_prims) if other_prims is not None else None,
                "other_substrings": list(other_substrings) if other_substrings is not None else None,
            },
            timeout=timeout,
        )
        return {k: v for k, v in res.items() if k != "ok"}

    def get_body_velocities(
        self,
        entities: Sequence[str] | None = None,
        *,
        substrings: Sequence[str] | None = None,
        timeout: float = 4.0,
    ) -> dict[str, dict[str, Any]]:
        res = self._rpc(
            {
                "op": "get_velocities",
                "prims": list(entities) if entities is not None else None,
                "substrings": list(substrings) if substrings is not None else None,
            },
            timeout=timeout,
        )
        raw = res.get("velocities") or {}
        return {str(k): dict(v) for k, v in raw.items() if isinstance(v, Mapping)}

    def close(self) -> None:
        return None
