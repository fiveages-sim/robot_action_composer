"""Capture, save, load, and restore simulation world states (``rac.world_state.v1``).

Bridges ``motion-preflight --emit-states`` and ``motion-generation --restore-state``
so single segments (e.g. ``rotate_blade --scene angle180``) can be replayed directly
via ``SimBackend.set_body_poses_world`` without re-running upstream transport stages,
with optional XY/yaw perturbation for grasp-robustness stress testing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import datetime as _dt
import json
import math
from pathlib import Path
import random
from typing import Any

from ros2_robot_interface.utils.quat_pose import (  # pyright: ignore[reportMissingImports]
    quat_multiply,
    quat_normalize,
)

WORLD_STATE_SCHEMA_VERSION = "rac.world_state.v1"


def _yaw_from_quat_xyzw(q: Sequence[float]) -> float:
    qx, qy, qz, qw = quat_normalize((float(q[0]), float(q[1]), float(q[2]), float(q[3])))
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def _quat_z_xyzw(yaw_rad: float) -> tuple[float, float, float, float]:
    half = 0.5 * float(yaw_rad)
    return (0.0, 0.0, math.sin(half), math.cos(half))


def collect_task_body_prims(
    *,
    objects: Mapping[str, Any] | None = None,
    active_object: str | None = None,
) -> list[str]:
    """Return ordered unique object prim paths (active object first) for state snapshots."""
    prims: list[str] = []
    if not isinstance(objects, Mapping):
        return prims
    keys: list[str] = []
    if active_object and str(active_object).strip() in objects:
        keys.append(str(active_object).strip())
    for k in objects:
        if k not in keys:
            keys.append(str(k))
    for k in keys:
        entry = objects.get(k)
        if not isinstance(entry, Mapping):
            continue
        p = str(entry.get("object_prim_path") or "").strip()
        if p and p not in prims:
            prims.append(p)
    return prims


def capture_world_state(
    sim_backend: Any,
    *,
    body_prims: Sequence[str],
    base_prim: str | None = None,
    task_key: str = "",
    scene: str = "",
    source: str = "live",
) -> dict[str, Any]:
    """Read current world poses of ``body_prims`` (and optional ``base_prim``) from ``sim_backend``."""
    bodies: list[dict[str, Any]] = []
    for raw_prim in body_prims:
        prim = str(raw_prim or "").strip()
        if not prim:
            continue
        try:
            pos, quat = sim_backend.get_entity_pose_world(prim)
        except Exception:
            continue
        bodies.append(
            {
                "prim": prim,
                "position": [round(float(pos[0]), 5), round(float(pos[1]), 5), round(float(pos[2]), 5)],
                "orientation": [
                    round(float(quat[0]), 6),
                    round(float(quat[1]), 6),
                    round(float(quat[2]), 6),
                    round(float(quat[3]), 6),
                ],
            }
        )
    robot_base: list[float] | None = None
    if base_prim and str(base_prim).strip():
        try:
            bp, bq = sim_backend.get_entity_pose_world(str(base_prim).strip())
            robot_base = [
                round(float(bp[0]), 4),
                round(float(bp[1]), 4),
                round(_yaw_from_quat_xyzw(bq), 4),
            ]
        except Exception:
            robot_base = None
    return {
        "schema_version": WORLD_STATE_SCHEMA_VERSION,
        "source": source,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "task_key": str(task_key),
        "scene": str(scene),
        "bodies": bodies,
        "robot_base": robot_base,
    }


def save_world_state(path: str | Path, state: Mapping[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(state), indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_world_state(path: str | Path, *, state_field: str = "auto") -> dict[str, Any]:
    """Load a ``rac.world_state.v1`` file OR extract ``world_state_end`` / ``world_state_start`` from a run ``report.json``."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"world state JSON not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"world state JSON must be an object: {p}")
    bodies = data.get("bodies")
    if isinstance(bodies, Sequence) and not isinstance(bodies, (str, bytes)):
        return dict(data)
    mode = str(state_field or "auto").strip().lower()
    candidates = (
        ("world_state_start", "world_state_end")
        if mode == "start"
        else ("world_state_end", "world_state_start")
    )
    for key in candidates:
        sub = data.get(key)
        if isinstance(sub, Mapping):
            sub_bodies = sub.get("bodies")
            if isinstance(sub_bodies, Sequence) and not isinstance(sub_bodies, (str, bytes)):
                out = dict(sub)
                out.setdefault("source", f"report:{key}")
                return out
    raise ValueError(
        f"world state JSON missing 'bodies' list (or report world_state_end/start): {p}"
    )


def apply_world_state(
    sim_backend: Any,
    state: Mapping[str, Any],
    *,
    perturb_xy_m: float = 0.0,
    perturb_yaw_deg: float = 0.0,
    perturb_seed: int | None = None,
    settle_seconds: float = 0.3,
    only_prims: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Teleport rigid bodies from ``state['bodies']`` via ``sim_backend.set_body_poses_world``.

    Optional ``perturb_xy_m`` and ``perturb_yaw_deg`` apply independent uniform random
    offsets in world XY and yaw around +Z to each restored body for robustness testing.
    """
    raw_bodies = state.get("bodies") or ()
    if not isinstance(raw_bodies, Sequence) or isinstance(raw_bodies, (str, bytes)):
        raise ValueError("world state 'bodies' must be a sequence")
    allow = {str(p).strip() for p in only_prims if str(p).strip()} if only_prims else None
    rng = random.Random(perturb_seed) if perturb_seed is not None else random.Random()
    pxy = max(0.0, float(perturb_xy_m or 0.0))
    pyaw = max(0.0, float(perturb_yaw_deg or 0.0))

    applied: list[dict[str, Any]] = []
    perturbations: list[dict[str, Any]] = []
    for entry in raw_bodies:
        if not isinstance(entry, Mapping):
            continue
        prim = str(entry.get("prim") or entry.get("entity") or entry.get("path") or "").strip()
        if not prim or (allow is not None and prim not in allow):
            continue
        pos = entry["position"]
        ori = entry.get("orientation") or (0.0, 0.0, 0.0, 1.0)
        dx = rng.uniform(-pxy, pxy) if pxy > 0.0 else 0.0
        dy = rng.uniform(-pxy, pxy) if pxy > 0.0 else 0.0
        dyaw_deg = rng.uniform(-pyaw, pyaw) if pyaw > 0.0 else 0.0
        q_base = quat_normalize((float(ori[0]), float(ori[1]), float(ori[2]), float(ori[3])))
        q_final = (
            quat_normalize(quat_multiply(_quat_z_xyzw(math.radians(dyaw_deg)), q_base))
            if abs(dyaw_deg) > 1e-9
            else q_base
        )
        new_pos = [float(pos[0]) + dx, float(pos[1]) + dy, float(pos[2])]
        applied.append(
            {
                "prim": prim,
                "position": [round(v, 5) for v in new_pos],
                "orientation": [round(float(v), 6) for v in q_final],
            }
        )
        perturbations.append(
            {
                "prim": prim,
                "dx_m": round(dx, 5),
                "dy_m": round(dy, 5),
                "dyaw_deg": round(dyaw_deg, 2),
            }
        )

    if not applied:
        return {"ok": True, "updated": 0, "bodies": [], "perturbations": []}

    res = sim_backend.set_body_poses_world(
        applied,
        zero_velocity=True,
        settle_seconds=float(settle_seconds),
    )
    return {
        "ok": bool(res.get("ok", True)) if isinstance(res, Mapping) else True,
        "updated": len(applied),
        "bodies": applied,
        "perturbations": perturbations,
    }


__all__ = [
    "WORLD_STATE_SCHEMA_VERSION",
    "apply_world_state",
    "capture_world_state",
    "collect_task_body_prims",
    "load_world_state",
    "save_world_state",
]
