"""Abstract simulation backend protocol and thread-safe active registry."""

from __future__ import annotations

from contextlib import contextmanager
import threading
from typing import Any, Iterator, Mapping, Protocol, Sequence, runtime_checkable

Vec3 = tuple[float, float, float]
QuatXyzw = tuple[float, float, float, float]
QuatWxyz = tuple[float, float, float, float]


@runtime_checkable
class SimBackend(Protocol):
    """Unified simulation query / reset / perturbation backend."""

    name: str

    def get_entity_pose_world(
        self,
        entity: str,
        *,
        timeout: float = 8.0,
        retries: int = 3,
        retry_delay: float = 0.2,
    ) -> tuple[Vec3, QuatXyzw]: ...

    def get_prim_relative_pose(
        self,
        parent_prim_path: str,
        tip_prim_path: str,
        *,
        timeout: float = 8.0,
        live: bool = False,
    ) -> tuple[Vec3, QuatXyzw] | None: ...

    def ensure_get_prim_attribute_service(self, *, timeout: float = 2.0) -> None: ...

    def try_get_prim_attribute(
        self,
        path: str,
        attribute: str,
        *,
        timeout: float = 2.0,
        retries: int = 1,
        retry_delay: float = 0.2,
    ) -> str | None: ...

    def get_prim_translate_local(
        self,
        path: str,
        *,
        timeout: float = 8.0,
        retries: int = 3,
        retry_delay: float = 0.2,
    ) -> Vec3: ...

    def try_get_prim_translate_local(
        self,
        path: str,
        *,
        timeout: float = 2.0,
        retries: int = 1,
        retry_delay: float = 0.2,
    ) -> Vec3 | None: ...

    def try_get_prim_orient_local_xyzw(
        self,
        path: str,
        *,
        timeout: float = 2.0,
        retries: int = 1,
        retry_delay: float = 0.2,
    ) -> QuatXyzw | None: ...

    def try_get_prim_local_rotation_xyzw(
        self,
        path: str,
        *,
        timeout: float = 2.0,
        retries: int = 1,
        retry_delay: float = 0.2,
    ) -> QuatXyzw | None: ...

    def set_prim_translate_local(
        self,
        path: str,
        xyz: Vec3,
        *,
        timeout: float = 8.0,
        retries: int = 3,
        retry_delay: float = 0.2,
    ) -> None: ...

    def set_prim_orientation_local(
        self,
        path: str,
        quat_wxyz: QuatWxyz,
        *,
        timeout: float = 8.0,
        retries: int = 3,
        retry_delay: float = 0.2,
    ) -> None: ...

    def set_simulation_state(
        self,
        state: int,
        *,
        timeout: float = 8.0,
        retries: int = 3,
        retry_delay: float = 0.2,
    ) -> None: ...

    def reset_simulation(
        self,
        *,
        sim_state_reset: int = 0,
        sim_state_playing: int = 1,
        timeout: float = 8.0,
        retries: int = 3,
        retry_delay: float = 0.2,
    ) -> None: ...

    def randomize_object_local_xyz(
        self,
        object_prim_path: str,
        *,
        xyz_offset: Vec3 | float = 0.04,
        timeout: float = 8.0,
        retries: int = 3,
        retry_delay: float = 0.2,
    ) -> None: ...

    def list_prims(
        self,
        prefix: str = "/World",
        *,
        limit: int = 200,
        timeout: float = 8.0,
    ) -> dict[str, list[str]]: ...

    def get_entity_poses_world(
        self,
        entities: Sequence[str] | None = None,
        *,
        prefix: str | None = None,
        timeout: float = 8.0,
    ) -> dict[str, tuple[Vec3, QuatXyzw, float]]: ...

    def set_body_poses_world(
        self,
        bodies: Sequence[Mapping[str, Any]],
        *,
        zero_velocity: bool = True,
        settle_seconds: float = 0.1,
        timeout: float = 15.0,
    ) -> dict[str, Any]: ...

    def query_contacts(
        self,
        target_prim: str,
        *,
        other_prims: Sequence[str] | None = None,
        other_substrings: Sequence[str] | None = None,
        timeout: float = 4.0,
    ) -> dict[str, Any]: ...

    def get_body_velocities(
        self,
        entities: Sequence[str] | None = None,
        *,
        substrings: Sequence[str] | None = None,
        timeout: float = 4.0,
    ) -> dict[str, dict[str, Any]]: ...

    def close(self) -> None: ...


_backend_lock = threading.RLock()
_active_backend: SimBackend | None = None


def get_sim_backend() -> SimBackend:
    """Return the active simulation backend (defaults lazily to ``IsaacSimBackend``)."""
    global _active_backend
    with _backend_lock:
        if _active_backend is None:
            from robot_action_composer.sim_backend.isaac import IsaacSimBackend

            _active_backend = IsaacSimBackend()
        return _active_backend


def set_sim_backend(backend: SimBackend | None) -> SimBackend | None:
    """Replace the process-wide simulation backend; returns previous backend."""
    global _active_backend
    with _backend_lock:
        prev = _active_backend
        _active_backend = backend
        return prev


@contextmanager
def use_sim_backend(backend: SimBackend) -> Iterator[SimBackend]:
    """Temporarily activate ``backend`` and restore the previous backend on exit."""
    prev = set_sim_backend(backend)
    try:
        yield backend
    finally:
        set_sim_backend(prev)
