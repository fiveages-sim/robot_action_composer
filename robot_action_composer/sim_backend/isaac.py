"""Isaac Sim ROS 2 service backend (lazy-imports Isaac ROS 2 message types)."""

from __future__ import annotations

import math
import random
import re
import threading
import time
from typing import Any, Callable, Mapping, Sequence, TypeVar

import numpy as np

from robot_action_composer.sim_backend.base import QuatWxyz, QuatXyzw, Vec3

SERVICE_CALL_TIMEOUT = 8.0
SERVICE_CALL_RETRIES = 3
SERVICE_RETRY_DELAY = 0.2
PRIM_ATTR_PROBE_TIMEOUT = 2.0
PRIM_ATTR_PROBE_RETRIES = 1
T = TypeVar("T")


def _parse_prim_attr_vec(value: str, *, expected_len: int, path: str, attribute: str) -> np.ndarray:
    vec = np.fromstring(value.strip().strip("[]"), sep=",")
    if vec.shape[0] != expected_len:
        raise RuntimeError(
            f"Invalid {attribute} for '{path}': expected {expected_len} values, got {value!r}"
        )
    return vec


def _quat_xyzw_from_rotate_xyz_deg(
    rx_deg: float, ry_deg: float, rz_deg: float
) -> QuatXyzw:
    from ros2_robot_interface.utils.quat_pose import (  # pyright: ignore[reportMissingImports]
        quat_multiply,
        quat_normalize,
    )

    hx = math.radians(float(rx_deg)) * 0.5
    hy = math.radians(float(ry_deg)) * 0.5
    hz = math.radians(float(rz_deg)) * 0.5
    qx = (math.sin(hx), 0.0, 0.0, math.cos(hx))
    qy = (0.0, math.sin(hy), 0.0, math.cos(hy))
    qz = (0.0, 0.0, math.sin(hz), math.cos(hz))
    return quat_normalize(quat_multiply(qz, quat_multiply(qy, qx)))


class IsaacSimBackend:
    """ROS 2 service-based simulation backend for Isaac Sim."""

    name: str = "isaac"

    def __init__(self) -> None:
        self._service_node: Any = None
        self._service_clients: dict[str, object] = {}
        self._service_lock = threading.RLock()

    def _ensure_service_node(self) -> Any:
        import rclpy
        from rclpy.parameter import Parameter

        with self._service_lock:
            if self._service_node is not None:
                return self._service_node
            if not rclpy.ok():
                rclpy.init()
            self._service_node = rclpy.create_node(
                "lerobot_isaac_service_client",
                parameter_overrides=[Parameter("use_sim_time", value=False)],
                automatically_declare_parameters_from_overrides=True,
            )
            return self._service_node

    def _get_service_client(self, service_type: type, service_name: str) -> tuple[Any, Any]:
        node = self._ensure_service_node()
        with self._service_lock:
            client = self._service_clients.get(service_name)
            if client is None:
                client = node.create_client(service_type, service_name)
                self._service_clients[service_name] = client
            return node, client

    def _wait_for_service_wall(self, client: Any, node: Any, timeout: float) -> bool:
        import rclpy

        deadline = time.monotonic() + max(0.1, float(timeout))
        while time.monotonic() < deadline:
            if client.service_is_ready():
                return True
            rclpy.spin_once(node, timeout_sec=0.05)
        return bool(client.service_is_ready())

    def _call_service_once(
        self,
        service_type: type,
        service_name: str,
        request: object,
        *,
        timeout: float = SERVICE_CALL_TIMEOUT,
    ) -> Any:
        import rclpy

        node, client = self._get_service_client(service_type, service_name)
        with self._service_lock:
            if not self._wait_for_service_wall(client, node, timeout):
                raise RuntimeError(f"Service '{service_name}' unavailable within {timeout:.1f}s")
            future = client.call_async(request)
            start = time.monotonic()
            while not future.done():
                if (time.monotonic() - start) > timeout:
                    raise RuntimeError(f"Service '{service_name}' timed out after {timeout:.1f}s")
                rclpy.spin_once(node, timeout_sec=0.01)
            if future.exception() is not None:
                raise RuntimeError(f"Service '{service_name}' call failed: {future.exception()}")
            return future.result()

    @staticmethod
    def _call_service_with_retry(
        call_fn: Callable[[], T],
        description: str,
        *,
        retries: int = SERVICE_CALL_RETRIES,
        retry_delay: float = SERVICE_RETRY_DELAY,
    ) -> T:
        attempts = max(1, int(retries))
        last_error: Exception | None = None
        for attempt_idx in range(attempts):
            try:
                return call_fn()
            except Exception as exc:
                last_error = exc
                if attempt_idx < (attempts - 1):
                    time.sleep(max(0.0, retry_delay))
        raise RuntimeError(
            f"{description} failed after {attempts} attempts: {last_error or 'unknown error'}"
        )

    def get_entity_pose_world(
        self,
        entity: str,
        *,
        timeout: float = SERVICE_CALL_TIMEOUT,
        retries: int = SERVICE_CALL_RETRIES,
        retry_delay: float = SERVICE_RETRY_DELAY,
    ) -> tuple[Vec3, QuatXyzw]:
        from simulation_interfaces.srv import GetEntityState

        request = GetEntityState.Request()
        request.entity = entity
        result = self._call_service_with_retry(
            lambda: self._call_service_once(
                GetEntityState,
                "/get_entity_state",
                request,
                timeout=timeout,
            ),
            f"get_entity_pose_world_service('{entity}')",
            retries=retries,
            retry_delay=retry_delay,
        )
        if result.result.error_message:
            raise RuntimeError(
                f"get_entity_state unsuccessful for '{entity}': {result.result.error_message}"
            )
        pose = result.state.pose
        return (
            (float(pose.position.x), float(pose.position.y), float(pose.position.z)),
            (
                float(pose.orientation.x),
                float(pose.orientation.y),
                float(pose.orientation.z),
                float(pose.orientation.w),
            ),
        )

    def get_prim_relative_pose(
        self,
        parent_prim_path: str,
        tip_prim_path: str,
        *,
        timeout: float = SERVICE_CALL_TIMEOUT,
        live: bool = False,
    ) -> tuple[Vec3, QuatXyzw] | None:
        del live
        return None

    def ensure_get_prim_attribute_service(
        self,
        *,
        timeout: float = PRIM_ATTR_PROBE_TIMEOUT,
    ) -> None:
        from isaac_ros2_messages.srv import GetPrimAttribute

        node, client = self._get_service_client(GetPrimAttribute, "/get_prim_attribute")
        if not self._wait_for_service_wall(client, node, timeout):
            raise RuntimeError(
                "/get_prim_attribute unavailable within "
                f"{timeout:.1f}s — add OmniGraph node isaacsim.ros2.bridge.ROS2ServicePrim "
                "to the robot ROS payload (not provided by isaacsim.ros2.sim_control)."
            )

    def try_get_prim_attribute(
        self,
        path: str,
        attribute: str,
        *,
        timeout: float = PRIM_ATTR_PROBE_TIMEOUT,
        retries: int = PRIM_ATTR_PROBE_RETRIES,
        retry_delay: float = SERVICE_RETRY_DELAY,
    ) -> str | None:
        from isaac_ros2_messages.srv import GetPrimAttribute

        request = GetPrimAttribute.Request()
        request.path = path
        request.attribute = attribute
        result = self._call_service_with_retry(
            lambda: self._call_service_once(
                GetPrimAttribute,
                "/get_prim_attribute",
                request,
                timeout=timeout,
            ),
            f"try_get_prim_attribute('{path}', '{attribute}')",
            retries=retries,
            retry_delay=retry_delay,
        )
        if not getattr(result, "success", False):
            return None
        raw = getattr(result, "value", None)
        if raw is None:
            return None
        text = str(raw).strip()
        return text or None

    def get_prim_translate_local(
        self,
        path: str,
        *,
        timeout: float = SERVICE_CALL_TIMEOUT,
        retries: int = SERVICE_CALL_RETRIES,
        retry_delay: float = SERVICE_RETRY_DELAY,
    ) -> Vec3:
        from isaac_ros2_messages.srv import GetPrimAttribute

        request = GetPrimAttribute.Request()
        request.path = path
        request.attribute = "xformOp:translate"
        result = self._call_service_with_retry(
            lambda: self._call_service_once(
                GetPrimAttribute,
                "/get_prim_attribute",
                request,
                timeout=timeout,
            ),
            f"get_prim_translate_local('{path}')",
            retries=retries,
            retry_delay=retry_delay,
        )
        if not result.success:
            raise RuntimeError(
                f"get_prim_attribute unsuccessful for '{path}': {result.message or 'unknown error'}"
            )
        vec = _parse_prim_attr_vec(
            result.value, expected_len=3, path=path, attribute="xformOp:translate"
        )
        return float(vec[0]), float(vec[1]), float(vec[2])

    def try_get_prim_translate_local(
        self,
        path: str,
        *,
        timeout: float = PRIM_ATTR_PROBE_TIMEOUT,
        retries: int = PRIM_ATTR_PROBE_RETRIES,
        retry_delay: float = SERVICE_RETRY_DELAY,
    ) -> Vec3 | None:
        raw = self.try_get_prim_attribute(
            path,
            "xformOp:translate",
            timeout=timeout,
            retries=retries,
            retry_delay=retry_delay,
        )
        if raw is None:
            return None
        try:
            vec = _parse_prim_attr_vec(
                raw, expected_len=3, path=path, attribute="xformOp:translate"
            )
        except RuntimeError:
            return None
        return float(vec[0]), float(vec[1]), float(vec[2])

    def try_get_prim_orient_local_xyzw(
        self,
        path: str,
        *,
        timeout: float = PRIM_ATTR_PROBE_TIMEOUT,
        retries: int = PRIM_ATTR_PROBE_RETRIES,
        retry_delay: float = SERVICE_RETRY_DELAY,
    ) -> QuatXyzw | None:
        raw = self.try_get_prim_attribute(
            path,
            "xformOp:orient",
            timeout=timeout,
            retries=retries,
            retry_delay=retry_delay,
        )
        if raw is None:
            return None
        try:
            vec = _parse_prim_attr_vec(
                raw, expected_len=4, path=path, attribute="xformOp:orient"
            )
        except RuntimeError:
            return None
        w, x, y, z = float(vec[0]), float(vec[1]), float(vec[2]), float(vec[3])
        return x, y, z, w

    def try_get_prim_local_rotation_xyzw(
        self,
        path: str,
        *,
        timeout: float = PRIM_ATTR_PROBE_TIMEOUT,
        retries: int = PRIM_ATTR_PROBE_RETRIES,
        retry_delay: float = SERVICE_RETRY_DELAY,
    ) -> QuatXyzw | None:
        q = self.try_get_prim_orient_local_xyzw(
            path, timeout=timeout, retries=retries, retry_delay=retry_delay
        )
        if q is not None:
            return q
        raw = self.try_get_prim_attribute(
            path,
            "xformOp:rotateXYZ",
            timeout=timeout,
            retries=retries,
            retry_delay=retry_delay,
        )
        if raw is None:
            return None
        try:
            vec = _parse_prim_attr_vec(
                raw, expected_len=3, path=path, attribute="xformOp:rotateXYZ"
            )
        except RuntimeError:
            return None
        return _quat_xyzw_from_rotate_xyz_deg(float(vec[0]), float(vec[1]), float(vec[2]))

    def set_prim_translate_local(
        self,
        path: str,
        xyz: Vec3,
        *,
        timeout: float = SERVICE_CALL_TIMEOUT,
        retries: int = SERVICE_CALL_RETRIES,
        retry_delay: float = SERVICE_RETRY_DELAY,
    ) -> None:
        from isaac_ros2_messages.srv import SetPrimAttribute

        x, y, z = xyz
        request = SetPrimAttribute.Request()
        request.path = path
        request.attribute = "xformOp:translate"
        request.value = f"[{x}, {y}, {z}]"
        result = self._call_service_with_retry(
            lambda: self._call_service_once(
                SetPrimAttribute,
                "/set_prim_attribute",
                request,
                timeout=timeout,
            ),
            f"set_prim_translate_local('{path}')",
            retries=retries,
            retry_delay=retry_delay,
        )
        if not result.success:
            raise RuntimeError(
                f"set_prim_attribute unsuccessful for '{path}': {result.message or 'unknown error'}"
            )

    def set_prim_orientation_local(
        self,
        path: str,
        quat_wxyz: QuatWxyz,
        *,
        timeout: float = SERVICE_CALL_TIMEOUT,
        retries: int = SERVICE_CALL_RETRIES,
        retry_delay: float = SERVICE_RETRY_DELAY,
    ) -> None:
        from isaac_ros2_messages.srv import SetPrimAttribute

        w, x, y, z = quat_wxyz
        request = SetPrimAttribute.Request()
        request.path = path
        request.attribute = "xformOp:orient"
        request.value = f"[{w}, {x}, {y}, {z}]"
        result = self._call_service_with_retry(
            lambda: self._call_service_once(
                SetPrimAttribute,
                "/set_prim_attribute",
                request,
                timeout=timeout,
            ),
            f"set_prim_orientation_local('{path}')",
            retries=retries,
            retry_delay=retry_delay,
        )
        if not result.success:
            raise RuntimeError(
                f"set_prim_attribute unsuccessful for '{path}': {result.message or 'unknown error'}"
            )

    def set_simulation_state(
        self,
        state: int,
        *,
        timeout: float = SERVICE_CALL_TIMEOUT,
        retries: int = SERVICE_CALL_RETRIES,
        retry_delay: float = SERVICE_RETRY_DELAY,
    ) -> None:
        from simulation_interfaces.srv import SetSimulationState

        request = SetSimulationState.Request()
        request.state.state = int(state)
        result = self._call_service_with_retry(
            lambda: self._call_service_once(
                SetSimulationState,
                "/set_simulation_state",
                request,
                timeout=timeout,
            ),
            f"set_simulation_state({state})",
            retries=retries,
            retry_delay=retry_delay,
        )
        if result.result.error_message:
            raise RuntimeError(
                f"set_simulation_state({state}) unsuccessful: {result.result.error_message}"
            )

    def reset_simulation(
        self,
        *,
        sim_state_reset: int = 0,
        sim_state_playing: int = 1,
        timeout: float = SERVICE_CALL_TIMEOUT,
        retries: int = SERVICE_CALL_RETRIES,
        retry_delay: float = SERVICE_RETRY_DELAY,
        stop_to_play_gap_s: float = 0.4,
    ) -> None:
        self.set_simulation_state(
            sim_state_reset,
            timeout=timeout,
            retries=retries,
            retry_delay=retry_delay,
        )
        time.sleep(max(0.0, float(stop_to_play_gap_s)))
        self.set_simulation_state(
            sim_state_playing,
            timeout=timeout,
            retries=retries,
            retry_delay=retry_delay,
        )

    def randomize_object_local_xyz(
        self,
        object_prim_path: str,
        *,
        xyz_offset: Vec3 | float = 0.04,
        timeout: float = SERVICE_CALL_TIMEOUT,
        retries: int = SERVICE_CALL_RETRIES,
        retry_delay: float = SERVICE_RETRY_DELAY,
    ) -> None:
        if isinstance(xyz_offset, tuple):
            if len(xyz_offset) != 3:
                raise ValueError(f"xyz_offset must be a 3-tuple, got: {xyz_offset}")
            off_x, off_y, off_z = xyz_offset
        else:
            off_x, off_y, off_z = float(xyz_offset), float(xyz_offset), 0.0
        cur_x, cur_y, cur_z = self.get_prim_translate_local(
            object_prim_path,
            timeout=timeout,
            retries=retries,
            retry_delay=retry_delay,
        )
        new_x = cur_x + random.uniform(-off_x, off_x)
        new_y = cur_y + random.uniform(-off_y, off_y)
        new_z = cur_z + random.uniform(-off_z, off_z)
        self.set_prim_translate_local(
            object_prim_path,
            (new_x, new_y, new_z),
            timeout=timeout,
            retries=retries,
            retry_delay=retry_delay,
        )
        print(
            f"[OK] Randomized object local xyz: "
            f"({cur_x:.3f}, {cur_y:.3f}, {cur_z:.3f}) -> ({new_x:.3f}, {new_y:.3f}, {new_z:.3f})"
        )

    @staticmethod
    def _extract_state_pose_speed(state: Any) -> tuple[Vec3, QuatXyzw, float]:
        pos = state.pose.position
        ori = state.pose.orientation
        vel = state.twist.linear
        return (
            (float(pos.x), float(pos.y), float(pos.z)),
            (float(ori.x), float(ori.y), float(ori.z), float(ori.w)),
            math.sqrt(float(vel.x) ** 2 + float(vel.y) ** 2 + float(vel.z) ** 2),
        )

    def list_prims(
        self,
        prefix: str = "/World",
        *,
        limit: int = 200,
        timeout: float = 8.0,
    ) -> dict[str, list[str]]:
        from simulation_interfaces.msg import Result
        from simulation_interfaces.srv import GetEntities

        pref = str(prefix or "/World").strip().rstrip("/") or "/"
        request = GetEntities.Request()
        request.filters.filter = "" if pref == "/" else f"^{re.escape(pref)}(?:/|$)"
        result = self._call_service_with_retry(
            lambda: self._call_service_once(
                GetEntities,
                "/get_entities",
                request,
                timeout=timeout,
            ),
            f"list_prims('{pref}')",
            retries=SERVICE_CALL_RETRIES,
            retry_delay=SERVICE_RETRY_DELAY,
        )
        if result.result.result != Result.RESULT_OK:
            raise RuntimeError(
                f"get_entities unsuccessful for '{pref}': {result.result.error_message or result.result.result}"
            )
        prims = sorted(str(p) for p in (result.entities or []))
        if pref == "/":
            links = [p for p in prims if p.startswith("/") and p.count("/") == 1]
        else:
            prefix_slash = pref + "/"
            links = [p for p in prims if p.startswith(prefix_slash) and "/" not in p[len(prefix_slash) :]]
        cap = max(1, int(limit))
        return {"links": links[:cap], "prims": prims[:cap]}

    def get_entity_poses_world(
        self,
        entities: Sequence[str] | None = None,
        *,
        prefix: str | None = None,
        timeout: float = SERVICE_CALL_TIMEOUT,
    ) -> dict[str, tuple[Vec3, QuatXyzw, float]]:
        from simulation_interfaces.msg import Result
        from simulation_interfaces.srv import GetEntitiesStates

        if entities is None:
            pref = str(prefix or "/World").strip().rstrip("/") or "/"
            request = GetEntitiesStates.Request()
            request.filters.filter = "" if pref == "/" else f"^{re.escape(pref)}(?:/|$)"
            result = self._call_service_with_retry(
                lambda: self._call_service_once(
                    GetEntitiesStates,
                    "/get_entities_states",
                    request,
                    timeout=timeout,
                ),
                f"get_entity_poses_world(prefix='{pref}')",
                retries=SERVICE_CALL_RETRIES,
                retry_delay=SERVICE_RETRY_DELAY,
            )
            if result.result.result != Result.RESULT_OK:
                raise RuntimeError(
                    "get_entities_states unsuccessful for "
                    f"'{pref}': {result.result.error_message or result.result.result}"
                )
            return {
                str(ent): self._extract_state_pose_speed(st)
                for ent, st in zip(result.entities or (), result.states or ())
            }

        targets = [str(e) for e in entities]
        if not targets:
            return {}

        out: dict[str, tuple[Vec3, QuatXyzw, float]] = {}
        try:
            request = GetEntitiesStates.Request()
            request.filters.filter = "^(?:" + "|".join(re.escape(t) for t in targets) + ")$"
            result = self._call_service_with_retry(
                lambda: self._call_service_once(
                    GetEntitiesStates,
                    "/get_entities_states",
                    request,
                    timeout=timeout,
                ),
                f"get_entity_poses_world(entities={len(targets)})",
                retries=1,
                retry_delay=SERVICE_RETRY_DELAY,
            )
            if result.result.result == Result.RESULT_OK:
                for ent, st in zip(result.entities or (), result.states or ()):
                    out[str(ent)] = self._extract_state_pose_speed(st)
        except Exception:
            pass

        for target in targets:
            if target not in out:
                pos, quat = self.get_entity_pose_world(target, timeout=timeout)
                out[target] = (pos, quat, 0.0)
        return out

    def set_body_poses_world(
        self,
        bodies: Sequence[Mapping[str, Any]],
        *,
        zero_velocity: bool = True,
        settle_seconds: float = 0.1,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        from simulation_interfaces.msg import Result
        from simulation_interfaces.srv import SetEntityState

        body_list = list(bodies)
        for body in body_list:
            prim = str(body.get("prim") or body.get("entity") or body.get("path") or "").strip()
            if not prim:
                raise ValueError(f"Body pose entry missing prim/entity/path: {body!r}")
            pos = body["position"]
            ori = body.get("orientation") or (0.0, 0.0, 0.0, 1.0)
            request = SetEntityState.Request()
            request.entity = prim
            request.state.pose.position.x = float(pos[0])
            request.state.pose.position.y = float(pos[1])
            request.state.pose.position.z = float(pos[2])
            request.state.pose.orientation.x = float(ori[0])
            request.state.pose.orientation.y = float(ori[1])
            request.state.pose.orientation.z = float(ori[2])
            request.state.pose.orientation.w = float(ori[3])
            if zero_velocity:
                request.state.twist.linear.x = 0.0
                request.state.twist.linear.y = 0.0
                request.state.twist.linear.z = 0.0
                request.state.twist.angular.x = 0.0
                request.state.twist.angular.y = 0.0
                request.state.twist.angular.z = 0.0
            result = self._call_service_with_retry(
                lambda req=request: self._call_service_once(
                    SetEntityState,
                    "/set_entity_state",
                    req,
                    timeout=timeout,
                ),
                f"set_body_poses_world('{prim}')",
                retries=SERVICE_CALL_RETRIES,
                retry_delay=SERVICE_RETRY_DELAY,
            )
            if result.result.result != Result.RESULT_OK:
                raise RuntimeError(
                    f"set_entity_state unsuccessful for '{prim}': "
                    f"{result.result.error_message or result.result.result}"
                )

        if float(settle_seconds) > 0.0:
            time.sleep(float(settle_seconds))
        return {
            "ok": True,
            "updated": len(body_list),
            "settle_seconds": float(settle_seconds),
        }

    def query_contacts(
        self,
        target_prim: str,
        *,
        other_prims: Sequence[str] | None = None,
        other_substrings: Sequence[str] | None = None,
        timeout: float = 4.0,
    ) -> dict[str, Any]:
        del other_prims, other_substrings, timeout
        return {
            "available": False,
            "backend": "isaac",
            "target_link": str(target_prim),
            "in_contact": None,
            "contacting_links": [],
            "contacting_geoms": [],
            "matched_links": [],
            "num_world_contacts": None,
            "target_net_contact_force_n": None,
            "target_net_contact_force_norm_n": None,
        }

    def get_body_velocities(
        self,
        entities: Sequence[str] | None = None,
        *,
        substrings: Sequence[str] | None = None,
        timeout: float = 4.0,
    ) -> dict[str, dict[str, Any]]:
        del substrings
        targets = [str(e) for e in (entities or ()) if str(e or "").strip()]
        if not targets:
            return {}
        try:
            poses = self.get_entity_poses_world(targets, timeout=timeout)
        except Exception:
            return {}
        return {
            ent: {
                "linear_velocity": None,
                "angular_velocity": None,
                "linear_speed": float(entry[2]),
                "net_contact_force_n": None,
                "net_contact_force_norm_n": None,
            }
            for ent, entry in poses.items()
        }

    def close(self) -> None:
        with self._service_lock:
            self._service_clients.clear()
            if self._service_node is not None:
                try:
                    self._service_node.destroy_node()
                except Exception:
                    pass
                self._service_node = None


_ISAAC_PROBE_SERVICES = frozenset({"/set_simulation_state", "/get_entity_state"})


def probe_isaac_sim(*, timeout_sec: float = 0.8) -> bool:
    """Return True if an Isaac Sim ROS 2 control/entity service is discoverable."""
    import rclpy

    if not rclpy.ok():
        rclpy.init()

    node = rclpy.create_node("rac_isaac_sim_probe")
    try:
        deadline = time.monotonic() + max(0.05, float(timeout_sec))
        while True:
            rclpy.spin_once(node, timeout_sec=0.02)
            for name, _types in node.get_service_names_and_types():
                if name in _ISAAC_PROBE_SERVICES:
                    return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
    finally:
        node.destroy_node()
