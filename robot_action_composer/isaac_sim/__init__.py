#!/usr/bin/env python3
"""Common simulation control helpers (dispatched via active :mod:`sim_backend`)."""

from __future__ import annotations

import threading
import time
from typing import Callable, TypeVar

import numpy as np
from geometry_msgs.msg import Pose
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from ros2_robot_interface.utils.quat_pose import (  # pyright: ignore[reportMissingImports]
    quat_conjugate,
    quat_multiply,
    quat_normalize,
    rotate_vector_by_quat_inverse,
)

from robot_action_composer.sim_backend.base import get_sim_backend
from robot_action_composer.sim_backend.isaac import (
    PRIM_ATTR_PROBE_RETRIES,
    PRIM_ATTR_PROBE_TIMEOUT,
    SERVICE_CALL_RETRIES,
    SERVICE_CALL_TIMEOUT,
    SERVICE_RETRY_DELAY,
)

T = TypeVar("T")


class SimTimeHelper:
    """Provide ROS(sim) time utilities from ``/clock``."""

    def __init__(self, poll_period: float = 0.01) -> None:
        import rclpy

        self._poll_period = poll_period
        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node(
            "lerobot_sim_time_helper",
            parameter_overrides=[Parameter("use_sim_time", value=True)],
            automatically_declare_parameters_from_overrides=True,
        )
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._thread.start()
        use_sim_time = self._node.get_parameter("use_sim_time").value
        print(f"[Clock] use_sim_time={use_sim_time}")

    def now_seconds(self) -> float:
        return self._node.get_clock().now().nanoseconds * 1e-9

    def sleep(self, duration: float) -> None:
        if duration <= 0.0:
            return
        start = self.now_seconds()
        while (self.now_seconds() - start) < duration:
            time.sleep(self._poll_period)

    def shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown()
            self._executor = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._node is not None:
            self._node.destroy_node()
            self._node = None


def set_simulation_state(
    state: int,
    timeout: float = SERVICE_CALL_TIMEOUT,
    retries: int = SERVICE_CALL_RETRIES,
    retry_delay: float = SERVICE_RETRY_DELAY,
) -> None:
    get_sim_backend().set_simulation_state(
        state, timeout=timeout, retries=retries, retry_delay=retry_delay
    )


def ensure_get_prim_attribute_service(
    *,
    timeout: float = PRIM_ATTR_PROBE_TIMEOUT,
) -> None:
    get_sim_backend().ensure_get_prim_attribute_service(timeout=timeout)


def try_get_prim_attribute(
    path: str,
    attribute: str,
    *,
    timeout: float = PRIM_ATTR_PROBE_TIMEOUT,
    retries: int = PRIM_ATTR_PROBE_RETRIES,
    retry_delay: float = SERVICE_RETRY_DELAY,
) -> str | None:
    return get_sim_backend().try_get_prim_attribute(
        path,
        attribute,
        timeout=timeout,
        retries=retries,
        retry_delay=retry_delay,
    )


def get_prim_translate_local(
    path: str,
    timeout: float = SERVICE_CALL_TIMEOUT,
    retries: int = SERVICE_CALL_RETRIES,
    retry_delay: float = SERVICE_RETRY_DELAY,
) -> tuple[float, float, float]:
    return get_sim_backend().get_prim_translate_local(
        path, timeout=timeout, retries=retries, retry_delay=retry_delay
    )


def try_get_prim_translate_local(
    path: str,
    timeout: float = PRIM_ATTR_PROBE_TIMEOUT,
    retries: int = PRIM_ATTR_PROBE_RETRIES,
    retry_delay: float = SERVICE_RETRY_DELAY,
) -> tuple[float, float, float] | None:
    return get_sim_backend().try_get_prim_translate_local(
        path, timeout=timeout, retries=retries, retry_delay=retry_delay
    )


def try_get_prim_orient_local_xyzw(
    path: str,
    timeout: float = PRIM_ATTR_PROBE_TIMEOUT,
    retries: int = PRIM_ATTR_PROBE_RETRIES,
    retry_delay: float = SERVICE_RETRY_DELAY,
) -> tuple[float, float, float, float] | None:
    return get_sim_backend().try_get_prim_orient_local_xyzw(
        path, timeout=timeout, retries=retries, retry_delay=retry_delay
    )


def try_get_prim_local_rotation_xyzw(
    path: str,
    timeout: float = PRIM_ATTR_PROBE_TIMEOUT,
    retries: int = PRIM_ATTR_PROBE_RETRIES,
    retry_delay: float = SERVICE_RETRY_DELAY,
) -> tuple[float, float, float, float] | None:
    return get_sim_backend().try_get_prim_local_rotation_xyzw(
        path, timeout=timeout, retries=retries, retry_delay=retry_delay
    )


def set_prim_translate_local(
    path: str,
    xyz: tuple[float, float, float],
    timeout: float = SERVICE_CALL_TIMEOUT,
    retries: int = SERVICE_CALL_RETRIES,
    retry_delay: float = SERVICE_RETRY_DELAY,
) -> None:
    get_sim_backend().set_prim_translate_local(
        path, xyz, timeout=timeout, retries=retries, retry_delay=retry_delay
    )


def set_prim_orientation_local(
    path: str,
    quat_wxyz: tuple[float, float, float, float],
    timeout: float = SERVICE_CALL_TIMEOUT,
    retries: int = SERVICE_CALL_RETRIES,
    retry_delay: float = SERVICE_RETRY_DELAY,
) -> None:
    get_sim_backend().set_prim_orientation_local(
        path, quat_wxyz, timeout=timeout, retries=retries, retry_delay=retry_delay
    )


def randomize_object_xyz_after_reset(
    object_prim_path: str,
    enabled: bool = True,
    xyz_offset: tuple[float, float, float] | float = 0.04,
    timeout: float = SERVICE_CALL_TIMEOUT,
    retries: int = SERVICE_CALL_RETRIES,
    retry_delay: float = SERVICE_RETRY_DELAY,
) -> None:
    """Apply a small random local translation to the object prim after reset."""
    if not enabled:
        return
    get_sim_backend().randomize_object_local_xyz(
        object_prim_path,
        xyz_offset=xyz_offset,
        timeout=timeout,
        retries=retries,
        retry_delay=retry_delay,
    )


def wait_entity_pose_readable(
    entity: str,
    *,
    max_wait: float = 10.0,
    poll_interval: float = 0.25,
    timeout: float = SERVICE_CALL_TIMEOUT,
    retries: int = 1,
    retry_delay: float = SERVICE_RETRY_DELAY,
    sleep_fn: Callable[[float], None] | None = None,
) -> bool:
    """Poll entity pose until simulator views are readable after reset."""
    sleep = sleep_fn or time.sleep
    deadline = time.monotonic() + max(0.0, float(max_wait))
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            get_entity_pose_world_service(
                entity,
                timeout=timeout,
                retries=max(1, int(retries)),
                retry_delay=retry_delay,
            )
            print(f"[OK] Entity pose readable after reset: '{entity}'")
            return True
        except Exception as exc:
            last_err = exc
            sleep(max(0.05, float(poll_interval)))
    print(
        f"[WARN] Entity pose still unreadable after {max_wait:.1f}s: '{entity}'"
        + (f" ({last_err})" if last_err is not None else "")
    )
    return False


def _timeline_stop_then_play(
    *,
    sim_state_reset: int,
    sim_state_playing: int,
    sim_service_timeout: float,
    retries: int,
    retry_delay: float,
    stop_to_play_gap_s: float = 0.4,
) -> None:
    del stop_to_play_gap_s
    get_sim_backend().reset_simulation(
        sim_state_reset=sim_state_reset,
        sim_state_playing=sim_state_playing,
        timeout=sim_service_timeout,
        retries=retries,
        retry_delay=retry_delay,
    )


def reset_simulation_state(
    settle_entity_path: str,
    *,
    sim_state_reset: int = 0,
    sim_state_playing: int = 1,
    sim_service_timeout: float = SERVICE_CALL_TIMEOUT,
    retries: int = SERVICE_CALL_RETRIES,
    retry_delay: float = SERVICE_RETRY_DELAY,
    post_reset_wait: float = 1.0,
    sleep_fn: Callable[[float], None] | None = None,
    enable_settle_wait: bool = True,
    settle_max_wait: float = 2.0,
    settle_sample_interval: float = 0.05,
    settle_stable_samples: int = 3,
    settle_position_epsilon: float = 0.002,
    also_settle_entity_path: str = "",
    physx_ready_max_wait: float = 8.0,
) -> None:
    """Reset/play simulator, wait ``post_reset_wait``, and optionally check pose stability."""
    get_sim_backend().reset_simulation(
        sim_state_reset=sim_state_reset,
        sim_state_playing=sim_state_playing,
        timeout=sim_service_timeout,
        retries=retries,
        retry_delay=retry_delay,
    )
    print("[OK] Simulation reset completed")
    (sleep_fn or time.sleep)(post_reset_wait)

    ready_budget = max(0.0, float(physx_ready_max_wait))
    if settle_entity_path and ready_budget > 0.0:
        wait_entity_pose_readable(
            settle_entity_path,
            max_wait=ready_budget,
            timeout=sim_service_timeout,
            retries=1,
            retry_delay=retry_delay,
            sleep_fn=sleep_fn,
        )
    also = (also_settle_entity_path or "").strip()
    if also and also != settle_entity_path and ready_budget > 0.0:
        wait_entity_pose_readable(
            also,
            max_wait=ready_budget,
            timeout=sim_service_timeout,
            retries=1,
            retry_delay=retry_delay,
            sleep_fn=sleep_fn,
        )

    if enable_settle_wait:
        wait_entity_position_stable(
            settle_entity_path,
            max_wait=settle_max_wait,
            sample_interval=settle_sample_interval,
            stable_samples=settle_stable_samples,
            position_epsilon=settle_position_epsilon,
            timeout=sim_service_timeout,
            retries=retries,
            retry_delay=retry_delay,
            sleep_fn=sleep_fn,
        )
        if also and also != settle_entity_path:
            wait_entity_position_stable(
                also,
                max_wait=settle_max_wait,
                sample_interval=settle_sample_interval,
                stable_samples=settle_stable_samples,
                position_epsilon=settle_position_epsilon,
                timeout=sim_service_timeout,
                retries=retries,
                retry_delay=retry_delay,
                sleep_fn=sleep_fn,
            )


def wait_entity_position_stable(
    entity: str,
    *,
    max_wait: float = 2.0,
    sample_interval: float = 0.05,
    stable_samples: int = 3,
    position_epsilon: float = 0.002,
    timeout: float = SERVICE_CALL_TIMEOUT,
    retries: int = SERVICE_CALL_RETRIES,
    retry_delay: float = SERVICE_RETRY_DELAY,
    sleep_fn: Callable[[float], None] | None = None,
) -> bool:
    """Wait until entity world position changes remain within tolerance."""
    required_stable = max(1, int(stable_samples))
    interval = max(0.0, float(sample_interval))
    settle_deadline = time.monotonic() + max(0.0, float(max_wait))
    sleep = sleep_fn or time.sleep

    try:
        (prev_x, prev_y, prev_z), _ = get_entity_pose_world_service(
            entity, timeout=timeout, retries=retries, retry_delay=retry_delay
        )
    except Exception as exc:
        print(f"[WARN] Failed to read initial pose for settle check '{entity}': {exc}")
        return False

    stable_count = 0
    while time.monotonic() < settle_deadline:
        sleep(interval)
        try:
            (cur_x, cur_y, cur_z), _ = get_entity_pose_world_service(
                entity, timeout=timeout, retries=retries, retry_delay=retry_delay
            )
        except Exception:
            stable_count = 0
            continue

        dx = cur_x - prev_x
        dy = cur_y - prev_y
        dz = cur_z - prev_z
        dist = float(np.sqrt(dx * dx + dy * dy + dz * dz))
        prev_x, prev_y, prev_z = cur_x, cur_y, cur_z
        if dist <= position_epsilon:
            stable_count += 1
            if stable_count >= required_stable:
                print(
                    f"[OK] Entity pose settled: '{entity}', "
                    f"delta<={position_epsilon:.4f}m for {required_stable} samples"
                )
                return True
        else:
            stable_count = 0

    print(
        f"[WARN] Entity pose not fully settled within {max_wait:.2f}s: '{entity}' "
        f"(threshold={position_epsilon:.4f}m, samples={required_stable})"
    )
    return False


def get_entity_pose_world_service(
    entity: str,
    timeout: float = SERVICE_CALL_TIMEOUT,
    retries: int = SERVICE_CALL_RETRIES,
    retry_delay: float = SERVICE_RETRY_DELAY,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    return get_sim_backend().get_entity_pose_world(
        entity, timeout=timeout, retries=retries, retry_delay=retry_delay
    )


def get_object_pose_from_service(
    base_world_pos: tuple[float, float, float],
    base_world_quat: tuple[float, float, float, float],
    object_prim_path: str,
    *,
    include_orientation: bool = False,
    entity_state_timeout: float = SERVICE_CALL_TIMEOUT,
    retries: int = SERVICE_CALL_RETRIES,
    retry_delay: float = SERVICE_RETRY_DELAY,
) -> Pose:
    base_wx, base_wy, base_wz = base_world_pos
    base_q = base_world_quat
    (obj_wx, obj_wy, obj_wz), obj_q = get_entity_pose_world_service(
        object_prim_path,
        timeout=entity_state_timeout,
        retries=retries,
        retry_delay=retry_delay,
    )
    rel_world = (obj_wx - base_wx, obj_wy - base_wy, obj_wz - base_wz)
    rel_x, rel_y, rel_z = rotate_vector_by_quat_inverse(rel_world, base_q)

    qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
    if include_orientation:
        q_obj_in_base = quat_multiply(
            quat_conjugate(quat_normalize(base_q)),
            quat_normalize(obj_q),
        )
        qx, qy, qz, qw = quat_normalize(q_obj_in_base)

    pose = Pose()
    pose.position.x = rel_x
    pose.position.y = rel_y
    pose.position.z = rel_z
    pose.orientation.x = qx
    pose.orientation.y = qy
    pose.orientation.z = qz
    pose.orientation.w = qw
    return pose
