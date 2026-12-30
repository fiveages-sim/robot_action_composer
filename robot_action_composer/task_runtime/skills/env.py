"""仿真环境类技能（``env.*``）：与机械臂笛卡尔段解耦。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import time
from typing import Any

from robot_action_composer.isaac_sim import randomize_object_xyz_after_reset  # pyright: ignore[reportMissingImports]
from robot_action_composer.motion_generation.sequence.cartesian_stages import (  # pyright: ignore[reportMissingImports]
    SendMode,
    StageTarget,
)

from robot_action_composer.task_runtime.context import QueueRuntimeContext
from robot_action_composer.task_runtime.log_utils import log_detail, log_sub, log_warn
from robot_action_composer.task_runtime.object_binding import resolve_object_prim_path
from robot_action_composer.task_runtime.registry import register_skill
from robot_action_composer.task_runtime.types import ExecutionMeta


def _param_vec3(
    params: Mapping[str, Any],
    key: str,
    default: tuple[float, float, float],
) -> tuple[float, float, float]:
    v = params.get(key)
    if v is None:
        return default
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise ValueError(f"{key} must be a length-3 list [x, y, z]")
    return (float(v[0]), float(v[1]), float(v[2]))


def _as_str_list(raw: Any, *, key: str) -> list[str]:
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            raise ValueError(f"{key} must be non-empty")
        return [s]
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        out = [str(x).strip() for x in raw if str(x).strip()]
        if out:
            return out
    raise ValueError(f"{key} must be a non-empty string or list of strings, got {raw!r}")


def _as_float_list(raw: Any, *, n: int, key: str) -> list[float]:
    if isinstance(raw, (int, float)):
        return [float(raw)] * n
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        vals = [float(x) for x in raw]
        if len(vals) == n:
            return vals
        if len(vals) == 1:
            return vals * n
    raise ValueError(f"{key} must be a float or length-{n} sequence, got {raw!r}")


def skill_randomize_object_local_xyz(
    ctx: QueueRuntimeContext, params: Mapping[str, Any],
) -> tuple[list[StageTarget], ExecutionMeta]:
    """对指定 Isaac prim 施加**局部**平移随机抖动（与 ``dual_arm.carry`` 几何无关）。

    典型用法：在 ``reset_env: true`` 时，把本技能作为 ``task_queue`` **第一个**顺序块（在 ``parallel`` 之前），
    以便 sim reset 完成后再对目标 prim 做扰动。

    调用 :func:`robot_action_composer.isaac_sim.randomize_object_xyz_after_reset`：
    各轴独立均匀分布 ``[-w_i, +w_i]``，``w_i`` 为 ``xyz_offset`` 对应分量。

    params:
        object_prim_path: 可选，要扰动的物体 / 刚体 prim 全路径（显式优先）。
        object_key: 可选，从任务 ``objects`` / ``.meta/objects`` 解析 prim；
            也可回退 ``active_object``。
        xyz_offset: 各轴半幅（米），默认 ``[0.04, 0.04, 0.0]``。
        enabled: 默认 ``true``；``false`` 时跳过（便于 YAML 开关）。
    """
    path = resolve_object_prim_path(
        params,
        objects=getattr(ctx, "objects", None),
        prim_param="object_prim_path",
        key_params="object_key",
        active_object=getattr(ctx, "active_object", None),
        use_active_object=True,
        required=True,
        label="env.randomize_object_local_xyz",
    )
    assert path  # required=True
    enabled = bool(params.get("enabled", True))
    off = _param_vec3(params, "xyz_offset", (0.04, 0.04, 0.0))

    randomize_object_xyz_after_reset(path, enabled=enabled, xyz_offset=off)

    fid = str(ctx.frame_id).strip() or "base_link"
    return [], ExecutionMeta(
        send_mode=SendMode.UNSTAMPED,
        frame_id=fid,
        warn_prefix="TaskQ env.randomize_object_local_xyz",
    )


def skill_step_joint_command(
    ctx: QueueRuntimeContext, params: Mapping[str, Any],
) -> tuple[list[StageTarget], ExecutionMeta]:
    """通过 ``sensor_msgs/JointState`` 平滑驱动仿真环境中的关节工装（如步进传送带、滑台、转盘）。

    在仿真时间下按三次 smoothstep（``3u² - 2u³``）从 ``start_position`` 插值到
    ``target_position``，并在 ``settle_s`` 内持续发送终点目标，使 PhysX / Newton
    ``IsaacArticulationController`` 稳定到位。

    params:
        topic: ROS 2 ``sensor_msgs/JointState`` 目标话题名（必填）。
        joint_name / joint_names: 目标关节名或列表（必填）。
        start_position / start_positions: 起点关节值，默认 ``0.0``。
        target_position / target_positions: 终点关节值（必填）。
        duration_s: 插值运动时长（秒），默认 ``3.0``（``<=0`` 时直接发终点）。
        rate_hz: 发布频率（Hz），默认 ``30.0``。
        settle_s: 到位后保持发送终点的稳定时长（秒），默认 ``0.5``。
        discovery_timeout_s: 等待订阅端发现的超时（秒），默认 ``2.0``。
        enabled: 默认 ``true``；``false`` 时跳过。
    """
    fid = str(ctx.frame_id).strip() or "base_link"
    meta = ExecutionMeta(
        send_mode=SendMode.UNSTAMPED,
        frame_id=fid,
        warn_prefix="TaskQ env.step_joint_command",
    )
    if not bool(params.get("enabled", True)):
        return [], meta

    topic = str(params.get("topic") or "").strip()
    if not topic:
        raise ValueError("env.step_joint_command requires non-empty params.topic")

    raw_names = params.get("joint_names") if params.get("joint_names") is not None else params.get("joint_name")
    names = _as_str_list(raw_names, key="joint_name/joint_names")
    n = len(names)

    raw_start = (
        params.get("start_positions")
        if params.get("start_positions") is not None
        else params.get("start_position", 0.0)
    )
    raw_target = (
        params.get("target_positions")
        if params.get("target_positions") is not None
        else params.get("target_position")
    )
    if raw_target is None:
        raise ValueError("env.step_joint_command requires params.target_position or params.target_positions")
    q_start = _as_float_list(raw_start, n=n, key="start_position")
    q_target = _as_float_list(raw_target, n=n, key="target_position")

    duration_s = max(0.0, float(params.get("duration_s", 3.0)))
    rate_hz = max(1.0, float(params.get("rate_hz", 30.0)))
    settle_s = max(0.0, float(params.get("settle_s", 0.5)))
    discovery_timeout_s = max(0.0, float(params.get("discovery_timeout_s", 2.0)))

    iface = getattr(ctx, "interface", None)
    node = (getattr(iface, "robot_node", None) or getattr(iface, "node", None)) if iface is not None else None
    if node is None:
        raise RuntimeError("env.step_joint_command requires an active ROS 2 node on ctx.interface")

    from sensor_msgs.msg import JointState  # noqa: PLC0415

    pubs = getattr(iface, "_rac_env_joint_cmd_pubs", None)
    if not isinstance(pubs, dict):
        pubs = {}
        setattr(iface, "_rac_env_joint_cmd_pubs", pubs)
    pub = pubs.get(topic)
    if pub is None:
        pub = node.create_publisher(JointState, topic, 10)
        pubs[topic] = pub

    sim_time = getattr(ctx, "sim_time", None)
    now_fn = getattr(sim_time, "now_seconds", None)
    sleep_fn = getattr(sim_time, "sleep", None)
    if not callable(now_fn):
        now_fn = time.monotonic
    if not callable(sleep_fn):
        sleep_fn = time.sleep

    count_fn = getattr(node, "count_subscribers", None)
    if callable(count_fn) and discovery_timeout_s > 0.0:
        t_disc = time.monotonic()
        while (time.monotonic() - t_disc) < discovery_timeout_s:
            try:
                if int(count_fn(topic) or 0) > 0:
                    break
            except Exception:
                break
            time.sleep(0.05)
        else:
            log_warn(
                f"[Env] step_joint_command: no subscriber detected on {topic!r} "
                f"after {discovery_timeout_s:.1f}s (publishing anyway)"
            )

    def _publish(pos: Sequence[float]) -> None:
        msg = JointState()
        get_clock = getattr(node, "get_clock", None)
        if callable(get_clock):
            try:
                msg.header.stamp = get_clock().now().to_msg()
            except Exception:
                pass
        msg.name = list(names)
        msg.position = [float(v) for v in pos]
        pub.publish(msg)

    dt = 1.0 / rate_hz
    log_sub(
        f"env.step_joint_command: {topic} {names} "
        f"{[round(v, 4) for v in q_start]} -> {[round(v, 4) for v in q_target]} "
        f"({duration_s:.2f}s + settle {settle_s:.2f}s)"
    )

    if duration_s > 0.0:
        t0 = float(now_fn())
        while True:
            elapsed = float(now_fn()) - t0
            u = 1.0 if elapsed >= duration_s else max(0.0, elapsed / duration_s)
            s = u * u * (3.0 - 2.0 * u)
            q_cur = [a + (b - a) * s for a, b in zip(q_start, q_target)]
            _publish(q_cur)
            if u >= 1.0:
                break
            sleep_fn(dt)
    else:
        _publish(q_target)

    if settle_s > 0.0:
        t_settle = float(now_fn())
        while (float(now_fn()) - t_settle) < settle_s:
            _publish(q_target)
            sleep_fn(dt)
        _publish(q_target)

    log_detail(f"[Env] step_joint_command finished: {topic} -> {[round(v, 4) for v in q_target]}")
    return [], meta


def register_env_skills() -> None:
    register_skill("env.randomize_object_local_xyz", skill_randomize_object_local_xyz)
    register_skill("env.step_joint_command", skill_step_joint_command)


register_env_skills()
