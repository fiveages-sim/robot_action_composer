"""显式等待与夹爪指令 skill（``robot.wait`` / ``gripper.set``）。

设计目的：把“等多久”从各技能内部拿到 ``task_queue`` 里，让等待在 YAML 中一眼可见。

- ``robot.wait``：只等待，不发任何命令。两种用法，二选一：
    * 定时：``seconds``（仿真秒）
    * 条件：``until`` + ``timeout``（夹爪开度达到阈值即返回，超时按 ``require_confirmed`` 处理）
- ``gripper.set``：只发夹爪命令，**不等待**。默认 ``target_command``；``force_feedback: false``
  时改发关节位置。需要等夹爪就在后面接一个 ``robot.wait``。

示例::

    task_queue:
      - skill: gripper.set
        id: right_close
      - skill: robot.wait
        id: right_close_wait
    skill_defaults:
      right_close:      {arm: right, command: close}
      right_close_wait: {until: gripper_closed, arm: right, timeout: 2.0}
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from typing import Any

from robot_action_composer.motion_generation.sequence.cartesian_stages import (  # pyright: ignore[reportMissingImports]
    SendMode,
    _live_gripper_open_fractions,
)
from robot_action_composer.task_runtime.context import QueueRuntimeContext
from robot_action_composer.task_runtime.log_utils import log_detail, log_sub, log_warn
from robot_action_composer.task_runtime.registry import register_skill
from robot_action_composer.task_runtime.types import ExecutionMeta

_ARMS = ("left", "right")
_UNTIL = ("gripper_open", "gripper_closed")
#: 默认开度判据：open ≥ 0.98；closed ≤ 0.02（开度 0=闭 1=开）。
_DEFAULT_THRESHOLD = {"gripper_open": 0.98, "gripper_closed": 0.02}
_POLL_PERIOD = 0.05


def _meta(ctx: QueueRuntimeContext) -> ExecutionMeta:
    return ExecutionMeta(
        send_mode=SendMode.STAMPED if ctx.use_stamped else SendMode.UNSTAMPED,
        frame_id=ctx.frame_id,
        warn_prefix="wait",
    )


def _non_negative(params: Mapping[str, Any], key: str, label: str) -> float:
    try:
        value = float(params[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: {key} must be a number, got {params[key]!r}") from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{label}: {key} must be a non-negative finite number, got {value}")
    return value


def _arms(params: Mapping[str, Any], label: str) -> tuple[str, ...]:
    arm = str(params.get("arm", "")).strip().lower()
    if arm == "both":
        return _ARMS
    if arm in _ARMS:
        return (arm,)
    raise ValueError(f"{label}: arm must be 'left', 'right' or 'both', got {params.get('arm')!r}")


def sleep_sim(ctx: QueueRuntimeContext, seconds: float, tag: str = "") -> None:
    """仿真时间睡眠；其他技能内部确需等待时也应走这里，保证日志可见、时钟一致。"""
    if seconds <= 0.0:
        return
    log_detail(f"[wait] {seconds:.2f}s {tag}".rstrip())
    sim_time = getattr(ctx, "sim_time", None)
    (sim_time.sleep if sim_time is not None else time.sleep)(seconds)


def skill_wait(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[Any], ExecutionMeta]:
    """等待（仿真时间）。``seconds`` 与 ``until`` 二选一。

    params:
        seconds (float): 固定等待时长。
        until (str): ``gripper_open`` | ``gripper_closed``，等实时夹爪开度满足条件。
        arm (str): ``until`` 用，``left`` / ``right`` / ``both``。
        threshold (float, 可选): 开度阈值 [0,1]。默认 open≥0.98，closed≤0.02。
        timeout (float): ``until`` 必填，最长等待（仿真秒）。
        require_confirmed (bool, 可选): 超时是否抛错并中止队列，默认 False（仅警告）。
    """
    label = "robot.wait"
    has_seconds = params.get("seconds") is not None
    has_until = params.get("until") is not None
    if has_seconds == has_until:
        raise ValueError(f"{label}: set exactly one of 'seconds' or 'until'")

    if has_seconds:
        seconds = _non_negative(params, "seconds", label)
        log_sub(f"wait {seconds:.2f}s")
        sleep_sim(ctx, seconds, "robot.wait")
        return [], _meta(ctx)

    until = str(params["until"]).strip().lower()
    if until not in _UNTIL:
        raise ValueError(f"{label}: until must be one of {list(_UNTIL)}, got {until!r}")
    arms = _arms(params, label)
    if params.get("timeout") is None:
        raise ValueError(f"{label}: 'timeout' is required with 'until'")
    timeout = _non_negative(params, "timeout", label)
    threshold = float(params.get("threshold", _DEFAULT_THRESHOLD[until]))
    require = bool(params.get("require_confirmed", False))

    reached, elapsed = wait_gripper_state(ctx, until, arms, threshold, timeout)
    if not reached:
        fractions = _live_gripper_open_fractions(ctx.interface)
        live = ", ".join(
            f"{arm}={'NA' if fractions[i] is None else f'{fractions[i]:.3f}'}"
            for i, arm in enumerate(("left", "right")) if arm in arms
        )
        message = (
            f"{label}: {until} ({'+'.join(arms)}, threshold={threshold}) "
            f"not reached within {timeout:.2f}s (open fraction {live})"
        )
        if require:
            raise RuntimeError(message)
        log_warn(message)
    else:
        log_sub(f"wait {until} ({'+'.join(arms)}) -> OK {elapsed:.2f}s")
    return [], _meta(ctx)


def wait_gripper_state(
    ctx: QueueRuntimeContext,
    until: str,
    arms: tuple[str, ...],
    threshold: float,
    timeout: float,
) -> tuple[bool, float]:
    """轮询实时夹爪开度直到满足条件或超时（仿真时间）；返回 ``(是否达成, 已等待秒数)``。"""
    sim_time = getattr(ctx, "sim_time", None)
    now_fn = sim_time.now_seconds if sim_time is not None else time.monotonic
    sleep_fn = sim_time.sleep if sim_time is not None else time.sleep
    index = {"left": 0, "right": 1}

    def satisfied() -> bool:
        fractions = _live_gripper_open_fractions(ctx.interface)
        for arm in arms:
            value = fractions[index[arm]]
            if value is None:
                return False
            if until == "gripper_open" and value < threshold:
                return False
            if until == "gripper_closed" and value > threshold:
                return False
        return True

    t0 = float(now_fn())
    while not satisfied():
        if float(now_fn()) - t0 >= timeout:
            return False, float(now_fn()) - t0
        sleep_fn(_POLL_PERIOD)
    return True, float(now_fn()) - t0


def skill_gripper_set(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[Any], ExecutionMeta]:
    """只发夹爪命令，不等待（等待请接 ``robot.wait``）。

    params:
        arm (str): ``left`` / ``right`` / ``both``。
        command (str | int): ``open`` / ``close`` 或 0 / 1（1=开，0=闭）。
        force_feedback (bool, 可选): 默认 True，走 ``target_command`` 并保留力反馈软停。
            False 时改发关节位置命令，控制器进入直接位置模式并关闭力反馈。
            张爪托着箱子再闭爪时，托举载荷会超过软停阈值，需要关掉力反馈才能闭合。
    """
    label = "gripper.set"
    arms = _arms(params, label)
    raw = params.get("command")
    if isinstance(raw, str) and raw.strip().lower() in ("open", "close"):
        value = 1 if raw.strip().lower() == "open" else 0
    elif raw in (0, 1) and not isinstance(raw, bool):
        value = int(raw)
    else:
        raise ValueError(f"{label}: command must be 'open', 'close', 0 or 1, got {raw!r}")
    force_feedback = bool(params.get("force_feedback", True))

    for arm in arms:
        handler = getattr(ctx.interface, f"{arm}_gripper_handler", None)
        if handler is None:
            raise RuntimeError(f"{label}: {arm} gripper handler is not available")
        if force_feedback:
            handler.send_target_command(value)
            continue
        cfg = getattr(handler, "config", None)
        if cfg is None or not hasattr(handler, "send_joint_positions"):
            raise RuntimeError(f"{label}: {arm} gripper cannot send a direct position command")
        position = cfg.gripper_max_position if value else cfg.gripper_min_position
        handler.send_joint_positions(float(position))
    mode = "" if force_feedback else " (direct position)"
    log_sub(f"gripper: {'+'.join(arms)} -> {'open' if value else 'close'}{mode}")
    return [], _meta(ctx)


register_skill("robot.wait", skill_wait)
register_skill("gripper.set", skill_gripper_set)
