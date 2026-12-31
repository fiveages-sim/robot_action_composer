"""会话暂存、末端/关节缓存与机器人状态快照 skill（无运动阶段，仅副作用）。"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from robot_action_composer.motion_generation.sequence.cartesian_stages import SendMode  # pyright: ignore[reportMissingImports]
from robot_action_composer.motion_generation.tasks.movej_return import (  # pyright: ignore[reportMissingImports]
    capture_initial_arm_joint_positions,
    capture_initial_body_joint_positions,
)

from robot_action_composer.task_runtime.context import QueueRuntimeContext
from robot_action_composer.task_runtime.log_utils import log_detail, log_sub, log_warn
from robot_action_composer.task_runtime.registry import register_skill
from robot_action_composer.task_runtime.types import ExecutionMeta


def _work_arm_handler(ctx: QueueRuntimeContext) -> tuple[Any, str]:
    """按 ``ctx.task_cfg.common.arm`` 返回 (ArmHandler|None, "left"|"right")。"""
    if not hasattr(ctx.task_cfg, "common"):
        raise TypeError("cache_ee_pose expects ctx.task_cfg with .common.arm")
    arm = str(ctx.task_cfg.common.arm).strip().lower()
    if arm == "right":
        return ctx.interface.right_arm_handler, "right"
    if arm == "left":
        return ctx.interface.left_arm_handler, "left"
    raise ValueError(f"arm must be 'left' or 'right', got {ctx.task_cfg.common.arm!r}")


def _session_meta(ctx: QueueRuntimeContext) -> ExecutionMeta:
    return ExecutionMeta(
        send_mode=SendMode.STAMPED if ctx.use_stamped else SendMode.UNSTAMPED,
        frame_id=ctx.frame_id,
        warn_prefix="session",
    )


def _pose_to_plain(pose: Any) -> dict[str, Any] | None:
    if pose is None:
        return None
    pos = getattr(pose, "position", None)
    ori = getattr(pose, "orientation", None)
    if pos is None or ori is None:
        return None
    return {
        "position": {
            "x": float(pos.x),
            "y": float(pos.y),
            "z": float(pos.z),
        },
        "orientation": {
            "x": float(ori.x),
            "y": float(ori.y),
            "z": float(ori.z),
            "w": float(ori.w),
        },
    }


def skill_scratch_put(ctx: QueueRuntimeContext, params: Mapping[str, Any]) -> tuple[list[Any], ExecutionMeta]:
    """写入 :attr:`QueueRuntimeContext.scratch`。

    params:
        key (str): 键。
        value: 任意 YAML 可表达的值（标量 / 列表 / 映射）。
    """
    raw_key = params.get("key")
    if raw_key is None or not str(raw_key).strip():
        raise ValueError("session.scratch_put requires non-empty params.key")
    if "value" not in params:
        raise ValueError("session.scratch_put requires params.value")
    key = str(raw_key)
    ctx.scratch_put(key, params["value"])
    print(f"[Session] scratch_put key={key!r}")
    return [], _session_meta(ctx)


def skill_scratch_clear(ctx: QueueRuntimeContext, params: Mapping[str, Any]) -> tuple[list[Any], ExecutionMeta]:
    """清空暂存区或删除键名前缀匹配项。

    params:
        prefix (str, 可选): 若设置，仅删除 ``str(key).startswith(prefix)`` 的键；否则清空全部。
    """
    prefix = params.get("prefix")
    if prefix is None or str(prefix) == "":
        n = len(ctx.scratch)
        ctx.scratch.clear()
        print(f"[Session] scratch_clear all ({n} key(s) removed)")
        return [], _session_meta(ctx)
    pfx = str(prefix)
    to_del = [k for k in list(ctx.scratch.keys()) if str(k).startswith(pfx)]
    for k in to_del:
        del ctx.scratch[k]
    print(f"[Session] scratch_clear prefix={pfx!r} removed={len(to_del)}")
    return [], _session_meta(ctx)


def _cache_one_arm_block(
    handler: Any,
    *,
    arm_label: str,
    grip_f: float,
) -> dict[str, Any] | None:
    """单臂一块 ``{pose, gripper}``；无 handler 时返回 ``None``（仅 ``which: both`` 时允许一侧缺失）。"""
    if handler is None:
        return None
    pose = handler.get_pose()
    if pose is None:
        raise RuntimeError(f"robot.cache_ee_pose: {arm_label} get_pose() returned None (no EE state yet)")
    plain = _pose_to_plain(pose)
    if plain is None:
        raise RuntimeError(f"robot.cache_ee_pose: failed to serialize {arm_label} pose")
    return {"pose": plain, "gripper": grip_f}


def skill_cache_ee_pose(ctx: QueueRuntimeContext, params: Mapping[str, Any]) -> tuple[list[Any], ExecutionMeta]:
    """将末端位姿与夹爪目标缓存到 ``ctx.scratch``。

    - **单臂**（默认）：``which: work``（或省略）按 ``task_cfg.common.arm`` 选臂，写入扁平
      ``{"pose": ..., "gripper": ...}``，配合 ``single_arm.goto_cache_pose``。
    - **显式单臂**：``which: left`` / ``which: right`` 只缓存该侧（仍为扁平结构）。
    - **双臂**：``which: both`` 写入 ``{"left": {...}|null, "right": {...}|null}``，配合
      ``dual_arm.goto_cache_pose``（两侧均需有效 pose）；若只需动一侧可用 ``single_arm.goto_cache_pose``
      并设 ``side: left|right``。

    典型放在 **task_queue 靠前**（reset/OCS2 后首步或 pregrasp 之后）、pick 之前。

    params:
        key (str, 可选): 缓存键，默认 ``saved_ee_pose``。
        which (str, 可选): ``work`` | ``left`` | ``right`` | ``both``，默认 ``work``。
        gripper (float, 可选): 单臂或与 ``both`` 时两侧默认夹爪目标；默认 ``ctx.gripper_open``。
        left_gripper / right_gripper (float, 可选): 仅 ``which: both`` 时按侧覆盖 ``gripper``。
    """
    key = str(params.get("key", "saved_ee_pose")).strip() or "saved_ee_pose"
    which = str(params.get("which", "work")).strip().lower()
    if which in ("", "work", "pick", "primary"):
        which = "work"

    grip_default = float(ctx.gripper_open if params.get("gripper") is None else params["gripper"])

    if which == "both":
        lg = float(params.get("left_gripper", grip_default))
        rg = float(params.get("right_gripper", grip_default))
        left_b = _cache_one_arm_block(ctx.interface.left_arm_handler, arm_label="left", grip_f=lg)
        right_b = _cache_one_arm_block(ctx.interface.right_arm_handler, arm_label="right", grip_f=rg)
        if left_b is None and right_b is None:
            raise RuntimeError("robot.cache_ee_pose which=both: neither arm handler available")
        ctx.scratch_put(key, {"left": left_b, "right": right_b})
        print(
            f"[Session] robot.cache_ee_pose which=both key={key!r} "
            f"left={'ok' if left_b else 'null'} right={'ok' if right_b else 'null'}"
        )
        return [], _session_meta(ctx)

    if which == "left":
        handler, arm_label = ctx.interface.left_arm_handler, "left"
    elif which == "right":
        handler, arm_label = ctx.interface.right_arm_handler, "right"
    elif which == "work":
        handler, arm_label = _work_arm_handler(ctx)
    else:
        raise ValueError(
            "robot.cache_ee_pose: which must be work|left|right|both, "
            f"got {params.get('which')!r}"
        )

    block = _cache_one_arm_block(handler, arm_label=arm_label, grip_f=grip_default)
    if block is None:
        raise RuntimeError(f"robot.cache_ee_pose: no {arm_label} arm handler")
    ctx.scratch_put(key, block)
    print(f"[Session] robot.cache_ee_pose which={which!r} arm={arm_label!r} key={key!r} gripper={grip_default}")
    return [], _session_meta(ctx)


def skill_cache_joint_state(ctx: QueueRuntimeContext, params: Mapping[str, Any]) -> tuple[list[Any], ExecutionMeta]:
    """将当前手臂（及可选躯干）关节角缓存到 ``ctx.scratch``，供 ``joint.goto_cached_joints`` 恢复。

    与 ``robot.cache_ee_pose`` 对称：前者笛卡尔回程，本技能关节空间回程。

    params:
        key (str, 可选): 默认 ``saved_joint_state``。
        include_body (bool, 可选): 是否缓存 ``body``，默认 True。
        wait_timeout (float, 可选): 读取关节状态等待超时（秒），默认 2.0。
        poll_period (float, 可选): 轮询间隔（秒），默认 0.05。

    写入结构::

        {"left": [...]|null, "right": [...]|null, "body": [...]|null}
    """
    key = str(params.get("key", "saved_joint_state")).strip() or "saved_joint_state"
    include_body = bool(params.get("include_body", True))
    wait_timeout = float(params.get("wait_timeout", 2.0))
    poll_period = float(params.get("poll_period", 0.05))

    iface = ctx.interface
    left, right = capture_initial_arm_joint_positions(
        iface, wait_timeout=wait_timeout, poll_period=poll_period
    )
    body = None
    if include_body:
        body = capture_initial_body_joint_positions(
            iface, wait_timeout=wait_timeout, poll_period=poll_period
        )

    if not left and not right and not body:
        raise RuntimeError(
            "robot.cache_joint_state: no arm or body joint positions captured "
            "(check get_joint_state / interface connection)"
        )

    ctx.scratch_put(
        key,
        {
            "left": left,
            "right": right,
            "body": body,
        },
    )
    lb = len(left) if left else 0
    rb = len(right) if right else 0
    bb = len(body) if body else 0
    print(f"[Session] robot.cache_joint_state key={key!r} left={lb} right={rb} body={bb}")
    return [], _session_meta(ctx)


def skill_robot_snapshot_state(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[Any], ExecutionMeta]:
    """从 ``ROS2RobotInterface`` 读取当前关节状态、可选双臂末端位姿等，写入 ``ctx.scratch[key]``。

    params:
        key (str, 可选): 写入 ``scratch`` 的键，默认 ``robot_state``。
        include_joint_state (bool, 可选): 默认 True；调用 ``get_joint_state``。
        joint_state_categorized (bool, 可选): 默认 False。
        include_left_pose / include_right_pose (bool, 可选): 默认 True；无 handler 时为 null。
        include_body_target (bool, 可选): 默认 True。
        include_fsm (bool, 可选): 默认 True；记录 ``fsm_command`` 数值。
    """
    key = str(params.get("key", "robot_state")).strip() or "robot_state"
    iface = ctx.interface
    include_js = bool(params.get("include_joint_state", True))
    js_cat = bool(params.get("joint_state_categorized", False))
    inc_l = bool(params.get("include_left_pose", True))
    inc_r = bool(params.get("include_right_pose", True))
    inc_body = bool(params.get("include_body_target", True))
    inc_fsm = bool(params.get("include_fsm", True))

    snap: dict[str, Any] = {}
    st = ctx.sim_time
    if st is not None and hasattr(st, "now_seconds"):
        snap["captured_at_sim_s"] = float(st.now_seconds())

    if include_js:
        js = iface.get_joint_state(categorized=js_cat)
        snap["joint_state"] = copy.deepcopy(js) if js is not None else None

    if inc_l:
        lh = iface.left_arm_handler
        snap["left_ee_pose"] = _pose_to_plain(lh.get_pose() if lh is not None else None)
    if inc_r:
        rh = iface.right_arm_handler
        snap["right_ee_pose"] = _pose_to_plain(rh.get_pose() if rh is not None else None)

    if inc_body:
        bt = iface.get_body_current_target()
        snap["body_current_target"] = list(bt) if bt is not None else None

    if inc_fsm and hasattr(iface, "get_fsm_command"):
        try:
            snap["fsm_command"] = int(iface.get_fsm_command())
        except Exception:  # noqa: BLE001
            snap["fsm_command"] = None

    ctx.scratch_put(key, snap)
    print(f"[Session] robot.snapshot_state → scratch[{key!r}] keys={list(snap.keys())!r}")
    return [], _session_meta(ctx)


def skill_send_mode_command(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[Any], ExecutionMeta]:
    """向 ``/mode_command`` 发布 WBC / 底盘模式命令（无运动阶段）。

    全身控制下开启双臂耦合示例：``command: ARMS_COUPLED``。
    追踪 + 双臂耦合可写 ``commands: [BODY_TRACKING, ARMS_COUPLED]``（按序发送）。
    本技能只发布 mode，不切换 FSM。默认先发完所有命令，再一次性等待
    ``/ocs2_wbc_controller/current_state`` 同时满足全部期望字段。

    params:
        command / mode (str | list): 单条或列表；也可用 ``commands``。
            如 ``ARMS_COUPLED``、``BODY_TRACKING``、``BODY_FREE``、``BASE_LOCK``。
        commands (list, 可选): 多条模式命令，按顺序发布（与 ``command`` 二选一或合并）。
        head_gaze_auto (bool, 可选): 若提供，在发送 mode 前写入控制器 ROS 参数
            ``head_gaze_auto``（开启后单臂使能时 ``HEAD_GAZE`` 自动聚焦启用侧手臂）。
        head_gaze_ratio (float, 可选): 若提供（``[0.0, 1.0]``），写入控制器 ROS 参数
            ``head_gaze_ratio``（``0.0``=左手、``0.5``=双手中点、``1.0``=右手）。
        wait_for_state (bool, 可选): 是否等 current_state 确认，默认 True。
        wait_timeout (float, 可选): 全部命令确认超时（秒），默认 5.0。
        require_confirmed (bool, 可选): 为 true 时，current_state 未确认则抛错并中止后续队列。默认 false（只警告）。
        settle_time (float, 可选): 确认后（或跳过确认时）额外固定等待；
            接口内置约 0.1s，更大时补睡差额。
    """
    import math
    import time

    cmds: list[str] = []
    raw_list = params.get("commands")
    if raw_list is not None:
        if not isinstance(raw_list, (list, tuple)):
            raise ValueError("robot.send_mode_command: params.commands must be a list of strings")
        cmds.extend(str(x).strip().upper() for x in raw_list if x is not None and str(x).strip())
    raw = params.get("command", params.get("mode"))
    if raw is not None:
        if isinstance(raw, (list, tuple)):
            cmds.extend(str(x).strip().upper() for x in raw if x is not None and str(x).strip())
        elif str(raw).strip():
            cmds.append(str(raw).strip().upper())

    gaze_params: dict[str, Any] = {}
    if "head_gaze_auto" in params and params["head_gaze_auto"] is not None:
        raw_auto = params["head_gaze_auto"]
        if not isinstance(raw_auto, bool):
            raise ValueError(
                f"robot.send_mode_command: head_gaze_auto must be a bool, got {raw_auto!r}"
            )
        gaze_params["head_gaze_auto"] = raw_auto
    if "head_gaze_ratio" in params and params["head_gaze_ratio"] is not None:
        try:
            ratio = float(params["head_gaze_ratio"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"robot.send_mode_command: head_gaze_ratio must be numeric, got {params['head_gaze_ratio']!r}"
            ) from exc
        if not math.isfinite(ratio) or ratio < 0.0 or ratio > 1.0:
            raise ValueError(
                f"robot.send_mode_command: head_gaze_ratio must be finite in [0.0, 1.0], got {ratio!r}"
            )
        gaze_params["head_gaze_ratio"] = ratio

    if not cmds and not gaze_params:
        raise ValueError(
            "robot.send_mode_command requires non-empty params.command / params.mode, "
            "params.commands, or head_gaze_auto / head_gaze_ratio"
        )

    wait_for_state = bool(params.get("wait_for_state", True))
    require_confirmed = bool(params.get("require_confirmed", False))
    wait_timeout = float(params.get("wait_timeout", 5.0))
    if wait_timeout < 0.0:
        raise ValueError("robot.send_mode_command: wait_timeout must be >= 0")

    settle_extra = 0.0
    settle_raw = params.get("settle_time")
    if settle_raw is not None:
        settle_target = float(settle_raw)
        if settle_target < 0.0:
            raise ValueError("robot.send_mode_command: settle_time must be >= 0")
        iface_settle = float(getattr(ctx.interface, "MODE_SWITCH_SETTLE_TIME_SEC", 0.1) or 0.0)
        settle_extra = max(0.0, settle_target - iface_settle)

    iface = ctx.interface
    if cmds and not hasattr(iface, "send_mode_command"):
        raise RuntimeError("robot.send_mode_command: interface has no send_mode_command")
    sim_time = getattr(ctx, "sim_time", None)
    sleep_fn = sim_time.sleep if sim_time else time.sleep
    time_now_fn = sim_time.now_seconds if sim_time else None

    if gaze_params:
        ctrl = str(getattr(iface, "arm_controller", "") or "").strip()
        setter = getattr(iface, "set_node_parameters", None)
        if not ctrl or not callable(setter):
            msg = (
                f"robot.send_mode_command: cannot set {gaze_params!r} "
                f"(arm_controller={ctrl!r}, has_setter={callable(setter)})"
            )
            if require_confirmed:
                raise RuntimeError(msg)
            log_warn(msg)
        else:
            param_ok = bool(setter(full_node_name=ctrl, parameters=gaze_params))
            if param_ok:
                log_detail(f"[Session] robot.send_mode_command set {ctrl} {gaze_params!r}")
                if not cmds:
                    log_sub(
                        "params: "
                        + ", ".join(f"{k}={v}" for k, v in gaze_params.items())
                        + " -> OK"
                    )
            else:
                msg = f"robot.send_mode_command: failed to set {ctrl} {gaze_params!r}"
                if require_confirmed:
                    raise RuntimeError(msg)
                log_warn(msg)

    for command in cmds:
        iface.send_mode_command(command)
        log_detail(f"[Session] robot.send_mode_command command={command!r}")

    ok = True
    if cmds and wait_for_state and hasattr(iface, "wait_until_mode_commands_applied"):
        log_detail(
            f"[Session] robot.send_mode_command waiting up to {wait_timeout:.1f}s "
            f"for modes={cmds!r}"
        )
        ok = bool(
            iface.wait_until_mode_commands_applied(
                cmds,
                timeout=wait_timeout,
                time_now_fn=time_now_fn,
                sleep_fn=sleep_fn,
            )
        )
        if ok:
            log_detail(f"[Session] robot.send_mode_command wait_ok=True modes={cmds!r}")
    elif cmds and wait_for_state and hasattr(iface, "wait_until_mode_command_applied"):
        # 旧接口兜底：仍按批末一次确认最后一条
        ok = bool(
            iface.wait_until_mode_command_applied(
                cmds[-1],
                timeout=wait_timeout,
                time_now_fn=time_now_fn,
                sleep_fn=sleep_fn,
            )
        )
    if cmds:
        if wait_for_state and not ok:
            message = (
                f"robot.send_mode_command: modes {cmds!r} not confirmed on "
                f"/ocs2_wbc_controller/current_state within {wait_timeout:.1f}s"
            )
            if require_confirmed:
                raise RuntimeError(message)
            log_warn(message)
        else:
            extra = (
                " (" + ", ".join(f"{k}={v}" for k, v in gaze_params.items()) + ")"
                if gaze_params
                else ""
            )
            log_sub(f"mode: {', '.join(cmds)}{extra} -> {'OK' if ok else 'SENT'}")

    if settle_extra > 0.0:
        sleep_fn(settle_extra)
        log_detail(f"[Session] robot.send_mode_command settle_extra={settle_extra:.3f}s")
    return [], _session_meta(ctx)


def skill_head_recenter(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[Any], ExecutionMeta]:
    """切 ``HEAD_TRACKING`` 并向 ``/head_target`` 发单位姿态目标以回正头部，保持当前位置。

    params:
        frame_id (str, 可选): 目标坐标系；默认沿用 ``/head_current_target`` 帧名，
            均缺失时回落为 ``base_footprint``。
        orientation_xyzw (list[float], 可选): 4 元数 ``[x, y, z, w]``，默认 ``[0, 0, 0, 1]``。
        position (list[float], 可选): 显式 ``[x, y, z]`` 位置；省略时读取 ``head_current_target_pose``。
        wait_for_state (bool, 可选): 是否等待 ``HEAD_TRACKING`` 生效，默认 True。
        require_confirmed (bool, 可选): 模式未确认时是否抛错，默认 False。
        wait_timeout (float, 可选): 模式确认及当前位姿等待超时（秒），默认 5.0。
        settle_time (float, 可选): 下发目标后额外等待（秒），默认 0.0。
    """
    import time
    from geometry_msgs.msg import Pose

    requested_frame = str(params.get("frame_id") or "").strip()
    quat = params.get("orientation_xyzw", (0.0, 0.0, 0.0, 1.0))
    if not isinstance(quat, (list, tuple)) or len(quat) != 4:
        raise ValueError("robot.head_recenter: orientation_xyzw must be [x, y, z, w]")
    qx, qy, qz, qw = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))

    explicit_pos = params.get("position")
    if explicit_pos is not None:
        if not isinstance(explicit_pos, (list, tuple)) or len(explicit_pos) != 3:
            raise ValueError("robot.head_recenter: position must be [x, y, z]")
        px, py, pz = (float(explicit_pos[0]), float(explicit_pos[1]), float(explicit_pos[2]))

    wait_for_state = bool(params.get("wait_for_state", True))
    require_confirmed = bool(params.get("require_confirmed", False))
    wait_timeout = float(params.get("wait_timeout", 5.0))
    if wait_timeout < 0.0:
        raise ValueError("robot.head_recenter: wait_timeout must be >= 0")
    settle_time = float(params.get("settle_time", 0.0))
    if settle_time < 0.0:
        raise ValueError("robot.head_recenter: settle_time must be >= 0")

    iface = ctx.interface
    if not hasattr(iface, "send_mode_command"):
        raise RuntimeError("robot.head_recenter: interface has no send_mode_command")
    if not (hasattr(iface, "send_head_target_stamped") or hasattr(iface, "send_head_target")):
        raise RuntimeError("robot.head_recenter: interface has no send_head_target[_stamped]")

    sim_time = getattr(ctx, "sim_time", None)
    sleep_fn = sim_time.sleep if sim_time else time.sleep
    mode_now_fn = sim_time.now_seconds if sim_time else None
    poll_now_fn = sim_time.now_seconds if sim_time else time.monotonic

    iface.send_mode_command("HEAD_TRACKING")
    log_detail("[Session] robot.head_recenter command='HEAD_TRACKING'")

    if wait_for_state:
        ok = True
        if hasattr(iface, "wait_until_mode_commands_applied"):
            ok = bool(
                iface.wait_until_mode_commands_applied(
                    ["HEAD_TRACKING"],
                    timeout=wait_timeout,
                    time_now_fn=mode_now_fn,
                    sleep_fn=sleep_fn,
                )
            )
        elif hasattr(iface, "wait_until_mode_command_applied"):
            ok = bool(
                iface.wait_until_mode_command_applied(
                    "HEAD_TRACKING",
                    timeout=wait_timeout,
                    time_now_fn=mode_now_fn,
                    sleep_fn=sleep_fn,
                )
            )
        if not ok:
            message = (
                "robot.head_recenter: mode 'HEAD_TRACKING' not confirmed on "
                f"/ocs2_wbc_controller/current_state within {wait_timeout:.1f}s"
            )
            if require_confirmed:
                raise RuntimeError(message)
            log_warn(message)

    reported_frame = ""
    if explicit_pos is None:
        current = None
        t0 = poll_now_fn()
        while True:
            getter = getattr(iface, "get_head_current_target_pose", None)
            current = getter() if callable(getter) else getattr(iface, "head_current_target_pose", None)
            if current is not None:
                break
            if poll_now_fn() - t0 >= wait_timeout:
                break
            sleep_fn(0.05)
        if current is None:
            raise RuntimeError(
                "robot.head_recenter: head pose unavailable (/head_current_target)"
            )
        px = float(current.position.x)
        py = float(current.position.y)
        pz = float(current.position.z)
        reported_frame = str(getattr(iface, "head_current_target_pose_frame_id", "") or "").strip()

    frame = requested_frame or reported_frame or "base_footprint"
    pose = Pose()
    pose.position.x = px
    pose.position.y = py
    pose.position.z = pz
    pose.orientation.x = qx
    pose.orientation.y = qy
    pose.orientation.z = qz
    pose.orientation.w = qw

    if hasattr(iface, "send_head_target_stamped") and frame:
        iface.send_head_target_stamped(frame_id=frame, pose=pose)
    else:
        iface.send_head_target(pose)
    log_detail(
        f"[Session] robot.head_recenter head target "
        f"pos=({px:.3f},{py:.3f},{pz:.3f}) "
        f"quat_xyzw=({qx:.3f},{qy:.3f},{qz:.3f},{qw:.3f}) "
        f"frame={frame}"
    )
    log_sub(f"head_recenter: ({px:.3f}, {py:.3f}, {pz:.3f}) ({frame})")

    if settle_time > 0.0:
        sleep_fn(settle_time)
    return [], _session_meta(ctx)



def skill_fsm_command(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[Any], ExecutionMeta]:
    """切换运控 FSM 状态（``/fsm_command``），无运动阶段、无关节目标。

    **与 ``robot.send_mode_command`` 的区别**：那个改的是「全身模式」
    （``/mode_command``：BASE_LOCK / ARMS_COUPLED / BODY_* …），本技能改的是
    **FSM 状态**（HOME / HOLD / OCS2 / MOVEJ）。两者是不同话题、不同层次。

    典型用途：任务末尾**回 HOME 归位**。对多数数采机器人来说，
    任务起始姿态就是 HOME 位（G1D 已确认），所以「切 HOME」等价于
    「回到可以开始下一轮的状态」，而且只涉及状态机、不涉及任何关节目标
    下发 —— 没有 joint_names 映射、没有到位判定失败的风险。

    为什么不推荐 ``joint.goto_cached_joints``：它要按名字把位置数组映射成
    WBC 消息，依赖 ``config.joint_names``；该配置的默认值是占位符
    （``left_joint1..7``），在未显式配置的机器人上会把目标发到错误关节
    （实测 ``joint arrival timeout, left_err=0.225``）。切 FSM 没有这个问题。

    params:
        state / target (str | int): ``HOME`` / ``HOLD`` / ``OCS2`` / ``MOVEJ``，
            或对应数值（1=HOME, 2=HOLD, 3=OCS2, 4=MOVEJ）。
        then (str | int, 可选): 切完之后再切一个状态（通常 ``HOLD``），
            用于「先回 HOME 再回 HOLD」这种收尾，保证下一轮起始 FSM 一致。
        settle_time (float, 可选): 每次切换后额外等待（秒），默认 0.3。
        require_confirmed (bool, 可选): 切换后未确认则抛错。默认 False（只警告）。
        wait_timeout (float, 可选): 确认超时（秒），默认 8.0。
    """
    import time

    from ros2_robot_interface import FSM_HOLD, FSM_HOME, FSM_MOVEJ, FSM_OCS2  # pyright: ignore

    _MAP = {
        "HOME": FSM_HOME, "HOLD": FSM_HOLD, "OCS2": FSM_OCS2, "MOVEJ": FSM_MOVEJ,
        "1": FSM_HOME, "2": FSM_HOLD, "3": FSM_OCS2, "4": FSM_MOVEJ,
    }

    def _resolve(raw: Any, label: str) -> int:
        key = str(raw).strip().upper()
        if key in _MAP:
            return int(_MAP[key])
        try:
            v = int(key)
            if v in (FSM_HOME, FSM_HOLD, FSM_OCS2, FSM_MOVEJ):
                return v
        except ValueError:
            pass
        raise ValueError(f"robot.fsm_command: bad {label}={raw!r} (want HOME/HOLD/OCS2/MOVEJ)")

    raw_state = params.get("state", params.get("target"))
    if raw_state is None:
        raise ValueError("robot.fsm_command requires params.state (HOME/HOLD/OCS2/MOVEJ)")
    seq = [_resolve(raw_state, "state")]
    raw_then = params.get("then")
    if raw_then is not None:
        seq.append(_resolve(raw_then, "then"))

    raw_settle = params.get("settle_time")
    require = bool(params.get("require_confirmed", False))
    timeout = float(params.get("wait_timeout", 8.0))

    iface = ctx.interface
    if not hasattr(iface, "send_fsm_command"):
        raise RuntimeError("robot.fsm_command: interface has no send_fsm_command")
    sim_time = getattr(ctx, "sim_time", None)
    sleep_fn = sim_time.sleep if sim_time else time.sleep

    name_of = {FSM_HOME: "HOME", FSM_HOLD: "HOLD", FSM_OCS2: "OCS2", FSM_MOVEJ: "MOVEJ"}
    for idx, code in enumerate(seq):
        cname = name_of.get(code, code)
        log_detail(f"[Session] robot.fsm_command → {cname}")
        iface.send_fsm_command(code)
        getter = getattr(iface, "get_fsm_state", None)
        if getter is None:
            fallback_settle = float(raw_settle) if raw_settle is not None else 0.3
            if fallback_settle > 0.0:
                sleep_fn(fallback_settle)
            log_sub(f"fsm: {cname} -> SENT")
            continue
        t0 = time.monotonic()
        ok = False
        while time.monotonic() - t0 < timeout:
            try:
                if int(getter()) == int(code):
                    ok = True
                    break
            except Exception:  # noqa: BLE001
                pass
            sleep_fn(0.05)
        if ok:
            post_settle = float(raw_settle) if raw_settle is not None else 0.08
            if post_settle > 0.0:
                sleep_fn(post_settle)
            log_detail(f"[Session] robot.fsm_command confirmed {cname}")
            log_sub(f"fsm: {cname} -> OK")
        else:
            msg = f"robot.fsm_command: FSM did not reach {cname} within {timeout:.1f}s"
            if require:
                raise RuntimeError(msg)
            log_warn(msg)

        # ---- 关键：HOME 是**异步插值**，FSM 立刻报 HOME 但动作还没做完 ----
        is_home = int(code) == int(FSM_HOME)
        if is_home and idx < len(seq) - 1:
            wait = float(params.get("motion_wait", 6.0))
            if wait > 0:
                log_detail(
                    f"[Session] robot.fsm_command 等 HOME 插值完成 {wait:.1f}s "
                    f"（home_duration 默认 5.0s）"
                )
                sleep_fn(wait)

    return [], _session_meta(ctx)


def skill_set_controller_params(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[Any], ExecutionMeta]:
    """动态设置指定 ROS 2 控制器节点参数（如提升 ``ocs2_wbc_controller`` / 手部控制器速度限值）。

    params:
        node (str, 可选): 目标节点全名，默认 ``ctx.interface.arm_controller``（如 ``/ocs2_wbc_controller``）。
        parameters (dict[str, Any]): 要写入的参数字典。
        require_ok (bool, 可选): 默认 False；为 True 时设置失败抛错。
    """
    raw_params = params.get("parameters")
    if not isinstance(raw_params, Mapping) or not raw_params:
        raise ValueError("robot.set_controller_params requires non-empty mapping params.parameters")
    iface = ctx.interface
    node = str(params.get("node") or getattr(iface, "arm_controller", "") or "").strip()
    if not node:
        raise ValueError("robot.set_controller_params: node is empty and interface.arm_controller unset")
    if not node.startswith("/"):
        node = "/" + node
    setter = getattr(iface, "set_node_parameters", None)
    if not callable(setter):
        raise RuntimeError("robot.set_controller_params: interface has no set_node_parameters()")
    ok = bool(setter(full_node_name=node, parameters=dict(raw_params)))
    if ok:
        log_detail(f"[Session] robot.set_controller_params {node} <- {dict(raw_params)}")
        log_sub(f"params {node}: {len(raw_params)} key(s) -> OK")
    else:
        msg = f"robot.set_controller_params: failed on {node} ({list(raw_params.keys())})"
        if bool(params.get("require_ok", False)):
            raise RuntimeError(msg)
        log_warn(msg)
    return [], _session_meta(ctx)


register_skill("session.scratch_put", skill_scratch_put)
register_skill("session.scratch_clear", skill_scratch_clear)
register_skill("robot.cache_ee_pose", skill_cache_ee_pose)
register_skill("robot.cache_joint_state", skill_cache_joint_state)
register_skill("robot.snapshot_state", skill_robot_snapshot_state)
register_skill("robot.fsm_command", skill_fsm_command)
register_skill("robot.send_mode_command", skill_send_mode_command)
register_skill("robot.head_recenter", skill_head_recenter)
register_skill("robot.set_controller_params", skill_set_controller_params)
