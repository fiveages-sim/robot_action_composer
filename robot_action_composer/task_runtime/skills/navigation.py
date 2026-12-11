"""导航 skill：robot.send_nav_goal / robot.wait_nav_arrived / robot.navigate_to_pose。

这三个 skill 封装 ``ROS2RobotInterface`` 的 Nav2 四件套 API，
并在导航完成后自动刷新 ``ctx.base_world_pos / ctx.base_world_quat``，
确保后续 pick/place 的相对位置计算使用机器人到达新位置后的基座坐标。

顺序模式（当前 runner 支持）::

    task_queue:
      - skill: robot.navigate_to_pose
        params:
          x: 2.0
          y: 1.5
          yaw: 0.0
          frame_id: map
          timeout: 60.0
      - skill: single_arm.pick

并行模式（未来 runner 支持 parallel 语法后）::

    task_queue:
      - parallel:
          - skill: robot.send_nav_goal
            params: {x: 2.0, y: 1.5, yaw: 0.0}
      - skill: robot.wait_nav_arrived
        params: {timeout: 60.0}
      - skill: single_arm.pick
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from typing import Any

from ros2_robot_interface.utils.quat_pose import quat_multiply, quat_conjugate  # pyright: ignore[reportMissingImports]

from robot_action_composer.motion_generation.sequence.cartesian_stages import SendMode  # pyright: ignore[reportMissingImports]

from robot_action_composer.isaac_sim import get_entity_pose_world_service  # pyright: ignore[reportMissingImports]

from robot_action_composer.task_runtime.context import QueueRuntimeContext  # pyright: ignore[reportMissingImports]
from robot_action_composer.task_runtime.object_binding import resolve_object_prim_path  # pyright: ignore[reportMissingImports]
from robot_action_composer.task_runtime.object_resolution_replay import resolve_nav_object_pose_for_task  # pyright: ignore[reportMissingImports]
from robot_action_composer.task_runtime.pallet_grid import (  # pyright: ignore[reportMissingImports]
    cell_containing,
    edge_prim_path,
    pallet_approach_pose,
    pallet_frame_from_edges,
    parse_approach_side,
    parse_layout,
    parse_slot,
)
from robot_action_composer.task_runtime.registry import register_skill  # pyright: ignore[reportMissingImports]
from robot_action_composer.task_runtime.types import ExecutionMeta  # pyright: ignore[reportMissingImports]

_NavContext = QueueRuntimeContext


def _refresh_base_pose(ctx: _NavContext) -> None:
    """导航完成后，从 Isaac Sim 重新获取机器人基座世界坐标。

    更新 ctx.base_world_pos / ctx.base_world_quat，
    后续 pick/place skill 的相对位置计算将使用新坐标。
    """
    base_world_pos, base_world_quat = get_entity_pose_world_service(ctx.base_link_entity_path)
    ctx.base_world_pos = base_world_pos
    ctx.base_world_quat = base_world_quat


def _default_meta(ctx: _NavContext) -> ExecutionMeta:
    return ExecutionMeta(
        send_mode=SendMode.STAMPED if getattr(ctx, "use_stamped", True) else SendMode.UNSTAMPED,
        frame_id=getattr(ctx, "frame_id", "arm_base"),
        warn_prefix="nav",
    )


def _quat_rotate_vector_xyzw(
    q: tuple[float, float, float, float], v: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Rotate 3D vector ``v`` by unit quaternion ``q`` (x, y, z, w)."""
    x, y, z = v
    v_quat = (float(x), float(y), float(z), 0.0)
    t = quat_multiply(q, v_quat)
    out = quat_multiply(t, quat_conjugate(q))
    return (out[0], out[1], out[2])


def _yaw_from_quat_xyzw(q: tuple[float, float, float, float]) -> float:
    x, y, z, w = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _world_xy_yaw_to_base_footprint(
    *,
    target_x: float,
    target_y: float,
    target_yaw: float,
    base_xy: tuple[float, float],
    base_quat_xyzw: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    """World approach pose → pose in current ``base_footprint`` (dx, dy, dyaw).

    Isaac GT ``/odom`` is relative to Play-start; with ``map≈odom`` at identity,
    sending **world** XY as ``frame_id=map`` goals is wrong whenever the robot
    did not start at world origin (e.g. teleported to x=-2). Body-frame goals
    stay correct.
    """
    dx_w = float(target_x) - float(base_xy[0])
    dy_w = float(target_y) - float(base_xy[1])
    base_yaw = _yaw_from_quat_xyzw(base_quat_xyzw)
    c = math.cos(base_yaw)
    s = math.sin(base_yaw)
    dx_b = c * dx_w + s * dy_w
    dy_b = -s * dx_w + c * dy_w
    dyaw = math.atan2(
        math.sin(float(target_yaw) - base_yaw),
        math.cos(float(target_yaw) - base_yaw),
    )
    return dx_b, dy_b, dyaw


def skill_send_nav_goal(
    ctx: _NavContext, params: Mapping[str, Any]
) -> tuple[list[Any], ExecutionMeta]:
    """非阻塞发送导航目标（立即返回，不等待到达）。

    params:
        x (float): 目标 X 坐标（米）。
        y (float): 目标 Y 坐标（米）。
        yaw (float, 可选): 目标朝向（弧度），默认 0.0。
        frame_id (str, 可选): TF 帧，默认 ``"map"``。
    """
    x = float(params["x"])
    y = float(params["y"])
    yaw = float(params.get("yaw", 0.0))
    frame_id = str(params.get("frame_id", "map"))

    ctx.interface.send_nav_goal(x, y, yaw, frame_id=frame_id)
    print(f"[Nav] Goal sent → x={x:.3f} y={y:.3f} yaw={yaw:.3f} (non-blocking)")
    return [], _default_meta(ctx)


def skill_wait_nav_arrived(
    ctx: _NavContext, params: Mapping[str, Any]
) -> tuple[list[Any], ExecutionMeta]:
    """阻塞等待当前导航目标到达，完成后刷新基座世界坐标。

    params:
        timeout (float, 可选): 最大等待时间（秒），默认 60.0。
        poll_period (float, 可选): 轮询间隔（秒），默认 0.1。
    """
    timeout = float(params.get("timeout", 60.0))
    poll_period = float(params.get("poll_period", 0.1))

    sim_time = getattr(ctx, "sim_time", None)
    time_now_fn = sim_time.now_seconds if sim_time is not None else None
    sleep_fn = sim_time.sleep if sim_time is not None else None

    success = ctx.interface.wait_nav_arrived(
        timeout=timeout,
        poll_period=poll_period,
        time_now_fn=time_now_fn,
        sleep_fn=sleep_fn,
    )
    if not success:
        raise RuntimeError(f"Navigation timed out or failed (timeout={timeout:.1f}s)")

    print("[Nav] Arrived — refreshing base world pose")
    _refresh_base_pose(ctx)
    return [], _default_meta(ctx)


def skill_navigate_to_pose(
    ctx: _NavContext, params: Mapping[str, Any]
) -> tuple[list[Any], ExecutionMeta]:
    """发送导航目标并阻塞等待到达，完成后刷新基座世界坐标。

    等价于 robot.send_nav_goal + robot.wait_nav_arrived 的顺序组合，
    适用于不需要并行的场景。

    params:
        x (float): 目标 X 坐标（米）。
        y (float): 目标 Y 坐标（米）。
        yaw (float, 可选): 目标朝向（弧度），默认 0.0。
        frame_id (str, 可选): TF 帧，默认 ``"map"``。
        timeout (float, 可选): 最大等待时间（秒），默认 60.0。
        poll_period (float, 可选): 轮询间隔（秒），默认 0.1。
    """
    x = float(params["x"])
    y = float(params["y"])
    yaw = float(params.get("yaw", 0.0))
    frame_id = str(params.get("frame_id", "map"))
    timeout = float(params.get("timeout", 60.0))
    poll_period = float(params.get("poll_period", 0.1))

    sim_time = getattr(ctx, "sim_time", None)
    time_now_fn = sim_time.now_seconds if sim_time is not None else None
    sleep_fn = sim_time.sleep if sim_time is not None else None

    print(f"[Nav] Navigating to x={x:.3f} y={y:.3f} yaw={yaw:.3f} (timeout={timeout:.0f}s)")
    success = ctx.interface.navigate_to_pose(
        x, y, yaw,
        frame_id=frame_id,
        timeout=timeout,
        poll_period=poll_period,
        time_now_fn=time_now_fn,
        sleep_fn=sleep_fn,
    )
    if not success:
        raise RuntimeError(f"Navigation failed or timed out (x={x:.3f} y={y:.3f})")

    print("[Nav] Arrived — refreshing base world pose")
    _refresh_base_pose(ctx)
    return [], _default_meta(ctx)


def skill_navigate_to_object(
    ctx: _NavContext, params: Mapping[str, Any]
) -> tuple[list[Any], ExecutionMeta]:
    """根据 Isaac Sim 中物体的世界坐标自动计算导航目标，并阻塞等待到达。

    从 ``object_prim_path`` 获取物体世界 (x, y)，叠加 ``approach_offset_x/y``
    后作为 Nav2 目标，适合"先导航到物体附近再抓取"的场景。

    完成后自动刷新 ``ctx.base_world_pos/quat``。

    params:
        object_prim_path (str): Isaac Sim 物体的 Prim 路径（世界坐标查询用）。
            可与 ``object_key`` 二选一；显式 prim 优先。
        object_key (str): 从任务 ``objects`` / ``.meta/objects`` 解析 ``object_prim_path``。
        approach_offset_x (float, 可选): 导航目标相对物体世界 X 的偏移（米），默认 -0.20。
            负值表示机器人在物体 -X 方向（从 X 前方接近）。
        approach_offset_y (float, 可选): 导航目标相对物体世界 Y 的偏移（米），默认 0.0。
        yaw (float, 可选): 机器人到达时的朝向（弧度），默认 0.0。
        frame_id (str, 可选): TF 帧，默认 ``"map"``。
        timeout (float, 可选): 最大等待时间（秒），默认 60.0。
        poll_period (float, 可选): 轮询间隔（秒），默认 0.1。
    """
    object_path = resolve_object_prim_path(
        params,
        objects=getattr(ctx, "objects", None),
        prim_param="object_prim_path",
        key_params="object_key",
        required=True,
        label="nav.navigate_to_object",
    )
    assert object_path  # required=True

    offset_x = float(params.get("approach_offset_x", -0.20))
    offset_y = float(params.get("approach_offset_y", 0.0))
    yaw = float(params.get("yaw", 0.0))
    # Default map: legacy warehouse demos (spawn≈world origin).
    # base_footprint: Isaac GT odom-safe (dex_hand / robot teleported away from origin).
    frame_id = str(params.get("frame_id", "map")).strip() or "map"
    timeout = float(params.get("timeout", 60.0))
    poll_period = float(params.get("poll_period", 0.1))
    lateral_offset_m = float(params.get("lateral_offset_m", 0.0) or 0.0)

    # Object pose is always resolved in world/map (Isaac GT: map≡world).
    obj_pose = resolve_nav_object_pose_for_task(
        ctx,
        object_prim_path=object_path,
        frame_id="map",
    )
    obj_x = float(obj_pose.position.x)
    obj_y = float(obj_pose.position.y)
    obj_z = float(obj_pose.position.z)
    nav_x = obj_x + offset_x
    nav_y = obj_y + offset_y

    return _execute_world_nav(
        ctx,
        nav_x=nav_x,
        nav_y=nav_y,
        yaw=yaw,
        frame_id=frame_id,
        timeout=timeout,
        poll_period=poll_period,
        label="nav.navigate_to_object",
        log_context=(
            f"Object world=({obj_x:.3f}, {obj_y:.3f}, {obj_z:.3f})"
        ),
    )


def skill_navigate_relative(
    ctx: _NavContext, params: Mapping[str, Any]
) -> tuple[list[Any], ExecutionMeta]:
    """按基座当前朝向做水平面内相对位移。

    使用 Isaac 查询的基座世界位姿；以当前前向 ``forward``（body +X 投影到世界 XY）、
    左向 ``left``（``(-forward_y, forward_x)``）构造目标：

    ``goal = pos + dx * forward + dy * left``，``goal_yaw = current_yaw + dyaw``。

    params:
        relative_position (list[float], 必填): 三元相对位移 ``[dx, dy, dyaw]``。
            - ``dx``: 沿当前前向(+) / 后向(-)位移（米）
            - ``dy``: 沿当前左向(+) / 右向(-)位移（米）
            - ``dyaw``: 在当前偏航基础上叠加旋转（弧度）
        frame_id (str, 可选): Nav2 目标帧，默认 ``map``。
        timeout (float, 可选): 默认 ``60.0``。
        poll_period (float, 可选): 默认 ``0.1``。
    """
    rel = params.get("relative_position", None)
    if not isinstance(rel, (list, tuple)) or len(rel) != 3:
        raise ValueError(
            "nav.navigate_relative requires params.relative_position=[dx, dy, dyaw] (len=3)"
        )
    relative_x = float(rel[0])
    relative_y = float(rel[1])
    relative_yaw = float(rel[2])
    frame_id = str(params.get("frame_id", "map"))
    timeout = float(params.get("timeout", 60.0))
    poll_period = float(params.get("poll_period", 0.1))

    base_path = getattr(ctx, "base_link_entity_path", None) or ""
    if not base_path:
        raise ValueError("nav.navigate_relative requires a resolved base_link_entity_path on context")

    (bx, by, _bz), quat = get_entity_pose_world_service(base_path)
    fx, fy, _fz = _quat_rotate_vector_xyzw(quat, (1.0, 0.0, 0.0))
    horiz = math.hypot(fx, fy)
    if horiz < 1e-6:
        fx, fy = 1.0, 0.0
        horiz = 1.0
    fx, fy = fx / horiz, fy / horiz
    lx, ly = -fy, fx
    gx = bx + relative_x * fx + relative_y * lx
    gy = by + relative_x * fy + relative_y * ly
    current_yaw = math.atan2(fy, fx)
    yaw = current_yaw + relative_yaw

    sim_time = getattr(ctx, "sim_time", None)
    time_now_fn = sim_time.now_seconds if sim_time is not None else None
    sleep_fn = sim_time.sleep if sim_time is not None else None

    def _sleep(sec: float) -> None:
        if sleep_fn is not None:
            sleep_fn(sec)
        else:
            time.sleep(sec)

    print(
        f"[Nav] Relative move (dx={relative_x:.3f}, dy={relative_y:.3f}, dyaw={relative_yaw:.3f}) "
        f"from ({bx:.3f},{by:.3f}) → ({gx:.3f},{gy:.3f}) yaw={yaw:.3f}"
    )
    success = False
    for attempt in range(3):
        t0 = time.monotonic()
        success = bool(
            ctx.interface.navigate_to_pose(
                gx,
                gy,
                yaw,
                frame_id=frame_id,
                timeout=timeout,
                poll_period=poll_period,
                time_now_fn=time_now_fn,
                sleep_fn=sleep_fn,
            )
        )
        if success or (time.monotonic() - t0) >= 1.5 or attempt == 2:
            break
        print("[Nav] Goal rejected quickly (Nav2 may still be activating); retrying in 1.5s...")
        _sleep(1.5)
    if not success:
        raise RuntimeError(
            "nav.navigate_relative failed "
            f"(target=({gx:.3f}, {gy:.3f}), relative_x={relative_x}, relative_y={relative_y}, "
            f"relative_yaw={relative_yaw})"
        )
    print("[Nav] Relative move complete — refreshing base world pose")
    _refresh_base_pose(ctx)
    return [], _default_meta(ctx)


_EDGE_QUERY_ROLE = {
    "+x": "nav_edge_pos_x",
    "-x": "nav_edge_neg_x",
    "+y": "nav_edge_pos_y",
    "-y": "nav_edge_neg_y",
}


def skill_navigate_to_pallet(
    ctx: _NavContext, params: Mapping[str, Any]
) -> tuple[list[Any], ExecutionMeta]:
    """停到托盘某一边外，并对准 2×2 / 3×3 网格里的一格。

    托盘根下要有四条边中线（``edge_mid_pos_x`` 等，+X 朝外）。
    格子由这些中线的间距等分：列 0 在 -X 侧，行 0 在 -Y 侧。
    未给 ``slot`` 时，用 ``align_object_key`` 或任务 ``active_object`` 的位置落格。
    朝向默认指向托盘；``yaw`` 可覆盖。

    params:
        object_prim_path / object_key: 托盘根 prim，不要指到边中线本身。
        approach_side: ``+x`` / ``-x`` / ``+y`` / ``-y``。
        approach_distance: 最终停靠时，底盘中心到这一侧边中线的向外距离（米）。
            从托盘边量，不是从托盘中心量。
        align_distance: 可选。先停在更外侧的边距（米，同样从边量），到达后再前进到
            ``approach_distance``。须大于 ``approach_distance``。
        layout: ``2x2`` 或 ``3x3``（也接受 ``2*2``）。
        slot: 可选 ``[col, row]``。给出后不再查询对齐物体。
        align_object_key: 可选。缺省用 ``active_object`` 决定格子。
        yaw: 可选，弧度。缺省为面向托盘。
        lateral_offset_m: 可选，米。沿目标机器人 +Y_base（左正右负）横向平移停靠点。
        frame_id / timeout / poll_period: 与 ``nav.navigate_to_object`` 相同。
    """
    pallet_path = resolve_object_prim_path(
        params,
        objects=getattr(ctx, "objects", None),
        prim_param="object_prim_path",
        key_params="object_key",
        required=True,
        label="nav.navigate_to_pallet",
    )
    assert pallet_path

    if "approach_side" not in params:
        raise ValueError("nav.navigate_to_pallet requires approach_side (+x/-x/+y/-y)")
    if "approach_distance" not in params:
        raise ValueError(
            "nav.navigate_to_pallet requires approach_distance "
            "(meters outward from the chosen edge)"
        )
    if "layout" not in params:
        raise ValueError("nav.navigate_to_pallet requires layout, e.g. 2x2 or 3x3")

    side = parse_approach_side(str(params["approach_side"]))
    distance = float(params["approach_distance"])
    align_distance = (
        float(params["align_distance"]) if "align_distance" in params else None
    )
    if align_distance is not None and align_distance <= distance:
        raise ValueError(
            "nav.navigate_to_pallet align_distance must be farther from the edge "
            f"than approach_distance (align={align_distance:.3f}, "
            f"approach={distance:.3f})"
        )
    layout = parse_layout(str(params["layout"]))
    slot = parse_slot(params.get("slot"))
    frame_id = str(params.get("frame_id", "map")).strip() or "map"
    timeout = float(params.get("timeout", 60.0))
    poll_period = float(params.get("poll_period", 0.1))
    lateral_offset_m = float(params.get("lateral_offset_m", 0.0) or 0.0)

    edge_xy: dict[str, tuple[float, float]] = {}
    for edge_side, role in _EDGE_QUERY_ROLE.items():
        pose = resolve_nav_object_pose_for_task(
            ctx,
            object_prim_path=edge_prim_path(pallet_path, edge_side),
            frame_id="map",
            object_role=role,
        )
        edge_xy[edge_side] = (float(pose.position.x), float(pose.position.y))

    frame = pallet_frame_from_edges(
        edge_xy["+x"],
        edge_xy["-x"],
        edge_xy["+y"],
        edge_xy["-y"],
    )
    if slot is None:
        align_key = str(params.get("align_object_key") or "").strip()
        if not align_key:
            align_key = str(getattr(ctx, "active_object", "") or "").strip()
        if not align_key:
            raise ValueError(
                "nav.navigate_to_pallet requires slot: [col, row] "
                "or align_object_key / active_object to choose the grid cell"
            )
        align_path = resolve_object_prim_path(
            {"object_key": align_key},
            objects=getattr(ctx, "objects", None),
            prim_param="object_prim_path",
            key_params="object_key",
            required=True,
            label="nav.navigate_to_pallet align object",
        )
        assert align_path
        align_pose = resolve_nav_object_pose_for_task(
            ctx,
            object_prim_path=align_path,
            frame_id="map",
            object_role="nav_align_object",
        )
        slot = cell_containing(
            frame,
            layout,
            (float(align_pose.position.x), float(align_pose.position.y)),
        )
        print(
            f"[Nav] Pallet align {align_key} → slot=[{slot[0]}, {slot[1]}] "
            f"of {layout[0]}x{layout[1]}"
        )

    yaw_override = float(params["yaw"]) if "yaw" in params else None
    via_raw = params.get("via_world_waypoints")
    if isinstance(via_raw, (list, tuple)):
        for vi, wp in enumerate(via_raw):
            if not isinstance(wp, (list, tuple)) or len(wp) < 2:
                raise ValueError(
                    f"nav.navigate_to_pallet via_world_waypoints[{vi}] must be [x, y] or [x, y, yaw], got {wp!r}"
                )
            vx, vy = float(wp[0]), float(wp[1])
            vyaw = float(wp[2]) if len(wp) >= 3 else 0.0
            print(
                f"[Nav] Pallet via[{vi}] → ({vx:.3f}, {vy:.3f}) yaw={vyaw:.3f}"
            )
            _execute_world_nav(
                ctx,
                nav_x=vx,
                nav_y=vy,
                yaw=vyaw,
                frame_id=frame_id,
                timeout=timeout,
                poll_period=poll_period,
                label="nav.navigate_to_pallet",
                log_context=f"Pallet via[{vi}]",
            )

    distances = [distance]
    if align_distance is not None:
        distances.insert(0, align_distance)

    result: tuple[list[Any], ExecutionMeta] | None = None
    target_x = 0.0
    target_y = 0.0
    yaw = 0.0
    for index, edge_distance in enumerate(distances):
        approach = pallet_approach_pose(
            frame,
            layout=layout,
            side=side,
            distance_m=edge_distance,
            slot=slot,
        )
        yaw = approach.yaw if yaw_override is None else yaw_override
        target_x = float(approach.x) - math.sin(yaw) * lateral_offset_m
        target_y = float(approach.y) + math.cos(yaw) * lateral_offset_m
        stage = "align" if index < len(distances) - 1 else "approach"
        lateral_note = f" lateral={lateral_offset_m:+.3f}" if abs(lateral_offset_m) > 1e-6 else ""
        print(
            f"[Nav] Pallet {layout[0]}x{layout[1]} slot=[{approach.col}, {approach.row}] "
            f"side={approach.side} stage={stage} edge_distance={edge_distance:.3f}"
            f"{lateral_note} → ({target_x:.3f}, {target_y:.3f}) yaw={yaw:.3f}"
        )
        result = _execute_world_nav(
            ctx,
            nav_x=target_x,
            nav_y=target_y,
            yaw=yaw,
            frame_id=frame_id,
            timeout=timeout,
            poll_period=poll_period,
            label="nav.navigate_to_pallet",
            log_context=(
                f"Pallet side={approach.side} stage={stage} "
                f"slot=[{approach.col}, {approach.row}]"
            ),
        )
    assert result is not None
    fine_align_raw = params.get("fine_align_tol_m")
    if fine_align_raw is not None:
        fine_tol = float(fine_align_raw)
        if fine_tol > 0.0:
            _fine_align_base_cmd_vel(
                ctx,
                target_x=target_x,
                target_y=target_y,
                target_yaw=yaw,
                pos_tol_m=fine_tol,
                yaw_tol_rad=float(params.get("fine_align_yaw_tol_rad", 0.035)),
                timeout_s=float(params.get("fine_align_timeout", 4.0)),
            )
    return result


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _fine_align_base_cmd_vel(
    ctx: _NavContext,
    *,
    target_x: float,
    target_y: float,
    target_yaw: float,
    pos_tol_m: float = 0.025,
    yaw_tol_rad: float = 0.035,
    timeout_s: float = 4.0,
    max_v_xy: float = 0.16,
    max_w_z: float = 0.35,
    max_initial_err_m: float = 0.30,
    settle_timeout_s: float = 1.5,
) -> None:
    """Closed-loop holonomic ``cmd_vel`` micro-trim after Nav2 pallet approach."""
    base_path = getattr(ctx, "base_link_entity_path", None) or ""
    iface = getattr(ctx, "interface", None)
    node = (getattr(iface, "robot_node", None) or getattr(iface, "node", None)) if iface is not None else None
    if not base_path or node is None:
        return

    from geometry_msgs.msg import Twist

    pub = getattr(iface, "_rac_cmd_vel_pub", None)
    if pub is None:
        pub = node.create_publisher(Twist, "cmd_vel", 10)
        setattr(iface, "_rac_cmd_vel_pub", pub)

    sim_time = getattr(ctx, "sim_time", None)
    now_fn = getattr(sim_time, "now_seconds", None)
    sleep_fn = getattr(sim_time, "sleep", None)
    if not callable(now_fn):
        now_fn = time.monotonic
    if not callable(sleep_fn):
        sleep_fn = time.sleep

    def _read_err() -> tuple[float, float, float, float, float, float, float]:
        (bx, by, _bz), quat = get_entity_pose_world_service(base_path)
        cur_yaw = _yaw_from_quat_xyzw(quat)
        ex = float(target_x) - float(bx)
        ey = float(target_y) - float(by)
        eyaw = math.atan2(math.sin(float(target_yaw) - cur_yaw), math.cos(float(target_yaw) - cur_yaw))
        return float(bx), float(by), cur_yaw, ex, ey, math.hypot(ex, ey), eyaw

    bx, by, cur_yaw, ex, ey, dist, eyaw = _read_err()
    if dist <= pos_tol_m and abs(eyaw) <= yaw_tol_rad:
        return
    if dist > max_initial_err_m:
        print(
            f"[Nav] Fine align skipped: initial error {dist:.3f}m > {max_initial_err_m:.3f}m"
        )
        return

    def _publish_twist(vx: float, vy: float, wz: float) -> None:
        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.angular.z = float(wz)
        pub.publish(msg)

    t0 = float(now_fn())
    try:
        while True:
            bx, by, cur_yaw, ex, ey, dist, eyaw = _read_err()
            if dist <= pos_tol_m and abs(eyaw) <= yaw_tol_rad:
                break
            if float(now_fn()) - t0 >= float(timeout_s):
                break
            c, s = math.cos(cur_yaw), math.sin(cur_yaw)
            dx_b = c * ex + s * ey
            dy_b = -s * ex + c * ey
            vx = _clamp(1.5 * dx_b, -max_v_xy, max_v_xy)
            vy = _clamp(1.5 * dy_b, -max_v_xy, max_v_xy)
            if dist > pos_tol_m:
                spd = math.hypot(vx, vy)
                if 1e-6 < spd < 0.035:
                    scale = 0.035 / spd
                    vx *= scale
                    vy *= scale
            else:
                vx, vy = 0.0, 0.0
            wz = 0.0 if abs(eyaw) <= yaw_tol_rad * 0.5 else _clamp(1.8 * eyaw, -max_w_z, max_w_z)
            _publish_twist(vx, vy, wz)
            sleep_fn(0.05)
    finally:
        _publish_twist(0.0, 0.0, 0.0)
        if settle_timeout_s > 0.0:
            t_stop = float(now_fn())
            prev_x, prev_y, prev_yaw, *_ = _read_err()
            settled_ticks = 0
            while True:
                sleep_fn(0.05)
                _publish_twist(0.0, 0.0, 0.0)
                bx, by, cur_yaw, *_ = _read_err()
                step_xy = math.hypot(bx - prev_x, by - prev_y)
                step_yaw = abs(
                    math.atan2(
                        math.sin(cur_yaw - prev_yaw),
                        math.cos(cur_yaw - prev_yaw),
                    )
                )
                prev_x, prev_y, prev_yaw = bx, by, cur_yaw
                settled_ticks = (
                    settled_ticks + 1
                    if (step_xy <= 0.0005 and step_yaw <= 0.001)
                    else 0
                )
                if settled_ticks >= 3 or (
                    float(now_fn()) - t_stop >= float(settle_timeout_s)
                ):
                    break
        _refresh_base_pose(ctx)
        bx, by, _cy, _ex, _ey, dist, eyaw = _read_err()
        print(
            f"[Nav] Fine align complete: err_xy={dist:.3f}m err_yaw={eyaw:.3f}rad "
            f"-> base=({bx:.3f}, {by:.3f})"
        )


def _execute_world_nav(
    ctx: _NavContext,
    *,
    nav_x: float,
    nav_y: float,
    yaw: float,
    frame_id: str,
    timeout: float,
    poll_period: float,
    label: str,
    log_context: str,
) -> tuple[list[Any], ExecutionMeta]:
    """把世界系接近点发给 Nav2，并在到达后刷新基座位姿。

    ``base_footprint`` / ``base_link`` / ``odom_relative`` 会先换成相对当前底盘的位移，
    再叠到 map←base 上，仍以 ``frame_id=map`` 发送。
    """
    goal_x, goal_y, goal_yaw = nav_x, nav_y, yaw
    send_frame = frame_id
    if frame_id in ("base_footprint", "base_link", "odom_relative"):
        base_path = getattr(ctx, "base_link_entity_path", None) or ""
        if not base_path:
            raise ValueError(
                f"{label} odom_relative/base_footprint requires "
                "base_link_entity_path on context"
            )
        (bx, by, _bz), bq = get_entity_pose_world_service(base_path)
        dx_b, dy_b, dyaw_b = _world_xy_yaw_to_base_footprint(
            target_x=nav_x,
            target_y=nav_y,
            target_yaw=yaw,
            base_xy=(bx, by),
            base_quat_xyzw=bq,
        )
        send_frame = "map"
        mx = my = 0.0
        myaw = 0.0
        tf = None
        lookup = getattr(ctx.interface, "lookup_transform", None)
        if callable(lookup):
            tf_deadline = time.monotonic() + 6.0
            while time.monotonic() < tf_deadline and tf is None:
                for base_frame in ("base_footprint", "base_link"):
                    try:
                        tf = lookup("map", base_frame, timeout=1.0)
                    except Exception:
                        tf = None
                    if tf is not None:
                        break
                if tf is None:
                    sim = getattr(ctx, "sim_time", None)
                    if sim is not None and hasattr(sim, "sleep"):
                        sim.sleep(0.25)
                    else:
                        time.sleep(0.25)
        if tf is not None:
            t = tf.transform.translation
            r = tf.transform.rotation
            mx, my = float(t.x), float(t.y)
            myaw = _yaw_from_quat_xyzw((float(r.x), float(r.y), float(r.z), float(r.w)))
            c, s = math.cos(myaw), math.sin(myaw)
            goal_x = mx + c * dx_b - s * dy_b
            goal_y = my + s * dx_b + c * dy_b
            goal_yaw = math.atan2(
                math.sin(myaw + dyaw_b), math.cos(myaw + dyaw_b)
            )
        else:
            goal_x, goal_y, goal_yaw = dx_b, dy_b, dyaw_b
            print(
                "[Nav] WARN: map←base TF unavailable; "
                "using body delta as map goal (ok if odom still at Play origin)"
            )
        print(
            f"[Nav] {log_context} approach_world=({nav_x:.3f}, {nav_y:.3f}) | "
            f"base_world=({bx:.3f}, {by:.3f}) body=({dx_b:.3f},{dy_b:.3f},{dyaw_b:.3f}) | "
            f"map_base=({mx:.3f},{my:.3f},{myaw:.3f}) → map goal "
            f"({goal_x:.3f}, {goal_y:.3f}) yaw={goal_yaw:.3f}"
        )
    else:
        print(
            f"[Nav] {log_context} → nav target: ({goal_x:.3f}, {goal_y:.3f}) "
            f"yaw={goal_yaw:.3f} frame={send_frame}"
        )

    sim_time = getattr(ctx, "sim_time", None)
    time_now_fn = sim_time.now_seconds if sim_time is not None else None
    sleep_fn = sim_time.sleep if sim_time is not None else None

    def _sleep(sec: float) -> None:
        if sleep_fn is not None:
            sleep_fn(sec)
        else:
            time.sleep(sec)

    success = False
    for attempt in range(3):
        t0 = time.monotonic()
        success = bool(
            ctx.interface.navigate_to_pose(
                goal_x, goal_y, goal_yaw,
                frame_id=send_frame,
                timeout=timeout,
                poll_period=poll_period,
                time_now_fn=time_now_fn,
                sleep_fn=sleep_fn,
            )
        )
        if success or (time.monotonic() - t0) >= 1.5 or attempt == 2:
            break
        print("[Nav] Goal rejected quickly (Nav2 may still be activating); retrying in 1.5s...")
        _sleep(1.5)
    if not success:
        raise RuntimeError(
            f"{label} failed "
            f"(frame={send_frame} goal=({goal_x:.3f}, {goal_y:.3f}) "
            f"approach_world=({nav_x:.3f}, {nav_y:.3f}))"
        )

    print("[Nav] Arrived at approach position — refreshing base world pose")
    _refresh_base_pose(ctx)
    return [], _default_meta(ctx)


def _register_navigation_skills() -> None:
    register_skill("nav.send_nav_goal", skill_send_nav_goal)
    register_skill("nav.wait_nav_arrived", skill_wait_nav_arrived)
    register_skill("nav.navigate_to_pose", skill_navigate_to_pose)
    register_skill("nav.navigate_to_object", skill_navigate_to_object)
    register_skill("nav.navigate_to_pallet", skill_navigate_to_pallet)
    register_skill("nav.navigate_relative", skill_navigate_relative)


_register_navigation_skills()
