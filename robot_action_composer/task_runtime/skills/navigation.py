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
from collections.abc import Callable, Mapping
from typing import Any

from ros2_robot_interface.utils.quat_pose import quat_multiply, quat_conjugate  # pyright: ignore[reportMissingImports]

from robot_action_composer.motion_generation.sequence.cartesian_stages import SendMode  # pyright: ignore[reportMissingImports]

from robot_action_composer.isaac_sim import get_entity_pose_world_service  # pyright: ignore[reportMissingImports]

from robot_action_composer.task_runtime.context import QueueRuntimeContext  # pyright: ignore[reportMissingImports]
from robot_action_composer.task_runtime.log_utils import log_detail, log_sub, log_warn  # pyright: ignore[reportMissingImports]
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
    """导航完成后，从 Isaac Sim 重新获取机器人基座世界坐标（``world`` 帧下保持零位）。

    更新 ctx.base_world_pos / ctx.base_world_quat，
    后续 pick/place skill 的相对位置计算将使用新坐标。
    """
    if str(getattr(ctx, "frame_id", "") or "").strip().lower() == "world":
        return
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
    log_sub(f"nav goal -> ({x:.3f}, {y:.3f}) yaw={yaw:.2f} (non-blocking)")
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

    log_sub("nav wait -> OK")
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

    mode = str(params.get("mode", "nav2") or "nav2").strip().lower()
    via_poses: list[tuple[float, float, float]] = []
    via_blend_radii: list[float | None] = []
    via_world_raw = params.get("via_world_waypoints")
    if isinstance(via_world_raw, (list, tuple)):
        for vi, wp in enumerate(via_world_raw):
            if not isinstance(wp, (list, tuple)) or len(wp) < 2:
                raise ValueError(
                    f"nav.navigate_to_pose via_world_waypoints[{vi}] must be [x, y] or [x, y, yaw(, blend_radius)], got {wp!r}"
                )
            via_poses.append((float(wp[0]), float(wp[1]), float(wp[2]) if len(wp) >= 3 else yaw))
            via_blend_radii.append(float(wp[3]) if len(wp) >= 4 and wp[3] is not None else None)

    if mode == "direct":
        return _servo_waypoints_direct(
            ctx,
            [*via_poses, (x, y, yaw)],
            params=params,
            timeout=timeout,
            label="nav.navigate_to_pose",
            log_context=f"Pose ({x:.3f}, {y:.3f})",
            waypoint_blend_radii=[*via_blend_radii, None],
        )

    if via_poses:
        via_mode = str(params.get("via_mode", "through") or "through").strip().lower()
        if via_mode not in ("waypoints", "through", "through_poses"):
            raise ValueError(
                f"nav.navigate_to_pose via_mode must be 'waypoints', 'through', or 'through_poses', got {via_mode!r}"
            )
        combined = [*via_poses, (x, y, yaw)]
        if via_mode in ("through", "through_poses"):
            return _execute_world_nav_through_poses(
                ctx,
                waypoints_world=combined,
                frame_id=frame_id,
                timeout=timeout,
                poll_period=poll_period,
                label="nav.navigate_to_pose",
                log_context=f"Pose ({x:.3f}, {y:.3f})",
            )
        last_res: tuple[list[Any], ExecutionMeta] | None = None
        for idx, (wx, wy, wyaw) in enumerate(combined):
            last_res = _execute_world_nav(
                ctx,
                nav_x=wx,
                nav_y=wy,
                yaw=wyaw,
                frame_id=frame_id,
                timeout=timeout,
                poll_period=poll_period,
                label="nav.navigate_to_pose",
                log_context=f"Pose[{idx}] ({wx:.3f}, {wy:.3f})",
            )
        assert last_res is not None
        return last_res

    sim_time = getattr(ctx, "sim_time", None)
    time_now_fn = sim_time.now_seconds if sim_time is not None else None
    sleep_fn = sim_time.sleep if sim_time is not None else None

    _ensure_nav_action_server_ready(ctx.interface)
    log_detail(f"[Nav] Navigating to x={x:.3f} y={y:.3f} yaw={yaw:.3f} (timeout={timeout:.0f}s)")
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

    log_sub(f"nav -> ({x:.3f}, {y:.3f}) yaw={yaw:.2f} OK")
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
        approach_offset_x (float, 可选): 导航目标相对物体 X 的偏移（米），默认 -0.20。
            ``offset_frame="world"``（默认）下按世界系叠加；``offset_frame="object"`` 下按物体当前朝向旋转。
        approach_offset_y (float, 可选): 导航目标相对物体 Y 的偏移（米），默认 0.0。
        yaw (float, 可选): 机器人到达时的朝向（弧度），默认 0.0。
            ``offset_frame="object"`` 下解释为相对物体当前偏航角的增量。
        offset_frame (str, 可选): ``"world"``（默认）或 ``"object"``。
        direct_approach_max_dist_m (float, 可选): 无途径点且当前底盘到目标点距离不超过该值
            （且航向差不超过 ``direct_approach_max_yaw_rad``，默认 35°）时，直接用闭环 ``cmd_vel``
            全向伺服平滑平移到位，跳过 Nav2 全局规划。默认 0.0（禁用）。
        reference_object_prim_path / reference_object_key (str, 可选): 移动参考系（如流水线承载车
            ``conveyor_carriage``）。设置后自动启用 ``track_moving_target``：闭环伺服每步实时计算
            目标物体与机器人底盘相对该参考系的位置，并在参考系内判稳，消除流水线运动导致的到达偏差。
        track_moving_target (bool, 可选): 直接闭环伺服期间每步重新读取目标物体实时位姿（默认 False；
            配置 ``reference_object_*`` 时自动为 True）。
        via_offsets (list, 可选): 途径点列表（相对物体坐标 ``[dx, dy]`` 或 ``[dx, dy, yaw]``，
            遵循 ``offset_frame``；缺省 ``yaw`` 沿用终点朝向）。
        via_world_waypoints (list, 可选): 途径点列表（世界坐标 ``[x, y]`` 或 ``[x, y, yaw]``，
            缺省 ``yaw`` 沿用终点朝向）；在 ``via_offsets`` 之后追加。
        via_mode (str, 可选): 有途径点时的执行模式：
            - ``"waypoints"``（默认）：逐个经过每个途径点并等待位置与朝向收敛（适合先原地转向再直行）。
            - ``"through"`` / ``"through_poses"``：一次发送给 Nav2 ``NavigateThroughPoses`` 连续通过。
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
    offset_frame = str(params.get("offset_frame", "world") or "world").strip().lower()
    if offset_frame not in ("world", "object", "reference"):
        raise ValueError(
            "nav.navigate_to_object offset_frame must be 'world', 'object', or 'reference', "
            f"got {offset_frame!r}"
        )
    ref_path = resolve_object_prim_path(
        params,
        objects=getattr(ctx, "objects", None),
        prim_param="reference_object_prim_path",
        key_params="reference_object_key",
        required=False,
        label="nav.navigate_to_object",
    )
    if offset_frame == "reference" and not ref_path:
        raise ValueError(
            "nav.navigate_to_object offset_frame='reference' requires "
            "reference_object_prim_path or reference_object_key"
        )
    track_moving_target = bool(params.get("track_moving_target", False)) or bool(ref_path)
    # Default map: legacy warehouse demos (spawn≈world origin).
    # base_footprint: Isaac GT odom-safe (dex_hand / robot teleported away from origin).
    frame_id = str(params.get("frame_id", "map")).strip() or "map"
    timeout = float(params.get("timeout", 60.0))
    poll_period = float(params.get("poll_period", 0.1))
    via_mode = str(params.get("via_mode", "waypoints") or "waypoints").strip().lower()
    if via_mode not in ("waypoints", "through", "through_poses"):
        raise ValueError(
            f"nav.navigate_to_object via_mode must be 'waypoints', 'through', or 'through_poses', got {via_mode!r}"
        )

    # Object pose is always resolved in world/map (Isaac GT: map≡world).
    obj_pose = resolve_nav_object_pose_for_task(
        ctx,
        object_prim_path=object_path,
        frame_id="map",
    )
    obj_x = float(obj_pose.position.x)
    obj_y = float(obj_pose.position.y)
    obj_z = float(obj_pose.position.z)

    obj_yaw = 0.0
    cos_obj, sin_obj = 1.0, 0.0
    ref_yaw0 = 0.0
    if ref_path:
        (_rx0, _ry0, _rz0), rq0 = get_entity_pose_world_service(ref_path)
        ref_yaw0 = _yaw_from_quat_xyzw(rq0)

    def _target_from_obj_and_ref(
        ox: float,
        oy: float,
        oq: tuple[float, float, float, float] | None,
        ryaw: float,
    ) -> tuple[float, float, float, float]:
        oyaw = _yaw_from_quat_xyzw(oq) if oq is not None else 0.0
        if offset_frame == "object":
            co, so = math.cos(oyaw), math.sin(oyaw)
            tx = ox + co * offset_x - so * offset_y
            ty = oy + so * offset_x + co * offset_y
            tyaw = math.atan2(math.sin(oyaw + yaw), math.cos(oyaw + yaw))
        elif offset_frame == "reference":
            cr, sr = math.cos(ryaw), math.sin(ryaw)
            tx = ox + cr * offset_x - sr * offset_y
            ty = oy + sr * offset_x + cr * offset_y
            tyaw = math.atan2(math.sin(ryaw + yaw), math.cos(ryaw + yaw))
        else:
            tx = ox + offset_x
            ty = oy + offset_y
            tyaw = yaw
        return tx, ty, tyaw, oyaw

    ori = getattr(obj_pose, "orientation", None)
    if offset_frame == "object" and ori is None:
        raise ValueError(
            f"nav.navigate_to_object offset_frame='object' requires orientation on resolved pose for {object_path!r}"
        )
    obj_q0 = (
        (float(ori.x), float(ori.y), float(ori.z), float(ori.w))
        if ori is not None
        else None
    )
    nav_x, nav_y, target_yaw, obj_yaw = _target_from_obj_and_ref(obj_x, obj_y, obj_q0, ref_yaw0)
    cos_obj = math.cos(obj_yaw)
    sin_obj = math.sin(obj_yaw)

    via_poses: list[tuple[float, float, float]] = []
    via_blend_radii: list[float | None] = []
    via_offsets_raw = params.get("via_offsets")
    if via_offsets_raw is not None:
        if not isinstance(via_offsets_raw, (list, tuple)):
            raise ValueError(
                f"nav.navigate_to_object via_offsets must be a list of [dx, dy(, yaw, blend_radius)], got {via_offsets_raw!r}"
            )
        for vi, wp in enumerate(via_offsets_raw):
            if not isinstance(wp, (list, tuple)) or len(wp) < 2:
                raise ValueError(
                    f"nav.navigate_to_object via_offsets[{vi}] must be [dx, dy] or [dx, dy, yaw(, blend_radius)], got {wp!r}"
                )
            dx, dy = float(wp[0]), float(wp[1])
            if offset_frame == "object":
                vx = obj_x + cos_obj * dx - sin_obj * dy
                vy = obj_y + sin_obj * dx + cos_obj * dy
                vyaw = (
                    math.atan2(math.sin(obj_yaw + float(wp[2])), math.cos(obj_yaw + float(wp[2])))
                    if len(wp) >= 3
                    else target_yaw
                )
            else:
                vx = obj_x + dx
                vy = obj_y + dy
                vyaw = float(wp[2]) if len(wp) >= 3 else target_yaw
            via_poses.append((vx, vy, vyaw))
            via_blend_radii.append(float(wp[3]) if len(wp) >= 4 and wp[3] is not None else None)

    via_world_raw = params.get("via_world_waypoints")
    if via_world_raw is not None:
        if not isinstance(via_world_raw, (list, tuple)):
            raise ValueError(
                f"nav.navigate_to_object via_world_waypoints must be a list of [x, y(, yaw, blend_radius)], got {via_world_raw!r}"
            )
        for vi, wp in enumerate(via_world_raw):
            if not isinstance(wp, (list, tuple)) or len(wp) < 2:
                raise ValueError(
                    f"nav.navigate_to_object via_world_waypoints[{vi}] must be [x, y] or [x, y, yaw(, blend_radius)], got {wp!r}"
                )
            vx = float(wp[0])
            vy = float(wp[1])
            vyaw = float(wp[2]) if len(wp) >= 3 else target_yaw
            via_poses.append((vx, vy, vyaw))
            via_blend_radii.append(float(wp[3]) if len(wp) >= 4 and wp[3] is not None else None)

    log_context = f"Object world=({obj_x:.3f}, {obj_y:.3f}, {obj_z:.3f})"
    if offset_frame == "object":
        log_context += f" yaw={math.degrees(obj_yaw):+.1f}deg"

    mode = str(params.get("mode", "nav2") or "nav2").strip().lower()
    if mode == "direct":
        return _servo_waypoints_direct(
            ctx,
            [*via_poses, (nav_x, nav_y, target_yaw)],
            params=params,
            timeout=timeout,
            label="nav.navigate_to_object",
            log_context=log_context,
            waypoint_blend_radii=[*via_blend_radii, None],
        )

    if not via_poses:
        direct_max_dist = float(params.get("direct_approach_max_dist_m", 0.0) or 0.0)
        direct_max_yaw = float(
            params.get("direct_approach_max_yaw_rad", math.radians(35.0))
        )
        if direct_max_dist > 0.0:
            base_path = getattr(ctx, "base_link_entity_path", None) or ""
            if base_path:
                (bx, by, _bz), bq = get_entity_pose_world_service(base_path)
                cur_yaw = _yaw_from_quat_xyzw(bq)
                dist_err = math.hypot(nav_x - float(bx), nav_y - float(by))
                yaw_err = abs(
                    math.atan2(math.sin(target_yaw - cur_yaw), math.cos(target_yaw - cur_yaw))
                )
                if dist_err <= direct_max_dist and yaw_err <= direct_max_yaw:
                    live_target_fn = None
                    live_ref_fn = None
                    if track_moving_target:
                        def _read_live_target() -> tuple[float, float, float]:
                            (lox, loy, _loz), loq = get_entity_pose_world_service(object_path)
                            lryaw = 0.0
                            if ref_path:
                                (_lrx, _lry, _lrz), lrq = get_entity_pose_world_service(ref_path)
                                lryaw = _yaw_from_quat_xyzw(lrq)
                            tx, ty, tyaw, _ = _target_from_obj_and_ref(
                                float(lox), float(loy), loq, lryaw
                            )
                            return tx, ty, tyaw

                        def _read_live_ref() -> tuple[float, float, float]:
                            ref_prim = ref_path or object_path
                            (lrx, lry, _lrz), lrq = get_entity_pose_world_service(ref_prim)
                            return float(lrx), float(lry), _yaw_from_quat_xyzw(lrq)

                        live_target_fn = _read_live_target
                        live_ref_fn = _read_live_ref

                    track_note = (
                        f" [tracking rel {ref_path.rsplit('/', 1)[-1]}]"
                        if ref_path
                        else (" [tracking moving target]" if track_moving_target else "")
                    )
                    log_detail(
                        f"[Nav] {log_context} direct approach{track_note} ({dist_err:.3f}m, "
                        f"dyaw={math.degrees(yaw_err):.1f}deg) → ({nav_x:.3f}, {nav_y:.3f}) "
                        f"yaw={target_yaw:.3f}"
                    )
                    servo_ok = _servo_base_to_world_pose(
                        ctx,
                        target_x=nav_x,
                        target_y=nav_y,
                        target_yaw=target_yaw,
                        pos_tol_m=float(params.get("direct_approach_pos_tol_m", 0.025)),
                        yaw_tol_rad=float(params.get("direct_approach_yaw_tol_rad", 0.035)),
                        timeout_s=float(params.get("direct_approach_timeout", 8.0)),
                        max_v_xy=float(params.get("direct_approach_max_v_xy", 0.35)),
                        max_w_z=float(params.get("direct_approach_max_w_z", 0.55)),
                        max_initial_err_m=direct_max_dist + 0.05,
                        linear_gain=float(params.get("direct_approach_linear_gain", 1.5)),
                        settle_timeout_s=float(params.get("direct_approach_settle_timeout_s", 0.8)),
                        live_target_fn=live_target_fn,
                        live_ref_fn=live_ref_fn,
                        log_label="Direct object approach",
                        sub_prefix=f"nav {log_context} (direct{track_note})",
                    )
                    if servo_ok:
                        return [], _default_meta(ctx)
        return _execute_world_nav(
            ctx,
            nav_x=nav_x,
            nav_y=nav_y,
            yaw=target_yaw,
            frame_id=frame_id,
            timeout=timeout,
            poll_period=poll_period,
            label="nav.navigate_to_object",
            log_context=log_context,
        )

    combined = [*via_poses, (nav_x, nav_y, target_yaw)]
    if via_mode in ("through", "through_poses"):
        return _execute_world_nav_through_poses(
            ctx,
            waypoints_world=combined,
            frame_id=frame_id,
            timeout=timeout,
            poll_period=poll_period,
            label="nav.navigate_to_object",
            log_context=log_context,
        )

    last_res: tuple[list[Any], ExecutionMeta] | None = None
    for idx, (wx, wy, wyaw) in enumerate(combined):
        stage_ctx = f"{log_context} via[{idx}]" if idx < len(combined) - 1 else log_context
        last_res = _execute_world_nav(
            ctx,
            nav_x=wx,
            nav_y=wy,
            yaw=wyaw,
            frame_id=frame_id,
            timeout=timeout,
            poll_period=poll_period,
            label="nav.navigate_to_object",
            log_context=stage_ctx,
        )
    assert last_res is not None
    return last_res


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

    if mode_res := _try_direct_relative_move(
        ctx,
        params=params,
        relative_x=relative_x,
        relative_y=relative_y,
        relative_yaw=relative_yaw,
        gx=gx,
        gy=gy,
        yaw=yaw,
        timeout=timeout,
    ):
        return mode_res
    if params.get('allow_nav2_fallback', True) is False and str(params.get('mode')).strip().lower() == 'direct':
        raise RuntimeError(f'Direct relative motion failed at target ({gx:.3f}, {gy:.3f}), Nav2 fallback disabled')

    log_detail(
        f"[Nav] Relative move (dx={relative_x:.3f}, dy={relative_y:.3f}, dyaw={relative_yaw:.3f}) "
        f"from ({bx:.3f},{by:.3f}) → ({gx:.3f},{gy:.3f}) yaw={yaw:.3f}"
    )
    _ensure_nav_action_server_ready(ctx.interface)
    success = _run_with_quick_reject_retry(
        lambda: bool(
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
        ),
        warn_msg="[Nav] Goal rejected quickly (Nav2 may still be activating); retrying every 0.25s...",
        sleep_fn=sleep_fn,
    )
    if not success:
        raise RuntimeError(
            "nav.navigate_relative failed "
            f"(target=({gx:.3f}, {gy:.3f}), relative_x={relative_x}, relative_y={relative_y}, "
            f"relative_yaw={relative_yaw})"
        )
    log_sub(f"nav rel: dx={relative_x:+.3f} dy={relative_y:+.3f} -> ({gx:.3f}, {gy:.3f})")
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
        log_detail(
            f"[Nav] Pallet align {align_key} → slot=[{slot[0]}, {slot[1]}] "
            f"of {layout[0]}x{layout[1]}"
        )

    yaw_override = float(params["yaw"]) if "yaw" in params else None
    approach_yaw_offset = float(params.get("approach_yaw_offset", 0.0) or 0.0)
    via_poses: list[tuple[float, float, float]] = []
    via_blend_radii: list[float | None] = []
    via_raw = params.get("via_world_waypoints")
    if isinstance(via_raw, (list, tuple)):
        for vi, wp in enumerate(via_raw):
            if not isinstance(wp, (list, tuple)) or len(wp) < 2:
                raise ValueError(
                    f"nav.navigate_to_pallet via_world_waypoints[{vi}] must be [x, y] or [x, y, yaw(, blend_radius)], got {wp!r}"
                )
            vx, vy = float(wp[0]), float(wp[1])
            vyaw = float(wp[2]) if len(wp) >= 3 else 0.0
            via_poses.append((vx, vy, vyaw))
            via_blend_radii.append(float(wp[3]) if len(wp) >= 4 and wp[3] is not None else None)

    distances = [distance]
    if align_distance is not None:
        distances.insert(0, align_distance)

    pallet_targets: list[tuple[str, float, float, float, float]] = []
    for index, edge_distance in enumerate(distances):
        approach = pallet_approach_pose(
            frame,
            layout=layout,
            side=side,
            distance_m=edge_distance,
            slot=slot,
        )
        facing_yaw = approach.yaw if yaw_override is None else yaw_override
        raw_stage_yaw = facing_yaw + approach_yaw_offset
        stage_yaw = math.atan2(math.sin(raw_stage_yaw), math.cos(raw_stage_yaw))
        # Lateral offset is always along the torso's left (+Y in facing_yaw), so rear-facing
        # waist-turn approaches (approach_yaw_offset=pi) still shift toward the outer arm side.
        tx = float(approach.x) - math.sin(facing_yaw) * lateral_offset_m
        ty = float(approach.y) + math.cos(facing_yaw) * lateral_offset_m
        stage = "align" if index < len(distances) - 1 else "approach"
        pallet_targets.append((stage, edge_distance, tx, ty, stage_yaw))

    mode = str(params.get("mode", "nav2") or "nav2").strip().lower()
    if mode == "direct":
        align_blend_cap_raw = params.get("align_blend_radius_m")
        align_blend_cap = (
            float(align_blend_cap_raw)
            if align_blend_cap_raw is not None
            else (0.20 if len(pallet_targets) >= 2 else None)
        )
        target_blend_radii = [
            align_blend_cap if st == "align" else None for (st, _ed, _tx, _ty, _syaw) in pallet_targets
        ]
        direct_wps = [*via_poses, *((tx, ty, syaw) for (_st, _ed, tx, ty, syaw) in pallet_targets)]
        return _servo_waypoints_direct(
            ctx,
            direct_wps,
            params=params,
            timeout=timeout,
            label="nav.navigate_to_pallet",
            log_context=f"Pallet side={side} slot=[{slot[0]}, {slot[1]}]",
            waypoint_blend_radii=[*via_blend_radii, *target_blend_radii],
        )

    result: tuple[list[Any], ExecutionMeta] | None = None
    start_idx = 0
    if via_poses and pallet_targets:
        first_stage, first_dist, first_x, first_y, first_yaw = pallet_targets[0]
        combined = [*via_poses, (first_x, first_y, first_yaw)]
        log_detail(
            f"[Nav] Pallet through {len(via_poses)} via waypoint(s) -> {first_stage} "
            f"({first_x:.3f}, {first_y:.3f}) yaw={first_yaw:.3f} (edge_dist={first_dist:.3f})"
        )
        result = _execute_world_nav_through_poses(
            ctx,
            waypoints_world=combined,
            frame_id=frame_id,
            timeout=timeout,
            poll_period=poll_period,
            label="nav.navigate_to_pallet",
            log_context=(
                f"Pallet side={side} stage=via+{first_stage} "
                f"slot=[{slot[0]}, {slot[1]}]"
            ),
        )
        start_idx = 1

    direct_approach_max_dist = float(params.get("direct_approach_max_dist_m", 0.0) or 0.0)
    direct_approach_max_yaw = float(
        params.get("direct_approach_max_yaw_rad", math.radians(35.0))
    )
    fine_align_raw = params.get("fine_align_tol_m")
    fine_tol = float(fine_align_raw) if fine_align_raw is not None else 0.0

    target_x = pallet_targets[-1][2]
    target_y = pallet_targets[-1][3]
    yaw = pallet_targets[-1][4]
    did_direct_approach = False

    for stage, edge_distance, tx, ty, stage_yaw in pallet_targets[start_idx:]:
        lateral_note = f" lateral={lateral_offset_m:+.3f}" if abs(lateral_offset_m) > 1e-6 else ""
        log_context = f"Pallet side={side} stage={stage} slot=[{slot[0]}, {slot[1]}]"
        if stage == "approach" and direct_approach_max_dist > 0.0:
            base_path = getattr(ctx, "base_link_entity_path", None) or ""
            if base_path:
                (bx, by, _bz), bq = get_entity_pose_world_service(base_path)
                cur_yaw = _yaw_from_quat_xyzw(bq)
                dist_err = math.hypot(tx - float(bx), ty - float(by))
                yaw_err = abs(
                    math.atan2(math.sin(stage_yaw - cur_yaw), math.cos(stage_yaw - cur_yaw))
                )
                if dist_err <= direct_approach_max_dist and yaw_err <= direct_approach_max_yaw:
                    log_detail(
                        f"[Nav] Pallet {layout[0]}x{layout[1]} slot=[{slot[0]}, {slot[1]}] "
                        f"side={side} stage={stage} (direct {dist_err:.3f}m, "
                        f"dyaw={math.degrees(yaw_err):.1f}deg) → ({tx:.3f}, {ty:.3f})"
                    )
                    servo_ok = _servo_base_to_world_pose(
                        ctx,
                        target_x=tx,
                        target_y=ty,
                        target_yaw=stage_yaw,
                        pos_tol_m=fine_tol if fine_tol > 0.0 else 0.025,
                        yaw_tol_rad=float(params.get("fine_align_yaw_tol_rad", 0.035)),
                        timeout_s=float(params.get("direct_approach_timeout", 8.0)),
                        max_v_xy=float(params.get("direct_approach_max_v_xy", 0.35)),
                        max_w_z=float(params.get("direct_approach_max_w_z", 0.55)),
                        max_initial_err_m=direct_approach_max_dist + 0.05,
                        log_label="Direct approach",
                        sub_prefix=f"nav {log_context} (direct)",
                    )
                    if servo_ok:
                        did_direct_approach = True
                        result = ([], _default_meta(ctx))
                        continue
        log_detail(
            f"[Nav] Pallet {layout[0]}x{layout[1]} slot=[{slot[0]}, {slot[1]}] "
            f"side={side} stage={stage} edge_distance={edge_distance:.3f}"
            f"{lateral_note} → ({tx:.3f}, {ty:.3f}) yaw={stage_yaw:.3f}"
        )
        result = _execute_world_nav(
            ctx,
            nav_x=tx,
            nav_y=ty,
            yaw=stage_yaw,
            frame_id=frame_id,
            timeout=timeout,
            poll_period=poll_period,
            label="nav.navigate_to_pallet",
            log_context=log_context,
        )
    assert result is not None
    if fine_tol > 0.0 and not did_direct_approach:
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


def _slew_toward(current: float, target: float, max_delta: float) -> float:
    if max_delta <= 0.0:
        return float(target)
    err = float(target) - float(current)
    if abs(err) <= max_delta:
        return float(target)
    return float(current) + math.copysign(max_delta, err)


def _select_cmd_vel_publisher(iface: Any, node: Any):
    """Prefer ``cmd_vel_nav`` (through velocity_smoother/collision_monitor) when subscribed."""
    count_fn = getattr(node, "count_subscribers", None)
    use_nav_topic = False
    if callable(count_fn):
        try:
            use_nav_topic = bool(
                int(count_fn("cmd_vel_nav") or 0) > 0
                or int(count_fn("/cmd_vel_nav") or 0) > 0
            )
        except Exception:
            use_nav_topic = False
    from geometry_msgs.msg import Twist

    if use_nav_topic:
        pub = getattr(iface, "_rac_cmd_vel_nav_pub", None)
        if pub is None:
            pub = node.create_publisher(Twist, "cmd_vel_nav", 10)
            setattr(iface, "_rac_cmd_vel_nav_pub", pub)
        return pub
    pub = getattr(iface, "_rac_cmd_vel_pub", None)
    if pub is None:
        pub = node.create_publisher(Twist, "cmd_vel", 10)
        setattr(iface, "_rac_cmd_vel_pub", pub)
    return pub


def _try_direct_relative_move(
    ctx: _NavContext,
    *,
    params: Mapping[str, Any],
    relative_x: float,
    relative_y: float,
    relative_yaw: float,
    gx: float,
    gy: float,
    yaw: float,
    timeout: float,
) -> tuple[list[Any], ExecutionMeta] | None:
    mode = str(params.get("mode", "nav2")).strip().lower() or "nav2"
    if mode != "direct":
        return None
    direct_max_dist = float(params.get("direct_max_dist_m", 1.0))
    direct_max_yaw = float(params.get("direct_max_yaw_rad", math.radians(45.0)))
    if math.hypot(relative_x, relative_y) > direct_max_dist or abs(relative_yaw) > direct_max_yaw:
        return None
    ok = _servo_base_to_world_pose(
        ctx,
        target_x=gx,
        target_y=gy,
        target_yaw=yaw,
        pos_tol_m=float(params.get("pos_tol_m", 0.04)),
        yaw_tol_rad=float(params.get("yaw_tol_rad", 0.06)),
        timeout_s=float(params.get("direct_timeout", min(timeout, 10.0))),
        max_v_xy=float(params.get("max_v_xy", 0.42)),
        max_w_z=float(params.get("max_w_z", 0.60)),
        max_initial_err_m=direct_max_dist + 0.10,
        log_label="Direct relative move",
        sub_prefix=f"nav rel (direct): dx={relative_x:+.3f} dy={relative_y:+.3f}",
    )
    if not ok:
        return None
    return [], _default_meta(ctx)


def _servo_base_to_world_pose(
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
    settle_timeout_s: float = 0.8,
    linear_gain: float = 1.5,
    angular_gain: float = 1.8,
    min_creep_v: float = 0.035,
    max_accel_xy: float = 1.6,
    max_accel_w: float = 2.2,
    live_target_fn: Callable[[], tuple[float, float, float]] | None = None,
    live_ref_fn: Callable[[], tuple[float, float, float]] | None = None,
    log_label: str = "Fine align",
    sub_prefix: str = "nav pallet: fine align",
) -> bool:
    """Closed-loop holonomic ``cmd_vel`` servo to a nearby world or moving-reference pose."""
    base_path = getattr(ctx, "base_link_entity_path", None) or ""
    iface = getattr(ctx, "interface", None)
    node = (getattr(iface, "robot_node", None) or getattr(iface, "node", None)) if iface is not None else None
    if not base_path or node is None:
        return False

    from geometry_msgs.msg import Twist

    pub = _select_cmd_vel_publisher(iface, node)

    sim_time = getattr(ctx, "sim_time", None)
    now_fn = getattr(sim_time, "now_seconds", None)
    sleep_fn = getattr(sim_time, "sleep", None)
    if not callable(now_fn):
        now_fn = time.monotonic
    if not callable(sleep_fn):
        sleep_fn = time.sleep

    def _to_ref_xy_yaw(
        x: float, y: float, yaw_val: float, ref_pose: tuple[float, float, float] | None
    ) -> tuple[float, float, float]:
        if ref_pose is None:
            return x, y, yaw_val
        rx, ry, ryaw = ref_pose
        cr, sr = math.cos(ryaw), math.sin(ryaw)
        dx, dy = x - rx, y - ry
        return (
            cr * dx + sr * dy,
            -sr * dx + cr * dy,
            math.atan2(math.sin(yaw_val - ryaw), math.cos(yaw_val - ryaw)),
        )

    def _read_err() -> tuple[float, float, float, float, float, float, float, tuple[float, float, float] | None]:
        (bx, by, _bz), quat = get_entity_pose_world_service(base_path)
        cur_yaw = _yaw_from_quat_xyzw(quat)
        if live_target_fn is not None:
            tx, ty, tyaw = live_target_fn()
        else:
            tx, ty, tyaw = float(target_x), float(target_y), float(target_yaw)
        ref_pose = live_ref_fn() if live_ref_fn is not None else None
        if ref_pose is not None:
            # Compute target & base both in the moving reference frame (e.g. conveyor_carriage),
            # then rotate reference-frame error back to world XY for the base-frame velocity loop.
            bx_r, by_r, _ = _to_ref_xy_yaw(float(bx), float(by), cur_yaw, ref_pose)
            tx_r, ty_r, _ = _to_ref_xy_yaw(float(tx), float(ty), float(tyaw), ref_pose)
            ex_r, ey_r = tx_r - bx_r, ty_r - by_r
            cr, sr = math.cos(ref_pose[2]), math.sin(ref_pose[2])
            ex = cr * ex_r - sr * ey_r
            ey = sr * ex_r + cr * ey_r
        else:
            ex = float(tx) - float(bx)
            ey = float(ty) - float(by)
        eyaw = math.atan2(math.sin(float(tyaw) - cur_yaw), math.cos(float(tyaw) - cur_yaw))
        return float(bx), float(by), cur_yaw, ex, ey, math.hypot(ex, ey), eyaw, ref_pose

    bx, by, cur_yaw, ex, ey, dist, eyaw, _ref0 = _read_err()
    if dist <= pos_tol_m and abs(eyaw) <= yaw_tol_rad:
        _refresh_base_pose(ctx)
        return True
    if dist > max_initial_err_m:
        log_warn(
            f"[Nav] {log_label} skipped: initial error {dist:.3f}m > {max_initial_err_m:.3f}m"
        )
        return False

    def _publish_twist(vx: float, vy: float, wz: float) -> None:
        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.angular.z = float(wz)
        pub.publish(msg)

    t0 = float(now_fn())
    dt_step = 0.05
    prev_vx, prev_vy, prev_wz = 0.0, 0.0, 0.0
    try:
        while True:
            fleet = getattr(ctx, "fleet", None)
            if fleet is not None and getattr(fleet, "is_aborted", False):
                raise RuntimeError(f"Fleet aborted during {log_label}: {getattr(fleet, 'abort_reason', '')}")
            bx, by, cur_yaw, ex, ey, dist, eyaw, _ref_now = _read_err()
            if (
                dist <= pos_tol_m
                and abs(eyaw) <= yaw_tol_rad
                and math.hypot(prev_vx, prev_vy) <= 0.12
            ):
                break
            if float(now_fn()) - t0 >= float(timeout_s):
                break
            c, s = math.cos(cur_yaw), math.sin(cur_yaw)
            dx_b = c * ex + s * ey
            dy_b = -s * ex + c * ey
            vx_des = float(linear_gain) * dx_b
            vy_des = float(linear_gain) * dy_b
            spd_des = math.hypot(vx_des, vy_des)
            if spd_des > max_v_xy and spd_des > 1e-6:
                scale = max_v_xy / spd_des
                vx_des *= scale
                vy_des *= scale
            if dist > pos_tol_m:
                if 1e-6 < spd_des < min_creep_v:
                    scale = min_creep_v / spd_des
                    vx_des *= scale
                    vy_des *= scale
            else:
                vx_des, vy_des = 0.0, 0.0
            wz_des = (
                0.0
                if abs(eyaw) <= yaw_tol_rad * 0.5
                else _clamp(float(angular_gain) * eyaw, -max_w_z, max_w_z)
            )
            vx = _slew_toward(prev_vx, vx_des, max_accel_xy * dt_step)
            vy = _slew_toward(prev_vy, vy_des, max_accel_xy * dt_step)
            wz = _slew_toward(prev_wz, wz_des, max_accel_w * dt_step)
            prev_vx, prev_vy, prev_wz = vx, vy, wz
            _publish_twist(vx, vy, wz)
            sleep_fn(dt_step)
    finally:
        _publish_twist(0.0, 0.0, 0.0)
        if settle_timeout_s > 0.0:
            t_stop = float(now_fn())
            bx0, by0, cy0, *_rest0, ref_p0 = _read_err()
            prev_x, prev_y, prev_yaw = _to_ref_xy_yaw(bx0, by0, cy0, ref_p0)
            settled_ticks = 0
            while True:
                sleep_fn(dt_step)
                _publish_twist(0.0, 0.0, 0.0)
                bx, by, cur_yaw, *_rest, ref_p = _read_err()
                cur_x, cur_y, cur_y_ref = _to_ref_xy_yaw(bx, by, cur_yaw, ref_p)
                step_xy = math.hypot(cur_x - prev_x, cur_y - prev_y)
                step_yaw = abs(
                    math.atan2(
                        math.sin(cur_y_ref - prev_yaw),
                        math.cos(cur_y_ref - prev_yaw),
                    )
                )
                prev_x, prev_y, prev_yaw = cur_x, cur_y, cur_y_ref
                settled_ticks = (
                    settled_ticks + 1
                    if (step_xy <= 0.002 and step_yaw <= 0.003)
                    else 0
                )
                if settled_ticks >= 2 or (
                    float(now_fn()) - t_stop >= float(settle_timeout_s)
                ):
                    break
        _refresh_base_pose(ctx)
        bx, by, cy_end, _ex, _ey, dist, eyaw, ref_end = _read_err()
        ref_note = ""
        if ref_end is not None:
            bx_r, by_r, _ = _to_ref_xy_yaw(bx, by, cy_end, ref_end)
            ref_note = f" rel_ref=({bx_r:.3f}, {by_r:.3f})"
        log_detail(
            f"[Nav] {log_label} complete: err_xy={dist:.3f}m err_yaw={eyaw:.3f}rad "
            f"-> base=({bx:.3f}, {by:.3f}){ref_note}"
        )
        log_sub(f"{sub_prefix} -> ({bx:.3f}, {by:.3f}){ref_note} err={dist * 1000.0:.0f}mm")
    return True


def _servo_waypoints_continuous(
    ctx: _NavContext,
    waypoints_world: list[tuple[float, float, float]],
    *,
    max_v_xy: float,
    max_w_z: float,
    max_accel_xy: float,
    max_accel_w: float,
    linear_gain: float,
    angular_gain: float,
    final_pos_tol: float,
    final_yaw_tol: float,
    via_blend_radius: float,
    via_yaw_tol: float,
    final_approach_max_v_xy: float | None,
    final_settle: float,
    timeout_s: float,
    label: str,
    log_context: str,
    waypoint_blend_radii: list[float | None] | None = None,
) -> bool:
    """Traverse multi-waypoint world path continuously without braking to zero at intermediate corners."""
    base_path = getattr(ctx, "base_link_entity_path", None) or ""
    iface = getattr(ctx, "interface", None)
    node = (getattr(iface, "robot_node", None) or getattr(iface, "node", None)) if iface is not None else None
    if not base_path or node is None or not waypoints_world:
        return False

    from geometry_msgs.msg import Twist

    pub = _select_cmd_vel_publisher(iface, node)
    sim_time = getattr(ctx, "sim_time", None)
    now_fn = getattr(sim_time, "now_seconds", None)
    sleep_fn = getattr(sim_time, "sleep", None)
    if not callable(now_fn):
        now_fn = time.monotonic
    if not callable(sleep_fn):
        sleep_fn = time.sleep

    def _publish_twist(vx: float, vy: float, wz: float) -> None:
        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.angular.z = float(wz)
        pub.publish(msg)

    n_wps = len(waypoints_world)
    idx = 0
    t0 = float(now_fn())
    dt_step = 0.05
    min_creep_v = 0.035
    prev_vx, prev_vy, prev_wz = 0.0, 0.0, 0.0
    reached_final = False
    try:
        while True:
            fleet = getattr(ctx, "fleet", None)
            if fleet is not None and getattr(fleet, "is_aborted", False):
                raise RuntimeError(f"Fleet aborted during {label}: {getattr(fleet, 'abort_reason', '')}")
            (bx, by, _bz), quat = get_entity_pose_world_service(base_path)
            bx_f, by_f = float(bx), float(by)
            cur_yaw = _yaw_from_quat_xyzw(quat)

            # Advance through intermediate waypoints seamlessly when within blend radius.
            while idx < n_wps - 1:
                wx, wy, wyaw = waypoints_world[idx]
                dist_wp = math.hypot(wx - bx_f, wy - by_f)
                next_x, next_y, next_yaw = waypoints_world[idx + 1]
                # If this waypoint aligns collinearly into the final approach slot (same yaw),
                # ensure heading is reasonably aligned before entering the final slot corridor.
                same_yaw_final = (idx == n_wps - 2) and (
                    abs(math.atan2(math.sin(next_yaw - wyaw), math.cos(next_yaw - wyaw))) < 0.25
                )
                eyaw_wp = abs(math.atan2(math.sin(wyaw - cur_yaw), math.cos(wyaw - cur_yaw)))
                yaw_ready = (not same_yaw_final) or (eyaw_wp <= max(via_yaw_tol, 0.22))
                wp_blend_override = (
                    waypoint_blend_radii[idx]
                    if (waypoint_blend_radii is not None and idx < len(waypoint_blend_radii))
                    else None
                )
                eff_blend = (
                    float(wp_blend_override)
                    if (wp_blend_override is not None and float(wp_blend_override) > 0.0)
                    else via_blend_radius
                )
                if dist_wp <= eff_blend and yaw_ready:
                    idx += 1
                    log_detail(
                        f"[Nav] {label} blend -> wp[{idx + 1}/{n_wps}] "
                        f"({next_x:.3f}, {next_y:.3f}, yaw={next_yaw:.2f})"
                    )
                else:
                    break

            is_last = idx == (n_wps - 1)
            tx, ty, tyaw = waypoints_world[idx]
            ex = tx - bx_f
            ey = ty - by_f
            dist = math.hypot(ex, ey)
            eyaw = math.atan2(math.sin(tyaw - cur_yaw), math.cos(tyaw - cur_yaw))

            if is_last and dist <= final_pos_tol and abs(eyaw) <= final_yaw_tol and math.hypot(prev_vx, prev_vy) <= 0.12:
                reached_final = True
                break
            if float(now_fn()) - t0 >= float(timeout_s):
                break

            c, s = math.cos(cur_yaw), math.sin(cur_yaw)
            dx_b = c * ex + s * ey
            dy_b = -s * ex + c * ey

            if is_last:
                # Smoothly cap final approach speed when entering close to the pallet slot.
                seg_max_v = (
                    min(max_v_xy, float(final_approach_max_v_xy))
                    if (final_approach_max_v_xy is not None and final_approach_max_v_xy > 0.0 and dist < 0.55)
                    else max_v_xy
                )
                vx_des = linear_gain * dx_b
                vy_des = linear_gain * dy_b
                spd_des = math.hypot(vx_des, vy_des)
                if spd_des > seg_max_v and spd_des > 1e-6:
                    scale = seg_max_v / spd_des
                    vx_des *= scale
                    vy_des *= scale
                if dist > final_pos_tol:
                    if 1e-6 < spd_des < min_creep_v:
                        scale = min_creep_v / spd_des
                        vx_des *= scale
                        vy_des *= scale
                else:
                    vx_des, vy_des = 0.0, 0.0
            else:
                # Intermediate leg: keep cruising speed without braking to zero; only modulate gently
                # near sharp corners so carried loads stay steady. If holding near an align waypoint
                # waiting for yaw alignment before final slot entry, use proportional hold instead of
                # full-speed bang-bang.
                seg_max_v = max_v_xy
                next_x, next_y, _ny = waypoints_world[idx + 1]
                nx, ny = next_x - tx, next_y - ty
                n_len = math.hypot(nx, ny)
                if dist < 0.55 and dist > 1e-4 and n_len > 1e-4:
                    cos_turn = max(-1.0, min(1.0, (ex * nx + ey * ny) / (dist * n_len)))
                    corner_factor = 0.45 + 0.55 * max(0.0, cos_turn)
                    seg_max_v = max(0.14, max_v_xy * corner_factor)
                cur_blend_override = (
                    waypoint_blend_radii[idx]
                    if (waypoint_blend_radii is not None and idx < len(waypoint_blend_radii))
                    else None
                )
                cur_eff_blend = (
                    float(cur_blend_override)
                    if (cur_blend_override is not None and float(cur_blend_override) > 0.0)
                    else via_blend_radius
                )
                if dist <= cur_eff_blend:
                    if dist > final_pos_tol:
                        vx_des = linear_gain * dx_b
                        vy_des = linear_gain * dy_b
                        spd_des = math.hypot(vx_des, vy_des)
                        if spd_des > seg_max_v and spd_des > 1e-6:
                            scale = seg_max_v / spd_des
                            vx_des *= scale
                            vy_des *= scale
                    else:
                        vx_des, vy_des = 0.0, 0.0
                elif dist > 1e-4:
                    vx_des = seg_max_v * (dx_b / dist)
                    vy_des = seg_max_v * (dy_b / dist)
                else:
                    vx_des, vy_des = 0.0, 0.0

            wz_des = (
                0.0
                if (is_last and abs(eyaw) <= final_yaw_tol * 0.5)
                else _clamp(angular_gain * eyaw, -max_w_z, max_w_z)
            )
            vx = _slew_toward(prev_vx, vx_des, max_accel_xy * dt_step)
            vy = _slew_toward(prev_vy, vy_des, max_accel_xy * dt_step)
            wz = _slew_toward(prev_wz, wz_des, max_accel_w * dt_step)
            prev_vx, prev_vy, prev_wz = vx, vy, wz
            _publish_twist(vx, vy, wz)
            sleep_fn(dt_step)
    finally:
        _publish_twist(0.0, 0.0, 0.0)
        if final_settle > 0.0:
            t_stop = float(now_fn())
            (bx0, by0, _bz0), q0 = get_entity_pose_world_service(base_path)
            prev_x, prev_y, prev_yaw = float(bx0), float(by0), _yaw_from_quat_xyzw(q0)
            settled_ticks = 0
            while True:
                sleep_fn(dt_step)
                _publish_twist(0.0, 0.0, 0.0)
                (bx1, by1, _bz1), q1 = get_entity_pose_world_service(base_path)
                cur_x, cur_y, cur_y1 = float(bx1), float(by1), _yaw_from_quat_xyzw(q1)
                step_xy = math.hypot(cur_x - prev_x, cur_y - prev_y)
                step_yaw = abs(math.atan2(math.sin(cur_y1 - prev_yaw), math.cos(cur_y1 - prev_yaw)))
                prev_x, prev_y, prev_yaw = cur_x, cur_y, cur_y1
                settled_ticks = settled_ticks + 1 if (step_xy <= 0.002 and step_yaw <= 0.003) else 0
                if settled_ticks >= 2 or (float(now_fn()) - t_stop >= float(final_settle)):
                    break
        _refresh_base_pose(ctx)
        (bxe, bye, _bze), qe = get_entity_pose_world_service(base_path)
        fx, fy, fyaw = waypoints_world[-1]
        rem_d = math.hypot(fx - float(bxe), fy - float(bye))
        rem_yaw = math.atan2(
            math.sin(fyaw - _yaw_from_quat_xyzw(qe)),
            math.cos(fyaw - _yaw_from_quat_xyzw(qe)),
        )
        log_detail(
            f"[Nav] {label} continuous ({n_wps} wps) complete: err_xy={rem_d:.3f}m "
            f"err_yaw={rem_yaw:.3f}rad -> base=({float(bxe):.3f}, {float(bye):.3f})"
        )
        log_sub(
            f"nav {log_context} (direct-cont {n_wps} wps) -> ({float(bxe):.3f}, {float(bye):.3f}) "
            f"err={rem_d * 1000.0:.0f}mm"
        )
    return reached_final


def _servo_waypoints_direct(
    ctx: _NavContext,
    waypoints_world: list[tuple[float, float, float]],
    *,
    params: Mapping[str, Any],
    timeout: float,
    label: str,
    log_context: str,
    waypoint_blend_radii: list[float | None] | None = None,
) -> tuple[list[Any], ExecutionMeta]:
    """Traverse one or more world ``(x, y, yaw)`` waypoints using closed-loop ``cmd_vel``."""
    if not waypoints_world:
        return [], _default_meta(ctx)
    max_v_xy = float(params.get("max_v_xy", params.get("direct_approach_max_v_xy", 0.45)))
    max_w_z = float(params.get("max_w_z", params.get("direct_approach_max_w_z", 0.70)))
    max_accel_xy = float(params.get("max_accel_xy", 0.90))
    max_accel_w = float(params.get("max_accel_w", 1.50))
    linear_gain = float(params.get("linear_gain", params.get("direct_approach_linear_gain", 1.5)))
    angular_gain = float(params.get("angular_gain", 1.8))
    final_pos_tol = float(params.get("pos_tol_m", params.get("fine_align_tol_m", 0.025)))
    final_yaw_tol = float(params.get("yaw_tol_rad", params.get("fine_align_yaw_tol_rad", 0.035)))
    via_pos_tol = float(params.get("via_pos_tol_m", max(0.06, final_pos_tol * 2.0)))
    via_yaw_tol = float(params.get("via_yaw_tol_rad", max(0.12, final_yaw_tol * 2.5)))
    final_settle = float(params.get("direct_settle_timeout_s", 0.30))
    per_wp_timeout = float(params.get("direct_timeout", timeout))

    n_wps = len(waypoints_world)
    use_continuous = bool(params.get("continuous_blend", True)) and n_wps >= 2
    if use_continuous:
        via_blend_radius = float(params.get("via_blend_radius_m", max(0.24, via_pos_tol)))
        raw_final_v = params.get("direct_approach_max_v_xy")
        final_v_cap = float(raw_final_v) if raw_final_v is not None else None
        ok = _servo_waypoints_continuous(
            ctx,
            waypoints_world,
            max_v_xy=max_v_xy,
            max_w_z=max_w_z,
            max_accel_xy=max_accel_xy,
            max_accel_w=max_accel_w,
            linear_gain=linear_gain,
            angular_gain=angular_gain,
            final_pos_tol=final_pos_tol,
            final_yaw_tol=final_yaw_tol,
            via_blend_radius=via_blend_radius,
            via_yaw_tol=via_yaw_tol,
            final_approach_max_v_xy=final_v_cap,
            final_settle=final_settle,
            timeout_s=float(params.get("direct_timeout", timeout)),
            label=label,
            log_context=log_context,
            waypoint_blend_radii=waypoint_blend_radii,
        )
        if not ok:
            fx, fy, fyaw = waypoints_world[-1]
            raise RuntimeError(
                f"{label} mode=direct (continuous) failed to reach final waypoint ({fx:.3f}, {fy:.3f}, yaw={fyaw:.3f})"
            )
        cur_pos = getattr(ctx, "base_world_pos", None)
        if cur_pos is not None and len(cur_pos) >= 2:
            fx, fy, _fyaw = waypoints_world[-1]
            rem_err = math.hypot(float(cur_pos[0]) - fx, float(cur_pos[1]) - fy)
            max_allow = max(0.25, final_pos_tol * 4.0)
            if rem_err > max_allow:
                raise RuntimeError(
                    f"{label} mode=direct stalled at final waypoint: "
                    f"pos=({float(cur_pos[0]):.3f}, {float(cur_pos[1]):.3f}) target=({fx:.3f}, {fy:.3f}) "
                    f"err={rem_err:.3f}m > {max_allow:.3f}m"
                )
        return [], _default_meta(ctx)

    for idx, (wx, wy, wyaw) in enumerate(waypoints_world):
        is_last = idx == (n_wps - 1)
        stage_lbl = f"{log_context} via[{idx}]" if not is_last else log_context
        ok = _servo_base_to_world_pose(
            ctx,
            target_x=wx,
            target_y=wy,
            target_yaw=wyaw,
            pos_tol_m=final_pos_tol if is_last else via_pos_tol,
            yaw_tol_rad=final_yaw_tol if is_last else via_yaw_tol,
            timeout_s=per_wp_timeout,
            max_v_xy=max_v_xy,
            max_w_z=max_w_z,
            max_accel_xy=max_accel_xy,
            max_accel_w=max_accel_w,
            max_initial_err_m=50.0,
            settle_timeout_s=final_settle if is_last else 0.0,
            linear_gain=linear_gain,
            angular_gain=angular_gain,
            log_label=f"{label} direct[{idx + 1}/{n_wps}]",
            sub_prefix=f"nav {stage_lbl} (direct)",
        )
        if not ok:
            raise RuntimeError(
                f"{label} mode=direct failed at waypoint {idx + 1}/{n_wps} ({wx:.3f}, {wy:.3f}, yaw={wyaw:.3f})"
            )
        cur_pos = getattr(ctx, "base_world_pos", None)
        if cur_pos is not None and len(cur_pos) >= 2:
            rem_err = math.hypot(float(cur_pos[0]) - wx, float(cur_pos[1]) - wy)
            max_allow = max(0.25, (final_pos_tol if is_last else via_pos_tol) * 4.0)
            if rem_err > max_allow:
                raise RuntimeError(
                    f"{label} mode=direct stalled at waypoint {idx + 1}/{n_wps}: "
                    f"pos=({float(cur_pos[0]):.3f}, {float(cur_pos[1]):.3f}) target=({wx:.3f}, {wy:.3f}) "
                    f"err={rem_err:.3f}m > {max_allow:.3f}m"
                )
    return [], _default_meta(ctx)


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
    settle_timeout_s: float = 0.8,
) -> None:
    """Closed-loop holonomic ``cmd_vel`` micro-trim after Nav2 pallet approach."""
    _servo_base_to_world_pose(
        ctx,
        target_x=target_x,
        target_y=target_y,
        target_yaw=target_yaw,
        pos_tol_m=pos_tol_m,
        yaw_tol_rad=yaw_tol_rad,
        timeout_s=timeout_s,
        max_v_xy=max_v_xy,
        max_w_z=max_w_z,
        max_initial_err_m=max_initial_err_m,
        settle_timeout_s=settle_timeout_s,
        log_label="Fine align",
        sub_prefix="nav pallet: fine align",
    )


def _resolve_map_goal_poses(
    ctx: _NavContext,
    *,
    waypoints_world: list[tuple[float, float, float]],
    frame_id: str,
    label: str,
    log_context: str,
) -> tuple[str, list[tuple[float, float, float]]]:
    """Convert world-frame approach poses into Nav2 goal poses (usually ``map``)."""
    if frame_id not in ("base_footprint", "base_link", "odom_relative"):
        out = [(float(x), float(y), float(yw)) for x, y, yw in waypoints_world]
        last = out[-1]
        log_detail(
            f"[Nav] {log_context} → nav target: ({last[0]:.3f}, {last[1]:.3f}) "
            f"yaw={last[2]:.3f} frame={frame_id}"
        )
        return frame_id, out

    base_path = getattr(ctx, "base_link_entity_path", None) or ""
    if not base_path:
        raise ValueError(
            f"{label} odom_relative/base_footprint requires base_link_entity_path on context"
        )
    (bx, by, _bz), bq = get_entity_pose_world_service(base_path)

    mx = my = myaw = 0.0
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
    else:
        log_warn(
            "[Nav] map←base TF unavailable; "
            "using body delta as map goal (ok if odom still at Play origin)"
        )

    c, s = math.cos(myaw), math.sin(myaw)
    out: list[tuple[float, float, float]] = []
    for nav_x, nav_y, yaw in waypoints_world:
        dx_b, dy_b, dyaw_b = _world_xy_yaw_to_base_footprint(
            target_x=nav_x,
            target_y=nav_y,
            target_yaw=yaw,
            base_xy=(bx, by),
            base_quat_xyzw=bq,
        )
        if tf is not None:
            gx = mx + c * dx_b - s * dy_b
            gy = my + s * dx_b + c * dy_b
            gyaw = math.atan2(math.sin(myaw + dyaw_b), math.cos(myaw + dyaw_b))
        else:
            gx, gy, gyaw = dx_b, dy_b, dyaw_b
        out.append((gx, gy, gyaw))

    last_w = waypoints_world[-1]
    last_g = out[-1]
    log_detail(
        f"[Nav] {log_context} ({len(out)} pose(s)) approach_world=({last_w[0]:.3f}, {last_w[1]:.3f}) | "
        f"base_world=({bx:.3f}, {by:.3f}) map_base=({mx:.3f},{my:.3f},{myaw:.3f}) → "
        f"map goal ({last_g[0]:.3f}, {last_g[1]:.3f}) yaw={last_g[2]:.3f}"
    )
    return "map", out


def _execute_world_nav_through_poses(
    ctx: _NavContext,
    *,
    waypoints_world: list[tuple[float, float, float]],
    frame_id: str,
    timeout: float,
    poll_period: float,
    label: str,
    log_context: str,
) -> tuple[list[Any], ExecutionMeta]:
    """Execute multi-waypoint transit smoothly via Nav2 ``NavigateThroughPoses``."""
    if not waypoints_world:
        raise ValueError(f"{label} requires at least one waypoint")
    if len(waypoints_world) == 1:
        x, y, yaw = waypoints_world[0]
        return _execute_world_nav(
            ctx,
            nav_x=x,
            nav_y=y,
            yaw=yaw,
            frame_id=frame_id,
            timeout=timeout,
            poll_period=poll_period,
            label=label,
            log_context=log_context,
        )

    iface = getattr(ctx, "interface", None)
    node = (getattr(iface, "robot_node", None) or getattr(iface, "node", None)) if iface is not None else None
    client = None
    nav_through_cls = None
    goal_status_cls = None
    pose_stamped_cls = None
    time_msg_cls = None
    if node is not None:
        try:
            from action_msgs.msg import GoalStatus as _GoalStatus
            from builtin_interfaces.msg import Time as _TimeMsg
            from geometry_msgs.msg import PoseStamped as _PoseStamped
            from nav2_msgs.action import NavigateThroughPoses as _NavigateThroughPoses
            from rclpy.action import ActionClient as _ActionClient

            nav_through_cls = _NavigateThroughPoses
            goal_status_cls = _GoalStatus
            pose_stamped_cls = _PoseStamped
            time_msg_cls = _TimeMsg
            client = getattr(iface, "_rac_nav_through_poses_client", None)
            if client is None:
                client = _ActionClient(node, _NavigateThroughPoses, "navigate_through_poses")
                setattr(iface, "_rac_nav_through_poses_client", client)
            if not client.wait_for_server(timeout_sec=5.0):
                client = None
        except Exception:
            client = None

    if client is None or nav_through_cls is None:
        log_detail(f"[Nav] {log_context}: navigate_through_poses unavailable; falling back to sequential waypoints")
        last_res: tuple[list[Any], ExecutionMeta] | None = None
        for idx, (wx, wy, wyaw) in enumerate(waypoints_world):
            last_res = _execute_world_nav(
                ctx,
                nav_x=wx,
                nav_y=wy,
                yaw=wyaw,
                frame_id=frame_id,
                timeout=timeout,
                poll_period=poll_period,
                label=label,
                log_context=f"{log_context}[{idx}]",
            )
        assert last_res is not None
        return last_res

    send_frame, map_goals = _resolve_map_goal_poses(
        ctx,
        waypoints_world=waypoints_world,
        frame_id=frame_id,
        label=label,
        log_context=log_context,
    )
    assert pose_stamped_cls is not None and time_msg_cls is not None and goal_status_cls is not None

    poses = []
    for gx, gy, gyaw in map_goals:
        ps = pose_stamped_cls()
        ps.header.frame_id = send_frame
        ps.header.stamp = time_msg_cls(sec=0, nanosec=0)
        ps.pose.position.x = float(gx)
        ps.pose.position.y = float(gy)
        ps.pose.position.z = 0.0
        half = float(gyaw) * 0.5
        ps.pose.orientation.z = math.sin(half)
        ps.pose.orientation.w = math.cos(half)
        poses.append(ps)

    sim_time = getattr(ctx, "sim_time", None)
    now_fn = getattr(sim_time, "now_seconds", None) or time.monotonic
    sleep_fn = getattr(sim_time, "sleep", None) or time.sleep

    def _run_once() -> bool:
        nav_goal = nav_through_cls.Goal()
        nav_goal.poses = poses
        goal_future = client.send_goal_async(nav_goal)
        goal_handle = None
        result_future = None
        start = float(now_fn())
        while (float(now_fn()) - start) <= float(timeout):
            if goal_handle is None and goal_future.done():
                goal_handle = goal_future.result()
                if goal_handle is None or not goal_handle.accepted:
                    return False
                result_future = goal_handle.get_result_async()
            if result_future is not None and result_future.done():
                res = result_future.result()
                return bool(res is not None and res.status == goal_status_cls.STATUS_SUCCEEDED)
            sleep_fn(max(0.0, float(poll_period)))
        return False

    _ensure_nav_action_server_ready(ctx.interface)
    success = _run_with_quick_reject_retry(
        _run_once,
        warn_msg="[Nav] NavigateThroughPoses rejected quickly; retrying every 0.25s...",
        sleep_fn=sleep_fn,
    )

    if not success:
        last_w = waypoints_world[-1]
        last_g = map_goals[-1]
        raise RuntimeError(
            f"{label} NavigateThroughPoses failed "
            f"(frame={send_frame} goal=({last_g[0]:.3f}, {last_g[1]:.3f}) "
            f"approach_world=({last_w[0]:.3f}, {last_w[1]:.3f}))"
        )

    last_w = waypoints_world[-1]
    log_detail("[Nav] Arrived at through-poses approach position — refreshing base world pose")
    log_sub(
        f"nav {log_context} ({len(waypoints_world)} poses): -> ({last_w[0]:.3f}, {last_w[1]:.3f}) yaw={last_w[2]:.2f}"
    )
    _refresh_base_pose(ctx)
    return [], _default_meta(ctx)


_NAV_QUICK_REJECT_MAX_ATTEMPTS = 60
_NAV_QUICK_REJECT_MAX_ELAPSED_S = 3.5
_NAV_QUICK_REJECT_RETRY_SLEEP_S = 0.25


def _run_with_quick_reject_retry(
    call_fn: Callable[[], bool],
    *,
    warn_msg: str,
    sleep_fn: Callable[[float], None] | None,
) -> bool:
    """Retry quickly when Nav2 rejects a goal immediately while still activating."""
    success = False
    for attempt in range(_NAV_QUICK_REJECT_MAX_ATTEMPTS):
        t0 = time.monotonic()
        success = bool(call_fn())
        if (
            success
            or (time.monotonic() - t0) >= _NAV_QUICK_REJECT_MAX_ELAPSED_S
            or attempt == _NAV_QUICK_REJECT_MAX_ATTEMPTS - 1
        ):
            break
        if attempt == 0:
            log_warn(warn_msg)
        if sleep_fn is not None:
            sleep_fn(_NAV_QUICK_REJECT_RETRY_SLEEP_S)
        else:
            time.sleep(_NAV_QUICK_REJECT_RETRY_SLEEP_S)
    return success


def _ensure_nav_action_server_ready(iface: Any, timeout_s: float = 10.0) -> None:
    """Wait briefly for ``_nav_action_client`` DDS discovery before sending a goal."""
    client = getattr(iface, "_nav_action_client", None)
    wait_fn = getattr(client, "wait_for_server", None) if client is not None else None
    if callable(wait_fn):
        try:
            wait_fn(timeout_sec=float(timeout_s))
        except Exception:
            pass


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
    send_frame, resolved = _resolve_map_goal_poses(
        ctx,
        waypoints_world=[(nav_x, nav_y, yaw)],
        frame_id=frame_id,
        label=label,
        log_context=log_context,
    )
    goal_x, goal_y, goal_yaw = resolved[0]

    sim_time = getattr(ctx, "sim_time", None)
    time_now_fn = sim_time.now_seconds if sim_time is not None else None
    sleep_fn = sim_time.sleep if sim_time is not None else None

    _ensure_nav_action_server_ready(ctx.interface)
    success = _run_with_quick_reject_retry(
        lambda: bool(
            ctx.interface.navigate_to_pose(
                goal_x,
                goal_y,
                goal_yaw,
                frame_id=send_frame,
                timeout=timeout,
                poll_period=poll_period,
                time_now_fn=time_now_fn,
                sleep_fn=sleep_fn,
            )
        ),
        warn_msg="[Nav] Goal rejected quickly (Nav2 may still be activating); retrying every 0.25s...",
        sleep_fn=sleep_fn,
    )
    if not success:
        raise RuntimeError(
            f"{label} failed "
            f"(frame={send_frame} goal=({goal_x:.3f}, {goal_y:.3f}) "
            f"approach_world=({nav_x:.3f}, {nav_y:.3f}))"
        )

    log_detail("[Nav] Arrived at approach position — refreshing base world pose")
    log_sub(f"nav {log_context}: -> ({nav_x:.3f}, {nav_y:.3f}) yaw={yaw:.2f}")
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
