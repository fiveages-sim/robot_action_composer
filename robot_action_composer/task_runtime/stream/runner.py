"""Continuous streaming task runner: observe -> route -> execute -> verify -> flow."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import math
import os
import signal
import sys
import time
from typing import Any

from robot_action_composer.isaac_sim import (  # pyright: ignore[reportMissingImports]
    get_entity_pose_world_service,
    reset_simulation_state,
)
from robot_action_composer.record import cinema
from robot_action_composer.task_runtime.object_binding import (
    load_leaf_meta_objects,
    merge_objects_registry,
)
from robot_action_composer.task_runtime.stream.judge import (
    JobJudgeReport,
    JudgeAbortError,
    RunJudgeReport,
    StreamJobJudge,
    format_job_report,
)
from robot_action_composer.task_runtime.stream.models import (
    JudgePolicySpec,
    StreamConfig,
    parse_stream_config,
)
from robot_action_composer.task_runtime.stream.scheduler import StreamScheduler
from robot_action_composer.task_runtime.stream.template import build_job_runtime
from robot_action_composer.task_runtime.types import queue_has_navigation, queue_requires_nav2
from robot_action_composer.task_runtime.stream.world_flow import WorldFlowController
from robot_action_composer.task_runtime.stream.world_state import WorldStateObserver


@dataclass(frozen=True)
class StreamRunSummary:
    """Outcome summary returned when a streaming loop terminates."""

    completed_jobs: int
    failed_jobs: int
    cleared_sinks: int
    replenished_sources: int
    stop_reason: str
    judge_report: RunJudgeReport | None = None
    last_failure_category: str | None = None
    last_route_action: str | None = None


def _resolve_judge_policy(base: JudgePolicySpec) -> JudgePolicySpec:
    """Apply ``RAC_JUDGE*`` env overrides on top of parsed ``stream.judge`` config."""
    raw_en = os.environ.get("RAC_JUDGE", "").strip().lower()
    enabled = base.enabled
    if raw_en in ("0", "false", "no", "off"):
        enabled = False
    elif raw_en in ("1", "true", "yes", "on"):
        enabled = True

    raw_ff = os.environ.get("RAC_JUDGE_FAIL_FAST", "").strip().lower()
    fail_fast = base.fail_fast_on_phase_fail
    if raw_ff in ("1", "true", "yes", "on"):
        fail_fast = True
    elif raw_ff in ("0", "false", "no", "off"):
        fail_fast = False

    raw_sc = os.environ.get("RAC_JUDGE_SHORT_CIRCUIT_ARTIFACT", "").strip().lower()
    short_circuit = base.short_circuit_sim_artifact
    if raw_sc in ("1", "true", "yes", "on"):
        short_circuit = True
    elif raw_sc in ("0", "false", "no", "off"):
        short_circuit = False

    raw_rep = os.environ.get("RAC_JUDGE_REPORT", "").strip()
    report_path = raw_rep or base.report_path
    return replace(
        base,
        enabled=enabled,
        fail_fast_on_phase_fail=fail_fast,
        short_circuit_sim_artifact=short_circuit,
        report_path=report_path,
    )


def _require_nav2_ready_for_stream(
    interface: Any,
    *,
    sim_time: Any,
    base_link_entity_path: str,
    max_wait_sec: float = 120.0,
) -> None:
    """Hard-require Nav2 + map←base before the first stream job.

    Uses wall-clock polling (not ``sim_time.sleep``) so a stalled ``/clock``
    cannot deadlock the gate. fasim-motrix keeps publishing clock in its own
    render loop while the parent waits.
    """
    del sim_time, base_link_entity_path
    deadline = time.monotonic() + max(5.0, float(max_wait_sec))
    last_log = 0.0
    try_init = getattr(interface, "_try_init_nav2", None)

    def _is_motrix() -> bool:
        try:
            from robot_action_composer.sim_backend import get_sim_backend

            return getattr(get_sim_backend(), "name", "") == "motrix"
        except Exception:
            return False

    def _lifecycle_ok() -> bool:
        if not _is_motrix():
            return True
        try:
            from robot_action_composer.sim_backend.motrix_launcher import _bt_navigator_active

            return bool(_bt_navigator_active())
        except Exception:
            return False

    def _tf_ok() -> bool:
        lookup = getattr(interface, "lookup_transform", None)
        if not callable(lookup):
            return True
        for base_frame in ("base_footprint", "base_link"):
            try:
                tf = lookup("map", base_frame, timeout=0.3)
            except Exception:
                tf = None
            if tf is not None:
                return True
        return False

    while time.monotonic() < deadline:
        if callable(try_init):
            try:
                try_init()
            except Exception:
                pass
        nav_ok = bool(getattr(interface, "nav_enabled", False))
        life_ok = _lifecycle_ok()
        tf_ok = _tf_ok()
        if nav_ok and life_ok and tf_ok:
            print("[OK] Nav2 ready for stream (action + lifecycle + map←base TF)")
            return
        now = time.monotonic()
        if now - last_log >= 10.0:
            last_log = now
            print(
                "[Stream] waiting for Nav2 before jobs: "
                f"nav_enabled={nav_ok} lifecycle_active={life_ok} map_tf={tf_ok} "
                f"({deadline - now:.0f}s left)...",
                flush=True,
            )
        time.sleep(0.5)

    raise RuntimeError(
        f"Nav2 not ready for stream within {max_wait_sec:.0f}s "
        "(need NavigateToPose client, bt_navigator+controller_server active on Motrix, "
        "and map←base TF). Refusing to start jobs."
    )


def _template_queue_requires_nav2(task_entry: Mapping[str, Any]) -> bool:
    """Check whether raw template ``task_queue`` contains any Nav2-dependent block."""
    raw_q = task_entry.get("task_queue") or ()
    if not isinstance(raw_q, (list, tuple)):
        return False
    cleaned: list[dict[str, Any]] = []
    for blk in raw_q:
        if not isinstance(blk, Mapping):
            continue
        if "parallel" in blk and isinstance(blk["parallel"], (list, tuple)):
            subs = [
                {k: v for k, v in s.items() if k != "when"}
                for s in blk["parallel"]
                if isinstance(s, Mapping)
            ]
            if subs:
                cleaned.append({"parallel": subs})
        else:
            cleaned.append({k: v for k, v in blk.items() if k != "when"})
    try:
        return queue_requires_nav2(cleaned)
    except Exception:
        return False


def _effective_base_path(robot_cfg: Any, task_entry: Mapping[str, Any]) -> str:
    rt = task_entry.get("runtime_defaults") or {}
    path = str(rt.get("base_link_entity_path") or "").strip()
    if path:
        return path
    cfg_path = str(getattr(robot_cfg, "base_link_entity_path", "") or "").strip()
    if cfg_path:
        return cfg_path
    raise ValueError("base_link_entity_path is required for stream task")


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


def _navigate_to_world_park_pose(
    interface: Any,
    *,
    sim_time: Any,
    base_link_entity_path: str,
    park_pose_world: tuple[float, float, float],
    timeout: float = 60.0,
) -> bool:
    """Navigate safely to ``(x, y, yaw)`` in world coords using ``map<-base_footprint`` TF."""
    tx, ty, tyaw = park_pose_world
    (bx, by, _bz), bq = get_entity_pose_world_service(base_link_entity_path)
    dx_b, dy_b, dyaw_b = _world_xy_yaw_to_base_footprint(
        target_x=tx,
        target_y=ty,
        target_yaw=tyaw,
        base_xy=(bx, by),
        base_quat_xyzw=bq,
    )
    goal_x, goal_y, goal_yaw = dx_b, dy_b, dyaw_b
    lookup = getattr(interface, "lookup_transform", None)
    tf = None
    if callable(lookup):
        for base_frame in ("base_footprint", "base_link"):
            try:
                tf = lookup("map", base_frame, timeout=1.0)
            except Exception:
                tf = None
            if tf is not None:
                break
    if tf is not None:
        t = tf.transform.translation
        r = tf.transform.rotation
        mx, my = float(t.x), float(t.y)
        myaw = _yaw_from_quat_xyzw((float(r.x), float(r.y), float(r.z), float(r.w)))
        c, s = math.cos(myaw), math.sin(myaw)
        goal_x = mx + c * dx_b - s * dy_b
        goal_y = my + s * dx_b + c * dy_b
        goal_yaw = math.atan2(math.sin(myaw + dyaw_b), math.cos(myaw + dyaw_b))

    time_now_fn = sim_time.now_seconds if sim_time is not None else None
    sleep_fn = sim_time.sleep if sim_time is not None else None
    return bool(
        interface.navigate_to_pose(
            goal_x,
            goal_y,
            goal_yaw,
            frame_id="map",
            timeout=timeout,
            poll_period=0.1,
            time_now_fn=time_now_fn,
            sleep_fn=sleep_fn,
        )
    )


def run_stream_task(
    *,
    robot_cfg: Any,
    task_entry: Mapping[str, Any],
    scene: str,
    allowed: frozenset[str] | None = None,
    reset_env: bool = True,
    use_stamped: bool = True,
    task_key: str = "",
    robot_key: str = "",
    max_jobs_override: int | None = None,
    interface: Any | None = None,
    sim_time: Any | None = None,
    observer: WorldStateObserver | None = None,
    world_flow: WorldFlowController | None = None,
    job_executor: Any | None = None,
) -> StreamRunSummary:
    """Run a continuous streaming crate/pallet orchestration loop until stopped or drained."""
    config: StreamConfig = parse_stream_config(
        task_entry,
        scene=scene,
        max_jobs_override=max_jobs_override,
    )
    base_path = _effective_base_path(robot_cfg, task_entry)
    config_dir = task_entry.get("_config_dir")
    meta_objects = load_leaf_meta_objects(config_dir) if config_dir else {}
    scene_presets = task_entry.get("scene_presets") or {}
    scene_objects = (scene_presets.get(scene) or {}).get("objects") if isinstance(scene_presets, Mapping) else {}
    objects_reg = merge_objects_registry(
        meta_objects=meta_objects,
        task_objects=task_entry.get("objects"),
        scene_objects=scene_objects,
    )

    owns_interface = interface is None
    owns_sim_time = sim_time is None
    if interface is None:
        from robot_action_composer.ros_interface_utils import build_ros2_interface_from_robot_cfg  # pyright: ignore[reportMissingImports]

        interface = build_ros2_interface_from_robot_cfg(robot_cfg)
    if sim_time is None:
        from robot_action_composer.isaac_sim import SimTimeHelper  # pyright: ignore[reportMissingImports]

        sim_time = SimTimeHelper()

    stop_requested = False
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _on_sigint(signum: int, frame: Any) -> None:
        nonlocal stop_requested
        if stop_requested:
            if owns_interface:
                try:
                    interface.disconnect()
                except Exception:
                    pass
            if owns_sim_time:
                try:
                    sim_time.shutdown()
                except Exception:
                    pass
            sys.exit(130)
        stop_requested = True
        print("\n[Stream] SIGINT received — will stop cleanly after current step.")

    signal.signal(signal.SIGINT, _on_sigint)

    robot_connected = False
    completed_jobs = 0
    failed_jobs = 0
    consecutive_failures = 0
    cleared_sinks_total = 0
    replenished_sources_total = 0
    attempt_counter = 0
    stop_reason = "completed"
    judge_policy = None
    judge_reports: list[Any] = []
    run_judge_report = None

    try:
        if owns_interface:
            interface.connect()
            robot_connected = True
            print("[OK] Robot connected (streaming task runner)")

        nav_wait_pending = reset_env

        def ensure_nav_tf() -> None:
            nonlocal nav_wait_pending
            if nav_wait_pending:
                from robot_action_composer.task_runtime.runner import _wait_nav_tf_ready

                _wait_nav_tf_ready(interface, sim_time=sim_time)
                nav_wait_pending = False

        if reset_env:
            reset_simulation_state(
                base_path,
                post_reset_wait=float(getattr(robot_cfg, "post_reset_wait", 1.0)),
                sleep_fn=sim_time.sleep,
                also_settle_entity_path=base_path,
            )
            if owns_sim_time:
                sim_time.sleep(2.0)

        # Hard gate: only require Nav2 + map←base TF when this stream actually uses navigation
        # or park_pose_world (fixed-base workzone / tabletop streams skip Nav2 cleanly).
        needs_nav2 = config.policy.park_pose_world is not None or _template_queue_requires_nav2(task_entry)
        if needs_nav2:
            _require_nav2_ready_for_stream(
                interface,
                sim_time=sim_time,
                base_link_entity_path=base_path,
                max_wait_sec=float(os.environ.get("RAC_STREAM_NAV2_WAIT_S", "120") or "120"),
            )

        obs = observer or WorldStateObserver(
            config,
            objects=objects_reg,
            base_link_entity_path=base_path,
        )
        flow_ctrl = world_flow or WorldFlowController(config)
        scheduler = StreamScheduler(config, robot_key=robot_key)
        grasp_offset_cache: dict[tuple[str, str], tuple[float, float, float]] = {}
        ee_tip_pose_cache: dict[tuple[str, str], Any] = {}
        if job_executor is not None:
            execute_fn = job_executor
        else:
            from robot_action_composer.task_runtime.runner import run_task_queue_on_connected_interface

            execute_fn = run_task_queue_on_connected_interface

        # Motrix first-frame render.sync can starve SceneBridge briefly; warm pose RPC
        # before the observe loop so a cold start does not abort the whole stream.
        try:
            from robot_action_composer.sim_backend import get_sim_backend

            warm_backend = get_sim_backend()
            if getattr(warm_backend, "name", "") == "motrix":
                warm_deadline = time.monotonic() + 60.0
                warm_err: BaseException | None = None
                while time.monotonic() < warm_deadline:
                    try:
                        warm_backend.get_entity_pose_world(base_path, timeout=20.0, retries=2)
                        warm_err = None
                        break
                    except Exception as exc:  # noqa: BLE001 — warm-up only
                        warm_err = exc
                        time.sleep(0.5)
                if warm_err is not None:
                    print(
                        f"[WARN] Motrix SceneBridge warm-up pose failed for {base_path}: {warm_err}",
                        flush=True,
                    )
        except Exception:
            pass

        trace_enabled = os.environ.get("RAC_STREAM_TRACE", "").strip().lower() not in (
            "",
            "0",
            "false",
            "no",
        )
        judge_policy = _resolve_judge_policy(config.judge)
        judge_reports: list[JobJudgeReport] = []
        run_judge_report: RunJudgeReport | None = None
        last_failure_category: str | None = None
        last_route_action: str | None = None
        idle_started_at: float | None = None
        needs_init = True
        while not stop_requested:
            if config.policy.max_jobs is not None and completed_jobs >= config.policy.max_jobs:
                stop_reason = "max_jobs"
                break

            snapshot = obs.observe()
            if trace_enabled:
                sink_summary = {
                    z.zone_id: [
                        (it.key, it.slot, it.layer, round(it.position[0], 3), round(it.position[1], 3), round(it.position[2], 3))
                        for it in snapshot.pallets[z.zone_id].all_items()
                    ]
                    for z in config.sinks
                    if z.zone_id in snapshot.pallets
                }
                off_pallet = [
                    (it.key, round(it.position[0], 3), round(it.position[1], 3), round(it.position[2], 3), round(it.linear_speed, 3), it.upright)
                    for it in snapshot.items.values()
                    if it.zone_id is None and not it.in_parking
                ]
                print(
                    f"[StreamTrace] observe: robot=({snapshot.robot_xy[0]:.3f},{snapshot.robot_xy[1]:.3f}) "
                    f"sinks={sink_summary} off_pallet={off_pallet}"
                )
            if config.mode == "pallet":
                flow_res = flow_ctrl.tick(snapshot)
                if flow_res.cleared_sinks:
                    cleared_sinks_total += len(flow_res.cleared_sinks)
                if flow_res.replenished_sources:
                    replenished_sources_total += len(flow_res.replenished_sources)
                if flow_res.moved_bodies > 0:
                    snapshot = obs.observe()
            else:
                flow_res = None

            job = scheduler.next_job(
                snapshot,
                completed_jobs + 1,
                attempt_counter=attempt_counter,
            )
            if job is None:
                if (
                    flow_res is not None
                    and flow_res.blocked_by_robot_zones
                    and config.policy.park_pose_world is not None
                ):
                    print(
                        f"[Stream] Backing off to park pose {config.policy.park_pose_world} "
                        f"so WorldFlow can service {flow_res.blocked_by_robot_zones}"
                    )
                    ensure_nav_tf()
                    parked = _navigate_to_world_park_pose(
                        interface,
                        sim_time=sim_time,
                        base_link_entity_path=base_path,
                        park_pose_world=config.policy.park_pose_world,
                    )
                    if not parked:
                        print("[Stream] WARN: failed to navigate to park pose")
                    continue

                keep_waiting = (
                    config.world_flow.enabled
                    if config.mode == "pallet"
                    else bool(config.workzone and config.workzone.keep_alive_when_empty)
                )
                if not keep_waiting:
                    stop_reason = "queue_drained"
                    break

                now = time.monotonic()
                if idle_started_at is None:
                    idle_started_at = now
                elif config.policy.max_idle_s is not None and (now - idle_started_at) >= config.policy.max_idle_s:
                    stop_reason = "max_idle"
                    break
                if config.mode == "workzone":
                    print("[Stream] IDLE — waiting for settled parcel in workzone...")
                else:
                    print("[Stream] IDLE — waiting for source/sink availability...")
                sim_time.sleep(config.policy.idle_poll_s)
                continue

            idle_started_at = None
            attempt_counter += 1
            nav_align_cfg = (task_entry.get("skill_defaults") or {}).get("nav_to_pallet_align")
            nav_align_handles_via = isinstance(nav_align_cfg, Mapping) and bool(nav_align_cfg.get("via_world_waypoints"))
            if job_executor is None and not nav_align_handles_via:
                src_occ = snapshot.pallets.get(job.source_zone.zone_id)
                if src_occ is not None:
                    cx, cy = src_occ.geometry.frame.center
                    rx, ry = snapshot.robot_xy
                    pick_side = job.bindings.get("pick_side")
                    if pick_side in ("+y", "-y"):
                        target_y = float(cy) + 1.25 if pick_side == "+y" else float(cy) - 1.25
                        lo_y, hi_y = min(float(ry), target_y), max(float(ry), target_y)
                        blocking = [
                            occ
                            for occ in snapshot.pallets.values()
                            if lo_y + 0.35 < float(occ.geometry.frame.center[1]) < hi_y - 0.35
                            and abs(float(occ.geometry.frame.center[0]) - float(cx)) < 1.5
                        ]
                        if blocking:
                            aisle_x = (
                                min([float(cx)] + [float(o.geometry.frame.center[0]) for o in blocking])
                                - 1.65
                            )
                            transit_yaw = math.pi * 0.5 if target_y > float(ry) else -math.pi * 0.5
                            waypoints: list[tuple[float, float, float]] = []
                            if float(rx) > aisle_x + 0.45:
                                waypoints.append((aisle_x, float(ry), transit_yaw))
                            waypoints.append((aisle_x, target_y, 0.0))
                            for wp in waypoints:
                                print(
                                    f"[Stream] Transit via wide-aisle waypoint ({wp[0]:.2f}, {wp[1]:.2f}) "
                                    f"before approaching {job.source_zone.zone_id} ({pick_side})"
                                )
                                ensure_nav_tf()
                                _navigate_to_world_park_pose(
                                    interface,
                                    sim_time=sim_time,
                                    base_link_entity_path=base_path,
                                    park_pose_world=wp,
                                )
            if config.mode == "workzone":
                job.bindings["needs_init"] = needs_init
            runtime, merged_queue = build_job_runtime(
                task_entry,
                scene=scene,
                job=job,
                item_pool=config.items,
                allowed=allowed,
            )
            if nav_wait_pending and queue_has_navigation(merged_queue):
                ensure_nav_tf()
            if config.mode == "workzone":
                cinema.set_segment(job.job_index - 1, job.item.prim_path)
                print(
                    f"[Stream] Job #{job.job_index} START: {job.item.key} "
                    f"(workzone={job.source_zone.zone_id} waybill={job.bindings.get('waybill_state')} "
                    f"cos_z={float(job.bindings.get('waybill_cos_z', 0.0)):+.2f} "
                    f"-> {job.sink_zone.zone_id})"
                )
            else:
                if job.bindings.get("can_bimanual_pick", False):
                    pick_mode_tag = "bimanual"
                else:
                    pull_flag = "yes" if job.bindings.get("needs_lateral_pull", True) else "no"
                    pick_mode_tag = f"{job.bindings['first_arm']}-first/pull={pull_flag}"
                slide_arm = job.bindings.get("place_slide_in_arm") or "none"
                cinema.set_segment(job.job_index - 1, job.item.prim_path)
                print(
                    f"[Stream] Job #{job.job_index} START: {job.item.key} "
                    f"({job.source_zone.zone_id} {list(job.pick_slot)} L{job.pick_layer} "
                    f"[{job.bindings['pick_side']}/{pick_mode_tag}] -> "
                    f"{job.sink_zone.zone_id} {list(job.place_slot)} L{job.place_layer} "
                    f"[{job.bindings['place_side']}/slide={slide_arm}])"
                )

            job_judge = (
                StreamJobJudge(
                    job_idx=attempt_counter,
                    job=job,
                    initial_snapshot=snapshot,
                    observer=obs,
                    config=judge_policy,
                    item_height_m=float(config.items.item_height),
                    interface=interface,
                )
                if (judge_policy.enabled and config.mode == "pallet")
                else None
            )
            judge_aborted = False
            abort_cat: Any = None
            abort_route: Any = None
            post_snap_for_judge: Any = None
            job_wall_t0 = time.monotonic()
            job_sim_t0 = float(sim_time.now_seconds()) if callable(getattr(sim_time, "now_seconds", None)) else None
            try:
                exec_kwargs: dict[str, Any] = dict(
                    interface=interface,
                    sim_time=sim_time,
                    robot_cfg=robot_cfg,
                    runtime=runtime,
                    blocks=merged_queue,
                    reset_env=False,
                    use_stamped=use_stamped,
                    task_key=task_key or str(task_entry.get("task_key") or ""),
                    scene=scene,
                    grasp_offset_cache=grasp_offset_cache,
                    hold_on_finish=False,
                )
                if job_executor is None:
                    exec_kwargs["ee_tip_pose_cache"] = ee_tip_pose_cache
                trace_block_fn = None
                trace_stage_fn = None
                if job_executor is None and trace_enabled:
                    trace_blocks = {
                        "retract_for_nav",
                        "pre_pick_movej",
                        "nav_to_pallet",
                        "first_pull_handle",
                        "first_pull_out",
                        "second_grasp_handle",
                        "bimanual_pick_handles",
                        "bimanual_close_grippers",
                        "coupled_hands_lift",
                        "coupled_hands_recenter",
                        "base_back_out",
                        "nav_to_place",
                        "place_on_pallet_01",
                        "slide_in",
                        "slide_pushin",
                        "right_pull_out",
                        "left_grasp_handle_01",
                        "post_place_back_out",
                        "retract_after_place",
                    }
                    trace_item = job.item

                    def _fmt_arm_pose(p: Any) -> str:
                        if p is None:
                            return "None"
                        if isinstance(p, tuple):
                            xyz = p[0]
                            return f"({xyz[0]:.3f},{xyz[1]:.3f},{xyz[2]:.3f})"
                        return f"({p.position.x:.3f},{p.position.y:.3f},{p.position.z:.3f})"

                    def _trace_hook(ctx: Any, spec: Any) -> None:
                        block_id = str(getattr(spec, "id", None) or getattr(spec, "skill", "")).strip()
                        if block_id not in trace_blocks:
                            return
                        poses = obs._sim().get_entity_poses_world([trace_item.prim_path, base_path])
                        ent = poses.get(trace_item.prim_path)
                        if ent is not None:
                            pos, quat, spd = ent
                            pos_str = f"({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f})"
                            quat_str = f"({quat[0]:.3f},{quat[1]:.3f},{quat[2]:.3f},{quat[3]:.3f})"
                            spd_str = f"{spd:.3f}"
                        else:
                            pos_str, quat_str, spd_str = "None", "None", "n/a"
                        base_ent = poses.get(base_path)
                        base_str = (
                            f"({base_ent[0][0]:.3f},{base_ent[0][1]:.3f})"
                            if base_ent is not None
                            else "None"
                        )
                        lh = getattr(ctx.interface, "left_arm_handler", None)
                        rh = getattr(ctx.interface, "right_arm_handler", None)
                        l_str = _fmt_arm_pose(lh.get_pose() if lh is not None else None)
                        r_str = _fmt_arm_pose(rh.get_pose() if rh is not None else None)
                        print(
                            f"[StreamTrace] {block_id}: item={trace_item.key} pos={pos_str} "
                            f"quat={quat_str} spd={spd_str} base={base_str} L_ee={l_str} R_ee={r_str}"
                        )

                    def _stage_trace_hook(
                        stage_name: str,
                        _left_res: Any,
                        _right_res: Any,
                    ) -> None:
                        if not (str(stage_name).startswith("PlaceRel") or "ParallelPick" in str(stage_name)):
                            return
                        try:
                            poses = obs._sim().get_entity_poses_world([trace_item.prim_path])
                            ent = poses.get(trace_item.prim_path)
                            if ent is None:
                                return
                            pos, quat, _spd = ent
                            print(
                                f"[StageCrate] {stage_name}: item={trace_item.key} "
                                f"pos=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f}) "
                                f"quat=({quat[0]:.3f},{quat[1]:.3f},{quat[2]:.3f},{quat[3]:.3f})"
                            )
                        except Exception:
                            return

                    trace_block_fn = _trace_hook
                    trace_stage_fn = _stage_trace_hook

                if trace_block_fn is not None or job_judge is not None:

                    def _combined_post_block_hook(ctx: Any, spec: Any) -> None:
                        if trace_block_fn is not None:
                            trace_block_fn(ctx, spec)
                        if job_judge is not None:
                            block_id = str(getattr(spec, "id", None) or getattr(spec, "skill", "")).strip()
                            job_judge.on_block_end(block_id, ctx)

                    def _combined_stage_end_hook(
                        stage_name: str,
                        left_res: Any,
                        right_res: Any,
                    ) -> None:
                        if trace_stage_fn is not None:
                            trace_stage_fn(stage_name, left_res, right_res)
                        if job_judge is not None:
                            job_judge.on_stage_end(stage_name, left_res, right_res)

                    exec_kwargs["post_block_hook"] = _combined_post_block_hook
                    exec_kwargs["execute_stage_kwargs"] = {"on_stage_end": _combined_stage_end_hook}
                execute_fn(**exec_kwargs)
                ok = True
                reason = "executed"
                if config.policy.verify_placement:
                    post_snap = obs.observe()
                    post_snap_for_judge = post_snap
                    if config.mode == "workzone" and config.workzone is not None:
                        ok, reason = obs.verify_workzone_outcome(
                            post_snap,
                            item_key=job.item.key,
                            wz=config.workzone,
                        )
                    else:
                        ok, reason = obs.verify_item_in_slot(
                            post_snap,
                            item_key=job.item.key,
                            sink_zone_id=job.sink_zone.zone_id,
                            expected_slot=job.place_slot,
                            expected_layer=job.place_layer,
                        )
            except JudgeAbortError as exc:
                ok = False
                reason = str(exc)
                judge_aborted = True
                abort_cat = exc.failure_category
                abort_route = exc.route_action
            except Exception as exc:
                ok = False
                reason = str(exc)
                abort_cat = None
                abort_route = None

            if job_judge is not None:
                j_rep = job_judge.finalize(
                    post_snap_for_judge,
                    execution_ok=ok,
                    execution_reason=reason,
                )
                judge_reports.append(j_rep)
                if not ok:
                    last_failure_category = j_rep.primary_failure_category or abort_cat
                    last_route_action = j_rep.recommended_route or abort_route
                print(format_job_report(j_rep))
            elif not ok:
                last_failure_category = abort_cat
                last_route_action = abort_route

            job_wall_dt = time.monotonic() - job_wall_t0
            job_sim_dt = (
                float(sim_time.now_seconds()) - job_sim_t0
                if (job_sim_t0 is not None and callable(getattr(sim_time, "now_seconds", None)))
                else None
            )
            dt_tag = (
                f" sim_dt={job_sim_dt:.2f}s wall_dt={job_wall_dt:.2f}s"
                if job_sim_dt is not None
                else f" wall_dt={job_wall_dt:.2f}s"
            )
            if ok:
                completed_jobs += 1
                consecutive_failures = 0
                needs_init = False
                scheduler.clear_cooldown(job.item.key)
                print(f"[Stream] Job #{job.job_index} OK ({reason}{dt_tag})")
            else:
                failed_jobs += 1
                consecutive_failures += 1
                needs_init = True
                scheduler.mark_failed(job.item.key, attempt_counter)
                print(f"[Stream] Job #{job.job_index} FAILED: {reason}{dt_tag}")
                if judge_aborted:
                    cat_s = last_failure_category or "UNKNOWN"
                    route_s = last_route_action or "RETRY_OR_REPLAN"
                    print(
                        f"[Stream] Fast-aborted by Judge (category={cat_s}, route={route_s}) "
                        "— see [Next-Round Advice] above."
                    )
                    stop_reason = "judge_abort"
                    break
                if consecutive_failures >= config.policy.max_consecutive_failures:
                    raise RuntimeError(
                        f"Stream aborted after {consecutive_failures} consecutive failure(s): {reason}"
                    )

        if stop_requested:
            stop_reason = "sigint"
        if judge_policy is not None and judge_policy.enabled:
            run_judge_report = RunJudgeReport.from_jobs(judge_reports)
        return StreamRunSummary(
            completed_jobs=completed_jobs,
            failed_jobs=failed_jobs,
            cleared_sinks=cleared_sinks_total,
            replenished_sources=replenished_sources_total,
            stop_reason=stop_reason,
            judge_report=run_judge_report,
            last_failure_category=last_failure_category,
            last_route_action=last_route_action,
        )
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        # Fail / SIGINT / normal exit: cancel Nav2 + hold arms so chassis/arms do not
        # keep executing after the stream stops (Judge abort or Ctrl+C).
        try:
            if interface is not None and (not owns_interface or robot_connected):
                cancel_nav = getattr(interface, "cancel_nav_goal", None)
                if callable(cancel_nav):
                    cancel_nav()
                from ros2_robot_interface import FSM_HOLD  # pyright: ignore[reportMissingImports]

                interface.send_fsm_command(FSM_HOLD)
        except Exception:
            pass
        if judge_policy is not None and judge_policy.enabled:
            final_judge_rep = run_judge_report or RunJudgeReport.from_jobs(judge_reports)
            print(final_judge_rep.format_summary())
            if judge_policy.report_path:
                try:
                    final_judge_rep.write_json(judge_policy.report_path)
                    print(f"[Judge] Report written: {judge_policy.report_path}")
                except Exception as exc:
                    print(f"[Judge] WARN: failed to write report {judge_policy.report_path}: {exc}")
        print(
            f"[Stream] Summary: completed_jobs={completed_jobs}, failed_jobs={failed_jobs}, "
            f"cleared_sinks={cleared_sinks_total}, replenished_sources={replenished_sources_total}, "
            f"stop_reason={stop_reason}"
        )
        if owns_sim_time:
            sim_time.shutdown()
        if owns_interface and robot_connected:
            interface.disconnect()
            print("[OK] Robot disconnected")
