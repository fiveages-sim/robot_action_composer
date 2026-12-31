"""Multi-robot concurrent fleet task runner (one sim, N namespaced ROS interfaces)."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import threading
import time
from typing import Any, Mapping, Sequence

from robot_action_composer.config.robot_profiles import MotionRobotConfig
from robot_action_composer.config.robot_yaml import (
    _build_ros2_interface,
    _parse_ee_tip,
    motion_profile_from_robot_yaml,
)
from robot_action_composer.isaac_sim import (
    SimTimeHelper,
    reset_simulation_state,
    wait_entity_pose_readable,
)
from robot_action_composer.ros_interface_utils import build_ros2_interface_from_robot_cfg
from robot_action_composer.task_config_io import validate_runtime_defaults_keys
from robot_action_composer.task_runtime.config.merged import build_merged_queue_config
from robot_action_composer.task_runtime.context import SegmentContext
from robot_action_composer.task_runtime.fleet.coordinator import (
    FleetAbortError,
    FleetCoordinator,
)
from robot_action_composer.task_runtime.merge import merge_task_queue_skill_params
from robot_action_composer.task_runtime.object_binding import build_objects_for_task_entry
from robot_action_composer.task_runtime.runner import (
    run_task_queue_on_connected_interface,
    wait_background_judge_finalizers,
)


def is_fleet_task(raw: Mapping[str, Any] | None) -> bool:
    """Return True if ``raw`` defines a multi-robot ``fleet:`` orchestration config."""
    return isinstance(raw, Mapping) and isinstance(raw.get("fleet"), Mapping)


def validate_fleet_task_structure(raw: Mapping[str, Any], *, context: str) -> None:
    """Validate basic schema of a ``fleet:`` YAML before execution."""
    fleet = raw.get("fleet")
    if not isinstance(fleet, Mapping):
        raise ValueError(f"{context}: 'fleet' must be a mapping")
    robots = fleet.get("robots")
    if not isinstance(robots, Mapping) or not robots:
        raise ValueError(f"{context}: 'fleet.robots' must be a non-empty mapping")
    for rid, rspec in robots.items():
        if not isinstance(rspec, Mapping):
            raise ValueError(f"{context}: fleet.robots.{rid!r} must be a mapping")
        jobs = rspec.get("jobs")
        if not isinstance(jobs, list) or not jobs:
            raise ValueError(f"{context}: fleet.robots.{rid!r}.jobs must be a non-empty list")
        for idx, job in enumerate(jobs):
            if isinstance(job, str):
                if not job.strip():
                    raise ValueError(f"{context}: fleet.robots.{rid!r}.jobs[{idx}] is empty")
                continue
            if not isinstance(job, Mapping) or not str(job.get("task_key") or "").strip():
                raise ValueError(
                    f"{context}: fleet.robots.{rid!r}.jobs[{idx}] requires string 'task_key'"
                )


def _resolve_project_root_from_task(task_entry: Mapping[str, Any]) -> Path | None:
    cfg_path = task_entry.get("_config_path")
    if not cfg_path:
        return None
    p = Path(str(cfg_path)).resolve()
    for parent in p.parents:
        if parent.name == "task_configs":
            return parent.parent
    return p.parent


def _build_fleet_robot_cfg(
    *,
    robot_id: str,
    rspec: Mapping[str, Any],
    base_robot_cfg: MotionRobotConfig,
    project_root: Path | None,
    robots_root: Path | None,
) -> MotionRobotConfig:
    """Resolve per-robot :class:`MotionRobotConfig` with namespace, base prim, and ee_tip."""
    cfg = base_robot_cfg
    ryaml_rel = str(rspec.get("robot_yaml") or "").strip()
    if ryaml_rel:
        ryaml_path = Path(ryaml_rel)
        if not ryaml_path.is_absolute():
            if project_root is None:
                raise ValueError(
                    f"fleet.robots.{robot_id}: relative robot_yaml {ryaml_rel!r} requires a project root"
                )
            ryaml_path = (project_root / ryaml_path).resolve()
        cfg, _rk, _rl = motion_profile_from_robot_yaml(ryaml_path, robots_root=robots_root)

    overrides: dict[str, Any] = {}
    if rspec.get("base_link_entity_path"):
        overrides["base_link_entity_path"] = str(rspec["base_link_entity_path"]).strip()
    if "ee_tip" in rspec and rspec["ee_tip"] is not None:
        overrides["ee_tip"] = _parse_ee_tip(
            rspec["ee_tip"], path=Path(f"fleet.robots.{robot_id}")
        )
    for num_field in (
        "fsm_switch_delay",
        "post_reset_wait",
        "arrival_timeout",
        "arrival_poll",
        "gripper_action_wait",
    ):
        if num_field in rspec and rspec[num_field] is not None:
            overrides[num_field] = float(rspec[num_field])

    ns = str(rspec.get("namespace") or "").strip().strip("/")
    topic_prefix = str(rspec.get("topic_prefix") or "").strip()
    node_name = str(rspec.get("node_name") or f"rac_fleet_{robot_id}").strip()
    ros2_section = dict(rspec.get("ros2_interface") or {})
    if ns and "namespace" not in ros2_section:
        ros2_section["namespace"] = ns
    if topic_prefix and "topic_prefix" not in ros2_section:
        ros2_section["topic_prefix"] = topic_prefix
    if node_name and "node_name" not in ros2_section:
        ros2_section["node_name"] = node_name

    if ros2_section:
        ros2_section.setdefault("preset", "auto")
        if hasattr(cfg.ros2_interface, "pose_position_threshold"):
            ros2_section.setdefault(
                "pose_position_threshold", float(cfg.ros2_interface.pose_position_threshold)
            )
            ros2_section.setdefault(
                "pose_orientation_threshold", float(cfg.ros2_interface.pose_orientation_threshold)
            )
        ros2_section.setdefault("discovery_timeout", 5.0)
        ros2_section.setdefault("connect_ready_timeout", 3.0)
        overrides["ros2_interface"] = _build_ros2_interface(ros2_section)

    return replace(cfg, **overrides) if overrides else cfg


def _wait_namespaces_ready(
    namespaces: Sequence[str],
    *,
    timeout_s: float = 45.0,
    wait_nav2: bool = False,
) -> None:
    """Wait until every robot namespace advertises ``joint_states`` (and WBC / Nav2 if requested)."""
    clean = [ns.strip("/") for ns in namespaces if ns and ns.strip("/")]
    if not clean:
        return
    import rclpy

    if not rclpy.ok():
        rclpy.init()
    probe = rclpy.create_node("rac_fleet_graph_probe")
    try:
        t0 = time.monotonic()
        while (time.monotonic() - t0) < float(timeout_s):
            rclpy.spin_once(probe, timeout_sec=0.15)
            topics = {name for name, _types in probe.get_topic_names_and_types()}
            def _has_left_ee(ns: str) -> bool:
                return any(
                    f"/{ns}/{ctrl}/target_command" in topics
                    for ctrl in (
                        "left_gripper_controller",
                        "left_hand_controller",
                        "left_suction_controller",
                        "gripper_controller",
                        "hand_controller",
                        "suction_controller",
                    )
                )

            def _has_right_ee_or_single_arm(ns: str) -> bool:
                is_dual = (
                    f"/{ns}/right_current_pose" in topics
                    or f"/{ns}/ocs2_wbc_controller/target_joint_position" in topics
                )
                if not is_dual:
                    return True
                return any(
                    f"/{ns}/{ctrl}/target_command" in topics
                    for ctrl in (
                        "right_gripper_controller",
                        "right_hand_controller",
                        "right_suction_controller",
                    )
                )

            def _has_nav2(ns: str) -> bool:
                if not wait_nav2:
                    return True
                return (
                    f"/{ns}/navigate_through_poses/_action/status" in topics
                    and f"/{ns}/navigate_to_pose/_action/status" in topics
                )

            ready = all(
                f"/{ns}/joint_states" in topics
                and (
                    f"/{ns}/ocs2_wbc_controller/target_joint_position" in topics
                    or f"/{ns}/ocs2_arm_controller/target_joint_position" in topics
                )
                and _has_left_ee(ns)
                and _has_right_ee_or_single_arm(ns)
                and _has_nav2(ns)
                for ns in clean
            )
            if ready:
                time.sleep(0.5)
                print(
                    f"[Fleet] All {len(clean)} robot namespaces ready in {time.monotonic() - t0:.1f}s: "
                    f"{', '.join(clean)}",
                    flush=True,
                )
                return
        print(
            f"[Fleet] WARN: timed out waiting {timeout_s:.0f}s for all namespaces {clean}; connecting anyway",
            flush=True,
        )
    finally:
        try:
            probe.destroy_node()
        except Exception:
            pass


def _wait_interface_joint_state(iface: Any, *, robot_id: str, timeout_s: float = 8.0) -> None:
    deadline = time.monotonic() + max(0.5, float(timeout_s))
    while time.monotonic() < deadline:
        st = iface.get_joint_state()
        if st:
            return
        time.sleep(0.05)
    print(f"[Fleet:{robot_id}] WARN: joint_states still empty after {timeout_s:.1f}s", flush=True)


def _zero_robot_cmd_vel(iface: Any) -> None:
    """Publish a zero Twist on any cached cmd_vel publisher belonging to ``iface``."""
    try:
        from geometry_msgs.msg import Twist

        zero = Twist()
        for attr in ("_rac_cmd_vel_pub", "_rac_cmd_vel_nav_pub"):
            pub = getattr(iface, attr, None)
            if pub is not None:
                pub.publish(zero)
    except Exception:
        pass


def run_fleet_task(
    *,
    robot_cfg: MotionRobotConfig,
    task_entry: Mapping[str, Any],
    tasks_registry: Mapping[str, Mapping[str, Any]],
    allowed: set[str],
    reset_env: bool = True,
    use_stamped: bool = True,
    task_key: str = "",
    scene: str = "default",
    robots_root: Path | None = None,
    diag_dir: Path | str | None = None,
    scene_usd: Path | str | None = None,
    only_robots: Sequence[str] | None = None,
    hold_on_finish: bool = True,
) -> dict[str, Any]:
    """Run multiple namespaced robots concurrently inside one shared simulation.

    Each robot runs in its own thread with its own :class:`ROS2RobotInterface`,
    :class:`QueueRuntimeContext`, and job list, while sharing:
    - one Isaac/Motrix simulation reset (performed ONCE before workers start),
    - one :class:`SimTimeHelper`,
    - one lock-serialized simulation backend,
    - one :class:`FleetCoordinator` (channels, zone mutexes, barriers, abort propagation).
    """
    validate_fleet_task_structure(task_entry, context=f"Fleet task {task_key!r}")
    fleet_raw = task_entry["fleet"]
    robots_raw: Mapping[str, Mapping[str, Any]] = fleet_raw["robots"]
    selected_ids = list(robots_raw.keys())
    if only_robots:
        wanted = {str(r).strip() for r in only_robots if str(r).strip()}
        selected_ids = [rid for rid in selected_ids if rid in wanted]
        if not selected_ids:
            raise ValueError(f"No matching fleet robots in {sorted(wanted)}; available: {list(robots_raw)}")

    project_root = _resolve_project_root_from_task(task_entry)

    # Build per-robot MotionRobotConfig & pre-merge every job so YAML errors fail fast!
    robot_cfgs: dict[str, MotionRobotConfig] = {}
    robot_jobs: dict[str, list[tuple[str, str, Any, list[Any]]]] = {}
    for rid in selected_ids:
        rspec = robots_raw[rid]
        rcfg = _build_fleet_robot_cfg(
            robot_id=rid,
            rspec=rspec,
            base_robot_cfg=robot_cfg,
            project_root=project_root,
            robots_root=robots_root,
        )
        robot_cfgs[rid] = rcfg
        merged_list: list[tuple[str, str, Any, list[Any]]] = []
        for raw_job in rspec["jobs"]:
            if isinstance(raw_job, str):
                j_tk = raw_job.strip()
                j_sc = ""
            else:
                j_tk = str(raw_job["task_key"]).strip()
                j_sc = str(raw_job.get("scene") or "").strip()
            if j_tk not in tasks_registry:
                raise KeyError(
                    f"fleet.robots.{rid}: referenced task_key {j_tk!r} not found in task registry "
                    f"(available: {sorted(tasks_registry)})"
                )
            sub_entry = tasks_registry[j_tk]
            presets = sub_entry.get("scene_presets") or {"default": {}}
            if not j_sc:
                j_sc = str(sub_entry.get("default_scene") or next(iter(presets)))
            scene_sd = presets.get(j_sc, {})
            base_root = validate_runtime_defaults_keys(
                sub_entry.get("runtime_defaults") or {},
                context=f"fleet.{rid}.{j_tk}.runtime_defaults",
            )
            scene_root = validate_runtime_defaults_keys(
                scene_sd,
                context=f"fleet.{rid}.{j_tk}.scene_presets.{j_sc}",
            )
            unknown_scene = [k for k in scene_root if k not in allowed]
            if unknown_scene:
                raise ValueError(
                    f"Unknown scene preset keys for fleet job {j_tk!r}: {unknown_scene}"
                )
            skill_defaults = dict(sub_entry.get("skill_defaults") or {})
            scene_skill_params = dict(scene_sd.get("skill_params") or {})
            objects_reg, active_object = build_objects_for_task_entry(sub_entry, scene=j_sc)
            runtime = build_merged_queue_config(
                runtime_defaults=base_root,
                skill_defaults=skill_defaults,
                scene_preset=scene_sd,
                objects=objects_reg or None,
                active_object=active_object,
            )
            task_queue = sub_entry.get("task_queue")
            if not task_queue:
                raise ValueError(f"fleet.{rid}.{j_tk}: task_queue is empty")
            merged_queue = merge_task_queue_skill_params(
                list(task_queue), skill_defaults, scene_skill_params
            )
            merged_list.append((j_tk, j_sc, runtime, merged_queue))
        robot_jobs[rid] = merged_list

    sim_time = SimTimeHelper()
    coordinator = FleetCoordinator(sim_time=sim_time)
    interfaces: dict[str, Any] = {}
    t_start_wall = time.monotonic()

    try:
        # 1. Reset shared simulation ONCE (never per-robot!).
        if reset_env:
            settle_prims: list[str] = [
                str(p).strip()
                for p in (fleet_raw.get("reset_settle_prims") or ())
                if str(p).strip()
            ]
            for rid in selected_ids:
                bp = str(getattr(robot_cfgs[rid], "base_link_entity_path", "") or "").strip()
                if bp and bp not in settle_prims:
                    settle_prims.append(bp)
            primary_settle = settle_prims[0] if settle_prims else ""
            if primary_settle:
                post_wait = float(fleet_raw.get("post_reset_wait", robot_cfg.post_reset_wait))
                print(
                    f"[Fleet] Resetting shared simulation once (primary settle={primary_settle})...",
                    flush=True,
                )
                reset_simulation_state(
                    primary_settle,
                    post_reset_wait=post_wait,
                    sleep_fn=sim_time.sleep,
                )
                for extra_prim in settle_prims[1:]:
                    wait_entity_pose_readable(
                        extra_prim, max_wait=15.0, sleep_fn=sim_time.sleep
                    )

        # 2. Wait for all selected namespaces to advertise controllers + joint_states.
        namespaces = [
            str(getattr(robot_cfgs[rid].ros2_interface, "namespace", "") or "")
            for rid in selected_ids
        ]
        _wait_namespaces_ready(
            namespaces,
            timeout_s=float(fleet_raw.get("ready_timeout_s", 45.0)),
            wait_nav2=bool(fleet_raw.get("wait_nav2", False)),
        )

        # 3. Connect all robot interfaces sequentially (clean DDS graph snapshots).
        for rid in selected_ids:
            rcfg = robot_cfgs[rid]
            iface = build_ros2_interface_from_robot_cfg(rcfg)
            ns_lbl = getattr(rcfg.ros2_interface, "namespace", "") or "(global)"
            print(f"[Fleet:{rid}] Connecting ROS2RobotInterface (namespace={ns_lbl})...", flush=True)
            iface.connect(wait_ready_timeout=8.0)
            _wait_interface_joint_state(iface, robot_id=rid, timeout_s=8.0)
            interfaces[rid] = iface
            print(
                f"[Fleet:{rid}] Connected (is_wbc={getattr(iface, 'is_wbc', False)}, "
                f"dual_arm={getattr(iface, 'right_arm_handler', None) is not None}, "
                f"left_grip={getattr(iface, 'left_gripper_handler', None) is not None}, "
                f"right_grip={getattr(iface, 'right_gripper_handler', None) is not None})",
                flush=True,
            )

        # 4. Seed initial signals (e.g. table_1_empty, table_2_empty, hopper_empty).
        for init_sig in fleet_raw.get("initial_signals") or ():
            if isinstance(init_sig, str):
                coordinator.signal(init_sig, sender="fleet_init")
            elif isinstance(init_sig, Mapping):
                coordinator.signal(
                    str(init_sig["channel"]),
                    init_sig.get("payload"),
                    sender="fleet_init",
                )

        # 5. Launch concurrent robot worker threads!
        errors: dict[str, BaseException] = {}
        err_lock = threading.Lock()
        robot_timings: dict[str, dict[str, Any]] = {}

        def _worker(rid: str) -> None:
            rcfg = robot_cfgs[rid]
            iface = interfaces[rid]
            jobs = robot_jobs[rid]
            grasp_cache: dict[tuple[str, str], tuple[float, float, float]] = {}
            ee_tip_cache: dict[tuple[str, str], Any] = {}
            t0_r = time.monotonic()
            completed_jobs: list[str] = []
            try:
                total_jobs = len(jobs)
                prev_tk: str | None = None
                for j_idx, (j_tk, j_sc, runtime, merged_queue) in enumerate(jobs):
                    if coordinator.is_aborted:
                        raise FleetAbortError(coordinator.abort_reason)
                    next_tk = jobs[j_idx + 1][0] if (j_idx + 1) < total_jobs else None
                    seg = SegmentContext(
                        index=j_idx,
                        total=total_jobs,
                        same_task_as_prev=(prev_tk == j_tk),
                        same_task_as_next=(next_tk == j_tk),
                        mode="chain" if total_jobs > 1 else "single",
                    )
                    sub_stamped = bool(tasks_registry[j_tk].get("use_stamped", use_stamped))
                    print(
                        f"\n[Fleet:{rid}] === Job {j_idx + 1}/{total_jobs}: {j_tk} (scene={j_sc}) ===",
                        flush=True,
                    )
                    run_task_queue_on_connected_interface(
                        interface=iface,
                        sim_time=sim_time,
                        robot_cfg=rcfg,
                        runtime=runtime,
                        blocks=merged_queue,
                        reset_env=False,
                        use_stamped=sub_stamped,
                        segment=seg,
                        task_key=j_tk,
                        scene=j_sc,
                        grasp_offset_cache=grasp_cache,
                        ee_tip_pose_cache=ee_tip_cache,
                        hold_on_finish=(hold_on_finish and j_idx == total_jobs - 1),
                        fleet=coordinator,
                        robot_id=rid,
                    )
                    completed_jobs.append(j_tk)
                    prev_tk = j_tk
                robot_timings[rid] = {
                    "ok": True,
                    "wall_s": round(time.monotonic() - t0_r, 2),
                    "completed_jobs": completed_jobs,
                }
                print(
                    f"[Fleet:{rid}] ALL {total_jobs} job(s) completed in {time.monotonic() - t0_r:.1f}s!",
                    flush=True,
                )
            except BaseException as exc:  # noqa: BLE001
                _zero_robot_cmd_vel(iface)
                with err_lock:
                    errors[rid] = exc
                robot_timings[rid] = {
                    "ok": False,
                    "wall_s": round(time.monotonic() - t0_r, 2),
                    "completed_jobs": completed_jobs,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                if not isinstance(exc, FleetAbortError):
                    print(f"[Fleet:{rid}] ERROR: {type(exc).__name__}: {exc}", flush=True)
                    coordinator.abort(f"{type(exc).__name__}: {exc}", source=rid)
            finally:
                released = coordinator.release_all_for(rid)
                if released:
                    print(f"[Fleet:{rid}] Released locks on teardown: {released}", flush=True)

        threads = [
            threading.Thread(target=_worker, args=(rid,), name=f"rac-fleet-{rid}", daemon=True)
            for rid in selected_ids
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        wait_background_judge_finalizers()

        wall_total = round(time.monotonic() - t_start_wall, 2)
        summary: dict[str, Any] = {
            "task_key": task_key,
            "scene": scene,
            "ok": not errors,
            "wall_s": wall_total,
            "robots": robot_timings,
            "events": coordinator.event_log,
        }
        if diag_dir:
            try:
                out_dir = Path(diag_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                out_file = out_dir / f"fleet_report_{task_key or 'fleet'}.json"
                out_file.write_text(
                    json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                print(f"[Fleet] Report written: {out_file}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[Fleet] WARN: failed to write fleet report: {exc}", flush=True)

        if errors:
            # Prefer raising the root-cause error rather than a secondary FleetAbortError
            primary = next(
                (e for e in errors.values() if not isinstance(e, FleetAbortError)),
                next(iter(errors.values())),
            )
            raise primary

        print(f"\n[OK] Fleet task {task_key!r} completed cleanly in {wall_total:.1f}s!", flush=True)
        return summary
    finally:
        for rid, iface in list(interfaces.items()):
            _zero_robot_cmd_vel(iface)
            try:
                iface.disconnect()
            except Exception:
                pass
        sim_time.shutdown()
