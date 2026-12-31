"""Orchestrate an offline preflight for a task / scene / chain and build the report."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import datetime as _dt
import json
import math
from pathlib import Path
import time
from typing import Any

from robot_action_composer.preflight.dry_run import DryRun, PreflightConfig, SegmentResult, _SEV_RANK

PREFLIGHT_SCHEMA_VERSION = "rac.preflight.v1"


@dataclass
class PreflightReport:
    robot: str
    task_key: str
    scene: str
    env_scene: str
    planning_urdf: str
    ocs2_info: str
    segments: list[SegmentResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0
    created: str = ""
    schema_version: str = PREFLIGHT_SCHEMA_VERSION

    @property
    def status(self) -> str:
        worst = "PASS"
        for seg in self.segments:
            s = seg.status
            if s == "FAIL":
                return "FAIL"
            if s == "WARN":
                worst = "WARN"
        return worst

    def to_dict(self, *, include_log: bool = False) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status
        for seg_d, seg in zip(d["segments"], self.segments):
            seg_d["status"] = seg.status
            if not include_log:
                seg_d.pop("log", None)
        return d

    def write_json(self, path: str | Path, *, include_log: bool = False) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(include_log=include_log), indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    def format_text(self, *, verbose: bool = False, max_issues: int = 40) -> str:
        lines = [
            f"[preflight] robot={self.robot} task={self.task_key} scene={self.scene} -> {self.status} ({self.elapsed_s:.1f}s)",
            f"  env={self.env_scene}",
            f"  urdf={self.planning_urdf}",
            f"  info={self.ocs2_info or '-'}",
        ]
        for n in self.notes:
            lines.append(f"  note: {n}")
        for i, seg in enumerate(self.segments, 1):
            n_fail = sum(1 for x in seg.issues if x.severity == "FAIL")
            n_warn = sum(1 for x in seg.issues if x.severity == "WARN")
            lines.append("")
            lines.append(f"== segment {i}/{len(self.segments)} {seg.task}[{seg.scene}]: {seg.status} (fail={n_fail} warn={n_warn})")
            shown = sorted(
                (x for x in seg.issues if x.severity != "INFO" or verbose),
                key=lambda x: -_SEV_RANK[x.severity],
            )
            for x in shown[:max_issues]:
                where = f"{x.block}/{x.stage}" if x.stage else x.block
                lines.append(f"  {x.severity:4s} {x.code:<26s} {where}: {x.message}")
            if len(shown) > max_issues:
                lines.append(f"  ... {len(shown) - max_issues} more (see JSON)")
            for j in seg.judge:
                if j["status"] != "PASS" or verbose:
                    lines.append(f"  judge {j['status']:4s} {j['rule']}: {j.get('summary') or ''} {j.get('metrics')}")
            lines.append(_stage_table(seg, verbose=verbose))
        return "\n".join(lines)


def _fmt(v: Any, scale: float = 1.0, nd: int = 0) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    return f"{float(v) * scale:.{nd}f}"


def _stage_table(seg: SegmentResult, *, verbose: bool) -> str:
    head = f"  {'block':<28s} {'stage':<34s} {'base x,y,yaw':<20s} {'ik mm':>6s} {'j67':>5s} {'jnt':>5s} {'bodyx':>6s} {'dBase':>6s}  min-clearance mm"
    rows = [head]
    for r in seg.records:
        if not verbose and r.worst == "INFO" and r.ik_pos_err_mm is None:
            continue
        if not verbose and r.worst == "INFO":
            continue
        clear = " ".join(
            f"{k}={_fmt(v, 1000)}" for k, v in sorted(r.min_clearance.items(), key=lambda kv: kv[1])[:4]
        )
        base = f"{r.base[0]:+.2f},{r.base[1]:+.2f},{math.degrees(r.base[2]):+.0f}"
        rows.append(
            f"{'!' if r.worst == 'FAIL' else ('~' if r.worst == 'WARN' else ' ')} {r.block[:28]:<28s} {r.stage[:34]:<34s} {base:<20s} "
            f"{_fmt(r.ik_pos_err_mm, 1, 1):>6s} {_fmt(r.j67_margin_deg, 1, 0):>5s} {_fmt(r.joint_margin_deg, 1, 0):>5s} "
            f"{_fmt(r.body_x, 1, 2):>6s} {_fmt(r.base_shift_m, 1, 2):>6s}  {clear}"
        )
    return "\n".join(rows) if len(rows) > 1 else "  (no flagged stages; use --verbose for the full table)"


def _robot_root_from(base_path: str, override: str = "") -> str:
    if override:
        return override.rstrip("/")
    parts = [p for p in base_path.split("/") if p]
    return "/" + "/".join(parts[:2]) if len(parts) >= 2 else ""


def _load_preflight_cfg(robot_entry: Mapping[str, Any]) -> dict[str, Any]:
    path = robot_entry.get("project_robot_yaml")
    if not path:
        return {}
    try:
        import yaml  # noqa: PLC0415

        data = yaml.safe_load(Path(str(path)).read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        return {}
    raw = data.get("preflight") if isinstance(data, Mapping) else None
    return dict(raw) if isinstance(raw, Mapping) else {}


def _custom_locked_joints(info_path: Path | None, mobile: bool) -> list[int]:
    if info_path is None:
        return []
    from robot_action_composer.preflight.info_file import info_get, info_list, load_info_file  # noqa: PLC0415

    data = load_info_file(info_path)
    if not bool(info_get(data, "customJointLock.activate", False)):
        return []
    off = 2 if mobile else 0
    out = []
    for v in info_list(info_get(data, "customJointLock.lockedJointIndices", {})):
        try:
            idx = int(float(v)) - off
        except (TypeError, ValueError):
            continue
        if idx >= 0:
            out.append(idx)
    return out


def run_preflight(
    *,
    workspace_dir: Path,
    task_key: str,
    scene: str | None = None,
    robot_key: str | None = None,
    robots_root: str | Path | None = None,
    urdf: str | None = None,
    ocs2_info: str | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> PreflightReport:
    t0 = time.monotonic()
    from robot_action_composer.cli.motion_main import _build_runtime_for_scene, _merged_queue_allowed_keys  # noqa: PLC0415
    from robot_action_composer.discovery.registry_loader import load_motion_entries  # noqa: PLC0415
    from robot_action_composer.preflight.assets import resolve_robot_assets  # noqa: PLC0415
    from robot_action_composer.preflight.offline_judge import make_judge_evaluator  # noqa: PLC0415
    from robot_action_composer.preflight.robot_model import OcsModelSettings, WholeBodyModel  # noqa: PLC0415
    from robot_action_composer.preflight.usd_world import UsdWorld  # noqa: PLC0415
    from robot_action_composer.task_chain import is_chain_task, resolve_chain_segments  # noqa: PLC0415
    from robot_action_composer.task_config_io import resolve_env_scene  # noqa: PLC0415
    from robot_action_composer.task_runtime.judge import resolve_task_judge_spec  # noqa: PLC0415

    registry = load_motion_entries(workspace_dir, robots_root=robots_root, default_robot_key=robot_key)
    if not registry:
        raise RuntimeError(f"no robot entries under {workspace_dir}")
    rkey = robot_key or (next(iter(registry)) if len(registry) == 1 else None)
    if rkey is None or rkey not in registry:
        raise ValueError(f"choose --robot from {sorted(registry)}")
    robot_entry = registry[rkey]
    tasks = robot_entry["tasks"]
    if task_key not in tasks:
        raise ValueError(f"unknown task {task_key!r}; available: {sorted(tasks)}")
    task_entry = tasks[task_key]
    scene_name = scene or str(task_entry.get("default_scene") or next(iter(task_entry.get("scene_presets") or {"default": {}})))

    if is_chain_task(task_entry):
        segments = resolve_chain_segments(task_entry, scene=scene_name, tasks=tasks)
        seg_list = [(str(s["task_key"]), str(s["scene"])) for s in segments]
    elif scene_name == "__all__":
        seg_list = [(task_key, s) for s in (task_entry.get("scene_presets") or {})]
    else:
        seg_list = [(task_key, scene_name)]

    first_cfg = tasks[seg_list[0][0]]
    project_root = Path(str(robot_entry.get("scene_project") or workspace_dir))
    env_path = resolve_env_scene(task_entry if task_entry.get("env_scene") else first_cfg, project_root=project_root, default_env_scene=robot_entry.get("default_env_scene"))
    if env_path is None:
        raise RuntimeError("task has no env_scene; preflight needs the USD scene")

    pf_raw = _load_preflight_cfg(robot_entry)
    for src in (first_cfg.get("preflight"), task_entry.get("preflight"), overrides):
        if isinstance(src, Mapping):
            pf_raw.update(src)
    cfg = PreflightConfig.from_mapping(pf_raw)
    robot_cfg = robot_entry["robot_cfg"]
    base_path = str(getattr(robot_cfg, "base_link_entity_path", "") or "")
    robot_root = _robot_root_from(base_path, str(pf_raw.get("robot_root", "") or ""))
    pf_raw.pop("robot_root", None)

    world = UsdWorld(
        env_path,
        robot_root=robot_root,
        ee_tip=getattr(robot_cfg, "ee_tip", None),
        base_prim=base_path,
        chassis_prim=cfg.chassis_prim,
        gripper_cfg=cfg.gripper,
        visual_obstacles=cfg.visual_obstacles,
    )
    assets = resolve_robot_assets(stage=world.stage, robot_key=rkey, robot_root=robot_root, urdf=urdf, ocs2_info=ocs2_info, preflight_cfg=pf_raw)
    settings = OcsModelSettings.from_info(assets.info_path)
    model = WholeBodyModel(assets.urdf_path, settings)
    dry = DryRun(world=world, model=model, robot_cfg=robot_cfg, cfg=cfg, custom_locked=_custom_locked_joints(assets.info_path, settings.mobile_base))

    report = PreflightReport(
        robot=rkey,
        task_key=task_key,
        scene=scene_name,
        env_scene=str(env_path),
        planning_urdf=str(assets.urdf_path),
        ocs2_info=str(assets.info_path or ""),
        created=_dt.datetime.now().isoformat(timespec="seconds"),
    )
    report.notes.extend(assets.notes)
    n_aabb = sum(1 for o in world.obstacles if o.kind == "aabb")
    report.notes.append(
        f"scene: {len(world.obstacles)} colliders ({n_aabb} as AABB), {len(world.bodies)} movable bodies, "
        f"{len(world.visual_points)} visual surface samples"
    )
    report.notes.extend(n for n in world.notes if "AABB" not in n)
    from robot_action_composer.task_runtime.context import SegmentContext  # noqa: PLC0415

    allowed = _merged_queue_allowed_keys()
    seg_mode = "chain" if is_chain_task(task_entry) else ("batch" if scene_name == "__all__" else "single")
    for idx, (tkey, sname) in enumerate(seg_list):
        entry = tasks[tkey]
        if scene_name == "__all__" and idx > 0:
            dry = DryRun(world=world, model=model, robot_cfg=robot_cfg, cfg=cfg, custom_locked=dry.custom_locked)
            world.overrides.clear()
        if isinstance(entry.get("stream"), Mapping) and str(entry["stream"].get("mode") or "").strip().lower() == "workzone":
            from robot_action_composer.preflight.usd_world import T_to_pose  # noqa: PLC0415
            from robot_action_composer.task_runtime.object_binding import load_leaf_meta_objects, merge_objects_registry  # noqa: PLC0415
            from robot_action_composer.task_runtime.stream.models import parse_stream_config  # noqa: PLC0415
            from robot_action_composer.task_runtime.stream.scheduler import StreamScheduler  # noqa: PLC0415
            from robot_action_composer.task_runtime.stream.template import build_job_runtime  # noqa: PLC0415
            from robot_action_composer.task_runtime.stream.world_state import WorldStateObserver  # noqa: PLC0415

            scfg = parse_stream_config(entry, scene=sname)
            cdir = entry.get("_config_dir")
            meta_o = load_leaf_meta_objects(cdir) if cdir else {}
            sc_o = ((entry.get("scene_presets") or {}).get(sname) or {}).get("objects")
            objs_reg = merge_objects_registry(meta_objects=meta_o, task_objects=entry.get("objects"), scene_objects=sc_o)

            class _UsdBackend:
                def get_entity_pose_world(self, p: str, **_kw: Any) -> Any:
                    return T_to_pose(world.world_T(p))

                def get_entity_poses_world(self, ps: list[str], **_kw: Any) -> dict[str, Any]:
                    out: dict[str, Any] = {}
                    for p in ps:
                        try:
                            pos, quat = T_to_pose(world.world_T(p))
                            out[p] = (pos, quat, 0.0)
                        except Exception:
                            pass
                    return out

                def list_prims(self, prefix: str, **_kw: Any) -> dict[str, list[str]]:
                    return {"links": [b for b in world.bodies if b.startswith(prefix)]}

            t_clk = [0.0]
            obs = WorldStateObserver(
                scfg,
                objects=objs_reg,
                base_link_entity_path=base_path,
                backend=_UsdBackend(),  # type: ignore[arg-type]
                clock_fn=lambda: t_clk[0],
            )
            obs.observe()
            t_clk[0] = (scfg.workzone.settle_s if scfg.workzone else 0.0) + 1.0
            snap = obs.observe()
            job = StreamScheduler(scfg, robot_key=rkey).next_job(snap, 1)
            if job is None:
                raise RuntimeError(f"preflight workzone found no item inside {scfg.workzone.zone_id!r} ROI")
            runtime, merged_queue = build_job_runtime(
                entry, scene=sname, job=job, item_pool=scfg.items, allowed=allowed
            )
            report.notes.append(
                f"workzone job preview: item={job.item.key} waybill={job.bindings.get('waybill_state')} "
                f"cos_z={job.bindings.get('waybill_cos_z')}"
            )
        else:
            runtime, merged_queue = _build_runtime_for_scene(task_entry=entry, scene=sname, allowed=allowed)
        judge_spec = resolve_task_judge_spec(entry, scene=sname)
        evaluator = make_judge_evaluator(runtime.objects, runtime.active_object) if judge_spec.enabled else None
        seg_ctx = SegmentContext(
            index=idx,
            total=len(seg_list),
            same_task_as_prev=(idx > 0 and seg_list[idx - 1][0] == tkey),
            same_task_as_next=(idx + 1 < len(seg_list) and seg_list[idx + 1][0] == tkey),
            mode=seg_mode,
        )
        seg = dry.run_segment(
            task_entry=entry,
            scene=sname,
            runtime=runtime,
            merged_queue=merged_queue,
            judge_rules=judge_spec.rules if judge_spec.enabled else (),
            judge_eval=evaluator,
            segment=seg_ctx,
        )
        report.segments.append(seg)
    report.elapsed_s = time.monotonic() - t0
    return report


def default_report_path(project_root: Path, task_key: str, scene: str) -> Path:
    safe = f"{task_key}__{scene}".replace("/", "_")
    return project_root / ".diag" / "preflight" / f"{safe}.json"


def write_segment_states(report: PreflightReport, project_root: Path) -> list[Path]:
    """Predicted object poses at every segment start (input for ``--restore-state``)."""
    out_dir = project_root / ".diag" / "preflight" / "states"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, seg in enumerate(report.segments, 1):
        p = out_dir / f"{report.task_key}__{i:02d}_{seg.task}_{seg.scene}.json"
        p.write_text(
            json.dumps(
                {
                    "schema_version": "rac.world_state.v1",
                    "source": "preflight",
                    "task_key": seg.task,
                    "scene": seg.scene,
                    "bodies": seg.start_state.get("bodies", []),
                    "robot_base": seg.start_state.get("robot_base"),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        paths.append(p)
    return paths


__all__ = ["PreflightReport", "default_report_path", "run_preflight", "write_segment_states"]
