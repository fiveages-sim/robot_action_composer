"""Offline re-judging of Pass-1 recordings (``stage_track.npz`` + ``cues.json``).

Re-evaluates ``place`` / ``rotation`` rules from a recorded take using the same
observation-window state machine and predicates as the online async judge, without
re-running physics.  Robot-state inputs (gripper fractions at block end, reference
object poses, block timestamps) come from the online ``report.json`` ``judge_trace``.
Rule thresholds can be re-tuned through ``rule_overrides`` or the current task YAML.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import datetime as _dt
import json
import math
from pathlib import Path
import statistics
from typing import Any

import numpy as np

from robot_action_composer.task_runtime.judge import (
    TaskJudgeRule,
    evaluate_place_predicate,
    evaluate_rotation_angle,
    format_place_summary,
    rule_uses_window,
)
from robot_action_composer.task_runtime.judge_observer import (
    ObservationWindow,
    SettleParams,
    apply_settle_policy,
)

REJUDGE_SCHEMA_VERSION = "rac.rejudge.v1"
_RANK = {"PASS": 0, "WARN": 1, "FAIL": 2}

Vec3 = tuple[float, float, float]
QuatXyzw = tuple[float, float, float, float]


class RecordedTrack:
    """Nearest/linear lookup of recorded rigid-body poses on the take sim-time axis."""

    def __init__(self, take_dir: str | Path) -> None:
        take = Path(take_dir).expanduser().resolve()
        data = np.load(take / "stage_track.npz", allow_pickle=True)
        self.paths = [str(p) for p in data["paths"]]
        self._index = {p: i for i, p in enumerate(self.paths)}
        self.times = np.asarray(data["sim_times"], dtype=np.float64)
        self.transforms = np.asarray(data["transforms"], dtype=np.float64)
        cues_raw = json.loads((take / "cues.json").read_text(encoding="utf-8"))
        self.meta: dict[str, Any] = dict(cues_raw.get("meta") or {})
        self.cues: list[dict[str, Any]] = list(cues_raw.get("cues") or [])
        self.take_dir = take

    @property
    def t_start(self) -> float:
        return float(self.times[0]) if len(self.times) else 0.0

    @property
    def t_end(self) -> float:
        return float(self.times[-1]) if len(self.times) else 0.0

    def __contains__(self, prim: object) -> bool:
        return isinstance(prim, str) and prim in self._index

    def pose_at(self, prim: str, t: float) -> tuple[Vec3, QuatXyzw] | None:
        idx = self._index.get(prim)
        if idx is None or not len(self.times):
            return None
        t = min(max(t, float(self.times[0])), float(self.times[-1]))
        j = int(np.searchsorted(self.times, t))
        j = min(max(j, 0), len(self.times) - 1)
        if j > 0 and abs(self.times[j - 1] - t) <= abs(self.times[j] - t):
            j -= 1
        row = self.transforms[j, idx]
        return (float(row[0]), float(row[1]), float(row[2])), (
            float(row[3]),
            float(row[4]),
            float(row[5]),
            float(row[6]),
        )

    def ros_offset_s(self) -> float:
        """``ros_sim_time - take_sim_time`` (constant per take); 0 when unavailable."""
        diffs = [
            float(c["ros_sim_time"]) - float(c["sim_time"])
            for c in self.cues
            if isinstance(c.get("ros_sim_time"), (int, float)) and isinstance(c.get("sim_time"), (int, float))
        ]
        return float(statistics.median(diffs)) if diffs else 0.0


def _rule_from_trace(
    tr: Mapping[str, Any],
    *,
    task_rules: Mapping[tuple[str, str], TaskJudgeRule] | None,
    rule_overrides: Mapping[str, Mapping[str, Any]] | None,
) -> TaskJudgeRule:
    name = str(tr.get("rule") or "")
    base = (task_rules or {}).get((str(tr.get("task_key") or ""), name)) or (task_rules or {}).get(("", name))
    params = dict(base.params) if base is not None else dict(tr.get("params") or {})
    if rule_overrides and name in rule_overrides:
        params.update(dict(rule_overrides[name]))
    return TaskJudgeRule(
        name=name,
        after_block=str(base.after_block if base is not None else tr.get("after_block") or ""),
        check=(base.check if base is not None else str(tr.get("check") or "place")),  # type: ignore[arg-type]
        object_key=(base.object_key if base is not None else (tr.get("object_key") or None)),
        arms=tuple(base.arms if base is not None else (tr.get("arms") or ("left", "right"))),
        params=params,
    )


def rejudge_take(
    take_dir: str | Path,
    reports: Sequence[Mapping[str, Any]],
    *,
    rule_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    task_rules: Mapping[tuple[str, str], TaskJudgeRule] | None = None,
    sample_hz: float | None = None,
) -> dict[str, Any]:
    """Re-evaluate window/object rules of ``reports`` against the recorded take."""
    track = RecordedTrack(take_dir)
    offset = track.ros_offset_s()
    results: list[dict[str, Any]] = []
    overall = "PASS"
    for rep in reports:
        for tr in rep.get("judge_trace") or ():
            if not isinstance(tr, Mapping):
                continue
            rule = _rule_from_trace(tr, task_rules=task_rules, rule_overrides=rule_overrides)
            online_status = str(tr.get("status") or "") or None
            prim = str(tr.get("object_prim") or "")
            entry: dict[str, Any] = {
                "task_key": rep.get("task_key"),
                "scene": rep.get("scene"),
                "rule": rule.name,
                "check": rule.check,
                "block": tr.get("block"),
                "online_status": online_status,
                "online_settle": tr.get("settle"),
            }
            if rule.check == "undisturbed" and prim in track and tr.get("t0_sim") is not None:
                tb = tr.get("t_span_start_sim") if tr.get("t_span_start_sim") is not None else tr.get("t_block_start_sim")
                if tb is not None:
                    t_start = max(track.t_start, float(tb) - offset)
                    t_end = min(track.t_end, float(tr["t0_sim"]) - offset)
                    p0_q0 = track.pose_at(prim, t_start)
                    if p0_q0 is not None:
                        pos0, q0 = p0_q0
                        from robot_action_composer.task_runtime.judge import (  # noqa: PLC0415
                            _canonical_wrap_deg,
                            _quat_geodesic_deg,
                            _yaw_from_quat_xyzw,
                        )
                        yaw0 = _canonical_wrap_deg(math.degrees(_yaw_from_quat_xyzw(q0)))
                        peak_yaw = 0.0
                        peak_ori = 0.0
                        peak_pos = 0.0
                        dt_step = (1.0 / float(sample_hz)) if sample_hz else (1.0 / 60.0)
                        t_cur = t_start
                        while t_cur <= t_end + 1e-6:
                            pq = track.pose_at(prim, min(t_cur, t_end))
                            if pq is not None:
                                dy = abs(_canonical_wrap_deg(math.degrees(_yaw_from_quat_xyzw(pq[1])) - yaw0))
                                do = _quat_geodesic_deg(q0, pq[1])
                                dp = math.dist(pos0, pq[0])
                                peak_yaw = max(peak_yaw, dy)
                                peak_ori = max(peak_ori, do)
                                peak_pos = max(peak_pos, dp)
                            t_cur += dt_step
                        code = None
                        advice = None
                        if rule.params.get("max_yaw_delta_deg") is not None and peak_yaw > float(rule.params["max_yaw_delta_deg"]):
                            code = "UNINTENDED_OBJECT_COLLISION"
                            advice = f"60Hz offline peak_dyaw={peak_yaw:.2f}deg > tol={float(rule.params['max_yaw_delta_deg']):.2f}deg"
                        elif rule.params.get("max_orient_delta_deg") is not None and peak_ori > float(rule.params["max_orient_delta_deg"]):
                            code = "UNINTENDED_OBJECT_COLLISION"
                            advice = f"60Hz offline peak_dori={peak_ori:.2f}deg > tol={float(rule.params['max_orient_delta_deg']):.2f}deg"
                        elif rule.params.get("max_pos_delta_m") is not None and peak_pos > float(rule.params["max_pos_delta_m"]):
                            code = "UNINTENDED_OBJECT_COLLISION"
                            advice = f"60Hz offline peak_dpos={peak_pos:.4f}m > tol={float(rule.params['max_pos_delta_m']):.4f}m"
                        status = "FAIL" if code else "PASS"
                        entry.update(
                            offline_status=status,
                            offline_code=code,
                            summary=advice or f"undisturbed peak_dyaw={peak_yaw:.2f}deg peak_dpos={peak_pos * 1000.0:.1f}mm",
                            metrics={"peak_yaw_delta_deg": round(peak_yaw, 2), "peak_orient_delta_deg": round(peak_ori, 2), "peak_pos_delta_m": round(peak_pos, 4)},
                            changed=bool(online_status) and status != online_status,
                        )
                        results.append(entry)
                        overall = max(overall, status, key=lambda s: _RANK.get(s, 0))
                        continue
            if rule.check == "clearance" and tr.get("t0_sim") is not None:
                tb = tr.get("t_span_start_sim") if tr.get("t_span_start_sim") is not None else tr.get("t_block_start_sim")
                scene_usd = tr.get("scene_usd") or track.meta.get("scene_usd")
                robot_prims = [str(p) for p in (tr.get("robot_prims") or ()) if str(p) in track]
                obs_prims = [str(p) for p in (tr.get("obstacle_prims") or ()) if str(p)]
                dyn_prim = prim if (prim and prim in track) else None
                if tb is not None and scene_usd and robot_prims and (obs_prims or dyn_prim):
                    from robot_action_composer.task_runtime.judge_geometry import (  # noqa: PLC0415
                        evaluate_clearance_sample,
                        get_stage_geometry_cache,
                    )

                    cache = get_stage_geometry_cache(scene_usd)
                    excl_tokens = tuple(str(t) for t in (rule.params.get("exclude_mesh_tokens") or ()))
                    voxel_m = float(rule.params.get("voxel_m", 0.008))
                    robot_clouds = {}
                    for rp in robot_prims:
                        nested = [o for o in robot_prims if o != rp and o.startswith(rp.rstrip("/") + "/")]
                        robot_clouds[rp] = cache.get_link_point_cloud_local(
                            rp, exclude_subpaths=nested, exclude_mesh_tokens=excl_tokens, voxel_m=voxel_m
                        )
                    static_obs = [cache.get_static_obstacle(p) for p in obs_prims]
                    dyn_surf = cache.get_object_surface(dyn_prim) if dyn_prim else None
                    t_start = max(track.t_start, float(tb) - offset)
                    t_end = min(track.t_end, float(tr["t0_sim"]) - offset)
                    dt_step = (1.0 / float(sample_hz)) if sample_hz else (1.0 / 60.0)
                    min_mm = float("inf")
                    worst_r = None
                    worst_t = None
                    worst_ts = None
                    n_samples = 0
                    t_cur = t_start
                    while t_cur <= t_end + 1e-6:
                        ts = min(t_cur, t_end)
                        rposes = {}
                        for rp in robot_prims:
                            pq = track.pose_at(rp, ts)
                            if pq is not None:
                                rposes[rp] = pq
                        dyn_arg = None
                        if dyn_prim and dyn_surf is not None:
                            op = track.pose_at(dyn_prim, ts)
                            if op is not None:
                                dyn_arg = (dyn_prim, dyn_surf, op)
                        if rposes and (static_obs or dyn_arg is not None):
                            c_mm, wr, wt = evaluate_clearance_sample(
                                robot_clouds=robot_clouds,
                                robot_poses=rposes,
                                static_obstacles=static_obs,
                                dynamic_object=dyn_arg,
                            )
                            if math.isfinite(c_mm):
                                n_samples += 1
                                if c_mm < min_mm:
                                    min_mm = c_mm
                                    worst_r = wr
                                    worst_t = wt
                                    worst_ts = round(ts + offset, 4)
                        t_cur += dt_step
                    thresh = float(rule.params.get("min_clearance_mm", 5.0))
                    code = "CLEARANCE_VIOLATION" if (n_samples > 0 and min_mm < thresh) else None
                    status = "FAIL" if code else ("WARN" if n_samples == 0 else "PASS")
                    entry.update(
                        offline_status=status,
                        offline_code=code,
                        summary=(
                            f"60Hz offline clearance min={min_mm:+.2f}mm (thresh={thresh:.1f}mm, "
                            f"worst={worst_r} vs {worst_t})"
                        ),
                        metrics={
                            "min_clearance_mm": round(min_mm, 2) if math.isfinite(min_mm) else None,
                            "threshold_mm": round(thresh, 2),
                            "worst_robot_prim": worst_r,
                            "worst_target": worst_t,
                            "worst_t_sim": worst_ts,
                            "samples": n_samples,
                        },
                        changed=bool(online_status) and status != online_status,
                    )
                    results.append(entry)
                    overall = max(overall, status, key=lambda s: _RANK.get(s, 0))
                    continue
            if rule.check == "suction_contact" and prim in track and tr.get("t0_sim") is not None:
                scene_usd = tr.get("scene_usd") or track.meta.get("scene_usd")
                tcp_anchors = tr.get("tcp_anchors")
                if scene_usd and isinstance(tcp_anchors, Mapping) and tcp_anchors:
                    from robot_action_composer.task_runtime.judge_geometry import (  # noqa: PLC0415
                        DEFAULT_YSW_E70_CUP_OFFSETS_XY,
                        compose_pose_with_mat,
                        evaluate_suction_contact,
                        get_stage_geometry_cache,
                    )

                    cache = get_stage_geometry_cache(scene_usd)
                    surf = cache.get_object_surface(prim)
                    t0 = float(tr["t0_sim"]) - offset
                    obj_pose = track.pose_at(prim, t0)
                    if obj_pose is not None:
                        raw_off = rule.params.get("cup_offsets_xy")
                        cup_offsets = (
                            tuple((float(p[0]), float(p[1])) for p in raw_off)
                            if isinstance(raw_off, Sequence) and not isinstance(raw_off, (str, bytes))
                            else DEFAULT_YSW_E70_CUP_OFFSETS_XY
                        )
                        per_arm: dict[str, Any] = {}
                        fails: list[str] = []
                        for arm, info in tcp_anchors.items():
                            anc_p = str(info.get("anchor_prim") or "")
                            tcp_p = str(info.get("tcp_prim") or anc_p)
                            anc_pose = track.pose_at(anc_p, t0) if anc_p in track else None
                            if anc_pose is None:
                                fails.append(f"[{arm}] missing recorded pose {anc_p}")
                                continue
                            T_rel = cache.get_relative_transform(anc_p, tcp_p) if tcp_p != anc_p else None
                            tcp_pose = compose_pose_with_mat(anc_pose, T_rel) if T_rel is not None else anc_pose
                            am, ac, aa = evaluate_suction_contact(
                                surf,
                                obj_pose=obj_pose,
                                tcp_pose=tcp_pose,
                                cup_offsets_xy=cup_offsets,
                                cup_radius_m=float(rule.params.get("cup_radius_m", 0.010)),
                                max_tilt_deg=float(rule.params.get("max_tilt_deg", 8.0)),
                                max_normal_tilt_deg=(
                                    float(rule.params["max_normal_tilt_deg"])
                                    if rule.params.get("max_normal_tilt_deg") is not None
                                    else None
                                ),
                                max_cup_gap_mm=float(rule.params.get("max_cup_gap_mm", 6.5)),
                                min_cup_gap_mm=float(rule.params.get("min_cup_gap_mm", -5.0)),
                                max_mean_gap_mm=(
                                    float(rule.params.get("max_mean_gap_mm", 4.5))
                                    if rule.params.get("max_mean_gap_mm", 4.5) is not None
                                    else None
                                ),
                                min_cups_on_surface=(
                                    int(rule.params["min_cups_on_surface"])
                                    if rule.params.get("min_cups_on_surface") is not None
                                    else None
                                ),
                            )
                            per_arm[str(arm)] = am
                            if ac is not None:
                                fails.append(f"[{arm}] {aa}")
                        code = "SUCTION_CONTACT_INVALID" if fails else None
                        status = "FAIL" if code else "PASS"
                        entry.update(
                            offline_status=status,
                            offline_code=code,
                            summary=" | ".join(fails) if fails else "offline suction_contact OK",
                            metrics={"per_arm": per_arm},
                            changed=bool(online_status) and status != online_status,
                        )
                        results.append(entry)
                        overall = max(overall, status, key=lambda s: _RANK.get(s, 0))
                        continue
            if rule.check not in ("place", "rotation") or prim not in track or tr.get("t0_sim") is None:
                entry.update(offline_status=None, note="online_only (robot-state rule or object not recorded)")
                results.append(entry)
                if online_status:
                    overall = max(overall, online_status, key=lambda s: _RANK.get(s, 0))
                continue

            t0 = float(tr["t0_sim"]) - offset
            settle: dict[str, Any] | None = None
            if rule_uses_window(rule):
                default_poll = (1.0 / float(sample_hz)) if sample_hz else 0.10
                sp = SettleParams.from_rule_params(rule.params, default_poll_s=default_poll)
                win = ObservationWindow(key=rule.name, prim_path=prim, t0=t0, params=sp)
                online_settle = tr.get("settle") or {}
                trunc_t = (
                    t0 + float(online_settle.get("waited_s") or 0.0)
                    if online_settle.get("reason") == "truncated"
                    else None
                )
                t = t0
                while True:
                    if trunc_t is not None and t >= trunc_t:
                        win.truncate(trunc_t, track.pose_at(prim, trunc_t))
                        break
                    if t > track.t_end:
                        win.force("take_end", track.t_end)
                        break
                    if win.update(t, track.pose_at(prim, t)) is not None:
                        break
                    t += sp.poll_s
                pose_eval = win.last_pose or track.pose_at(prim, t0)
                settle = win.settle_info()
            else:
                pose_eval = track.pose_at(prim, t0)
            assert pose_eval is not None
            pos, quat = pose_eval

            grips = list(tr.get("grips") or [None, None]) + [None, None]
            if rule.check == "place":
                ref_raw = tr.get("reference_pose")
                ref_pose = (
                    (tuple(ref_raw[0]), tuple(ref_raw[1])) if isinstance(ref_raw, (list, tuple)) and len(ref_raw) == 2 else None
                )
                metrics, code, advice = evaluate_place_predicate(rule, pos, quat, ref_pose, grips[0], grips[1])  # type: ignore[arg-type]
                summary = advice if code else format_place_summary(metrics)
            else:
                tb = tr.get("t_block_start_sim")
                before = track.pose_at(prim, float(tb) - offset) if tb is not None else None
                if before is None:
                    entry.update(offline_status=None, note="online_only (no block-start time)")
                    results.append(entry)
                    continue
                metrics, code, advice = evaluate_rotation_angle(rule, before[1], quat)
                min_z = rule.params.get("min_z_m")
                if code is None and min_z is not None and pos[2] < float(min_z):
                    code = "TARGET_DROPPED"
                    advice = f"翻转期间物体高度 {pos[2]:.3f}m 低于 {float(min_z):.3f}m"
                summary = advice or f"angle={metrics.get('actual_angle_deg')}deg"
            status = "FAIL" if code else "PASS"
            status, code, advice, summary = apply_settle_policy(status, code, advice, summary or "", settle)
            entry.update(
                offline_status=status,
                offline_code=code,
                summary=summary,
                settle=settle,
                metrics=metrics,
                changed=bool(online_status) and status != online_status,
            )
            results.append(entry)
            overall = max(overall, status, key=lambda s: _RANK.get(s, 0))
    return {
        "schema_version": REJUDGE_SCHEMA_VERSION,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "take_dir": str(track.take_dir),
        "ros_offset_s": round(offset, 4),
        "status": overall,
        "rules_total": len(results),
        "rules_rejudged": sum(1 for r in results if r.get("offline_status")),
        "rules_changed": sum(1 for r in results if r.get("changed")),
        "rules": results,
    }


def discover_take_reports(take_dir: str | Path, reports_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Find ``report.json`` files written while the take was recording (async judge traces)."""
    track_meta = json.loads((Path(take_dir) / "cues.json").read_text(encoding="utf-8")).get("meta") or {}
    root = Path(reports_dir) if reports_dir else Path(take_dir).expanduser().resolve().parents[1] / "runs"
    if not root.is_dir():
        return []
    try:
        t_start = _dt.datetime.fromisoformat(str(track_meta.get("started_at")))
        t_end = _dt.datetime.fromisoformat(str(track_meta.get("finished_at")))
    except (TypeError, ValueError):
        t_start = t_end = None
    out: list[dict[str, Any]] = []
    for p in sorted(root.rglob("report.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(data, Mapping) or not data.get("judge_trace"):
            continue
        if t_start is not None and t_end is not None:
            try:
                created = _dt.datetime.fromisoformat(str(data.get("created")))
            except (TypeError, ValueError):
                continue
            if not (t_start - _dt.timedelta(seconds=5) <= created <= t_end + _dt.timedelta(seconds=120)):
                continue
        item = dict(data)
        item["_report_path"] = str(p)
        out.append(item)
    return out


__all__ = ["REJUDGE_SCHEMA_VERSION", "RecordedTrack", "discover_take_reports", "rejudge_take"]
