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
