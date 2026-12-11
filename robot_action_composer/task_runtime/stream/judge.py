"""Structured per-phase and per-job evaluation (Stream Judge) for crate orchestration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Literal

from robot_action_composer.task_runtime.pallet_grid import cell_center, parent_xy
from robot_action_composer.task_runtime.stream.models import (
    JudgePolicySpec,
    StreamJob,
    WorldSnapshot,
)

JudgeStatus = Literal["PASS", "WARN", "FAIL"]
_STATUS_ORDER: dict[JudgeStatus, int] = {"PASS": 0, "WARN": 1, "FAIL": 2}


class JudgeAbortError(RuntimeError):
    """Raised when ``fail_fast_on_phase_fail`` is enabled and a phase check fails."""


@dataclass(frozen=True)
class JudgeCheckResult:
    """Evaluation outcome for a single execution phase or final placement."""

    phase: str
    status: JudgeStatus
    summary: str
    metrics: dict[str, Any]
    offenders: tuple[dict[str, Any], ...] = ()
    failure_code: str | None = None
    advice: str | None = None


@dataclass(frozen=True)
class JobJudgeReport:
    """Full judge scorecard for one streaming job."""

    job_idx: int
    item_key: str
    pick_mode: str
    slide_in_arm: str
    source_zone: str
    pick_slot: tuple[int, int]
    pick_layer: int
    sink_zone: str
    place_slot: tuple[int, int]
    place_layer: int
    execution_ok: bool
    execution_reason: str
    status: JudgeStatus
    checks: tuple[JudgeCheckResult, ...]
    stage_telemetry: tuple[dict[str, Any], ...]
    final_placement: dict[str, Any]
    max_non_target_shift_xy_m: float
    max_non_target_shift_z_m: float
    diagnosis: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RunJudgeReport:
    """Aggregated judge summary across an entire streaming run."""

    total_jobs: int
    passed_jobs: int
    warned_jobs: int
    failed_jobs: int
    jobs: tuple[JobJudgeReport, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write_json(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    def format_summary(self) -> str:
        worst_dist_xy = 0.0
        worst_dist_job: int | None = None
        worst_place_xy = 0.0
        worst_place_job: int | None = None
        for rep in self.jobs:
            if rep.max_non_target_shift_xy_m >= worst_dist_xy and self.jobs:
                worst_dist_xy = rep.max_non_target_shift_xy_m
                worst_dist_job = rep.job_idx
            err_xy = rep.final_placement.get("err_xy_m")
            if isinstance(err_xy, (int, float)) and float(err_xy) >= worst_place_xy:
                worst_place_xy = float(err_xy)
                worst_place_job = rep.job_idx
        extras: list[str] = []
        if worst_dist_job is not None:
            extras.append(f"worst_other_dxy={worst_dist_xy * 1000.0:.1f}mm(job#{worst_dist_job})")
        if worst_place_job is not None:
            extras.append(f"worst_place_err_xy={worst_place_xy * 1000.0:.1f}mm(job#{worst_place_job})")
        extra_str = (" " + " ".join(extras)) if extras else ""
        return (
            f"[Judge] Run Summary: total={self.total_jobs} "
            f"pass={self.passed_jobs} warn={self.warned_jobs} fail={self.failed_jobs}"
            f"{extra_str}"
        )


def _worst_status(*statuses: JudgeStatus) -> JudgeStatus:
    best: JudgeStatus = "PASS"
    for st in statuses:
        if _STATUS_ORDER[st] > _STATUS_ORDER[best]:
            best = st
    return best


def _upright_cos(quat_xyzw: Sequence[float]) -> float:
    qx, qy = float(quat_xyzw[0]), float(quat_xyzw[1])
    return max(-1.0, min(1.0, 1.0 - 2.0 * (qx * qx + qy * qy)))


def _tilt_deg(quat_xyzw: Sequence[float]) -> float:
    return math.degrees(math.acos(_upright_cos(quat_xyzw)))


def _non_target_shifts(
    before: Mapping[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]],
    after: Mapping[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]],
    *,
    target_key: str,
    cfg: JudgePolicySpec,
) -> tuple[JudgeStatus, float, float, tuple[dict[str, Any], ...]]:
    max_dxy = 0.0
    max_dz = 0.0
    status: JudgeStatus = "PASS"
    offenders: list[dict[str, Any]] = []

    for key, (pos_b, _q_b) in before.items():
        if key == target_key:
            continue
        after_entry = after.get(key)
        if after_entry is None:
            continue
        pos_a = after_entry[0]
        dxy = math.hypot(float(pos_a[0]) - float(pos_b[0]), float(pos_a[1]) - float(pos_b[1]))
        dz = abs(float(pos_a[2]) - float(pos_b[2]))
        if dxy > max_dxy:
            max_dxy = dxy
        if dz > max_dz:
            max_dz = dz
        item_status: JudgeStatus = "PASS"
        if dxy >= cfg.disturbance_fail_xy_m or dz >= cfg.disturbance_fail_z_m:
            item_status = "FAIL"
        elif dxy >= cfg.disturbance_warn_xy_m or dz >= cfg.disturbance_warn_z_m:
            item_status = "WARN"
        if item_status != "PASS":
            status = _worst_status(status, item_status)
            offenders.append(
                {
                    "item": key,
                    "status": item_status,
                    "dxy_m": round(dxy, 5),
                    "dz_m": round(dz, 5),
                    "delta_xyz_m": [
                        round(float(pos_a[0]) - float(pos_b[0]), 5),
                        round(float(pos_a[1]) - float(pos_b[1]), 5),
                        round(float(pos_a[2]) - float(pos_b[2]), 5),
                    ],
                }
            )
    offenders.sort(key=lambda o: max(o["dxy_m"], o["dz_m"]), reverse=True)
    return status, max_dxy, max_dz, tuple(offenders)


def _snapshot_item_poses(
    observer: Any,
    prims_by_key: Mapping[str, str],
    fallback_snap: WorldSnapshot,
) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]]:
    """Read lightweight world poses for all tracked items (sim batch first, observer fallback)."""
    prims = [p for p in prims_by_key.values() if p]
    sim_fn = getattr(observer, "_sim", None)
    if callable(sim_fn) and prims:
        try:
            poses = sim_fn().get_entity_poses_world(prims)
            out: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = {}
            for key, prim in prims_by_key.items():
                entry = poses.get(prim)
                if entry is not None:
                    pos, quat = entry[0], entry[1]
                    out[key] = (
                        (float(pos[0]), float(pos[1]), float(pos[2])),
                        (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
                    )
            if out:
                return out
        except Exception:
            pass

    obs_fn = getattr(observer, "observe", None)
    if callable(obs_fn):
        try:
            snap = obs_fn()
            return {
                k: (
                    (float(it.position[0]), float(it.position[1]), float(it.position[2])),
                    (
                        float(it.orientation[0]),
                        float(it.orientation[1]),
                        float(it.orientation[2]),
                        float(it.orientation[3]),
                    ),
                )
                for k, it in snap.items.items()
            }
        except Exception:
            pass

    return {
        k: (
            (float(it.position[0]), float(it.position[1]), float(it.position[2])),
            (
                float(it.orientation[0]),
                float(it.orientation[1]),
                float(it.orientation[2]),
                float(it.orientation[3]),
            ),
        )
        for k, it in fallback_snap.items.items()
    }


def _single_item_pose(
    observer: Any,
    *,
    prim_path: str,
    item_key: str,
    fallback_snap: WorldSnapshot,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]] | None:
    sim_fn = getattr(observer, "_sim", None)
    if callable(sim_fn) and prim_path:
        try:
            poses = sim_fn().get_entity_poses_world([prim_path])
            entry = poses.get(prim_path)
            if entry is not None:
                p, q = entry[0], entry[1]
                return (
                    (float(p[0]), float(p[1]), float(p[2])),
                    (float(q[0]), float(q[1]), float(q[2]), float(q[3])),
                )
        except Exception:
            pass
    obs_fn = getattr(observer, "observe", None)
    if callable(obs_fn):
        try:
            snap = obs_fn()
            it = snap.items.get(item_key)
            if it is not None:
                return (
                    (float(it.position[0]), float(it.position[1]), float(it.position[2])),
                    (
                        float(it.orientation[0]),
                        float(it.orientation[1]),
                        float(it.orientation[2]),
                        float(it.orientation[3]),
                    ),
                )
        except Exception:
            pass
    it_fb = fallback_snap.items.get(item_key)
    if it_fb is None:
        return None
    return (
        (float(it_fb.position[0]), float(it_fb.position[1]), float(it_fb.position[2])),
        (
            float(it_fb.orientation[0]),
            float(it_fb.orientation[1]),
            float(it_fb.orientation[2]),
            float(it_fb.orientation[3]),
        ),
    )


def _gripper_open_fractions(interface: Any) -> tuple[float | None, float | None]:
    """Read live [0, 1] open fraction (0=closed, 1=open) for left & right grippers."""
    if interface is None:
        return None, None

    latest_js = getattr(interface, "latest_joint_state", None)
    raw_by_side: dict[str, float] = {}
    if isinstance(latest_js, Mapping):
        names = latest_js.get("names") or latest_js.get("name") or ()
        positions = latest_js.get("positions") or latest_js.get("position") or ()
        for jname, jpos in zip(names, positions):
            lname = str(jname).lower()
            if "gripper" not in lname:
                continue
            if "left_" in lname or lname.startswith("left"):
                raw_by_side["left"] = float(jpos)
            elif "right_" in lname or lname.startswith("right"):
                raw_by_side["right"] = float(jpos)

    out: dict[str, float | None] = {"left": None, "right": None}
    for side in ("left", "right"):
        handler = getattr(interface, f"{side}_gripper_handler", None)
        pos = raw_by_side.get(side)
        if pos is None and handler is not None:
            hist = getattr(handler, "position_history", None)
            if hist:
                try:
                    pos = float(hist[-1])
                except (TypeError, ValueError):
                    pos = None
        if pos is None or handler is None:
            continue
        cfg = getattr(handler, "config", None)
        lo = getattr(cfg, "gripper_min_position", None)
        hi = getattr(cfg, "gripper_max_position", None)
        if lo is None or hi is None or abs(float(hi) - float(lo)) <= 1e-9:
            continue
        frac = (float(pos) - float(lo)) / (float(hi) - float(lo))
        out[side] = max(0.0, min(1.0, round(frac, 4)))
    return out["left"], out["right"]


def _arm_ee_z(interface: Any) -> tuple[float | None, float | None]:
    if interface is None:
        return None, None
    vals: list[float | None] = []
    for attr in ("left_arm_handler", "right_arm_handler"):
        handler = getattr(interface, attr, None)
        if handler is None or not callable(getattr(handler, "get_pose", None)):
            vals.append(None)
            continue
        try:
            pose = handler.get_pose()
            vals.append(float(pose.position.z) if pose is not None else None)
        except Exception:
            vals.append(None)
    return vals[0], vals[1]


def _classify_phase(block_id: str) -> str:
    bid = block_id.strip().lower()
    if bid == "retract_for_nav":
        return "pre_nav"
    if bid.startswith("pre_pick"):
        return "pre_pick"
    if bid == "bimanual_pick_handles":
        return "grasp"
    if bid in ("coupled_hands_lift", "bimanual_pick", "pick_crate"):
        return "pick"
    if bid in ("retract_after_place", "retract"):
        return "retract"
    if bid.startswith("nav_to_pallet"):
        return "approach"
    if bid.startswith("nav_to_place") or "to_place" in bid:
        return "transit"
    if bid.startswith("place_on_pallet") or bid == "place":
        return "place"
    return bid or "block"


def _job_pick_mode(job: StreamJob) -> str:
    b = job.bindings or {}
    if b.get("can_bimanual_pick") or b.get("bimanual_direct_pick"):
        return "bimanual"
    first_arm = b.get("first_arm")
    if first_arm:
        pull_flag = "yes" if b.get("needs_lateral_pull", True) else "no"
        return f"{first_arm}-first/pull={pull_flag}"
    return "bimanual"


def _job_slide_in_arm(job: StreamJob) -> str:
    return str((job.bindings or {}).get("place_slide_in_arm") or "none")


class StreamJobJudge:
    """Tracks per-phase and per-stage ground-truth telemetry during one streaming job."""

    def __init__(
        self,
        *,
        job_idx: int,
        job: StreamJob,
        initial_snapshot: WorldSnapshot,
        observer: Any,
        config: JudgePolicySpec,
        item_height_m: float,
        interface: Any = None,
    ) -> None:
        self._job_idx = int(job_idx)
        self._job = job
        self._initial_snapshot = initial_snapshot
        self._obs = observer
        self._cfg = config
        self._item_height = float(item_height_m)
        self._interface = interface

        self._target_key = job.item.key
        self._target_prim = job.item.prim_path
        self._prims_by_key: dict[str, str] = {
            k: it.prim_path for k, it in initial_snapshot.items.items() if it.prim_path
        }
        self._phase_start_poses = _snapshot_item_poses(
            observer, self._prims_by_key, initial_snapshot
        )
        init_target = self._phase_start_poses.get(self._target_key)
        self._target_initial_pos = init_target[0] if init_target is not None else job.item.position
        self._pick_lifted_z: float | None = None

        self._checks: list[JudgeCheckResult] = []
        self._stage_telemetry: list[dict[str, Any]] = []
        self._prev_place_target_pos: tuple[float, float, float] | None = None
        self._prev_place_ee_z: tuple[float | None, float | None] = (None, None)
        self._spread_drag_status: JudgeStatus = "PASS"
        self._spread_drag_metrics: dict[str, Any] = {}
        self._release_peak_grip: dict[str, float] = {"left": 0.0, "right": 0.0}
        self._release_open_phase_active: bool = False

    def on_stage_end(
        self,
        stage_name: str,
        left_arrive: Mapping[str, Any],
        right_arrive: Mapping[str, Any],
    ) -> None:
        """Observe ``PlaceRel-*`` sub-stage gripper opening, spread drag, and Z plunge."""
        if not stage_name.startswith("PlaceRel-"):
            return

        l_grip, r_grip = _gripper_open_fractions(self._interface)
        l_ee_z, r_ee_z = _arm_ee_z(self._interface)
        t_pose = _single_item_pose(
            self._obs,
            prim_path=self._target_prim,
            item_key=self._target_key,
            fallback_snap=self._initial_snapshot,
        )
        t_pos = t_pose[0] if t_pose is not None else None
        tilt = _tilt_deg(t_pose[1]) if t_pose is not None else None

        drag_xy: float | None = None
        if t_pos is not None and self._prev_place_target_pos is not None:
            drag_xy = math.hypot(
                float(t_pos[0]) - float(self._prev_place_target_pos[0]),
                float(t_pos[1]) - float(self._prev_place_target_pos[1]),
            )

        ee_dz_l: float | None = None
        ee_dz_r: float | None = None
        if l_ee_z is not None and self._prev_place_ee_z[0] is not None:
            ee_dz_l = float(l_ee_z) - float(self._prev_place_ee_z[0])
        if r_ee_z is not None and self._prev_place_ee_z[1] is not None:
            ee_dz_r = float(r_ee_z) - float(self._prev_place_ee_z[1])

        self._stage_telemetry.append(
            {
                "stage": stage_name,
                "l_grip": l_grip,
                "r_grip": r_grip,
                "l_ee_z_m": round(l_ee_z, 5) if l_ee_z is not None else None,
                "r_ee_z_m": round(r_ee_z, 5) if r_ee_z is not None else None,
                "ee_dz_l_m": round(ee_dz_l, 5) if ee_dz_l is not None else None,
                "ee_dz_r_m": round(ee_dz_r, 5) if ee_dz_r is not None else None,
                "target_drag_xy_m": round(drag_xy, 5) if drag_xy is not None else None,
                "target_tilt_deg": round(tilt, 2) if tilt is not None else None,
                "left_ok": bool(left_arrive.get("ok", True)) if isinstance(left_arrive, Mapping) else None,
                "right_ok": bool(right_arrive.get("ok", True)) if isinstance(right_arrive, Mapping) else None,
            }
        )

        # Detect workflow anomaly: gripper opened at release then re-closed before spreading outward.
        if any(tok in stage_name for tok in ("OuterBumperClose", "BumperPush", "BumperClearOut")):
            self._release_open_phase_active = False
        elif any(tok in stage_name for tok in ("ReleaseOpen", "ReleaseUnclamp", "UnhookDrop", "Spread")):
            self._release_open_phase_active = True

        if self._release_open_phase_active:
            for side, cur, dz_val in (("left", l_grip, ee_dz_l), ("right", r_grip, ee_dz_r)):
                if cur is None:
                    continue
                peak = self._release_peak_grip[side]
                if peak >= 0.25 and (peak - cur) >= 0.15:
                    dz_str = "NA" if dz_val is None else f"{dz_val * 1000.0:+.1f}mm"
                    summary = f"{side}_grip re-closed before spread ({peak:.2f} -> {cur:.2f}, ee_dz={dz_str})"
                    advice = (
                        "夹爪松开后尚未向两侧张开就重新闭合（多由释放阶段 Z 轴下压/卡滞或夹爪指令冲突引起）；"
                        "检查 PlaceRel-2* 阶段是否下压、增大 place_clearance 至 >=0.0 或移除下压动作后再外张。"
                    )
                    self._checks.append(
                        JudgeCheckResult(
                            phase=f"stage:{stage_name}",
                            status="FAIL",
                            summary=summary,
                            metrics={
                                "side": side,
                                "peak_grip": round(peak, 4),
                                "current_grip": round(cur, 4),
                                "ee_dz_m": round(dz_val, 5) if dz_val is not None else None,
                            },
                            failure_code="GRIPPER_RECLOSED_BEFORE_SPREAD",
                            advice=advice,
                        )
                    )
                    if self._cfg.fail_fast_on_phase_fail:
                        raise JudgeAbortError(
                            f"[Judge] ABORT {stage_name} [GRIPPER_RECLOSED_BEFORE_SPREAD]: "
                            f"{summary} | advice: {advice}"
                        )
                self._release_peak_grip[side] = max(peak, cur)

        # SpreadClearOpen / SpreadOpen check: catch crate drag and Z-plunge relative to ReleaseUnclamp3.
        if "SpreadClearOpen" in stage_name or "SpreadOpen" in stage_name:
            drag_status: JudgeStatus = "PASS"
            if drag_xy is not None:
                if drag_xy >= self._cfg.spread_drag_fail_xy_m:
                    drag_status = "FAIL"
                elif drag_xy >= self._cfg.spread_drag_warn_xy_m:
                    drag_status = "WARN"

            dz_vals = [v for v in (ee_dz_l, ee_dz_r) if v is not None]
            min_dz = min(dz_vals) if dz_vals else None
            plunge_warn = (
                min_dz is not None and min_dz < -abs(self._cfg.max_z_plunge_during_spread_m)
            )
            if plunge_warn and drag_status == "PASS":
                drag_status = "WARN"

            # Check non-sliding hand opened during SpreadClearOpen (or both if slide=="none").
            slide = _job_slide_in_arm(self._job).lower()
            open_vals: list[float] = []
            if slide != "left" and l_grip is not None:
                open_vals.append(l_grip)
            if slide != "right" and r_grip is not None:
                open_vals.append(r_grip)
            if open_vals:
                min_open = min(open_vals)
                if min_open < self._cfg.grip_open_fail_min:
                    drag_status = _worst_status(drag_status, "FAIL")
                elif min_open < self._cfg.grip_open_warn_min:
                    drag_status = _worst_status(drag_status, "WARN")

            self._spread_drag_status = _worst_status(self._spread_drag_status, drag_status)
            self._spread_drag_metrics = {
                "spread_drag_xy_m": round(drag_xy, 5) if drag_xy is not None else None,
                "spread_ee_dz_m": round(min_dz, 5) if min_dz is not None else None,
                "spread_l_grip": l_grip,
                "spread_r_grip": r_grip,
            }
            if drag_status == "FAIL":
                if open_vals and min(open_vals) < self._cfg.grip_open_fail_min:
                    st_code = "GRIPPER_NOT_OPEN_BEFORE_SPREAD"
                    st_advice = (
                        "夹爪未充分张开即开始向两侧外张；检查 place_clearance 是否压紧提手、"
                        "增加 release_unclamp_half 微外张或等待夹爪完全张开后再执行 Spread。"
                    )
                else:
                    st_code = "SPREAD_DRAG_OR_TIP"
                    st_advice = (
                        "向两侧外张时挂拖箱子；检查外张阶段 Z 轴是否保持 (hold_current_z)、"
                        "夹爪开度是否接近 1.00，或调整 release_unclamp_half。"
                    )
                st_summary = (
                    f"L_grip={'NA' if l_grip is None else f'{l_grip:.2f}'} "
                    f"R_grip={'NA' if r_grip is None else f'{r_grip:.2f}'} "
                    f"drag={'NA' if drag_xy is None else f'{drag_xy * 1000.0:.1f}mm'}"
                )
                self._checks.append(
                    JudgeCheckResult(
                        phase=f"stage:{stage_name}",
                        status="FAIL",
                        summary=st_summary,
                        metrics=dict(self._spread_drag_metrics),
                        failure_code=st_code,
                        advice=st_advice,
                    )
                )
                if self._cfg.fail_fast_on_phase_fail:
                    raise JudgeAbortError(
                        f"[Judge] ABORT {stage_name} [{st_code}]: {st_summary} | advice: {st_advice}"
                    )

        if t_pos is not None:
            self._prev_place_target_pos = t_pos
        self._prev_place_ee_z = (l_ee_z, r_ee_z)

    def on_block_end(self, block_id: str, ctx: Any = None) -> JudgeCheckResult:
        """Evaluate non-target disturbance and phase-specific post-conditions."""
        del ctx
        phase = _classify_phase(block_id)
        after_poses = _snapshot_item_poses(
            self._obs, self._prims_by_key, self._initial_snapshot
        )
        shift_status, max_dxy, max_dz, offenders = _non_target_shifts(
            self._phase_start_poses,
            after_poses,
            target_key=self._target_key,
            cfg=self._cfg,
        )

        status: JudgeStatus = shift_status
        metrics: dict[str, Any] = {
            "block_id": block_id,
            "other_max_dxy_m": round(max_dxy, 5),
            "other_max_dz_m": round(max_dz, 5),
        }
        notes: list[str] = [
            f"other_max_dxy={max_dxy * 1000.0:.1f}mm",
            f"other_max_dz={max_dz * 1000.0:.1f}mm",
        ]

        t_before = self._phase_start_poses.get(self._target_key)
        t_after = after_poses.get(self._target_key)

        if phase == "approach" and t_before is not None and t_after is not None:
            t_dxy = math.hypot(
                t_after[0][0] - t_before[0][0], t_after[0][1] - t_before[0][1]
            )
            metrics["target_bump_xy_m"] = round(t_dxy, 5)
            notes.append(f"target_dxy={t_dxy * 1000.0:.1f}mm")
            if t_dxy >= self._cfg.disturbance_fail_xy_m:
                status = _worst_status(status, "FAIL")
            elif t_dxy >= self._cfg.disturbance_warn_xy_m:
                status = _worst_status(status, "WARN")

        elif phase == "pick" and t_after is not None:
            lift_dz = float(t_after[0][2]) - float(self._target_initial_pos[2])
            self._pick_lifted_z = float(t_after[0][2])
            up_cos = _upright_cos(t_after[1])
            tilt = _tilt_deg(t_after[1])
            metrics.update(
                {
                    "target_lift_dz_m": round(lift_dz, 5),
                    "target_upright_cos": round(up_cos, 4),
                    "target_tilt_deg": round(tilt, 2),
                }
            )
            notes.append(f"target_dz={lift_dz:+.3f}m tilt={tilt:.1f}deg")
            if lift_dz < self._cfg.target_lift_min_m or up_cos < self._cfg.target_upright_cos_min:
                status = _worst_status(status, "FAIL")

        elif phase == "transit" and t_after is not None:
            abs_z = float(t_after[0][2])
            up_cos = _upright_cos(t_after[1])
            tilt = _tilt_deg(t_after[1])
            metrics.update(
                {
                    "target_z_m": round(abs_z, 5),
                    "target_tilt_deg": round(tilt, 2),
                }
            )
            notes.append(f"z={abs_z:.3f}m tilt={tilt:.1f}deg")
            if abs_z < 0.25 or up_cos < self._cfg.target_upright_cos_min:
                status = _worst_status(status, "FAIL")

        elif phase == "place":
            l_grip, r_grip = _gripper_open_fractions(self._interface)
            metrics["l_grip"] = l_grip
            metrics["r_grip"] = r_grip
            metrics.update(self._spread_drag_metrics)
            status = _worst_status(status, self._spread_drag_status)

            grip_vals = [g for g in (l_grip, r_grip) if g is not None]
            if grip_vals:
                min_grip = min(grip_vals)
                if min_grip < self._cfg.grip_open_fail_min:
                    status = _worst_status(status, "FAIL")
                elif min_grip < self._cfg.grip_open_warn_min:
                    status = _worst_status(status, "WARN")
            notes.append(
                f"L_grip={'NA' if l_grip is None else f'{l_grip:.2f}'} "
                f"R_grip={'NA' if r_grip is None else f'{r_grip:.2f}'}"
            )
            if self._spread_drag_metrics.get("spread_drag_xy_m") is not None:
                notes.append(
                    f"spread_drag={self._spread_drag_metrics['spread_drag_xy_m'] * 1000.0:.1f}mm"
                )
            if self._spread_drag_metrics.get("spread_ee_dz_m") is not None:
                notes.append(
                    f"spread_ee_dz={self._spread_drag_metrics['spread_ee_dz_m'] * 1000.0:+.1f}mm"
                )

        elif phase == "retract" and t_before is not None and t_after is not None:
            t_dxy = math.hypot(
                t_after[0][0] - t_before[0][0], t_after[0][1] - t_before[0][1]
            )
            metrics["target_retract_shift_xy_m"] = round(t_dxy, 5)
            notes.append(f"target_shift={t_dxy * 1000.0:.1f}mm")
            if t_dxy >= self._cfg.spread_drag_fail_xy_m:
                status = _worst_status(status, "FAIL")
            elif t_dxy >= self._cfg.spread_drag_warn_xy_m:
                status = _worst_status(status, "WARN")

        failure_code: str | None = None
        advice: str | None = None
        if status == "FAIL":
            if phase == "pick" and (
                metrics.get("target_lift_dz_m", 1.0) < self._cfg.target_lift_min_m
                or metrics.get("target_upright_cos", 1.0) < self._cfg.target_upright_cos_min
            ):
                failure_code = "TARGET_NOT_LIFTED"
                advice = "取箱未有效抬升或发生倾倒；检查 grasp 偏移、夹爪闭合力度与手柄对齐。"
            elif phase == "transit" and (
                metrics.get("target_z_m", 1.0) < 0.25
                or not _upright_cos_ok(t_after[1] if t_after is not None else None, self._cfg.target_upright_cos_min)
            ):
                failure_code = "TARGET_DROPPED_IN_TRANSIT"
                advice = "转运阶段箱子掉落或倾倒；检查夹持稳固性、coupled_hands_lift 高度及折腰轨迹。"
            elif phase == "place":
                grip_vals_chk = [g for g in (metrics.get("l_grip"), metrics.get("r_grip")) if g is not None]
                if grip_vals_chk and min(grip_vals_chk) < self._cfg.grip_open_fail_min:
                    failure_code = "GRIPPER_STALLED_AT_PLACE"
                    advice = "放置结束时夹爪仍未完全打开；检查 PlaceRel 释放与退爪阶段的夹爪命令及 settle 等待。"
                elif self._spread_drag_status == "FAIL":
                    failure_code = "SPREAD_DRAG_OR_TIP"
                    advice = "向两侧外张时挂拖箱子；检查外张阶段 Z 轴保持与夹爪完全张开状态。"
                elif shift_status == "FAIL":
                    moved = ", ".join(o["item"] for o in offenders[:3])
                    failure_code = "NON_TARGET_DISTURBED"
                    advice = f"阶段 {phase} 碰动了非目标箱子 [{moved}]；增大内侧避让距离、抬升高度或后撤安全余量。"
            elif shift_status == "FAIL" or (
                phase in ("approach", "retract") and failure_code is None
            ):
                moved = ", ".join(o["item"] for o in offenders[:3]) or self._target_key
                failure_code = "NON_TARGET_DISTURBED"
                advice = f"阶段 {phase} 碰动了周围箱子 [{moved}]；检查导航绕行路线、抬升高度 (coupled_hands_lift) 或后撤清理距离。"

        self._phase_start_poses = after_poses
        result = JudgeCheckResult(
            phase=phase,
            status=status,
            summary=" ".join(notes),
            metrics=metrics,
            offenders=offenders,
            failure_code=failure_code,
            advice=advice,
        )
        self._checks.append(result)

        if self._cfg.fail_fast_on_phase_fail and status == "FAIL":
            tag = f" [{failure_code}]" if failure_code else ""
            adv = f" | advice: {advice}" if advice else ""
            raise JudgeAbortError(
                f"[Judge] ABORT phase={phase}{tag} item={self._target_key}: {result.summary}{adv}"
            )
        return result

    def finalize(
        self,
        final_snapshot: WorldSnapshot | None,
        *,
        execution_ok: bool,
        execution_reason: str,
    ) -> JobJudgeReport:
        """Compute final placement accuracy against the routed sink slot & assemble report."""
        snap = final_snapshot
        if snap is None and callable(getattr(self._obs, "observe", None)):
            try:
                snap = self._obs.observe()
            except Exception:
                snap = None

        final_info: dict[str, Any] = {
            "expected_zone": self._job.sink_zone.zone_id,
            "expected_slot": list(self._job.place_slot),
            "expected_layer": int(self._job.place_layer),
        }
        final_status: JudgeStatus = "PASS"
        final_summary = "placement not evaluated"

        if snap is None:
            final_status = "WARN"
            final_summary = "snapshot unavailable"
        else:
            item = snap.items.get(self._target_key)
            occ = snap.pallets.get(self._job.sink_zone.zone_id)
            if item is None:
                final_status = "FAIL"
                final_summary = f"item={self._target_key} missing from snapshot"
            else:
                tilt = _tilt_deg(item.orientation)
                up_cos = _upright_cos(item.orientation)
                final_info.update(
                    {
                        "zone": item.zone_id,
                        "slot": list(item.slot) if item.slot is not None else None,
                        "layer": item.layer,
                        "upright": bool(item.upright),
                        "tilt_deg": round(tilt, 2),
                    }
                )
                err_xy: float | None = None
                err_z: float | None = None
                if occ is not None:
                    geom = occ.geometry
                    cx, cy = parent_xy(
                        geom.frame,
                        cell_center(geom.frame, geom.zone.layout, self._job.place_slot),
                    )
                    err_xy = math.hypot(float(item.position[0]) - cx, float(item.position[1]) - cy)
                    expected_z = geom.top_z + int(self._job.place_layer) * self._item_height
                    err_z = float(item.position[2]) - expected_z
                    final_info["err_xy_m"] = round(err_xy, 5)
                    final_info["err_z_m"] = round(err_z, 5)

                zone_ok = item.zone_id == self._job.sink_zone.zone_id
                slot_ok = item.slot == self._job.place_slot
                layer_ok = item.layer == self._job.place_layer
                upright_ok = bool(item.upright) and up_cos >= self._cfg.target_upright_cos_min
                tilt_ok = tilt <= self._cfg.place_tilt_max_deg
                xy_ok = err_xy is None or err_xy <= self._cfg.place_tol_xy_m
                z_ok = err_z is None or abs(err_z) <= self._cfg.place_tol_z_m

                if not (zone_ok and slot_ok and layer_ok and upright_ok and xy_ok and z_ok):
                    final_status = "FAIL"
                elif not tilt_ok:
                    final_status = "WARN"

                err_xy_s = "NA" if err_xy is None else f"{err_xy * 1000.0:.1f}mm"
                err_z_s = "NA" if err_z is None else f"{err_z * 1000.0:+.1f}mm"
                final_summary = (
                    f"zone={item.zone_id} slot={item.slot} layer={item.layer} "
                    f"err_xy={err_xy_s} err_z={err_z_s} tilt={tilt:.1f}deg"
                )

        final_code: str | None = None
        final_advice: str | None = None
        if final_status == "FAIL":
            final_code = "PLACEMENT_OUT_OF_TOLERANCE"
            final_advice = (
                f"最终放置位姿偏离预期 ({final_summary})；"
                "检查 nav_to_place 对齐精度、place_clearance、release_unclamp_half 或 slide_in_offset/margin。"
            )

        checks = list(self._checks)
        checks.append(
            JudgeCheckResult(
                phase="final",
                status=final_status,
                summary=final_summary,
                metrics=dict(final_info),
                failure_code=final_code,
                advice=final_advice,
            )
        )

        diagnosis_list: list[dict[str, Any]] = []
        seen_diag: set[tuple[str, str]] = set()
        for chk in checks:
            if chk.failure_code and chk.advice:
                sig = (chk.failure_code, chk.phase)
                if sig in seen_diag:
                    continue
                seen_diag.add(sig)
                diagnosis_list.append(
                    {
                        "phase": chk.phase,
                        "code": chk.failure_code,
                        "reason": chk.summary,
                        "advice": chk.advice,
                    }
                )

        overall: JudgeStatus = _worst_status(*(c.status for c in checks))
        if not execution_ok:
            overall = "FAIL"

        max_other_xy = max(
            (float(c.metrics.get("other_max_dxy_m", 0.0)) for c in self._checks),
            default=0.0,
        )
        max_other_z = max(
            (float(c.metrics.get("other_max_dz_m", 0.0)) for c in self._checks),
            default=0.0,
        )

        return JobJudgeReport(
            job_idx=self._job_idx,
            item_key=self._target_key,
            pick_mode=_job_pick_mode(self._job),
            slide_in_arm=_job_slide_in_arm(self._job),
            source_zone=self._job.source_zone.zone_id,
            pick_slot=self._job.pick_slot,
            pick_layer=int(self._job.pick_layer),
            sink_zone=self._job.sink_zone.zone_id,
            place_slot=self._job.place_slot,
            place_layer=int(self._job.place_layer),
            execution_ok=bool(execution_ok),
            execution_reason=str(execution_reason),
            status=overall,
            checks=tuple(checks),
            stage_telemetry=tuple(self._stage_telemetry),
            final_placement=final_info,
            max_non_target_shift_xy_m=round(max_other_xy, 5),
            max_non_target_shift_z_m=round(max_other_z, 5),
            diagnosis=tuple(diagnosis_list),
        )


def _upright_cos_ok(quat: Sequence[float] | None, threshold: float) -> bool:
    if quat is None:
        return True
    return _upright_cos(quat) >= threshold


def format_job_report(report: JobJudgeReport) -> str:
    """Render a compact multi-line per-job Judge scorecard."""
    header = (
        f"[Judge] Job #{report.job_idx} "
        f"({report.item_key} | {report.pick_mode} | slide={report.slide_in_arm} | "
        f"{report.source_zone}{list(report.pick_slot)}L{report.pick_layer} -> "
        f"{report.sink_zone}{list(report.place_slot)}L{report.place_layer}): {report.status}"
    )
    lines = [header]
    for chk in report.checks:
        off_str = ""
        if chk.offenders:
            top = ", ".join(
                f"{o['item']}(dxy={o['dxy_m'] * 1000.0:.1f}mm,dz={o['dz_m'] * 1000.0:.1f}mm)"
                for o in chk.offenders[:3]
            )
            off_str = f" | moved=[{top}]"
        code_str = f" [{chk.failure_code}]" if chk.failure_code else ""
        lines.append(f"  {chk.phase:<10s}: {chk.status:<4s} {chk.summary}{off_str}{code_str}")
    if report.diagnosis:
        lines.append("  [Next-Round Advice]")
        seen_adv: set[tuple[str, str]] = set()
        for d in report.diagnosis:
            pair = (str(d.get("code") or ""), str(d.get("advice") or ""))
            if pair in seen_adv:
                continue
            seen_adv.add(pair)
            lines.append(f"    - [{pair[0]}] ({d.get('phase')}) {pair[1]}")
    if not report.execution_ok:
        lines.append(f"  exec_err: {report.execution_reason}")
    return "\n".join(lines)
