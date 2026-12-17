"""Structured per-phase and per-job evaluation (Stream Judge) for crate orchestration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Literal

from robot_action_composer.task_runtime.pallet_grid import cell_center, parent_xy
from robot_action_composer.task_runtime.stream.models import (
    JudgePolicySpec,
    StreamJob,
    WorldSnapshot,
)
from robot_action_composer.task_runtime.stream.probes import (
    DeterministicProbeCollector,
    ProbeThresholds,
)

JUDGE_SCHEMA_VERSION = "rac.judge.v1"
JudgeStatus = Literal["PASS", "WARN", "FAIL"]
FailureCategory = Literal["AGENT_LOGIC_ERROR", "WBC_OPT_CONFLICT", "SIM_PHYSICS_ARTIFACT"]
RouteAction = Literal["RETRY_OR_REPLAN", "ADJUST_NAV_OR_WAIST", "ABORT_EPISODE_BLACKLIST_DR"]
_STATUS_ORDER: dict[JudgeStatus, int] = {"PASS": 0, "WARN": 1, "FAIL": 2}
_CATEGORY_PRIORITY: dict[FailureCategory, int] = {
    "AGENT_LOGIC_ERROR": 1,
    "WBC_OPT_CONFLICT": 2,
    "SIM_PHYSICS_ARTIFACT": 3,
}
_GRASP_BLOCK_IDS = frozenset(
    {"first_pull_handle", "second_grasp_handle", "bimanual_pick_handles", "bimanual_close_grippers"}
)
_ACTIVE_MANIP_PHASES = frozenset(
    {
        "grasp",
        "first_pull_handle",
        "first_pull_out",
        "second_grasp_handle",
        "pick",
        "place",
        "slide_in_push",
    }
)
_GRASP_FAILURE_CODES = frozenset(
    {
        "GRASP_MISSED_EMPTY",
        "GRASP_GRIPPER_NOT_CLOSED",
        "GRASP_NO_CONTACT",
        "GRASP_TARGET_TIPPED",
        "FIRST_PULL_MISSED_GRASP",
    }
)
_FINGER_TOKEN_RE = re.compile(r"(?:left|right)_(?:finger|pad|knuckle|inner|outer)")
_LEFT_ARM_TOKEN_RE = re.compile(
    r"(?:^|[^a-z])(?:left_gripper|left_arm|arm_l|arm_left|l_arm|l_gripper|left_hand|l_hand|left_rg75|l_rg75)(?:[^a-z]|$)"
)
_RIGHT_ARM_TOKEN_RE = re.compile(
    r"(?:^|[^a-z])(?:right_gripper|right_arm|arm_r|arm_right|r_arm|r_gripper|right_hand|r_hand|right_rg75|r_rg75)(?:[^a-z]|$)"
)


class JudgeAbortError(RuntimeError):
    """Raised when ``fail_fast_on_phase_fail`` or ``short_circuit_sim_artifact`` aborts."""

    def __init__(
        self,
        message: str,
        *,
        failure_category: FailureCategory | None = None,
        failure_code: str | None = None,
        route_action: RouteAction | None = None,
        feedback: StepFeedbackRecord | None = None,
    ) -> None:
        super().__init__(message)
        self.failure_category = failure_category
        self.failure_code = failure_code
        self.route_action = route_action
        self.feedback = feedback


@dataclass(frozen=True)
class StepFeedbackRecord:
    """Structured per-step closed-loop telemetry and 3-way routing feedback."""

    step_id: int
    phase: str
    command_sent: str
    status: JudgeStatus
    failure_type: FailureCategory | None = None
    failure_code: str | None = None
    route_action: RouteAction | None = None
    telemetry_evidence: dict[str, Any] = field(default_factory=dict)
    actionable_feedback: str = ""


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
    failure_category: FailureCategory | None = None
    route_action: RouteAction | None = None
    telemetry_evidence: dict[str, Any] = field(default_factory=dict)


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
    step_feedback: tuple[StepFeedbackRecord, ...] = ()
    primary_failure_category: FailureCategory | None = None
    recommended_route: RouteAction | None = None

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
    schema_version: str = JUDGE_SCHEMA_VERSION
    failure_counts_by_category: dict[str, int] = field(default_factory=dict)
    sim_artifact_events: tuple[dict[str, Any], ...] = ()

    @classmethod
    def from_jobs(cls, jobs: Sequence[JobJudgeReport]) -> RunJudgeReport:
        job_tuple = tuple(jobs)
        counts: dict[str, int] = {
            "AGENT_LOGIC_ERROR": 0,
            "WBC_OPT_CONFLICT": 0,
            "SIM_PHYSICS_ARTIFACT": 0,
        }
        artifacts: list[dict[str, Any]] = []
        for rep in job_tuple:
            if rep.primary_failure_category in counts:
                counts[rep.primary_failure_category] += 1
            for chk in rep.checks:
                if chk.failure_category == "SIM_PHYSICS_ARTIFACT":
                    artifacts.append(
                        {
                            "job_idx": rep.job_idx,
                            "item_key": rep.item_key,
                            "phase": chk.phase,
                            "failure_code": chk.failure_code,
                            "pick_mode": rep.pick_mode,
                            "slide_in_arm": rep.slide_in_arm,
                            "telemetry_evidence": dict(chk.telemetry_evidence),
                        }
                    )
        return cls(
            total_jobs=len(job_tuple),
            passed_jobs=sum(1 for r in job_tuple if r.status == "PASS"),
            warned_jobs=sum(1 for r in job_tuple if r.status == "WARN"),
            failed_jobs=sum(1 for r in job_tuple if r.status == "FAIL"),
            jobs=job_tuple,
            schema_version=JUDGE_SCHEMA_VERSION,
            failure_counts_by_category=counts,
            sim_artifact_events=tuple(artifacts),
        )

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
        non_zero_cats = {k: v for k, v in self.failure_counts_by_category.items() if v > 0}
        if non_zero_cats:
            cats_s = ",".join(f"{k}={v}" for k, v in sorted(non_zero_cats.items()))
            extras.append(f"categories={{{cats_s}}}")
        extra_str = (" " + " ".join(extras)) if extras else ""
        return (
            f"[Judge] Run Summary: total={self.total_jobs} "
            f"pass={self.passed_jobs} warn={self.warned_jobs} fail={self.failed_jobs}"
            f"{extra_str}"
        )


def classify_failure(
    *,
    phase: str,
    failure_code: str | None,
    evidence: Mapping[str, Any],
    metrics: Mapping[str, Any],
    default_advice: str | None,
    cfg: JudgePolicySpec,
) -> tuple[FailureCategory, RouteAction, str]:
    """Classify a failed check into 3-way attribution and deterministic routing action."""
    grippers = evidence.get("grippers")
    gripper_vals = (
        [g for g in grippers.values() if isinstance(g, Mapping)]
        if isinstance(grippers, Mapping)
        else []
    )
    any_interlock = any(bool(g.get("stalled_interlock")) for g in gripper_vals)
    any_kin_stall = any(bool(g.get("kinematic_stalled")) for g in gripper_vals)
    any_open_cmd = any(
        bool(g.get("is_open_cmd")) or float(g.get("cmd_open_fraction") or 0.0) >= 0.9
        for g in gripper_vals
    )
    any_open_stalled = any(
        float(g.get("cmd_open_fraction") or 0.0) >= 0.9
        and (bool(g.get("stalled_interlock")) or bool(g.get("kinematic_stalled")))
        for g in gripper_vals
    )
    contact_active = evidence.get("gripper_contact_active") is True
    drag_vel = evidence.get("velocity_coupled_drag") is True

    # Priority 1: SIM_PHYSICS_ARTIFACT (short-circuit & blacklist DR/asset; never retry blindly)
    if (
        failure_code == "GRIPPER_STICKING_ARTIFACT"
        or (
            failure_code == "SPREAD_DRAG_OR_TIP"
            and (contact_active or drag_vel or any_open_stalled)
        )
        or (
            failure_code in ("GRIPPER_NOT_OPEN_BEFORE_SPREAD", "GRIPPER_STALLED_AT_PLACE")
            and (any_interlock or (any_kin_stall and contact_active))
        )
        or (phase == "retract" and drag_vel and contact_active and any_open_cmd)
    ):
        feedback = (
            f"[物理仿真异常熔断] 检测到疑似粘箱/穿模互锁 (code={failure_code or 'ARTIFACT'}, "
            f"contact={contact_active}, coupled_drag={drag_vel}, interlock={any_interlock})。"
            "直接短路并丢弃本 Episode，不回传编排器重试；已记录资产与 DR 参数供异常隔离。"
        )
        return "SIM_PHYSICS_ARTIFACT", "ABORT_EPISODE_BLACKLIST_DR", feedback

    # Priority 2: WBC_OPT_CONFLICT (forbid local EE micro-tweaks; re-position chassis nav / waist)
    raw_ee_err = evidence.get("ee_pos_error_m")
    ee_err = float(raw_ee_err) if isinstance(raw_ee_err, (int, float)) else None
    sat_joints = [str(j) for j in (evidence.get("saturated_joints") or ())]
    j67_sat = evidence.get("j67_saturated") is True
    min_j67 = evidence.get("min_j67_margin_deg")
    fsm_hold = evidence.get("fsm_in_hold") is True
    wbc_state = evidence.get("wbc_state")
    base_locked = isinstance(wbc_state, Mapping) and wbc_state.get("base_state") == 0
    ee_or_ok_bad = (
        (ee_err is not None and ee_err >= cfg.ee_pos_conflict_m)
        or metrics.get("left_ok") is False
        or metrics.get("right_ok") is False
    )

    if (
        failure_code == "WBC_TRACKING_CONFLICT"
        or (fsm_hold and (phase in _ACTIVE_MANIP_PHASES or phase.startswith("stage:")))
        or ((bool(sat_joints) or j67_sat) and ee_or_ok_bad)
        or (
            ee_err is not None
            and ee_err >= max(0.08, cfg.ee_pos_conflict_m)
            and base_locked
            and (
                failure_code in ("TARGET_NOT_LIFTED", "PLACEMENT_OUT_OF_TOLERANCE")
                or failure_code in _GRASP_FAILURE_CODES
            )
        )
    ):
        ee_cm = f"{ee_err * 100.0:.1f}cm" if ee_err is not None else "NA"
        sat_parts = list(sat_joints)
        if j67_sat:
            sat_parts.append(f"j67_margin={min_j67}deg" if min_j67 is not None else "j67_saturated")
        sat_str = ", ".join(sat_parts) if sat_parts else ("FSM_HOLD(自碰撞/保护触发)" if fsm_hold else "无")
        feedback = (
            f"WBC/可达性冲突：末端跟踪误差 {ee_cm}，受限关节/状态=[{sat_str}]。"
            "禁止原地微调手部坐标，请优先调用 nav 调整底盘站位或调整 waist 高度/俯仰。"
        )
        return "WBC_OPT_CONFLICT", "ADJUST_NAV_OR_WAIST", feedback

    # Priority 3: AGENT_LOGIC_ERROR (command sequence / alignment / phase preconditions)
    feedback = default_advice or (
        f"阶段 {phase} 执行逻辑/对齐异常 ({failure_code or 'LOGIC_ERROR'})，回传编排器调整指令或重规划。"
    )
    return "AGENT_LOGIC_ERROR", "RETRY_OR_REPLAN", feedback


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
    if bid in ("bimanual_pick_handles", "bimanual_close_grippers"):
        return "grasp"
    if bid in ("coupled_hands_lift", "bimanual_pick", "pick_crate"):
        return "pick"
    if bid in ("retract_after_place", "retract"):
        return "retract"
    if bid.startswith("nav_to_pallet"):
        return "approach"
    if bid.startswith("nav_to_place") or "to_place" in bid:
        return "transit"
    if bid.startswith("slide_in_push"):
        return "slide_in_push"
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


def _expected_grasp_arms(block_id: str, job: StreamJob) -> tuple[str, ...]:
    """Return expected grasping arm sides for a grasp block."""
    bid = block_id.strip().lower()
    if bid == "first_pull_handle":
        fa = str((job.bindings or {}).get("first_arm") or "").strip().lower()
        return (fa,) if fa in ("left", "right") else ("left", "right")
    if bid == "second_grasp_handle":
        return ("left", "right")
    return ("left", "right")


def _contacting_arm_sides(links: Sequence[str]) -> set[str]:
    """Extract unambiguous arm sides from contacting link names, ignoring finger sub-links."""
    sides: set[str] = set()
    for link in links:
        cleaned = _FINGER_TOKEN_RE.sub("", str(link).lower())
        if _LEFT_ARM_TOKEN_RE.search(cleaned):
            sides.add("left")
        if _RIGHT_ARM_TOKEN_RE.search(cleaned):
            sides.add("right")
    return sides


def _sim_contact_info(evidence: Mapping[str, Any]) -> tuple[bool, bool | None, tuple[str, ...]]:
    """Read (contact_available, gripper_contact_active, contacting_gripper_links) from probe evidence."""
    sim_phys = evidence.get("sim_physics")
    phys_map = sim_phys if isinstance(sim_phys, Mapping) else {}
    contact_avail = bool(phys_map.get("contact_available", False))
    contact_active = evidence.get("gripper_contact_active")
    if contact_active is None:
        contact_active = phys_map.get("gripper_contact_active")
    links = tuple(str(x) for x in (phys_map.get("contacting_gripper_links") or ()))
    return contact_avail, contact_active, links


def _format_grip_pair(l_grip: float | None, r_grip: float | None) -> str:
    l_s = "NA" if l_grip is None else f"{l_grip:.2f}"
    r_s = "NA" if r_grip is None else f"{r_grip:.2f}"
    return f"L_grip={l_s} R_grip={r_s}"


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
        probe_collector: DeterministicProbeCollector | None = None,
        hook_before_close: bool = False,
    ) -> None:
        self._job_idx = int(job_idx)
        self._job = job
        self._initial_snapshot = initial_snapshot
        self._obs = observer
        self._cfg = config
        self._item_height = float(item_height_m)
        self._interface = interface
        self._hook_before_close = bool(
            hook_before_close or (job.bindings or {}).get("pick_hook_before_close", False)
        )

        if probe_collector is not None:
            self._probe = probe_collector
        else:
            sim_fn = getattr(observer, "_sim", None)
            sim_backend = sim_fn() if callable(sim_fn) else None
            self._probe = DeterministicProbeCollector(
                interface=interface,
                sim_backend=sim_backend,
                thresholds=ProbeThresholds(
                    ee_pos_conflict_m=float(config.ee_pos_conflict_m),
                    joint_limit_margin_rad=float(config.joint_limit_margin_rad),
                ),
            )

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
        self._step_feedback: list[StepFeedbackRecord] = []
        self._step_counter: int = 0
        self._stage_telemetry: list[dict[str, Any]] = []
        self._prev_place_target_pos: tuple[float, float, float] | None = None
        self._prev_place_ee_z: tuple[float | None, float | None] = (None, None)
        self._spread_drag_status: JudgeStatus = "PASS"
        self._spread_drag_metrics: dict[str, Any] = {}
        self._release_peak_grip: dict[str, float] = {"left": 0.0, "right": 0.0}
        self._release_open_phase_active: bool = False

    def _next_step_id(self) -> int:
        self._step_counter += 1
        return self._step_counter

    def _sample_probe(self, step_context: str) -> dict[str, Any]:
        return self._probe.sample(target_prim=self._target_prim, step_context=step_context)

    def _record_check(
        self,
        *,
        phase: str,
        command_sent: str,
        status: JudgeStatus,
        summary: str,
        metrics: dict[str, Any],
        offenders: tuple[dict[str, Any], ...] = (),
        failure_code: str | None = None,
        advice: str | None = None,
        evidence: dict[str, Any] | None = None,
        allow_abort: bool = True,
    ) -> JudgeCheckResult:
        ev = dict(evidence or {})
        category: FailureCategory | None = None
        route: RouteAction | None = None
        fb_text = summary
        if status == "FAIL":
            category, route, fb_text = classify_failure(
                phase=phase,
                failure_code=failure_code,
                evidence=ev,
                metrics=metrics,
                default_advice=advice,
                cfg=self._cfg,
            )
            advice = fb_text
        elif advice:
            fb_text = advice

        fb_rec = StepFeedbackRecord(
            step_id=self._next_step_id(),
            phase=phase,
            command_sent=command_sent,
            status=status,
            failure_type=category,
            failure_code=failure_code,
            route_action=route,
            telemetry_evidence=ev,
            actionable_feedback=fb_text,
        )
        self._step_feedback.append(fb_rec)

        result = JudgeCheckResult(
            phase=phase,
            status=status,
            summary=summary,
            metrics=metrics,
            offenders=offenders,
            failure_code=failure_code,
            advice=advice,
            failure_category=category,
            route_action=route,
            telemetry_evidence=ev,
        )
        self._checks.append(result)

        should_abort = allow_abort and status == "FAIL" and (
            self._cfg.fail_fast_on_phase_fail
            or (self._cfg.short_circuit_sim_artifact and category == "SIM_PHYSICS_ARTIFACT")
        )
        if should_abort:
            tag = f" [{failure_code}]" if failure_code else ""
            cat_tag = f" [{category}->{route}]" if category else ""
            adv = f" | advice: {advice}" if advice else ""
            raise JudgeAbortError(
                f"[Judge] ABORT phase={phase}{tag}{cat_tag} item={self._target_key}: {result.summary}{adv}",
                failure_category=category,
                failure_code=failure_code,
                route_action=route,
                feedback=fb_rec,
            )
        return result

    def _check_stage_wbc_conflict(
        self,
        stage_name: str,
        *,
        left_ok: bool,
        right_ok: bool,
        evidence: dict[str, Any],
    ) -> None:
        if (left_ok and right_ok) or not self._cfg.detect_wbc_conflict:
            return
        ee_err = evidence.get("ee_pos_error_m")
        sat = evidence.get("saturated_joints") or []
        if (
            evidence.get("fsm_in_hold") is True
            or (ee_err is not None and float(ee_err) >= self._cfg.ee_pos_conflict_m)
            or bool(sat)
        ):
            self._record_check(
                phase=f"stage:{stage_name}",
                command_sent=stage_name,
                status="FAIL",
                summary=f"{stage_name} arrival failed (left_ok={left_ok}, right_ok={right_ok})",
                metrics={
                    "left_ok": left_ok,
                    "right_ok": right_ok,
                    "ee_pos_error_m": ee_err,
                    "saturated_joints": list(sat),
                },
                failure_code="WBC_TRACKING_CONFLICT",
                evidence=evidence,
            )

    def on_stage_end(
        self,
        stage_name: str,
        left_arrive: Mapping[str, Any],
        right_arrive: Mapping[str, Any],
    ) -> None:
        """Observe ``PlaceRel-*`` / ``SlideIn-*`` and ``*Pick*`` sub-stage telemetry."""
        is_place_stage = stage_name.startswith("PlaceRel-") or stage_name.startswith("SlideIn-")
        is_pick_stage = (not is_place_stage) and ("Pick" in stage_name)
        if not (is_place_stage or is_pick_stage):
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
        left_ok = bool(left_arrive.get("ok", True)) if isinstance(left_arrive, Mapping) else True
        right_ok = bool(right_arrive.get("ok", True)) if isinstance(right_arrive, Mapping) else True

        if is_pick_stage:
            pick_ev = (
                self._sample_probe(f"stage:{stage_name}")
                if (not left_ok or not right_ok)
                else None
            )
            pick_row: dict[str, Any] = {
                "stage": stage_name,
                "l_grip": l_grip,
                "r_grip": r_grip,
                "l_ee_z_m": round(l_ee_z, 5) if l_ee_z is not None else None,
                "r_ee_z_m": round(r_ee_z, 5) if r_ee_z is not None else None,
                "target_tilt_deg": round(tilt, 2) if tilt is not None else None,
                "left_ok": left_ok if isinstance(left_arrive, Mapping) else None,
                "right_ok": right_ok if isinstance(right_arrive, Mapping) else None,
            }
            if pick_ev is not None:
                pick_row["ee_pos_error_m"] = pick_ev.get("ee_pos_error_m")
                pick_row["gripper_contact_active"] = pick_ev.get("gripper_contact_active")
                self._stage_telemetry.append(pick_row)
                self._check_stage_wbc_conflict(
                    stage_name, left_ok=left_ok, right_ok=right_ok, evidence=pick_ev
                )
            else:
                self._stage_telemetry.append(pick_row)
            return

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

        sample_stage = (
            any(tok in stage_name for tok in ("SpreadClearOpen", "SpreadOpen", "RetreatOpen"))
            or not left_ok
            or not right_ok
        )
        stage_evidence_box: list[dict[str, Any] | None] = [
            self._sample_probe(f"stage:{stage_name}") if sample_stage else None
        ]

        def _get_stage_evidence() -> dict[str, Any]:
            if stage_evidence_box[0] is None:
                stage_evidence_box[0] = self._sample_probe(f"stage:{stage_name}")
            return stage_evidence_box[0]

        stage_row: dict[str, Any] = {
            "stage": stage_name,
            "l_grip": l_grip,
            "r_grip": r_grip,
            "l_ee_z_m": round(l_ee_z, 5) if l_ee_z is not None else None,
            "r_ee_z_m": round(r_ee_z, 5) if r_ee_z is not None else None,
            "ee_dz_l_m": round(ee_dz_l, 5) if ee_dz_l is not None else None,
            "ee_dz_r_m": round(ee_dz_r, 5) if ee_dz_r is not None else None,
            "target_drag_xy_m": round(drag_xy, 5) if drag_xy is not None else None,
            "target_tilt_deg": round(tilt, 2) if tilt is not None else None,
            "left_ok": left_ok if isinstance(left_arrive, Mapping) else None,
            "right_ok": right_ok if isinstance(right_arrive, Mapping) else None,
        }
        if stage_evidence_box[0] is not None:
            stage_row["ee_pos_error_m"] = stage_evidence_box[0].get("ee_pos_error_m")
            stage_row["gripper_contact_active"] = stage_evidence_box[0].get("gripper_contact_active")
            stage_row["velocity_coupled_drag"] = stage_evidence_box[0].get("velocity_coupled_drag")
        self._stage_telemetry.append(stage_row)

        # Detect WBC/reachability conflict on failed stage arrival when controller probes concur.
        if not left_ok or not right_ok:
            self._check_stage_wbc_conflict(
                stage_name,
                left_ok=left_ok,
                right_ok=right_ok,
                evidence=_get_stage_evidence(),
            )

        # Detect workflow anomaly: gripper opened at release then re-closed before spreading outward.
        if any(tok in stage_name for tok in ("OuterBumperClose", "BumperPush", "BumperClearOut", "PushSlow")):
            self._release_open_phase_active = False
            self._release_peak_grip = {"left": 0.0, "right": 0.0}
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
                    self._record_check(
                        phase=f"stage:{stage_name}",
                        command_sent=stage_name,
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
                        evidence=_get_stage_evidence(),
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

            slide = _job_slide_in_arm(self._job).lower()
            if stage_name.startswith("SlideIn-") and slide == "left":
                dz_vals = [ee_dz_l] if ee_dz_l is not None else []
            elif stage_name.startswith("SlideIn-") and slide == "right":
                dz_vals = [ee_dz_r] if ee_dz_r is not None else []
            else:
                dz_vals = [v for v in (ee_dz_l, ee_dz_r) if v is not None]
            min_dz = min(dz_vals) if dz_vals else None
            plunge_warn = (
                min_dz is not None and min_dz < -abs(self._cfg.max_z_plunge_during_spread_m)
            )
            if plunge_warn and drag_status == "PASS":
                drag_status = "WARN"

            # Check non-sliding hand opened during PlaceRel-* SpreadClearOpen/SpreadOpen,
            # or the sliding hand during SlideIn-* SpreadOpen.
            open_vals: list[float] = []
            if stage_name.startswith("SlideIn-"):
                if slide == "left" and l_grip is not None:
                    open_vals.append(l_grip)
                elif slide == "right" and r_grip is not None:
                    open_vals.append(r_grip)
                elif slide not in ("left", "right"):
                    open_vals.extend(v for v in (l_grip, r_grip) if v is not None)
            else:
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
                "left_ok": left_ok,
                "right_ok": right_ok,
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
                self._record_check(
                    phase=f"stage:{stage_name}",
                    command_sent=stage_name,
                    status="FAIL",
                    summary=st_summary,
                    metrics=dict(self._spread_drag_metrics),
                    failure_code=st_code,
                    advice=st_advice,
                    evidence=_get_stage_evidence(),
                )

        if t_pos is not None:
            self._prev_place_target_pos = t_pos
        self._prev_place_ee_z = (l_ee_z, r_ee_z)

    def on_block_end(self, block_id: str, ctx: Any = None) -> JudgeCheckResult:
        """Evaluate non-target disturbance and phase-specific post-conditions."""
        del ctx
        phase = _classify_phase(block_id)
        evidence = self._sample_probe(f"block:{block_id}")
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
        bid = block_id.strip().lower()
        grasp_fail_code: str | None = None
        grasp_fail_advice: str | None = None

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

        elif phase == "grasp" or bid in _GRASP_BLOCK_IDS:
            l_grip, r_grip = _gripper_open_fractions(self._interface)
            grip_by_side = {"left": l_grip, "right": r_grip}
            expected_arms = _expected_grasp_arms(block_id, self._job)
            metrics.update(
                {
                    "l_grip": l_grip,
                    "r_grip": r_grip,
                    "expected_grasp_arms": list(expected_arms),
                }
            )
            grip_str = _format_grip_pair(l_grip, r_grip)
            notes.append(grip_str)

            missed_arms: list[str] = []
            unclosed_arms: list[str] = []
            skip_closed_check = bool(
                self._hook_before_close
                and bid in ("first_pull_handle", "second_grasp_handle", "bimanual_pick_handles")
            )
            if not skip_closed_check:
                for side in expected_arms:
                    val = grip_by_side.get(side)
                    if val is None:
                        continue
                    if self._cfg.grasp_grip_min_closed > 0.0 and val < self._cfg.grasp_grip_min_closed:
                        missed_arms.append(side)
                    elif self._cfg.grasp_grip_max_closed < 1.0 and val > self._cfg.grasp_grip_max_closed:
                        unclosed_arms.append(side)

            contact_avail, contact_active, contact_links = _sim_contact_info(evidence)
            no_contact_arms: list[str] = []
            if contact_avail:
                metrics["contact_available"] = True
                metrics["gripper_contact_active"] = contact_active
                if contact_active is False:
                    no_contact_arms = list(expected_arms)
                elif contact_active is True:
                    sides = _contacting_arm_sides(contact_links)
                    if sides:
                        no_contact_arms = [s for s in expected_arms if s not in sides]

            tipped = False
            if t_after is not None:
                up_cos = _upright_cos(t_after[1])
                tilt = _tilt_deg(t_after[1])
                metrics["target_upright_cos"] = round(up_cos, 4)
                metrics["target_tilt_deg"] = round(tilt, 2)
                notes.append(f"tilt={tilt:.1f}deg")
                tipped = up_cos < self._cfg.target_upright_cos_min

            if missed_arms:
                metrics["missed_arms"] = missed_arms
                status = _worst_status(status, "FAIL")
                grasp_fail_code = "GRASP_MISSED_EMPTY"
                grasp_fail_advice = (
                    f"抓取阶段 {block_id} [{', '.join(missed_arms)}] 夹爪空闭未抓到提手 "
                    f"({grip_str})；检查抓点偏移、底盘站位精度与提手高度对齐。"
                )
            elif unclosed_arms:
                metrics["unclosed_arms"] = unclosed_arms
                status = _worst_status(status, "FAIL")
                grasp_fail_code = "GRASP_GRIPPER_NOT_CLOSED"
                grasp_fail_advice = (
                    f"抓取阶段 {block_id} [{', '.join(unclosed_arms)}] 夹爪未闭合 "
                    f"({grip_str})；检查夹爪控制指令、碰撞卡滞或关节限位。"
                )
            elif no_contact_arms:
                metrics["no_contact_arms"] = no_contact_arms
                status = _worst_status(status, "FAIL")
                grasp_fail_code = "GRASP_NO_CONTACT"
                grasp_fail_advice = (
                    f"抓取阶段 {block_id} [{', '.join(no_contact_arms)}] 未建立物理接触 "
                    f"(contact={contact_active}, {grip_str})；检查抓点对齐与提手漏抓。"
                )
            elif tipped:
                status = _worst_status(status, "FAIL")
                grasp_fail_code = "GRASP_TARGET_TIPPED"
                grasp_fail_advice = (
                    f"抓取阶段 {block_id} 导致目标箱子倾倒 "
                    f"(tilt={metrics.get('target_tilt_deg', 0.0):.1f}deg)；检查抓点偏移与接触推力。"
                )

        elif bid == "first_pull_out":
            l_grip, r_grip = _gripper_open_fractions(self._interface)
            grip_by_side = {"left": l_grip, "right": r_grip}
            first_arm = str((self._job.bindings or {}).get("first_arm") or "").strip().lower()
            pull_dxy = (
                math.hypot(t_after[0][0] - t_before[0][0], t_after[0][1] - t_before[0][1])
                if (t_before is not None and t_after is not None)
                else None
            )
            raw_delta = (self._job.bindings or {}).get("first_pull_delta")
            cmd_pull = (
                math.hypot(float(raw_delta[0]), float(raw_delta[1]))
                if (
                    isinstance(raw_delta, Sequence)
                    and not isinstance(raw_delta, (str, bytes))
                    and len(raw_delta) >= 2
                )
                else 0.0
            )
            up_cos = _upright_cos(t_after[1]) if t_after is not None else 1.0
            tilt = _tilt_deg(t_after[1]) if t_after is not None else 0.0
            metrics.update(
                {
                    "target_pull_dxy_m": round(pull_dxy, 5) if pull_dxy is not None else None,
                    "expected_pull_m": round(cmd_pull, 5),
                    "first_arm": first_arm,
                    "l_grip": l_grip,
                    "r_grip": r_grip,
                }
            )
            if t_after is not None:
                metrics["target_upright_cos"] = round(up_cos, 4)
                metrics["target_tilt_deg"] = round(tilt, 2)
            grip_str = _format_grip_pair(l_grip, r_grip)
            pull_str = "NA" if pull_dxy is None else f"{pull_dxy * 1000.0:.1f}mm"
            notes.append(f"pull_dxy={pull_str} {grip_str}")
            if t_after is not None:
                notes.append(f"tilt={tilt:.1f}deg")

            min_req = (
                min(self._cfg.pull_min_displacement_m, 0.45 * cmd_pull)
                if (cmd_pull >= 0.03 and self._cfg.pull_min_displacement_m > 0.0)
                else 0.0
            )
            insufficient_pull = pull_dxy is not None and min_req > 0.0 and pull_dxy < min_req
            grip_empty = False
            grip_open = False
            if (
                not self._hook_before_close
                and first_arm in ("left", "right")
                and grip_by_side.get(first_arm) is not None
            ):
                fg = float(grip_by_side[first_arm])
                grip_empty = self._cfg.grasp_grip_min_closed > 0.0 and fg < self._cfg.grasp_grip_min_closed
                grip_open = self._cfg.grasp_grip_max_closed < 1.0 and fg > self._cfg.grasp_grip_max_closed
            contact_avail, contact_active, _ = _sim_contact_info(evidence)
            if contact_avail:
                metrics["contact_available"] = True
                metrics["gripper_contact_active"] = contact_active
            no_contact = contact_avail and contact_active is False
            tipped = t_after is not None and up_cos < self._cfg.target_upright_cos_min

            if insufficient_pull or grip_empty or grip_open or no_contact or tipped:
                status = _worst_status(status, "FAIL")
                grasp_fail_code = "FIRST_PULL_MISSED_GRASP"
                reasons: list[str] = []
                if insufficient_pull:
                    reasons.append(f"位移不足({pull_str} < {min_req * 1000.0:.1f}mm)")
                if grip_empty:
                    reasons.append(f"{first_arm}空闭")
                elif grip_open:
                    reasons.append(f"{first_arm}未闭合")
                if no_contact:
                    reasons.append("无物理接触")
                if tipped:
                    reasons.append(f"箱体倾倒({tilt:.1f}deg)")
                grasp_fail_advice = (
                    f"侧向拉出失败 [{first_arm or 'unknown'}] ({', '.join(reasons)}, {grip_str})；"
                    "说明首臂未稳固抓住提手或发生滑脱，已提前中止避免第二臂误碰撞。"
                )

        elif phase == "pick" and t_after is not None:
            lift_dz = float(t_after[0][2]) - float(self._target_initial_pos[2])
            self._pick_lifted_z = float(t_after[0][2])
            up_cos = _upright_cos(t_after[1])
            tilt = _tilt_deg(t_after[1])
            l_grip, r_grip = _gripper_open_fractions(self._interface)
            grip_str = _format_grip_pair(l_grip, r_grip)
            metrics.update(
                {
                    "target_lift_dz_m": round(lift_dz, 5),
                    "target_upright_cos": round(up_cos, 4),
                    "target_tilt_deg": round(tilt, 2),
                    "l_grip": l_grip,
                    "r_grip": r_grip,
                }
            )
            notes.append(f"target_dz={lift_dz:+.3f}m tilt={tilt:.1f}deg {grip_str}")

            # Asymmetric one-handed empty grip catches single-hand slip/miss even if partial lift occurred.
            if (
                l_grip is not None
                and r_grip is not None
                and self._cfg.grasp_grip_min_closed > 0.0
                and min(l_grip, r_grip) < self._cfg.grasp_grip_min_closed
                and max(l_grip, r_grip) >= 0.18
            ):
                empty_arms = [
                    s
                    for s, v in (("left", l_grip), ("right", r_grip))
                    if v < self._cfg.grasp_grip_min_closed
                ]
                metrics["missed_arms"] = empty_arms
                status = _worst_status(status, "FAIL")
                grasp_fail_code = "GRASP_MISSED_EMPTY"
                grasp_fail_advice = (
                    f"抬升阶段单手空抓 ({', '.join(empty_arms)} 夹爪空闭，{grip_str})；"
                    "检查该侧抓点对齐与提手碰撞。"
                )

            if lift_dz < self._cfg.target_lift_min_m or up_cos < self._cfg.target_upright_cos_min:
                status = _worst_status(status, "FAIL")
                if grasp_fail_code is None:
                    grip_pairs = [(s, v) for s, v in (("left", l_grip), ("right", r_grip)) if v is not None]
                    unclosed = [
                        s
                        for s, v in grip_pairs
                        if self._cfg.grasp_grip_max_closed < 1.0 and v > self._cfg.grasp_grip_max_closed
                    ]
                    missed = [
                        s
                        for s, v in grip_pairs
                        if self._cfg.grasp_grip_min_closed > 0.0 and v < self._cfg.grasp_grip_min_closed
                    ]
                    contact_avail, contact_active, _ = _sim_contact_info(evidence)
                    max_g = max((v for _, v in grip_pairs), default=0.0)
                    if missed and (max_g >= 0.18 or (contact_avail and contact_active is False)):
                        metrics["missed_arms"] = missed
                        grasp_fail_code = "GRASP_MISSED_EMPTY"
                        grasp_fail_advice = (
                            f"抬升失败：[{', '.join(missed)}] 夹爪空闭未抓到提手 ({grip_str})；"
                            "检查 grasp 偏移、夹爪闭合位置与提手对齐。"
                        )
                    elif unclosed:
                        metrics["unclosed_arms"] = unclosed
                        grasp_fail_code = "GRASP_GRIPPER_NOT_CLOSED"
                        grasp_fail_advice = (
                            f"抬升失败：[{', '.join(unclosed)}] 夹爪未闭合 ({grip_str})；"
                            "检查夹爪指令或卡滞。"
                        )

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

        elif phase in ("place", "slide_in_push"):
            l_grip, r_grip = _gripper_open_fractions(self._interface)
            metrics["l_grip"] = l_grip
            metrics["r_grip"] = r_grip
            metrics.update(self._spread_drag_metrics)
            status = _worst_status(status, self._spread_drag_status)

            hold_outer = bool((self._job.bindings or {}).get("place_slide_hold_outer", False))
            slide = _job_slide_in_arm(self._job).lower()
            if phase == "place" and hold_outer and slide in ("left", "right"):
                # Outer arm stays intentionally closed here to hold crate for slide_in_push.
                inner_grip = r_grip if slide == "left" else l_grip
                grip_vals = [inner_grip] if inner_grip is not None else []
            else:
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

        # Promote active manipulation drop to HOLD into WBC_TRACKING_CONFLICT.
        forced_hold_conflict = (
            status != "FAIL"
            and self._cfg.detect_wbc_conflict
            and phase in _ACTIVE_MANIP_PHASES
            and evidence.get("fsm_in_hold") is True
        )
        if forced_hold_conflict:
            status = "FAIL"
            notes.append("fsm=HOLD(unexpected)")

        failure_code: str | None = None
        advice: str | None = None
        if status == "FAIL":
            if forced_hold_conflict:
                failure_code = "WBC_TRACKING_CONFLICT"
            elif grasp_fail_code is not None:
                failure_code = grasp_fail_code
                advice = grasp_fail_advice
            elif phase == "pick" and (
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
            elif phase in ("place", "slide_in_push"):
                hold_outer_chk = bool((self._job.bindings or {}).get("place_slide_hold_outer", False))
                slide_chk = _job_slide_in_arm(self._job).lower()
                if phase == "place" and hold_outer_chk and slide_chk in ("left", "right"):
                    inner_val = metrics.get("r_grip") if slide_chk == "left" else metrics.get("l_grip")
                    grip_vals_chk = [inner_val] if inner_val is not None else []
                else:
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
            elif phase == "retract":
                grippers_ev = evidence.get("grippers")
                any_open = isinstance(grippers_ev, Mapping) and any(
                    bool(g.get("is_open_cmd")) or float(g.get("cmd_open_fraction") or 0.0) >= 0.9
                    for g in grippers_ev.values()
                    if isinstance(g, Mapping)
                )
                retract_drag = float(metrics.get("target_retract_shift_xy_m") or 0.0) >= self._cfg.spread_drag_fail_xy_m
                if (
                    retract_drag
                    and evidence.get("gripper_contact_active") is True
                    and evidence.get("velocity_coupled_drag") is True
                    and any_open
                ):
                    failure_code = "GRIPPER_STICKING_ARTIFACT"
                else:
                    moved = ", ".join(o["item"] for o in offenders[:3]) or self._target_key
                    failure_code = "NON_TARGET_DISTURBED"
                    advice = f"阶段 {phase} 碰动了周围箱子 [{moved}]；检查导航绕行路线、抬升高度 (coupled_hands_lift) 或后撤清理距离。"
            elif shift_status == "FAIL" or (
                phase == "approach" and failure_code is None
            ):
                moved = ", ".join(o["item"] for o in offenders[:3]) or self._target_key
                failure_code = "NON_TARGET_DISTURBED"
                advice = f"阶段 {phase} 碰动了周围箱子 [{moved}]；检查导航绕行路线、抬升高度 (coupled_hands_lift) 或后撤清理距离。"

        if phase in ("place", "slide_in_push"):
            self._spread_drag_status = "PASS"
            self._spread_drag_metrics = {}
        self._phase_start_poses = after_poses
        return self._record_check(
            phase=phase,
            command_sent=block_id,
            status=status,
            summary=" ".join(notes),
            metrics=metrics,
            offenders=offenders,
            failure_code=failure_code,
            advice=advice,
            evidence=evidence,
        )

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
        final_evidence: dict[str, Any] = {}
        if final_status == "FAIL":
            final_code = "PLACEMENT_OUT_OF_TOLERANCE"
            final_advice = (
                f"最终放置位姿偏离预期 ({final_summary})；"
                "检查 nav_to_place 对齐精度、place_clearance、release_unclamp_half 或 slide_in_offset/margin。"
            )
            final_evidence = self._sample_probe("final")

        self._record_check(
            phase="final",
            command_sent="verify_placement",
            status=final_status,
            summary=final_summary,
            metrics=dict(final_info),
            failure_code=final_code,
            advice=final_advice,
            evidence=final_evidence,
            allow_abort=False,
        )
        checks = list(self._checks)

        diagnosis_list: list[dict[str, Any]] = []
        seen_diag: set[tuple[str, str]] = set()
        primary_cat: FailureCategory | None = None
        recommended_route: RouteAction | None = None
        for chk in checks:
            if chk.failure_category is not None:
                if primary_cat is None or (
                    _CATEGORY_PRIORITY[chk.failure_category] > _CATEGORY_PRIORITY[primary_cat]
                ):
                    primary_cat = chk.failure_category
                    recommended_route = chk.route_action
            if chk.failure_code and chk.advice:
                sig = (chk.failure_code, chk.phase)
                if sig in seen_diag:
                    continue
                seen_diag.add(sig)
                diagnosis_list.append(
                    {
                        "phase": chk.phase,
                        "code": chk.failure_code,
                        "category": chk.failure_category,
                        "route_action": chk.route_action,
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
            step_feedback=tuple(self._step_feedback),
            primary_failure_category=primary_cat,
            recommended_route=recommended_route,
        )


def _upright_cos_ok(quat: Sequence[float] | None, threshold: float) -> bool:
    if quat is None:
        return True
    return _upright_cos(quat) >= threshold


def format_job_report(report: JobJudgeReport) -> str:
    """Render a compact multi-line per-job Judge scorecard."""
    cat_tag = (
        f" [{report.primary_failure_category} -> {report.recommended_route}]"
        if report.primary_failure_category
        else ""
    )
    header = (
        f"[Judge] Job #{report.job_idx} "
        f"({report.item_key} | {report.pick_mode} | slide={report.slide_in_arm} | "
        f"{report.source_zone}{list(report.pick_slot)}L{report.pick_layer} -> "
        f"{report.sink_zone}{list(report.place_slot)}L{report.place_layer}): {report.status}{cat_tag}"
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
        if chk.failure_code and chk.failure_category:
            code_str = f" [{chk.failure_code} | {chk.failure_category} -> {chk.route_action}]"
        elif chk.failure_code:
            code_str = f" [{chk.failure_code}]"
        else:
            code_str = ""
        lines.append(f"  {chk.phase:<10s}: {chk.status:<4s} {chk.summary}{off_str}{code_str}")
    if report.diagnosis:
        lines.append("  [Next-Round Advice]")
        seen_adv: set[tuple[str, str]] = set()
        for d in report.diagnosis:
            code_lbl = str(d.get("code") or "")
            cat_lbl = str(d.get("category") or "")
            route_lbl = str(d.get("route_action") or "")
            adv_lbl = str(d.get("advice") or "")
            pair = (code_lbl, adv_lbl)
            if pair in seen_adv:
                continue
            seen_adv.add(pair)
            meta = f"{code_lbl} | {cat_lbl} -> {route_lbl}" if cat_lbl else code_lbl
            lines.append(f"    - [{meta}] ({d.get('phase')}) {adv_lbl}")
    if not report.execution_ok:
        lines.append(f"  exec_err: {report.execution_reason}")
    return "\n".join(lines)
