"""Declarative per-block runtime judge for standard YAML ``task_queue`` execution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import threading
from typing import Any, Literal

from ros2_robot_interface.utils.quat_pose import (  # pyright: ignore[reportMissingImports]
    quat_conjugate,
    quat_multiply,
    quat_normalize,
    rotate_vector_by_quat,
    rotate_vector_by_quat_inverse,
)

from robot_action_composer.isaac_sim import (  # pyright: ignore[reportMissingImports]
    get_entity_pose_world_service,
)
from robot_action_composer.task_runtime.object_binding import (
    deep_merge_dicts,
    normalize_prim_path,
)
from robot_action_composer.task_runtime.stream.judge import (
    JudgeAbortError,
    JudgeCheckResult,
    JudgeStatus,
    StepFeedbackRecord,
    _contacting_arm_sides,
    _format_grip_pair,
    _gripper_open_fractions,
    _sim_contact_info,
    _worst_status,
    classify_failure,
)
from robot_action_composer.task_runtime.stream.models import JudgePolicySpec
from robot_action_composer.task_runtime.stream.probes import (
    DeterministicProbeCollector,
    ProbeThresholds,
)

TASK_JUDGE_SCHEMA_VERSION = "rac.task_judge.v1"
CheckKind = Literal["grasp", "held", "rotation", "place"]
_VALID_CHECKS = frozenset({"grasp", "held", "rotation", "place"})
_AXIS_VECTORS: dict[str, tuple[float, float, float]] = {
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
}
Vec3 = tuple[float, float, float]
QuatXyzw = tuple[float, float, float, float]


@dataclass(frozen=True)
class TaskJudgeRule:
    """One declarative verification rule attached to a queue block."""

    name: str
    after_block: str
    check: CheckKind
    object_key: str | None = None
    arms: tuple[str, ...] = ("left", "right")
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskJudgeSpec:
    """Declarative judge configuration for a task_queue run."""

    enabled: bool = False
    fail_fast: bool = True
    report_path: str | None = None
    rules: tuple[TaskJudgeRule, ...] = ()


@dataclass(frozen=True)
class TaskJudgeReport:
    """Summary scorecard for one task_queue execution."""

    task_key: str
    scene: str
    status: JudgeStatus
    checks: tuple[JudgeCheckResult, ...]
    step_feedback: tuple[StepFeedbackRecord, ...]
    schema_version: str = TASK_JUDGE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write_json(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    def format_summary(self) -> str:
        passed = sum(1 for c in self.checks if c.status == "PASS")
        warned = sum(1 for c in self.checks if c.status == "WARN")
        failed = sum(1 for c in self.checks if c.status == "FAIL")
        return (
            f"[Judge] Task {self.task_key!r} (scene={self.scene!r}): "
            f"status={self.status} total={len(self.checks)} "
            f"pass={passed} warn={warned} fail={failed}"
        )


def _normalize_arms(raw: Any, *, rule_name: str) -> tuple[str, ...]:
    if raw is None:
        return ("left", "right")
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, Sequence):
        items = [str(x) for x in raw]
    else:
        raise ValueError(f"judge rule {rule_name!r}: arms must be a sequence, got {type(raw).__name__}")
    out: list[str] = []
    for item in items:
        s = item.strip().lower()
        if s not in ("left", "right"):
            raise ValueError(f"judge rule {rule_name!r}: arm must be 'left' or 'right', got {item!r}")
        if s not in out:
            out.append(s)
    return tuple(out) if out else ("left", "right")


def _parse_rule(raw: Any, *, idx: int) -> TaskJudgeRule:
    if not isinstance(raw, Mapping):
        raise ValueError(f"judge.rules[{idx}] must be a mapping, got {type(raw).__name__}")
    name = str(raw.get("name") or "").strip()
    after_block = str(raw.get("after_block") or "").strip()
    check = str(raw.get("check") or "").strip().lower()
    if not name:
        raise ValueError(f"judge.rules[{idx}]: 'name' is required")
    if not after_block:
        raise ValueError(f"judge.rules[{idx}] ({name!r}): 'after_block' is required")
    if check not in _VALID_CHECKS:
        raise ValueError(
            f"judge.rules[{idx}] ({name!r}): unknown check {check!r}; "
            f"expected one of {sorted(_VALID_CHECKS)}"
        )
    obj_key_raw = raw.get("object_key")
    object_key = str(obj_key_raw).strip() if obj_key_raw not in (None, "") else None
    arms = _normalize_arms(raw.get("arms"), rule_name=name)
    reserved = {"name", "after_block", "check", "object_key", "arms"}
    params = {str(k): v for k, v in raw.items() if k not in reserved}
    return TaskJudgeRule(
        name=name,
        after_block=after_block,
        check=check,  # type: ignore[arg-type]
        object_key=object_key,
        arms=arms,
        params=params,
    )


def parse_task_judge_config(raw: Mapping[str, Any] | None) -> TaskJudgeSpec:
    """Parse task-level ``judge:`` block into a :class:`TaskJudgeSpec`."""
    if not raw:
        return TaskJudgeSpec()
    if not isinstance(raw, Mapping):
        raise TypeError(f"judge config must be a mapping, got {type(raw).__name__}")
    enabled = bool(raw.get("enabled", True))
    fail_fast = bool(raw.get("fail_fast", True))
    report_raw = raw.get("report_path")
    report_path = str(report_raw).strip() if report_raw not in (None, "") else None
    raw_rules = raw.get("rules") or ()
    if not isinstance(raw_rules, Sequence) or isinstance(raw_rules, (str, bytes)):
        raise ValueError("judge.rules must be a list of rule mappings")
    rules = tuple(_parse_rule(r, idx=i) for i, r in enumerate(raw_rules))
    return TaskJudgeSpec(
        enabled=enabled,
        fail_fast=fail_fast,
        report_path=report_path,
        rules=rules,
    )


def resolve_task_judge_spec(task_entry: Mapping[str, Any], *, scene: str) -> TaskJudgeSpec:
    """Merge top-level ``task_entry['judge']`` with ``scene_presets[scene]['judge']``."""
    base_raw = task_entry.get("judge")
    presets = task_entry.get("scene_presets") or {}
    preset_raw = (
        presets.get(scene).get("judge")
        if isinstance(presets, Mapping) and isinstance(presets.get(scene), Mapping)
        else None
    )
    if base_raw is None and preset_raw is None:
        return TaskJudgeSpec()
    if base_raw is not None and not isinstance(base_raw, Mapping):
        raise TypeError(f"task judge config must be a mapping, got {type(base_raw).__name__}")
    if preset_raw is not None and not isinstance(preset_raw, Mapping):
        raise TypeError(
            f"scene_presets[{scene!r}].judge must be a mapping, got {type(preset_raw).__name__}"
        )

    merged_scalar = deep_merge_dicts(
        {k: v for k, v in (base_raw or {}).items() if k not in ("rules", "rule_overrides")},
        {k: v for k, v in (preset_raw or {}).items() if k not in ("rules", "rule_overrides")},
    )
    if preset_raw and "rules" in preset_raw:
        merged_scalar["rules"] = preset_raw["rules"]
    elif base_raw and "rules" in base_raw:
        merged_scalar["rules"] = base_raw["rules"]

    spec = parse_task_judge_config(merged_scalar)

    overrides: dict[str, Any] = {}
    for src in (base_raw, preset_raw):
        if isinstance(src, Mapping) and isinstance(src.get("rule_overrides"), Mapping):
            overrides = deep_merge_dicts(overrides, src["rule_overrides"])
    if overrides and spec.rules:
        known = {r.name for r in spec.rules}
        unknown = sorted(set(overrides) - known)
        if unknown:
            raise ValueError(
                f"scene_presets[{scene!r}].judge.rule_overrides references unknown rules: {unknown}"
            )
        updated: list[TaskJudgeRule] = []
        for rule in spec.rules:
            ov = overrides.get(rule.name)
            if not isinstance(ov, Mapping):
                updated.append(rule)
                continue
            ov_arms = _normalize_arms(ov["arms"], rule_name=rule.name) if "arms" in ov else rule.arms
            ov_obj = (
                str(ov["object_key"]).strip() if ov.get("object_key") not in (None, "") else rule.object_key
            )
            ov_after = (
                str(ov["after_block"]).strip() if ov.get("after_block") not in (None, "") else rule.after_block
            )
            ov_params = deep_merge_dicts(
                rule.params,
                {k: v for k, v in ov.items() if k not in ("arms", "object_key", "after_block", "check", "name")},
            )
            updated.append(
                TaskJudgeRule(
                    name=rule.name,
                    after_block=ov_after,
                    check=rule.check,
                    object_key=ov_obj,
                    arms=ov_arms,
                    params=ov_params,
                )
            )
        spec = TaskJudgeSpec(
            enabled=spec.enabled,
            fail_fast=spec.fail_fast,
            report_path=spec.report_path,
            rules=tuple(updated),
        )
    return spec


def _vec3(raw: Any, *, name: str) -> Vec3:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != 3:
        raise ValueError(f"{name} must be a 3-element sequence, got {raw!r}")
    return (float(raw[0]), float(raw[1]), float(raw[2]))


def _axis_unit(raw: Any, *, name: str) -> Vec3:
    if isinstance(raw, str):
        key = raw.strip().lower()
        if key not in _AXIS_VECTORS:
            raise ValueError(f"{name} must be one of {sorted(_AXIS_VECTORS)} or [x,y,z], got {raw!r}")
        return _AXIS_VECTORS[key]
    vx, vy, vz = _vec3(raw, name=name)
    norm = math.sqrt(vx * vx + vy * vy + vz * vz)
    if norm <= 1e-9:
        raise ValueError(f"{name} vector cannot be zero")
    return (vx / norm, vy / norm, vz / norm)


def _quat_geodesic_deg(q1: QuatXyzw, q2: QuatXyzw) -> float:
    a = quat_normalize(q1)
    b = quat_normalize(q2)
    dot = abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])
    dot = max(0.0, min(1.0, dot))
    return math.degrees(2.0 * math.acos(dot))


def _canonical_wrap_deg(deg: float) -> float:
    wrapped = (deg + 180.0) % 360.0 - 180.0
    return wrapped


def _block_matches_rule(spec: Any, rule: TaskJudgeRule) -> bool:
    target = rule.after_block.strip().lower()
    bid = str(getattr(spec, "id", "") or "").strip().lower()
    skill = str(getattr(spec, "skill", "") or "").strip().lower()
    return target == bid or target == skill


def _resolve_rule_prim_path(
    ctx: Any,
    *,
    object_key: str | None,
    params: Mapping[str, Any],
    param_name: str = "object_prim_path",
) -> str:
    explicit = normalize_prim_path(str(params.get(param_name) or ""))
    if explicit:
        return explicit
    key = (object_key or "").strip() or str(getattr(ctx, "active_object", "") or "").strip()
    if not key:
        return ""
    objects = getattr(ctx, "objects", None) or {}
    entry = objects.get(key) if isinstance(objects, Mapping) else None
    if isinstance(entry, Mapping):
        return normalize_prim_path(str(entry.get("object_prim_path") or ""))
    return ""


def _read_prim_pose_world(prim_path: str) -> tuple[Vec3, QuatXyzw]:
    pos, quat = get_entity_pose_world_service(prim_path)
    return (
        (float(pos[0]), float(pos[1]), float(pos[2])),
        quat_normalize((float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))),
    )


class TaskQueueJudge:
    """Runtime judge that verifies ``task_queue`` blocks via ``pre_block_hook`` / ``post_block_hook``."""

    def __init__(
        self,
        spec: TaskJudgeSpec,
        *,
        task_key: str = "",
        scene: str = "",
        interface: Any = None,
        sim_backend: Any = None,
        policy_spec: JudgePolicySpec | None = None,
        probe_collector: DeterministicProbeCollector | None = None,
    ) -> None:
        self._spec = spec
        self._task_key = str(task_key)
        self._scene = str(scene)
        self._interface = interface
        self._policy = policy_spec or JudgePolicySpec(
            enabled=spec.enabled,
            fail_fast_on_phase_fail=spec.fail_fast,
            report_path=spec.report_path,
        )
        if probe_collector is not None:
            self._probe = probe_collector
        else:
            if sim_backend is None:
                try:
                    from robot_action_composer.sim_backend.base import get_sim_backend

                    sim_backend = get_sim_backend()
                except Exception:
                    sim_backend = None
            self._probe = DeterministicProbeCollector(
                interface=interface,
                sim_backend=sim_backend,
                thresholds=ProbeThresholds(
                    ee_pos_conflict_m=float(self._policy.ee_pos_conflict_m),
                    joint_limit_margin_rad=float(self._policy.joint_limit_margin_rad),
                ),
            )
        self._lock = threading.Lock()
        self._pre_poses: dict[str, tuple[str, Vec3, QuatXyzw]] = {}
        self._checks: list[JudgeCheckResult] = []
        self._feedback: list[StepFeedbackRecord] = []
        self._step_counter = 0

    def _record(
        self,
        *,
        rule: TaskJudgeRule,
        block_label: str,
        status: JudgeStatus,
        summary: str,
        metrics: dict[str, Any],
        failure_code: str | None = None,
        advice: str | None = None,
        evidence: Mapping[str, Any] | None = None,
    ) -> JudgeCheckResult:
        ev = dict(evidence or {})
        category = None
        route = None
        fb_text = summary
        if status == "FAIL":
            category, route, fb_text = classify_failure(
                phase=rule.name,
                failure_code=failure_code,
                evidence=ev,
                metrics=metrics,
                default_advice=advice,
                cfg=self._policy,
            )
            advice = fb_text
        elif advice:
            fb_text = advice

        with self._lock:
            self._step_counter += 1
            step_id = self._step_counter
            fb = StepFeedbackRecord(
                step_id=step_id,
                phase=rule.name,
                command_sent=block_label,
                status=status,
                failure_type=category,
                failure_code=failure_code,
                route_action=route,
                telemetry_evidence=ev,
                actionable_feedback=fb_text,
            )
            res = JudgeCheckResult(
                phase=rule.name,
                status=status,
                summary=summary,
                metrics=metrics,
                failure_code=failure_code,
                advice=advice,
                failure_category=category,
                route_action=route,
                telemetry_evidence=ev,
            )
            self._feedback.append(fb)
            self._checks.append(res)

        tag = f" [{failure_code}]" if failure_code else ""
        print(f"[Judge] {status} {rule.name}{tag}: {summary}")
        if status == "FAIL" and self._spec.fail_fast:
            cat_tag = f" [{category}->{route}]" if category else ""
            adv = f" | advice: {advice}" if advice else ""
            raise JudgeAbortError(
                f"[Judge] ABORT rule={rule.name}{tag}{cat_tag} block={block_label}: {summary}{adv}",
                failure_category=category,
                failure_code=failure_code,
                route_action=route,
                feedback=fb,
            )
        return res

    def pre_block_hook(self, ctx: Any, spec: Any) -> None:
        if not self._spec.enabled:
            return
        matching = [r for r in self._spec.rules if _block_matches_rule(spec, r)]
        if not matching:
            return
        for rule in matching:
            prim_path = _resolve_rule_prim_path(
                ctx,
                object_key=rule.object_key,
                params=rule.params,
            )
            if not prim_path:
                continue
            try:
                pos, quat = _read_prim_pose_world(prim_path)
            except Exception:
                continue
            with self._lock:
                self._pre_poses[rule.name] = (prim_path, pos, quat)

    def post_block_hook(self, ctx: Any, spec: Any) -> None:
        if not self._spec.enabled:
            return
        matching = [r for r in self._spec.rules if _block_matches_rule(spec, r)]
        if not matching:
            return
        block_label = str(getattr(spec, "id", "") or getattr(spec, "skill", "") or "block")
        iface = getattr(ctx, "interface", None) or self._interface
        for rule in matching:
            prim_path = _resolve_rule_prim_path(
                ctx,
                object_key=rule.object_key,
                params=rule.params,
            )
            with self._lock:
                pre_entry = self._pre_poses.get(rule.name)
            if not prim_path and pre_entry is not None:
                prim_path = pre_entry[0]
            evidence = self._probe.sample(
                target_prim=prim_path or None,
                step_context=f"rule:{rule.name}",
            )
            if rule.check == "grasp":
                self._eval_grasp(rule, block_label, iface, prim_path, pre_entry, evidence)
            elif rule.check == "held":
                self._eval_held(rule, block_label, iface, prim_path, pre_entry, evidence)
            elif rule.check == "rotation":
                self._eval_rotation(rule, block_label, iface, prim_path, pre_entry, evidence)
            elif rule.check == "place":
                self._eval_place(ctx, rule, block_label, iface, prim_path, pre_entry, evidence)

    def _check_grippers_closed(
        self,
        rule: TaskJudgeRule,
        iface: Any,
        *,
        empty_code: str,
        open_code: str,
    ) -> tuple[dict[str, Any], str | None, str | None]:
        l_grip, r_grip = _gripper_open_fractions(iface)
        grip_by_side = {"left": l_grip, "right": r_grip}
        min_c = float(rule.params.get("grip_min_closed", 0.04))
        max_c = float(rule.params.get("grip_max_closed", 0.75))
        missed: list[str] = []
        unclosed: list[str] = []
        for arm in rule.arms:
            val = grip_by_side.get(arm)
            if val is None:
                continue
            if min_c > 0.0 and val < min_c:
                missed.append(arm)
            elif max_c < 1.0 and val > max_c:
                unclosed.append(arm)
        metrics: dict[str, Any] = {
            "l_grip": l_grip,
            "r_grip": r_grip,
            "arms": list(rule.arms),
        }
        grip_s = _format_grip_pair(l_grip, r_grip)
        if missed:
            metrics["missed_arms"] = missed
            return (
                metrics,
                empty_code,
                f"[{', '.join(missed)}] 夹爪空闭脱抓 ({grip_s}, threshold>={min_c:.2f})",
            )
        if unclosed:
            metrics["unclosed_arms"] = unclosed
            return (
                metrics,
                open_code,
                f"[{', '.join(unclosed)}] 夹爪未闭合 ({grip_s}, threshold<={max_c:.2f})",
            )
        return metrics, None, None

    def _eval_grasp(
        self,
        rule: TaskJudgeRule,
        block_label: str,
        iface: Any,
        prim_path: str,
        pre_entry: tuple[str, Vec3, QuatXyzw] | None,
        evidence: Mapping[str, Any],
    ) -> JudgeCheckResult:
        metrics, fail_code, fail_advice = self._check_grippers_closed(
            rule,
            iface,
            empty_code="GRASP_MISSED_EMPTY",
            open_code="GRASP_GRIPPER_NOT_CLOSED",
        )
        pos_after, q_after = _read_prim_pose_world(prim_path)
        metrics["after_z_m"] = round(pos_after[2], 4)

        lift_dz: float | None = None
        drift_deg: float | None = None
        if pre_entry is not None:
            _, pos_before, q_before = pre_entry
            lift_dz = pos_after[2] - pos_before[2]
            drift_deg = _quat_geodesic_deg(q_before, q_after)
            metrics["lift_dz_m"] = round(lift_dz, 4)
            metrics["orient_drift_deg"] = round(drift_deg, 2)

        lift_min = float(rule.params.get("lift_min_m", 0.0) or 0.0)
        min_z = rule.params.get("min_z_m")
        max_drift = rule.params.get("max_orient_drift_deg")

        contact_avail, contact_active, contact_links = _sim_contact_info(evidence)
        no_contact_arms: list[str] = []
        if contact_avail:
            metrics["gripper_contact_active"] = contact_active
            if contact_active is False:
                no_contact_arms = list(rule.arms)
            elif contact_active is True and contact_links:
                sides = _contacting_arm_sides(contact_links)
                if sides:
                    no_contact_arms = [a for a in rule.arms if a not in sides]

        if fail_code is None and no_contact_arms:
            metrics["no_contact_arms"] = no_contact_arms
            fail_code = "GRASP_NO_CONTACT"
            fail_advice = f"[{', '.join(no_contact_arms)}] 未检测到与叶片的物理接触"
        if fail_code is None and min_z is not None and pos_after[2] < float(min_z):
            fail_code = "TARGET_DROPPED"
            fail_advice = f"抓取后物体高度 {pos_after[2]:.3f}m 低于下限 {float(min_z):.3f}m"
        if fail_code is None and lift_min > 0.0 and lift_dz is not None and lift_dz < lift_min:
            fail_code = "TARGET_NOT_LIFTED"
            fail_advice = f"抓取抬升 {lift_dz:.3f}m 低于要求 {lift_min:.3f}m（物体滑落或未抓起）"
        if fail_code is None and max_drift is not None and drift_deg is not None and drift_deg > float(max_drift):
            fail_code = "GRASP_UNSTABLE_TILT"
            fail_advice = f"抓取过程物体姿态偏斜 {drift_deg:.1f}deg > {float(max_drift):.1f}deg"

        status: JudgeStatus = "FAIL" if fail_code else "PASS"
        grip_s = _format_grip_pair(metrics["l_grip"], metrics["r_grip"])
        lift_s = f"dz={lift_dz:+.3f}m" if lift_dz is not None else f"z={pos_after[2]:.3f}m"
        drift_s = f" drift={drift_deg:.1f}deg" if drift_deg is not None else ""
        summary = fail_advice if fail_code else f"{grip_s} {lift_s}{drift_s}"
        return self._record(
            rule=rule,
            block_label=block_label,
            status=status,
            summary=summary,
            metrics=metrics,
            failure_code=fail_code,
            advice=fail_advice,
            evidence=evidence,
        )

    def _eval_held(
        self,
        rule: TaskJudgeRule,
        block_label: str,
        iface: Any,
        prim_path: str,
        pre_entry: tuple[str, Vec3, QuatXyzw] | None,
        evidence: Mapping[str, Any],
    ) -> JudgeCheckResult:
        metrics, fail_code, fail_advice = self._check_grippers_closed(
            rule,
            iface,
            empty_code="HELD_GRIPPER_EMPTY",
            open_code="HELD_GRIPPER_OPEN",
        )
        pos_after, q_after = _read_prim_pose_world(prim_path)
        metrics["after_z_m"] = round(pos_after[2], 4)

        drift_deg: float | None = None
        if pre_entry is not None:
            drift_deg = _quat_geodesic_deg(pre_entry[2], q_after)
            metrics["orient_drift_deg"] = round(drift_deg, 2)

        min_z = rule.params.get("min_z_m")
        max_drift = rule.params.get("max_orient_drift_deg")
        if fail_code is None and min_z is not None and pos_after[2] < float(min_z):
            fail_code = "TARGET_DROPPED"
            fail_advice = f"搬运途中物体高度跌落至 {pos_after[2]:.3f}m (< {float(min_z):.3f}m)"
        if fail_code is None and max_drift is not None and drift_deg is not None and drift_deg > float(max_drift):
            fail_code = "HELD_UNSTABLE_TILT"
            fail_advice = f"搬运途中姿态漂移 {drift_deg:.1f}deg > {float(max_drift):.1f}deg"

        status: JudgeStatus = "FAIL" if fail_code else "PASS"
        grip_s = _format_grip_pair(metrics["l_grip"], metrics["r_grip"])
        summary = fail_advice if fail_code else f"{grip_s} z={pos_after[2]:.3f}m"
        return self._record(
            rule=rule,
            block_label=block_label,
            status=status,
            summary=summary,
            metrics=metrics,
            failure_code=fail_code,
            advice=fail_advice,
            evidence=evidence,
        )

    def _eval_rotation(
        self,
        rule: TaskJudgeRule,
        block_label: str,
        iface: Any,
        prim_path: str,
        pre_entry: tuple[str, Vec3, QuatXyzw] | None,
        evidence: Mapping[str, Any],
    ) -> JudgeCheckResult:
        metrics: dict[str, Any] = {}
        fail_code: str | None = None
        fail_advice: str | None = None

        if bool(rule.params.get("require_held", True)):
            metrics, fail_code, fail_advice = self._check_grippers_closed(
                rule,
                iface,
                empty_code="ROTATION_GRIP_LOST",
                open_code="ROTATION_GRIP_LOST",
            )
        else:
            l_grip, r_grip = _gripper_open_fractions(iface)
            metrics = {"l_grip": l_grip, "r_grip": r_grip, "arms": list(rule.arms)}

        if pre_entry is None:
            raise RuntimeError(f"judge rule {rule.name!r}: missing pre-block pose for {prim_path!r}")
        _, _pos_before, q_before = pre_entry
        pos_after, q_after = _read_prim_pose_world(prim_path)
        metrics["after_z_m"] = round(pos_after[2], 4)

        min_z = rule.params.get("min_z_m")
        if fail_code is None and min_z is not None and pos_after[2] < float(min_z):
            fail_code = "TARGET_DROPPED"
            fail_advice = f"翻转期间物体高度 {pos_after[2]:.3f}m 低于 {float(min_z):.3f}m"

        q_rel = quat_normalize(quat_multiply(quat_conjugate(q_before), q_after))
        if q_rel[3] < 0.0:
            q_rel = (-q_rel[0], -q_rel[1], -q_rel[2], -q_rel[3])
        vec_norm = math.sqrt(q_rel[0] * q_rel[0] + q_rel[1] * q_rel[1] + q_rel[2] * q_rel[2])
        theta_deg = math.degrees(2.0 * math.atan2(vec_norm, max(0.0, min(1.0, q_rel[3]))))
        metrics["total_angle_deg"] = round(theta_deg, 2)

        expected_deg = float(rule.params.get("expected_delta_deg", 90.0))
        angle_tol = float(rule.params.get("angle_tol_deg", 20.0))
        axis_tol = float(rule.params.get("axis_tol_deg", 25.0))
        signed = bool(rule.params.get("signed", True))

        if rule.params.get("axis_in_object") is not None:
            u = _axis_unit(rule.params["axis_in_object"], name=f"{rule.name}.axis_in_object")
            proj = q_rel[0] * u[0] + q_rel[1] * u[1] + q_rel[2] * u[2]
            signed_angle = math.degrees(2.0 * math.atan2(proj, q_rel[3]))
            actual_deg = _canonical_wrap_deg(signed_angle) if signed else abs(_canonical_wrap_deg(signed_angle))
            if vec_norm > 1e-6:
                rot_axis = (q_rel[0] / vec_norm, q_rel[1] / vec_norm, q_rel[2] / vec_norm)
                cos_axis = rot_axis[0] * u[0] + rot_axis[1] * u[1] + rot_axis[2] * u[2]
                if signed and expected_deg != 0.0:
                    cos_axis *= 1.0 if expected_deg > 0.0 else -1.0
                else:
                    cos_axis = abs(cos_axis)
                axis_err_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_axis))))
            else:
                axis_err_deg = 180.0
            metrics["actual_angle_deg"] = round(actual_deg, 2)
            metrics["expected_angle_deg"] = round(expected_deg, 2)
            metrics["axis_err_deg"] = round(axis_err_deg, 2)
            if fail_code is None:
                ang_diff = abs(_canonical_wrap_deg(actual_deg - expected_deg)) if signed else abs(actual_deg - abs(expected_deg))
                if ang_diff > angle_tol or axis_err_deg > axis_tol:
                    fail_code = "ROTATION_FAILED"
                    fail_advice = (
                        f"翻面角度/轴向未达预期：actual={actual_deg:+.1f}deg "
                        f"(expected={expected_deg:+.1f}±{angle_tol:.1f}deg), "
                        f"axis_err={axis_err_deg:.1f}deg (tol={axis_tol:.1f}deg)"
                    )
        else:
            exp_abs = abs(expected_deg)
            metrics["actual_angle_deg"] = round(theta_deg, 2)
            metrics["expected_angle_deg"] = round(exp_abs, 2)
            if fail_code is None and abs(theta_deg - exp_abs) > angle_tol:
                fail_code = "ROTATION_FAILED"
                fail_advice = (
                    f"翻面角度未达预期：actual={theta_deg:.1f}deg (expected={exp_abs:.1f}±{angle_tol:.1f}deg)"
                )

        status: JudgeStatus = "FAIL" if fail_code else "PASS"
        summary = (
            fail_advice
            if fail_code
            else f"angle={metrics['actual_angle_deg']:+.1f}deg (exp={metrics['expected_angle_deg']:+.1f}deg)"
            + (f" axis_err={metrics['axis_err_deg']:.1f}deg" if "axis_err_deg" in metrics else "")
        )
        return self._record(
            rule=rule,
            block_label=block_label,
            status=status,
            summary=summary,
            metrics=metrics,
            failure_code=fail_code,
            advice=fail_advice,
            evidence=evidence,
        )

    def _eval_place(
        self,
        ctx: Any,
        rule: TaskJudgeRule,
        block_label: str,
        iface: Any,
        prim_path: str,
        pre_entry: tuple[str, Vec3, QuatXyzw] | None,
        evidence: Mapping[str, Any],
    ) -> JudgeCheckResult:
        del pre_entry
        pos_after, q_after = _read_prim_pose_world(prim_path)
        l_grip, r_grip = _gripper_open_fractions(iface)
        metrics: dict[str, Any] = {
            "world_pos_m": [round(x, 4) for x in pos_after],
            "l_grip": l_grip,
            "r_grip": r_grip,
        }
        fail_code: str | None = None
        fail_advice: str | None = None

        ref_key = rule.params.get("reference_object_key")
        ref_prim = _resolve_rule_prim_path(
            ctx,
            object_key=str(ref_key).strip() if ref_key else None,
            params=rule.params,
            param_name="reference_object_prim_path",
        )
        if ref_prim:
            ref_pos, ref_q = _read_prim_pose_world(ref_prim)
            rel_xyz = rotate_vector_by_quat_inverse(
                (
                    pos_after[0] - ref_pos[0],
                    pos_after[1] - ref_pos[1],
                    pos_after[2] - ref_pos[2],
                ),
                ref_q,
            )
            metrics["rel_offset_m"] = [round(x, 4) for x in rel_xyz]
            if rule.params.get("target_offset_xyz") is not None:
                tx, ty, tz = _vec3(rule.params["target_offset_xyz"], name=f"{rule.name}.target_offset_xyz")
                err_xy = math.hypot(rel_xyz[0] - tx, rel_xyz[1] - ty)
                err_z = abs(rel_xyz[2] - tz)
                metrics["err_xy_m"] = round(err_xy, 4)
                metrics["err_z_m"] = round(err_z, 4)
                tol_xy = rule.params.get("tol_xy_m")
                tol_z = rule.params.get("tol_z_m")
                if tol_xy is not None and err_xy > float(tol_xy):
                    fail_code = "PLACEMENT_OUT_OF_TOLERANCE"
                    fail_advice = f"放置水平偏移过大：err_xy={err_xy:.3f}m > tol={float(tol_xy):.3f}m"
                elif tol_z is not None and err_z > float(tol_z):
                    fail_code = "PLACEMENT_OUT_OF_TOLERANCE"
                    fail_advice = f"放置高度偏移过大：err_z={err_z:.3f}m > tol={float(tol_z):.3f}m"

            min_z_off = rule.params.get("min_z_offset_m")
            max_z_off = rule.params.get("max_z_offset_m")
            if fail_code is None and min_z_off is not None and rel_xyz[2] < float(min_z_off):
                fail_code = "PLACEMENT_OUT_OF_TOLERANCE"
                fail_advice = f"放置相对高度 {rel_xyz[2]:.3f}m 低于台面下限 {float(min_z_off):.3f}m（可能跌落）"
            if fail_code is None and max_z_off is not None and rel_xyz[2] > float(max_z_off):
                fail_code = "PLACEMENT_OUT_OF_TOLERANCE"
                fail_advice = f"放置相对高度 {rel_xyz[2]:.3f}m 高于上限 {float(max_z_off):.3f}m"

        if fail_code is None and rule.params.get("expected_object_up_axis") is not None:
            up_local = _axis_unit(
                rule.params["expected_object_up_axis"],
                name=f"{rule.name}.expected_object_up_axis",
            )
            world_dir = rotate_vector_by_quat(up_local, q_after)
            up_err_deg = math.degrees(math.acos(max(-1.0, min(1.0, world_dir[2]))))
            up_tol = float(rule.params.get("up_axis_tol_deg", 22.0))
            metrics["expected_up_axis"] = rule.params["expected_object_up_axis"]
            metrics["up_axis_err_deg"] = round(up_err_deg, 2)
            if up_err_deg > up_tol:
                fail_code = "PLACE_WRONG_ORIENTATION"
                fail_advice = (
                    f"放置后物体朝向错误：期望局部轴 {rule.params['expected_object_up_axis']} 朝上，"
                    f"实际偏差 {up_err_deg:.1f}deg > {up_tol:.1f}deg"
                )

        if fail_code is None and bool(rule.params.get("require_grippers_open", True)):
            open_min = float(rule.params.get("grip_open_min", 0.70))
            grip_by_side = {"left": l_grip, "right": r_grip}
            stuck = [a for a in rule.arms if grip_by_side.get(a) is not None and float(grip_by_side[a]) < open_min]
            if stuck:
                fail_code = "GRIPPER_NOT_OPEN_AFTER_PLACE"
                fail_advice = (
                    f"放置后夹爪 [{', '.join(stuck)}] 未完全张开 ({_format_grip_pair(l_grip, r_grip)}, "
                    f"threshold>={open_min:.2f})"
                )

        status: JudgeStatus = "FAIL" if fail_code else "PASS"
        parts: list[str] = [_format_grip_pair(l_grip, r_grip)]
        if "err_xy_m" in metrics:
            parts.append(f"err_xy={metrics['err_xy_m']:.3f}m")
        if "up_axis_err_deg" in metrics:
            parts.append(f"up_err={metrics['up_axis_err_deg']:.1f}deg")
        summary = fail_advice if fail_code else " ".join(parts)
        return self._record(
            rule=rule,
            block_label=block_label,
            status=status,
            summary=summary,
            metrics=metrics,
            failure_code=fail_code,
            advice=fail_advice,
            evidence=evidence,
        )

    def finalize(self) -> TaskJudgeReport:
        with self._lock:
            checks = tuple(self._checks)
            feedback = tuple(self._feedback)
        overall: JudgeStatus = "PASS"
        for chk in checks:
            overall = _worst_status(overall, chk.status)
        return TaskJudgeReport(
            task_key=self._task_key,
            scene=self._scene,
            status=overall,
            checks=checks,
            step_feedback=feedback,
        )


__all__ = [
    "TASK_JUDGE_SCHEMA_VERSION",
    "CheckKind",
    "TaskJudgeReport",
    "TaskJudgeRule",
    "TaskJudgeSpec",
    "TaskQueueJudge",
    "parse_task_judge_config",
    "resolve_task_judge_spec",
]
