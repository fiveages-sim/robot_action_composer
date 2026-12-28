"""Declarative per-block runtime judge for standard YAML ``task_queue`` execution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import datetime as _dt
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Literal
import weakref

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

_DEFAULT_GET_ENTITY_POSE_WORLD_SERVICE = get_entity_pose_world_service
from robot_action_composer.task_runtime.judge_observer import (
    JudgeWorker,
    ObservationWindow,
    SettleParams,
    apply_settle_policy,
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

TASK_JUDGE_SCHEMA_VERSION = "rac.task_judge.v2"
CheckKind = Literal[
    "grasp",
    "held",
    "rotation",
    "place",
    "slip",
    "undisturbed",
    "base_motion",
    "clearance",
    "suction_contact",
]
_VALID_CHECKS = frozenset(
    {
        "grasp",
        "held",
        "rotation",
        "place",
        "slip",
        "undisturbed",
        "base_motion",
        "clearance",
        "suction_contact",
    }
)
_WORLD_FRAMES = frozenset({"world", "map", "odom"})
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
    monitor_hz: float = 5.0
    j67_warn_deg: float = 3.0
    diag_dir: str | None = None
    auto_diag_report: bool = True
    mode: str = "async"
    observer_hz: float = 10.0
    scene_usd: str | None = None


JUDGE_MODES = frozenset({"async", "blocking"})
JUDGE_MODE_ENV = "RAC_JUDGE_MODE"


def _env_judge_mode() -> str | None:
    raw = str(os.environ.get(JUDGE_MODE_ENV, "") or "").strip().lower()
    if not raw:
        return None
    if raw not in (*JUDGE_MODES, "off"):
        raise ValueError(f"{JUDGE_MODE_ENV} must be async|blocking|off, got {raw!r}")
    return raw


@dataclass(frozen=True)
class TaskJudgeReport:
    """Summary scorecard for one task_queue execution."""

    task_key: str
    scene: str
    status: JudgeStatus
    checks: tuple[JudgeCheckResult, ...]
    step_feedback: tuple[StepFeedbackRecord, ...]
    schema_version: str = TASK_JUDGE_SCHEMA_VERSION
    block_telemetry: tuple[dict[str, Any], ...] = ()
    primary_failure_category: str | None = None
    primary_failure_code: str | None = None
    recommended_route: str | None = None
    world_state_start: dict[str, Any] | None = None
    world_state_end: dict[str, Any] | None = None
    execution_error: str | None = None
    created: str = ""
    judge_mode: str = "blocking"
    judge_trace: tuple[dict[str, Any], ...] = ()
    async_stats: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    def format_summary(self) -> str:
        passed = sum(1 for c in self.checks if c.status == "PASS")
        warned = sum(1 for c in self.checks if c.status == "WARN")
        failed = sum(1 for c in self.checks if c.status == "FAIL")
        extras: list[str] = []
        if self.primary_failure_code:
            cat = f"{self.primary_failure_category}->" if self.primary_failure_category else ""
            route = self.recommended_route or ""
            extras.append(f"primary={self.primary_failure_code}({cat}{route})")
        min_j67_vals = [
            float(b["min_j67_margin_deg"])
            for b in self.block_telemetry
            if isinstance(b.get("min_j67_margin_deg"), (int, float))
        ]
        if min_j67_vals:
            extras.append(f"min_j67={min(min_j67_vals):.1f}deg")
        slip_vals = [
            float(b["in_hand_slip_pos_m"])
            for b in self.block_telemetry
            if isinstance(b.get("in_hand_slip_pos_m"), (int, float))
        ]
        if slip_vals:
            extras.append(f"max_slip={max(slip_vals) * 1000.0:.1f}mm")
        extra_s = (" " + " ".join(extras)) if extras else ""
        return (
            f"[Judge] Task {self.task_key!r} (scene={self.scene!r}): "
            f"status={self.status} total={len(self.checks)} "
            f"pass={passed} warn={warned} fail={failed}{extra_s}"
        )


def default_diag_report_path(diag_dir: str | Path, *, task_key: str, scene: str) -> Path:
    """Return ``<diag_dir>/<YYYYmmdd_HHMMSS>_<task>_<scene>/report.json``."""
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_task = (task_key or "task").replace("/", "_")
    safe_scene = (scene or "default").replace("/", "_")
    return Path(diag_dir) / f"{ts}_{safe_task}_{safe_scene}" / "report.json"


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
    diag_raw = raw.get("diag_dir")
    diag_dir = str(diag_raw).strip() if diag_raw not in (None, "") else None
    auto_diag_report = bool(raw.get("auto_diag_report", True))
    monitor_hz = max(0.0, float(raw.get("monitor_hz", 5.0)))
    mode = str(raw.get("mode", "async") or "async").strip().lower()
    if mode not in JUDGE_MODES:
        raise ValueError(f"judge.mode must be one of {sorted(JUDGE_MODES)}, got {mode!r}")
    env_mode = _env_judge_mode()
    if env_mode == "off":
        enabled = False
    elif env_mode is not None:
        mode = env_mode
    observer_hz = max(0.5, float(raw.get("observer_hz", 10.0)))
    j67_warn_deg = float(raw.get("j67_warn_deg", 3.0))
    scene_usd_raw = raw.get("scene_usd")
    scene_usd = str(scene_usd_raw).strip() if scene_usd_raw not in (None, "") else None
    raw_rules = raw.get("rules") or ()
    if not isinstance(raw_rules, Sequence) or isinstance(raw_rules, (str, bytes)):
        raise ValueError("judge.rules must be a list of rule mappings")
    rules = tuple(_parse_rule(r, idx=i) for i, r in enumerate(raw_rules))
    return TaskJudgeSpec(
        enabled=enabled,
        fail_fast=fail_fast,
        report_path=report_path,
        rules=rules,
        monitor_hz=monitor_hz,
        j67_warn_deg=j67_warn_deg,
        diag_dir=diag_dir,
        auto_diag_report=auto_diag_report,
        mode=mode,
        observer_hz=observer_hz,
        scene_usd=scene_usd,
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
            monitor_hz=spec.monitor_hz,
            j67_warn_deg=spec.j67_warn_deg,
            diag_dir=spec.diag_dir,
            auto_diag_report=spec.auto_diag_report,
            mode=spec.mode,
            observer_hz=spec.observer_hz,
            scene_usd=spec.scene_usd,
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


def _block_matches_name(spec: Any, name: str | None) -> bool:
    target = str(name or "").strip().lower()
    if not target:
        return False
    bid = str(getattr(spec, "id", "") or "").strip().lower()
    skill = str(getattr(spec, "skill", "") or "").strip().lower()
    return target == bid or target == skill


def _block_matches_rule(spec: Any, rule: TaskJudgeRule) -> bool:
    return _block_matches_name(spec, rule.after_block)


def _block_starts_span(spec: Any, rule: TaskJudgeRule) -> bool:
    start_name = str(rule.params.get("from_block") or rule.after_block).strip()
    return _block_matches_name(spec, start_name)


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


def _is_fsm_in_hold(iface: Any) -> bool:
    """Return True if the robot controller FSM reports HOLD (state == 2)."""
    if iface is None:
        return False
    fsm_state: int | None = None
    get_fsm = getattr(iface, "get_fsm_state", None)
    if callable(get_fsm):
        try:
            raw = get_fsm()
            if raw is not None:
                fsm_state = int(raw)
        except Exception:
            fsm_state = None
    if fsm_state is None:
        raw_attr = getattr(iface, "_current_fsm_state", None)
        if raw_attr is not None:
            try:
                fsm_state = int(raw_attr)
            except (TypeError, ValueError):
                fsm_state = None
    return fsm_state == 2


def _arm_joint_positions(iface: Any, arms: Sequence[str]) -> dict[str, float] | None:
    """Snapshot arm/body/waist joint positions (rad) for finite-difference velocity checks."""
    js = getattr(iface, "latest_joint_state", None)
    if not isinstance(js, Mapping):
        return None
    names = js.get("names")
    positions = js.get("positions")
    if not names or not positions or len(names) != len(positions):
        return None
    arm_tokens = tuple(a.strip().lower() for a in arms if str(a).strip())
    out: dict[str, float] = {}
    for raw_name, raw_pos in zip(names, positions):
        name = str(raw_name).lower()
        if any(tok in name for tok in ("gripper", "finger", "wheel", "steer")):
            continue
        if any(tok in name for tok in (*arm_tokens, "body", "waist")):
            out[name] = float(raw_pos)
    return out or None


def _max_arm_joint_speed(
    iface: Any,
    arms: Sequence[str],
    *,
    prev_positions: Mapping[str, float] | None = None,
    dt: float | None = None,
) -> tuple[float | None, dict[str, float] | None]:
    """Return (max |joint velocity| in rad/s, current_positions) across requested arms/body.

    When live joint positions update across polls (``max |Δq| > 0``), computes
    ``min(raw_vel, max |Δq| / dt)`` so high-frequency PhysX PD velocity chatter on
    stationary joints does not cause false motion-settle timeouts.
    """
    js = getattr(iface, "latest_joint_state", None)
    if not isinstance(js, Mapping):
        return None, None
    names = js.get("names")
    vels = js.get("velocities")
    cur_pos = _arm_joint_positions(iface, arms)

    raw_max: float | None = None
    if names and vels and len(names) == len(vels):
        arm_tokens = tuple(a.strip().lower() for a in arms if str(a).strip())
        for raw_name, raw_vel in zip(names, vels):
            name = str(raw_name).lower()
            if any(tok in name for tok in ("gripper", "finger", "wheel", "steer")):
                continue
            if any(tok in name for tok in (*arm_tokens, "body", "waist")):
                val = abs(float(raw_vel))
                raw_max = val if raw_max is None or val > raw_max else raw_max

    pos_speed: float | None = None
    if cur_pos and prev_positions and dt is not None and dt > 1e-9:
        max_dq = 0.0
        for k, q_cur in cur_pos.items():
            q_prev = prev_positions.get(k)
            if q_prev is not None:
                dq = abs(q_cur - q_prev)
                if dq > max_dq:
                    max_dq = dq
        # Only trust finite-difference speed when positions are live-updating (max_dq > 0);
        # constant mock positions (max_dq == 0 with non-zero velocities) keep raw_max.
        if max_dq > 0.0:
            pos_speed = max_dq / dt

    if raw_max is not None and pos_speed is not None:
        return min(raw_max, pos_speed), cur_pos
    if raw_max is not None:
        return raw_max, cur_pos
    return pos_speed, cur_pos


def _yaw_from_quat_xyzw(q: QuatXyzw) -> float:
    qx, qy, qz, qw = quat_normalize(q)
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def _pose_msg_to_vec_quat(raw: Any) -> tuple[Vec3, QuatXyzw] | None:
    pose = getattr(raw, "pose", raw)
    pos = getattr(pose, "position", None)
    ori = getattr(pose, "orientation", None)
    if pos is None or ori is None:
        return None
    try:
        p = (float(pos.x), float(pos.y), float(pos.z))
        q = quat_normalize((float(ori.x), float(ori.y), float(ori.z), float(ori.w)))
    except (AttributeError, TypeError, ValueError):
        return None
    return p, q


def _read_ee_world_poses(
    ctx: Any,
    iface: Any,
    arms: Sequence[str],
) -> dict[str, tuple[Vec3, QuatXyzw]]:
    """Read live EE poses in world frame for requested arms (best-effort, non-raising)."""
    if iface is None:
        return {}
    out: dict[str, tuple[Vec3, QuatXyzw]] = {}
    base_world: tuple[Vec3, QuatXyzw] | None = None
    base_loaded = False

    for arm in arms:
        side = str(arm).strip().lower()
        if side not in ("left", "right"):
            continue
        handler = getattr(iface, f"{side}_arm_handler", None)
        if handler is None:
            continue
        get_pose = getattr(handler, "get_pose", None)
        if not callable(get_pose):
            continue
        try:
            raw_pose = get_pose()
        except Exception:
            continue
        if raw_pose is None:
            continue
        fid = ""
        get_fid = getattr(handler, "get_frame_id", None)
        if callable(get_fid):
            try:
                fid = str(get_fid() or "").strip()
            except Exception:
                fid = ""
        if not fid:
            fid = str(getattr(ctx, "frame_id", "") or "").strip()
        if not fid or fid.lower() in _WORLD_FRAMES:
            pq = _pose_msg_to_vec_quat(raw_pose)
            if pq is not None:
                out[side] = pq
            continue
        # Non-world frame: try interface.transform_pose -> world first, else compose with base_link world pose.
        transformed = None
        tf_fn = getattr(iface, "transform_pose", None)
        if callable(tf_fn):
            try:
                transformed = tf_fn(raw_pose, fid, "world", timeout=0.5)
            except Exception:
                transformed = None
        if transformed is not None:
            pq = _pose_msg_to_vec_quat(transformed)
            if pq is not None:
                out[side] = pq
                continue
        pq_local = _pose_msg_to_vec_quat(raw_pose)
        if pq_local is None:
            continue
        if not base_loaded:
            base_loaded = True
            base_path = str(getattr(ctx, "base_link_entity_path", "") or "").strip()
            if base_path:
                try:
                    base_world = _read_prim_pose_world(base_path)
                except Exception:
                    base_world = None
        if base_world is not None:
            bp, bq = base_world
            lp, lq = pq_local
            rot_p = rotate_vector_by_quat(lp, bq)
            out[side] = (
                (bp[0] + rot_p[0], bp[1] + rot_p[1], bp[2] + rot_p[2]),
                quat_normalize(quat_multiply(bq, lq)),
            )
    return out


def _relative_ee_obj_pose(
    ee_world: tuple[Vec3, QuatXyzw],
    obj_world: tuple[Vec3, QuatXyzw],
) -> tuple[Vec3, QuatXyzw]:
    """Compute ``T_ee_obj = inv(T_world_ee) @ T_world_obj``."""
    ep, eq = ee_world
    op, oq = obj_world
    p_rel = rotate_vector_by_quat_inverse((op[0] - ep[0], op[1] - ep[1], op[2] - ep[2]), eq)
    q_rel = quat_normalize(quat_multiply(quat_conjugate(eq), oq))
    return p_rel, q_rel


def _compute_in_hand_slip(
    refs: Mapping[str, tuple[Vec3, QuatXyzw]],
    ee_world: Mapping[str, tuple[Vec3, QuatXyzw]],
    obj_world: tuple[Vec3, QuatXyzw],
    arms: Sequence[str],
) -> tuple[float | None, float | None, dict[str, dict[str, float]]]:
    """Compare current ``T_ee_obj`` against grasp reference; return (max_pos_m, max_ori_deg, per_arm)."""
    per_arm: dict[str, dict[str, float]] = {}
    max_pos: float | None = None
    max_ori: float | None = None
    for arm in arms:
        side = str(arm).strip().lower()
        if side not in refs or side not in ee_world:
            continue
        ref_p, ref_q = refs[side]
        cur_p, cur_q = _relative_ee_obj_pose(ee_world[side], obj_world)
        dp = math.sqrt(
            (cur_p[0] - ref_p[0]) ** 2
            + (cur_p[1] - ref_p[1]) ** 2
            + (cur_p[2] - ref_p[2]) ** 2
        )
        da = _quat_geodesic_deg(ref_q, cur_q)
        per_arm[side] = {"pos_m": round(dp, 5), "ori_deg": round(da, 2)}
        max_pos = dp if max_pos is None or dp > max_pos else max_pos
        max_ori = da if max_ori is None or da > max_ori else max_ori
    return max_pos, max_ori, per_arm


def format_place_summary(metrics: Mapping[str, Any]) -> str:
    parts: list[str] = [_format_grip_pair(metrics.get("l_grip"), metrics.get("r_grip"))]
    if "err_xy_m" in metrics:
        parts.append(f"err_xy={metrics['err_xy_m']:.3f}m")
    if "rel_yaw_deg" in metrics:
        parts.append(f"rel_yaw={metrics['rel_yaw_deg']:+.2f}deg")
    if "up_axis_err_deg" in metrics:
        parts.append(f"up_err={metrics['up_axis_err_deg']:.1f}deg")
    return " ".join(parts)


def evaluate_place_predicate(
    rule: TaskJudgeRule,
    pos_after: Vec3,
    q_after: QuatXyzw,
    ref_pose: tuple[Vec3, QuatXyzw] | None,
    l_grip: float | None,
    r_grip: float | None,
) -> tuple[dict[str, Any], str | None, str | None]:
    """Pure ``place`` predicate shared by the online judge and offline rejudge."""
    metrics: dict[str, Any] = {
        "world_pos_m": [round(x, 4) for x in pos_after],
        "l_grip": l_grip,
        "r_grip": r_grip,
    }
    fail_code: str | None = None
    fail_advice: str | None = None

    if ref_pose is not None:
        ref_pos, ref_q = ref_pose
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

        if rule.params.get("expected_rel_yaw_deg") is not None:
            q_rel_ref = quat_normalize(quat_multiply(quat_conjugate(ref_q), q_after))
            rel_yaw_deg = _canonical_wrap_deg(math.degrees(_yaw_from_quat_xyzw(q_rel_ref)))
            exp_rel_yaw = float(rule.params["expected_rel_yaw_deg"])
            rel_yaw_tol = float(rule.params.get("rel_yaw_tol_deg", 5.0))
            rel_yaw_err = abs(_canonical_wrap_deg(rel_yaw_deg - exp_rel_yaw))
            metrics["rel_yaw_deg"] = round(rel_yaw_deg, 2)
            metrics["expected_rel_yaw_deg"] = round(exp_rel_yaw, 2)
            metrics["rel_yaw_err_deg"] = round(rel_yaw_err, 2)
            if fail_code is None and rel_yaw_err > rel_yaw_tol:
                fail_code = "PLACE_WRONG_ORIENTATION"
                fail_advice = (
                    f"相对偏航角未到位：rel_yaw={rel_yaw_deg:+.2f}deg "
                    f"(expected={exp_rel_yaw:+.2f}±{rel_yaw_tol:.2f}deg)"
                )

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

    box_min_raw = rule.params.get("world_box_min_xyz")
    box_max_raw = rule.params.get("world_box_max_xyz")
    if fail_code is None and (box_min_raw is not None or box_max_raw is not None):
        if box_min_raw is None or box_max_raw is None:
            raise ValueError(f"{rule.name}: world_box_min_xyz and world_box_max_xyz must be set together")
        bmin = _vec3(box_min_raw, name=f"{rule.name}.world_box_min_xyz")
        bmax = _vec3(box_max_raw, name=f"{rule.name}.world_box_max_xyz")
        inside = all(bmin[i] <= pos_after[i] <= bmax[i] for i in range(3))
        metrics["in_world_box"] = inside
        if not inside:
            fail_code = "OBJECT_OUTSIDE_TARGET_REGION"
            fail_advice = (
                f"物体最终位置 ({pos_after[0]:.3f},{pos_after[1]:.3f},{pos_after[2]:.3f}) 不在目标区域 "
                f"[{bmin[0]:.3f},{bmax[0]:.3f}]x[{bmin[1]:.3f},{bmax[1]:.3f}]x[{bmin[2]:.3f},{bmax[2]:.3f}] 内"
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
    return metrics, fail_code, fail_advice


def evaluate_rotation_angle(
    rule: TaskJudgeRule,
    q_before: QuatXyzw,
    q_after: QuatXyzw,
) -> tuple[dict[str, Any], str | None, str | None]:
    """Pure rotation-angle/axis/up-axis predicate shared by online judge and offline rejudge."""
    metrics: dict[str, Any] = {}
    fail_code: str | None = None
    fail_advice: str | None = None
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

    expected_up_raw = rule.params.get("expected_object_up_axis")
    up_tol = float(rule.params.get("up_axis_tol_deg", 22.0))
    min_delta_deg = float(rule.params.get("min_delta_deg", 35.0))
    up_err_deg: float | None = None
    target_up_ok = False
    if expected_up_raw is not None:
        up_local = _axis_unit(expected_up_raw, name=f"{rule.name}.expected_object_up_axis")
        world_dir = rotate_vector_by_quat(up_local, q_after)
        up_err_deg = math.degrees(math.acos(max(-1.0, min(1.0, world_dir[2]))))
        metrics["expected_up_axis"] = expected_up_raw
        metrics["up_axis_err_deg"] = round(up_err_deg, 2)
        target_up_ok = up_err_deg <= up_tol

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
        ang_diff = abs(_canonical_wrap_deg(actual_deg - expected_deg)) if signed else abs(actual_deg - abs(expected_deg))
        if expected_up_raw is not None:
            if signed:
                delta_progress_ok = (
                    actual_deg >= min_delta_deg
                    if expected_deg >= 0.0
                    else actual_deg <= -min_delta_deg
                )
            else:
                delta_progress_ok = abs(actual_deg) >= min_delta_deg
            rot_ok = (axis_err_deg <= axis_tol) and target_up_ok and (ang_diff <= angle_tol or delta_progress_ok)
        else:
            rot_ok = (ang_diff <= angle_tol) and (axis_err_deg <= axis_tol)
        if not rot_ok:
            fail_code = "ROTATION_FAILED"
            fail_advice = (
                f"翻面角度/轴向未达预期：actual={actual_deg:+.1f}deg "
                f"(expected={expected_deg:+.1f}±{angle_tol:.1f}deg), "
                f"axis_err={axis_err_deg:.1f}deg (tol={axis_tol:.1f}deg)"
            )
            if up_err_deg is not None:
                fail_advice += f", up_err={up_err_deg:.1f}deg (tol={up_tol:.1f}deg)"
    else:
        exp_abs = abs(expected_deg)
        metrics["actual_angle_deg"] = round(theta_deg, 2)
        metrics["expected_angle_deg"] = round(exp_abs, 2)
        if expected_up_raw is not None:
            delta_progress_ok = theta_deg >= min_delta_deg
            rot_ok = target_up_ok and (abs(theta_deg - exp_abs) <= angle_tol or delta_progress_ok)
        else:
            rot_ok = abs(theta_deg - exp_abs) <= angle_tol
        if not rot_ok:
            fail_code = "ROTATION_FAILED"
            fail_advice = (
                f"翻面角度未达预期：actual={theta_deg:.1f}deg (expected={exp_abs:.1f}±{angle_tol:.1f}deg)"
            )
            if up_err_deg is not None:
                fail_advice += f", up_err={up_err_deg:.1f}deg (tol={up_tol:.1f}deg)"
    return metrics, fail_code, fail_advice


def rule_uses_window(rule: TaskJudgeRule) -> bool:
    """True when a rule is evaluated through a non-blocking settle observation window.

    Only released objects are observed (``place``, or ``rotation`` with ``require_held: false``);
    in-hand checks are snapshots at block end because the next block moves the object immediately.
    """
    if rule.check not in ("place", "rotation"):
        return False
    if not bool(rule.params.get("wait_until_settled", True)):
        return False
    if rule.check == "rotation" and bool(rule.params.get("require_held", True)):
        return False
    return True


def _block_mentions(spec: Any, needles: Sequence[str]) -> bool:
    """True when a block's params reference any of ``needles`` (object keys / prim paths)."""
    wanted = {str(n).strip() for n in needles if str(n or "").strip()}
    if not wanted:
        return False
    params = getattr(spec, "params", None) or {}

    def _walk(v: Any) -> bool:
        if isinstance(v, str):
            return v.strip() in wanted
        if isinstance(v, Mapping):
            return any(_walk(x) for x in v.values())
        if isinstance(v, (list, tuple)):
            return any(_walk(x) for x in v)
        return False

    return _walk(params)


_LIVE_ASYNC_JUDGES: "weakref.WeakSet[TaskQueueJudge]" = weakref.WeakSet()
_LIVE_LOCK = threading.Lock()



class _BlockMonitor:
    """Lightweight in-memory telemetry sampler spanning a single block execution."""

    def __init__(
        self,
        *,
        block_label: str,
        skill: str,
        probe: DeterministicProbeCollector,
        monitor_hz: float,
        base_start: tuple[Vec3, QuatXyzw] | None,
    ) -> None:
        self.block_label = block_label
        self.skill = skill
        self._probe = probe
        self._interval = (1.0 / monitor_hz) if monitor_hz > 0.0 else 0.0
        self._t0 = time.monotonic()
        self._base_start = base_start
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples = 0
        self.peak_ee_pos_err_m: float | None = None
        self.peak_ee_ori_err_rad: float | None = None
        self.saturated_joints: set[str] = set()
        self.min_j67_margin_deg: float | None = None
        self.j67_saturated_ever = False
        self.gripper_stalled_interlock_ever = False
        self.fsm_in_hold_samples = 0
        self.body_x_start: float | None = None
        self.body_x_end: float | None = None
        self.body_x_min: float | None = None
        self.body_x_max: float | None = None
        self.body_pitch_min_deg: float | None = None
        self.body_pitch_max_deg: float | None = None
        self._t_end: float | None = None

    def _ingest(self, snap: Mapping[str, Any]) -> None:
        with self._lock:
            self.samples += 1
            pe = snap.get("ee_pos_error_m")
            if isinstance(pe, (int, float)) and math.isfinite(pe):
                val = float(pe)
                if self.peak_ee_pos_err_m is None or val > self.peak_ee_pos_err_m:
                    self.peak_ee_pos_err_m = val
            oe = snap.get("ee_orient_error_rad")
            if isinstance(oe, (int, float)) and math.isfinite(oe):
                val = float(oe)
                if self.peak_ee_ori_err_rad is None or val > self.peak_ee_ori_err_rad:
                    self.peak_ee_ori_err_rad = val
            for jn in snap.get("saturated_joints") or ():
                self.saturated_joints.add(str(jn))
            mj = snap.get("min_j67_margin_deg")
            if isinstance(mj, (int, float)) and math.isfinite(mj):
                val = float(mj)
                if self.min_j67_margin_deg is None or val < self.min_j67_margin_deg:
                    self.min_j67_margin_deg = val
            if snap.get("j67_saturated") is True:
                self.j67_saturated_ever = True
            if snap.get("gripper_stalled_interlock") is True:
                self.gripper_stalled_interlock_ever = True
            if snap.get("fsm_in_hold") is True:
                self.fsm_in_hold_samples += 1
            bp = snap.get("body_pose")
            if isinstance(bp, Mapping):
                bx = bp.get("x_m")
                if isinstance(bx, (int, float)) and math.isfinite(bx):
                    bx_f = float(bx)
                    if self.body_x_start is None:
                        self.body_x_start = bx_f
                    self.body_x_end = bx_f
                    if self.body_x_min is None or bx_f < self.body_x_min:
                        self.body_x_min = bx_f
                    if self.body_x_max is None or bx_f > self.body_x_max:
                        self.body_x_max = bx_f
                bpd = bp.get("pitch_deg")
                if isinstance(bpd, (int, float)) and math.isfinite(bpd):
                    bp_f = float(bpd)
                    if self.body_pitch_min_deg is None or bp_f < self.body_pitch_min_deg:
                        self.body_pitch_min_deg = bp_f
                    if self.body_pitch_max_deg is None or bp_f > self.body_pitch_max_deg:
                        self.body_pitch_max_deg = bp_f

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._ingest(self._probe.sample_fast(step_context=f"monitor:{self.block_label}"))
            except Exception:
                pass
            if self._stop.wait(self._interval):
                break

    def start(self) -> None:
        try:
            self._ingest(self._probe.sample_fast(step_context=f"pre:{self.block_label}"))
        except Exception:
            pass
        if self._interval > 0.0:
            self._thread = threading.Thread(
                target=self._loop,
                name=f"rac-judge-mon-{self.block_label[:24]}",
                daemon=True,
            )
            self._thread.start()

    def request_stop(self) -> None:
        """Stop sampling at block end (cheap, in-memory); summary may be built later."""
        if self._t_end is not None:
            return
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        try:
            self._ingest(self._probe.sample_fast(step_context=f"post:{self.block_label}"))
        except Exception:
            pass
        self._t_end = time.monotonic()

    def stop(self, *, base_end: tuple[Vec3, QuatXyzw] | None) -> dict[str, Any]:
        self.request_stop()
        duration_s = max(0.0, (self._t_end or time.monotonic()) - self._t0)
        with self._lock:
            out: dict[str, Any] = {
                "block": self.block_label,
                "skill": self.skill,
                "duration_s": round(duration_s, 3),
                "samples": self.samples,
                "peak_ee_pos_error_m": (
                    round(self.peak_ee_pos_err_m, 5) if self.peak_ee_pos_err_m is not None else None
                ),
                "peak_ee_orient_error_rad": (
                    round(self.peak_ee_ori_err_rad, 5) if self.peak_ee_ori_err_rad is not None else None
                ),
                "saturated_joints": sorted(self.saturated_joints),
                "min_j67_margin_deg": (
                    round(self.min_j67_margin_deg, 2) if self.min_j67_margin_deg is not None else None
                ),
                "j67_saturated_ever": self.j67_saturated_ever,
                "gripper_stalled_interlock_ever": self.gripper_stalled_interlock_ever,
                "fsm_in_hold_samples": self.fsm_in_hold_samples,
            }
            if self.body_x_min is not None and self.body_x_max is not None:
                out["body_x_start_m"] = round(self.body_x_start, 4) if self.body_x_start is not None else None
                out["body_x_end_m"] = round(self.body_x_end, 4) if self.body_x_end is not None else None
                out["body_x_min_m"] = round(self.body_x_min, 4)
                out["body_x_max_m"] = round(self.body_x_max, 4)
                out["body_x_span_m"] = round(self.body_x_max - self.body_x_min, 4)
                out["body_back_lean_ever"] = bool(self.body_x_min < -0.05)
            if self.body_pitch_min_deg is not None and self.body_pitch_max_deg is not None:
                out["body_pitch_span_deg"] = round(self.body_pitch_max_deg - self.body_pitch_min_deg, 2)
        if self._base_start is not None:
            bp, bq = self._base_start
            out["base_start_xy_yaw"] = [round(bp[0], 4), round(bp[1], 4), round(_yaw_from_quat_xyzw(bq), 4)]
        if base_end is not None:
            ep, eq = base_end
            out["base_end_xy_yaw"] = [round(ep[0], 4), round(ep[1], 4), round(_yaw_from_quat_xyzw(eq), 4)]
            if self._base_start is not None:
                bp, bq = self._base_start
                out["base_travel_xy_m"] = round(math.hypot(ep[0] - bp[0], ep[1] - bp[1]), 4)
                dyaw = _canonical_wrap_deg(math.degrees(_yaw_from_quat_xyzw(eq) - _yaw_from_quat_xyzw(bq)))
                out["base_dyaw_deg"] = round(dyaw, 2)
        return out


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
        scene_usd: str | Path | None = None,
    ) -> None:
        self._spec = spec
        self._task_key = str(task_key)
        self._scene = str(scene)
        self._interface = interface
        self._scene_usd: str | None = (
            str(Path(scene_usd).expanduser().resolve())
            if scene_usd
            else (str(Path(spec.scene_usd).expanduser().resolve()) if spec.scene_usd else None)
        )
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
                    j67_margin_warn_deg=float(spec.j67_warn_deg),
                ),
            )
        self._lock = threading.Lock()
        self._pre_poses: dict[str, tuple[str, Vec3, QuatXyzw]] = {}
        self._grasp_refs: dict[str, dict[str, tuple[Vec3, QuatXyzw]]] = {}
        self._active_monitors: dict[tuple[int, str], _BlockMonitor] = {}
        self._block_telemetry: list[dict[str, Any]] = []
        self._world_state_start: dict[str, Any] | None = None
        self._world_state_end: dict[str, Any] | None = None
        self._execution_error: str | None = None
        self._checks: list[JudgeCheckResult] = []
        self._feedback: list[StepFeedbackRecord] = []
        self._step_counter = 0
        # ---- async observer state ----
        self._async = bool(spec.enabled) and str(spec.mode or "async") == "async"
        self._tls = threading.local()
        self._worker: JudgeWorker | None = None
        self._abort_error: JudgeAbortError | None = None
        self._abort_raised = False
        self._block_seq = 0
        self._pre_slots: dict[str, dict[str, Any]] = {}
        self._mon_summaries: dict[str, dict[str, Any]] = {}
        self._trace: list[dict[str, Any]] = []
        self._hook_wall_s: list[float] = []
        self._finalized = False
        self._undisturbed_spans: dict[str, dict[str, Any]] = {}
        self._base_motion_spans: dict[str, dict[str, Any]] = {}
        self._clearance_spans: dict[str, dict[str, Any]] = {}
        self._clearance_stop = threading.Event()
        self._clearance_thread: threading.Thread | None = None
        self._clearance_block_label: str = ""

    def set_world_state_start(self, state: Mapping[str, Any] | None) -> None:
        with self._lock:
            self._world_state_start = dict(state) if isinstance(state, Mapping) else None

    def set_world_state_end(self, state: Mapping[str, Any] | None) -> None:
        with self._lock:
            self._world_state_end = dict(state) if isinstance(state, Mapping) else None

    def record_execution_error(self, error: BaseException | str) -> None:
        with self._lock:
            self._execution_error = str(error)

    def _try_read_base_pose(self, ctx: Any) -> tuple[Vec3, QuatXyzw] | None:
        base_path = str(getattr(ctx, "base_link_entity_path", "") or "").strip()
        if not base_path:
            return None
        try:
            return _read_prim_pose_world(base_path)
        except Exception:
            return None

    def _capture_grasp_ref(
        self,
        ctx: Any,
        iface: Any,
        prim_path: str,
        arms: Sequence[str],
        obj_pose: tuple[Vec3, QuatXyzw] | None = None,
    ) -> dict[str, tuple[Vec3, QuatXyzw]]:
        if not prim_path:
            return {}
        ee_world = _read_ee_world_poses(ctx, iface, arms)
        if not ee_world:
            return {}
        if obj_pose is None:
            try:
                obj_pose = _read_prim_pose_world(prim_path)
            except Exception:
                return {}
        refs = {side: _relative_ee_obj_pose(ee_pq, obj_pose) for side, ee_pq in ee_world.items()}
        if refs:
            with self._lock:
                self._grasp_refs[prim_path] = refs
        return refs

    def _evaluate_slip_metrics(
        self,
        ctx: Any,
        rule: TaskJudgeRule,
        iface: Any,
        prim_path: str,
        obj_pose: tuple[Vec3, QuatXyzw],
        metrics: dict[str, Any],
    ) -> tuple[JudgeStatus | None, str | None, str | None]:
        """Populate ``metrics`` with in-hand slip and check optional warn/fail thresholds."""
        with self._lock:
            refs = dict(self._grasp_refs.get(prim_path) or {})
        if not refs:
            return None, None, None
        ee_world = _read_ee_world_poses(ctx, iface, rule.arms)
        slip_pos, slip_ori, per_arm = _compute_in_hand_slip(refs, ee_world, obj_pose, rule.arms)
        if slip_pos is None and slip_ori is None:
            return None, None, None
        if slip_pos is not None:
            metrics["in_hand_slip_pos_m"] = round(slip_pos, 5)
        if slip_ori is not None:
            metrics["in_hand_slip_ori_deg"] = round(slip_ori, 2)
        metrics["in_hand_slip_by_arm"] = per_arm

        max_pos = rule.params.get("max_in_hand_slip_m")
        max_ori = rule.params.get("max_in_hand_slip_deg")
        warn_pos = rule.params.get("warn_in_hand_slip_m")
        warn_ori = rule.params.get("warn_in_hand_slip_deg")
        if (
            (max_pos is not None and slip_pos is not None and slip_pos > float(max_pos))
            or (max_ori is not None and slip_ori is not None and slip_ori > float(max_ori))
        ):
            pos_s = f"{slip_pos * 1000.0:.1f}mm" if slip_pos is not None else "n/a"
            ori_s = f"{slip_ori:.1f}deg" if slip_ori is not None else "n/a"
            return (
                "FAIL",
                "IN_HAND_SLIP_EXCEEDED",
                f"手内滑移超限：pos={pos_s}, ori={ori_s}（抓点力封闭不足或中途擦碰）",
            )
        if (
            (warn_pos is not None and slip_pos is not None and slip_pos > float(warn_pos))
            or (warn_ori is not None and slip_ori is not None and slip_ori > float(warn_ori))
        ):
            pos_s = f"{slip_pos * 1000.0:.1f}mm" if slip_pos is not None else "n/a"
            ori_s = f"{slip_ori:.1f}deg" if slip_ori is not None else "n/a"
            return (
                "WARN",
                "IN_HAND_SLIP_WARN",
                f"手内滑移偏大：pos={pos_s}, ori={ori_s}",
            )
        return None, None, None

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
        settle = getattr(self._tls, "settle", None)
        if settle is not None:
            metrics = dict(metrics)
            metrics["settle"] = dict(settle)
            status, failure_code, advice, summary = apply_settle_policy(  # type: ignore[assignment]
                status, failure_code, advice, summary, settle
            )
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
        self._note_trace(status=status, failure_code=failure_code, metrics=metrics)
        if status == "FAIL" and self._spec.fail_fast:
            cat_tag = f" [{category}->{route}]" if category else ""
            adv = f" | advice: {advice}" if advice else ""
            err = JudgeAbortError(
                f"[Judge] ABORT rule={rule.name}{tag}{cat_tag} block={block_label}: {summary}{adv}",
                failure_category=category,
                failure_code=failure_code,
                route_action=route,
                feedback=fb,
            )
            if getattr(self._tls, "defer_abort", False):
                with self._lock:
                    if self._abort_error is None:
                        self._abort_error = err
                print(f"[Judge] fail_fast: {rule.name} FAIL -> abort at next block boundary")
                return res
            raise err
        return res

    def _read_prim_poses_batch(
        self,
        prim_paths: Sequence[str],
    ) -> tuple[dict[str, tuple[Vec3, QuatXyzw]], dict[str, float]]:
        """Read world poses (and optional linear speeds) for unique prims in one batch RPC when supported."""
        unique = list(dict.fromkeys(p for p in prim_paths if p))
        if not unique:
            return {}, {}
        poses: dict[str, tuple[Vec3, QuatXyzw]] = {}
        speeds: dict[str, float] = {}

        sim = getattr(self._probe, "_sim", None)
        batch_fn = getattr(sim, "get_entity_poses_world", None) if sim is not None else None
        use_batch = (
            callable(batch_fn)
            and get_entity_pose_world_service is _DEFAULT_GET_ENTITY_POSE_WORLD_SERVICE
        )
        if use_batch:
            try:
                raw = batch_fn(unique)
                if isinstance(raw, Mapping):
                    for prim in unique:
                        entry = raw.get(prim)
                        if isinstance(entry, Sequence) and len(entry) >= 2:
                            pos, quat = entry[0], entry[1]
                            poses[prim] = (
                                (float(pos[0]), float(pos[1]), float(pos[2])),
                                quat_normalize(
                                    (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
                                ),
                            )
                            if len(entry) >= 3 and entry[2] is not None:
                                speeds[prim] = float(entry[2])
            except Exception:
                pass

        for prim in unique:
            if prim not in poses:
                try:
                    poses[prim] = _read_prim_pose_world(prim)
                except Exception:
                    pass
        return poses, speeds

    def pre_block_hook(self, ctx: Any, spec: Any) -> None:
        if not self._spec.enabled:
            return
        if self._async:
            self._pre_block_hook_async(ctx, spec)
            return
        self._pre_block_hook_blocking(ctx, spec)

    def _pre_block_hook_blocking(self, ctx: Any, spec: Any) -> None:
        block_label = str(getattr(spec, "id", "") or getattr(spec, "skill", "") or "block")
        skill_name = str(getattr(spec, "skill", "") or "")
        iface = getattr(ctx, "interface", None) or self._interface
        if iface is not None:
            mon = _BlockMonitor(
                block_label=block_label,
                skill=skill_name,
                probe=self._probe,
                monitor_hz=self._spec.monitor_hz,
                base_start=self._try_read_base_pose(ctx),
            )
            mon.start()
            with self._lock:
                self._active_monitors[(threading.get_ident(), block_label)] = mon

        matching = [r for r in self._spec.rules if _block_matches_rule(spec, r)]
        span_starts = [
            r for r in self._spec.rules
            if r.check in ("undisturbed", "base_motion", "clearance") and _block_starts_span(spec, r)
        ]
        self._clearance_block_label = block_label
        for rule in span_starts:
            if rule.check == "base_motion":
                self._start_base_motion_span(rule, base_start=self._try_read_base_pose(ctx), t_sim=self._now(ctx))
            elif rule.check == "undisturbed":
                p_path = _resolve_rule_prim_path(ctx, object_key=rule.object_key, params=rule.params)
                if p_path:
                    try:
                        pq = _read_prim_pose_world(p_path)
                        self._start_undisturbed_span(rule, prim_path=p_path, pose=pq, t_sim=self._now(ctx))
                    except Exception:
                        pass
            elif rule.check == "clearance":
                self._start_clearance_span(ctx, rule, block_label=block_label, t_sim=self._now(ctx))
        self._sample_active_undisturbed_spans(block_label)
        self._sample_active_clearance_spans(block_label, ctx=ctx)
        if not matching:
            return
        # Only rules that compare against pre-block pose (grasp/held/rotation) or need
        # an initial grasp ref (slip without prior grasp) require pre-block entity RPCs.
        # `place` rules ignore pre_entry completely, so skip them to avoid wasted RPCs.
        rules_needing_pre: list[tuple[TaskJudgeRule, str, bool]] = []
        for rule in matching:
            if rule.check in ("undisturbed", "base_motion", "clearance", "suction_contact"):
                continue
            prim_path = _resolve_rule_prim_path(
                ctx,
                object_key=rule.object_key,
                params=rule.params,
            )
            if not prim_path:
                continue
            with self._lock:
                has_ref = prim_path in self._grasp_refs
            needs_pose = rule.check in ("grasp", "held", "rotation") or (
                rule.check == "slip" and not has_ref
            )
            if needs_pose:
                rules_needing_pre.append((rule, prim_path, has_ref))

        if not rules_needing_pre:
            return
        poses_batch, _ = self._read_prim_poses_batch([p for _, p, _ in rules_needing_pre])
        for rule, prim_path, has_ref in rules_needing_pre:
            pq = poses_batch.get(prim_path)
            if pq is None:
                continue
            pos, quat = pq
            with self._lock:
                self._pre_poses[rule.name] = (prim_path, pos, quat)
            # If a held/rotation/slip check runs without a preceding grasp rule, establish the
            # reference T_ee_obj right before the block begins.
            if rule.check in ("held", "rotation", "slip") and not has_ref:
                self._capture_grasp_ref(ctx, iface, prim_path, rule.arms, obj_pose=(pos, quat))

    @staticmethod
    def _rule_needs_arm_settle(rule: TaskJudgeRule) -> bool:
        if "settle_check_arm" in rule.params and rule.params["settle_check_arm"] is not None:
            return bool(rule.params["settle_check_arm"])
        # Decoupled `place` checks (e.g. poured payloads with require_grippers_open=False)
        # judge independent object landing; robot arm micro-jitter is irrelevant.
        if rule.check == "place" and not bool(rule.params.get("require_grippers_open", True)):
            return False
        return True

    def _wait_for_block_motion_settle(
        self,
        ctx: Any,
        block_label: str,
        rules_with_prims: Sequence[tuple[TaskJudgeRule, str]],
        iface: Any,
    ) -> tuple[dict[str, Any], dict[str, tuple[Vec3, QuatXyzw]], dict[str, float]]:
        """Wait once per block until all waiting rules' target objects (and arms when relevant) settle."""
        waiting: list[tuple[TaskJudgeRule, str]] = []
        for rule, prim_path in rules_with_prims:
            default_wait = rule.check in ("rotation", "place")
            if bool(rule.params.get("wait_until_settled", default_wait)):
                waiting.append((rule, prim_path))
        if not waiting:
            return {"waited_s": 0.0, "settled": True}, {}, {}

        sim_time = getattr(ctx, "sim_time", None)
        now_fn = getattr(sim_time, "now_seconds", None) if sim_time is not None else None
        sleep_fn = getattr(sim_time, "sleep", None) if sim_time is not None else None
        settle_timeout = max(float(r.params.get("settle_timeout_s", 3.0)) for r, _ in waiting)
        if settle_timeout <= 0.0 or not callable(now_fn) or not callable(sleep_fn):
            return {"waited_s": 0.0, "settled": True}, {}, {}

        poll_s = min(max(0.02, float(r.params.get("settle_poll_s", 0.10))) for r, _ in waiting)
        arm_vel_tol = min(float(r.params.get("settle_arm_vel_tol", 0.08)) for r, _ in waiting)
        obj_lin_tol = min(float(r.params.get("settle_obj_lin_vel_tol", 0.02)) for r, _ in waiting)
        obj_ang_tol = min(float(r.params.get("settle_obj_ang_vel_tol", 4.0)) for r, _ in waiting)
        req_samples = max(max(1, int(r.params.get("settle_stable_samples", 2))) for r, _ in waiting)

        arm_rules = [r for r, _ in waiting if self._rule_needs_arm_settle(r)]
        check_arm = bool(arm_rules) and not _is_fsm_in_hold(iface)
        arm_sides: tuple[str, ...] = tuple(
            dict.fromkeys(side for r in arm_rules for side in r.arms)
        )
        unique_prims = list(dict.fromkeys(p for _, p in waiting if p))

        t_start = float(now_fn())
        t_prev = t_start
        prev_poses, last_speeds = self._read_prim_poses_batch(unique_prims)
        prev_arm_pos = _arm_joint_positions(iface, arm_sides) if check_arm else None

        stable = 0
        settled = False
        logged_wait = False
        last_arm_v: float | None = None
        last_lin_v = 0.0
        last_ang_v = 0.0
        label_str = waiting[0][0].name if len(waiting) == 1 else f"{block_label} ({len(waiting)} rules)"

        while True:
            elapsed = float(now_fn()) - t_start
            rem = settle_timeout - elapsed
            if rem <= 1e-6:
                break
            sleep_fn(min(poll_s, rem))
            t_cur = float(now_fn())
            dt = t_cur - t_prev
            if dt <= 1e-9:
                # Constant/mock clock: exit cleanly without spinning
                settled = True
                break

            if check_arm:
                if _is_fsm_in_hold(iface):
                    last_arm_v = None
                else:
                    last_arm_v, prev_arm_pos = _max_arm_joint_speed(
                        iface, arm_sides, prev_positions=prev_arm_pos, dt=dt
                    )
            else:
                last_arm_v = None

            last_lin_v = 0.0
            last_ang_v = 0.0
            if unique_prims:
                cur_poses, cur_speeds = self._read_prim_poses_batch(unique_prims)
                if cur_speeds:
                    last_speeds = cur_speeds
                for prim in unique_prims:
                    cur_pq = cur_poses.get(prim)
                    prev_pq = prev_poses.get(prim)
                    if cur_pq is not None and prev_pq is not None:
                        p_cur, q_cur = cur_pq
                        p_prev, q_prev = prev_pq
                        lv = math.sqrt(
                            (p_cur[0] - p_prev[0]) ** 2
                            + (p_cur[1] - p_prev[1]) ** 2
                            + (p_cur[2] - p_prev[2]) ** 2
                        ) / dt
                        av = _quat_geodesic_deg(q_prev, q_cur) / dt
                        if lv > last_lin_v:
                            last_lin_v = lv
                        if av > last_ang_v:
                            last_ang_v = av
                if cur_poses:
                    prev_poses = cur_poses
            t_prev = t_cur

            arm_ok = (not check_arm) or last_arm_v is None or last_arm_v <= arm_vel_tol
            obj_ok = last_lin_v <= obj_lin_tol and last_ang_v <= obj_ang_tol
            if arm_ok and obj_ok:
                stable += 1
                if stable >= req_samples:
                    settled = True
                    break
            else:
                stable = 0
                if not logged_wait:
                    arm_str = f"{last_arm_v:.3f}rad/s" if last_arm_v is not None else "n/a"
                    print(
                        f"[Judge] waiting for motion settle ({label_str}: "
                        f"arm_v={arm_str}, obj_v={last_lin_v:.3f}m/s, obj_w={last_ang_v:.1f}deg/s)"
                    )
                    logged_wait = True

        waited_s = max(0.0, float(now_fn()) - t_start)
        if logged_wait:
            arm_str = f"{last_arm_v:.3f}rad/s" if last_arm_v is not None else "n/a"
            status_txt = "settled" if settled else f"settle timeout ({settle_timeout:.1f}s)"
            print(
                f"[Judge] motion {status_txt} after {waited_s:.2f}s ({label_str}: "
                f"arm_v={arm_str}, obj_v={last_lin_v:.3f}m/s, obj_w={last_ang_v:.1f}deg/s)"
            )
        return {"waited_s": round(waited_s, 3), "settled": settled}, prev_poses, last_speeds

    def _wait_for_motion_settle(
        self,
        ctx: Any,
        rule: TaskJudgeRule,
        iface: Any,
        prim_path: str,
    ) -> dict[str, Any]:
        """Single-rule compatibility wrapper around :meth:`_wait_for_block_motion_settle`."""
        info, _, _ = self._wait_for_block_motion_settle(
            ctx, rule.name, [(rule, prim_path)], iface
        )
        return info

    def _merge_monitor_into_evidence(
        self,
        evidence: dict[str, Any],
        mon_summary: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        if not mon_summary:
            return evidence
        merged = dict(evidence)
        merged["block_telemetry"] = dict(mon_summary)
        # Promote peak in-block tracking errors / saturations so classify_failure catches
        # transient mid-motion WBC conflicts even if the robot settled afterwards.
        peak_ee = mon_summary.get("peak_ee_pos_error_m")
        cur_ee = merged.get("ee_pos_error_m")
        if isinstance(peak_ee, (int, float)) and (cur_ee is None or float(peak_ee) > float(cur_ee)):
            merged["ee_pos_error_m"] = float(peak_ee)
        sat_union = sorted(set(merged.get("saturated_joints") or ()) | set(mon_summary.get("saturated_joints") or ()))
        if sat_union:
            merged["saturated_joints"] = sat_union
        mon_j67 = mon_summary.get("min_j67_margin_deg")
        cur_j67 = merged.get("min_j67_margin_deg")
        if isinstance(mon_j67, (int, float)) and (cur_j67 is None or float(mon_j67) < float(cur_j67)):
            merged["min_j67_margin_deg"] = float(mon_j67)
        if mon_summary.get("j67_saturated_ever") is True:
            merged["j67_saturated"] = True
        if mon_summary.get("gripper_stalled_interlock_ever") is True:
            merged["gripper_stalled_interlock"] = True
        return merged

    def post_block_hook(self, ctx: Any, spec: Any) -> None:
        if not self._spec.enabled:
            return
        if self._async:
            self._post_block_hook_async(ctx, spec)
            return
        self._post_block_hook_blocking(ctx, spec)

    def _post_block_hook_blocking(self, ctx: Any, spec: Any) -> None:
        block_label = str(getattr(spec, "id", "") or getattr(spec, "skill", "") or "block")
        iface = getattr(ctx, "interface", None) or self._interface
        with self._lock:
            mon = self._active_monitors.pop((threading.get_ident(), block_label), None)
        mon_summary: dict[str, Any] | None = None
        base_end_pose = self._try_read_base_pose(ctx)
        if mon is not None:
            mon_summary = mon.stop(base_end=base_end_pose)
            # If an object is currently held, attach live end-of-block slip to block telemetry.
            with self._lock:
                active_refs = list(self._grasp_refs.items())
            if active_refs and iface is not None:
                prim_held, refs_held = active_refs[-1]
                try:
                    obj_pq = _read_prim_pose_world(prim_held)
                    ee_w = _read_ee_world_poses(ctx, iface, tuple(refs_held.keys()))
                    sp, so, _ = _compute_in_hand_slip(refs_held, ee_w, obj_pq, tuple(refs_held.keys()))
                    if sp is not None:
                        mon_summary["in_hand_slip_pos_m"] = round(sp, 5)
                    if so is not None:
                        mon_summary["in_hand_slip_ori_deg"] = round(so, 2)
                except Exception:
                    pass
            with self._lock:
                self._block_telemetry.append(mon_summary)
        self._update_active_base_motion_spans(block_label, base_end=base_end_pose, mon_summary=mon_summary)
        self._sample_active_undisturbed_spans(block_label)
        self._sample_active_clearance_spans(block_label, ctx=ctx)

        matching = [r for r in self._spec.rules if _block_matches_rule(spec, r)]
        if not matching:
            return

        resolved: list[tuple[TaskJudgeRule, str, tuple[str, Vec3, QuatXyzw] | None]] = []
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
            resolved.append((rule, prim_path, pre_entry))

        # 1. Single batched motion-settle pass for all waiting rules on this block.
        _, pose_cache, speed_cache = self._wait_for_block_motion_settle(
            ctx,
            block_label,
            [(r, p) for r, p, _ in resolved],
            iface,
        )

        # 2. Fetch any uncached target/reference prim poses in a single batch RPC.
        needed_prims: list[str] = []
        for rule, prim_path, _ in resolved:
            if prim_path and prim_path not in pose_cache:
                needed_prims.append(prim_path)
            if rule.check == "place":
                ref_key = rule.params.get("reference_object_key")
                ref_prim = _resolve_rule_prim_path(
                    ctx,
                    object_key=str(ref_key).strip() if ref_key else None,
                    params=rule.params,
                    param_name="reference_object_prim_path",
                )
                if ref_prim and ref_prim not in pose_cache:
                    needed_prims.append(ref_prim)
        if needed_prims:
            extra_poses, extra_speeds = self._read_prim_poses_batch(needed_prims)
            pose_cache.update(extra_poses)
            speed_cache.update(extra_speeds)

        # 3. Sample shared robot ROS telemetry once per block; reuse batched sim speeds
        #    on Isaac Sim (where contact queries are unavailable) to avoid N extra RPCs.
        shared_fast = self._probe.sample_fast(step_context=f"block:{block_label}")
        sim = getattr(self._probe, "_sim", None)
        sim_is_isaac = getattr(sim, "name", None) == "isaac"

        for rule, prim_path, pre_entry in resolved:
            sim_override: dict[str, Any] | None = None
            if sim_is_isaac and prim_path in speed_cache:
                sim_override = {
                    "contact_available": False,
                    "gripper_contact_active": None,
                    "contacting_gripper_links": [],
                    "all_contacting_links": [],
                    "target_net_contact_force_n": None,
                    "target_net_contact_force_norm_n": None,
                    "target_linear_vel_mps": None,
                    "target_linear_speed_mps": round(float(speed_cache[prim_path]), 5),
                    "velocity_coupled_drag": False,
                }
            evidence = self._probe.sample(
                target_prim=prim_path or None,
                step_context=f"rule:{rule.name}",
                base_fast=shared_fast,
                sim_physics_override=sim_override,
            )
            evidence = self._merge_monitor_into_evidence(evidence, mon_summary)
            if rule.check == "grasp":
                self._eval_grasp(ctx, rule, block_label, iface, prim_path, pre_entry, evidence, pose_cache=pose_cache)
            elif rule.check == "held":
                self._eval_held(ctx, rule, block_label, iface, prim_path, pre_entry, evidence, pose_cache=pose_cache)
            elif rule.check == "rotation":
                self._eval_rotation(ctx, rule, block_label, iface, prim_path, pre_entry, evidence, pose_cache=pose_cache)
            elif rule.check == "place":
                self._eval_place(ctx, rule, block_label, iface, prim_path, pre_entry, evidence, pose_cache=pose_cache)
            elif rule.check == "slip":
                self._eval_slip(ctx, rule, block_label, iface, prim_path, pre_entry, evidence, pose_cache=pose_cache)
            elif rule.check == "undisturbed":
                self._eval_undisturbed(ctx, rule, block_label, prim_path, evidence, pose_cache=pose_cache)
            elif rule.check == "base_motion":
                self._eval_base_motion(ctx, rule, block_label, evidence, mon_summary=mon_summary)
            elif rule.check == "clearance":
                self._eval_clearance(ctx, rule, block_label, evidence)
            elif rule.check == "suction_contact":
                self._eval_suction_contact(ctx, rule, block_label, prim_path, evidence, pose_cache=pose_cache)

    def _check_grippers_closed(
        self,
        rule: TaskJudgeRule,
        iface: Any,
        *,
        empty_code: str,
        open_code: str,
    ) -> tuple[dict[str, Any], str | None, str | None]:
        l_grip, r_grip = self._grips(iface)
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
        ctx: Any,
        rule: TaskJudgeRule,
        block_label: str,
        iface: Any,
        prim_path: str,
        pre_entry: tuple[str, Vec3, QuatXyzw] | None,
        evidence: Mapping[str, Any],
        *,
        pose_cache: Mapping[str, tuple[Vec3, QuatXyzw]] | None = None,
    ) -> JudgeCheckResult:
        metrics, fail_code, fail_advice = self._check_grippers_closed(
            rule,
            iface,
            empty_code="GRASP_MISSED_EMPTY",
            open_code="GRASP_GRIPPER_NOT_CLOSED",
        )
        pos_after, q_after = (
            pose_cache[prim_path] if pose_cache and prim_path in pose_cache else _read_prim_pose_world(prim_path)
        )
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
        if status == "PASS" and prim_path:
            refs = self._capture_grasp_ref(ctx, iface, prim_path, rule.arms, obj_pose=(pos_after, q_after))
            if refs:
                metrics["in_hand_ref_arms"] = sorted(refs.keys())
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
        ctx: Any,
        rule: TaskJudgeRule,
        block_label: str,
        iface: Any,
        prim_path: str,
        pre_entry: tuple[str, Vec3, QuatXyzw] | None,
        evidence: Mapping[str, Any],
        *,
        pose_cache: Mapping[str, tuple[Vec3, QuatXyzw]] | None = None,
    ) -> JudgeCheckResult:
        metrics, fail_code, fail_advice = self._check_grippers_closed(
            rule,
            iface,
            empty_code="HELD_GRIPPER_EMPTY",
            open_code="HELD_GRIPPER_OPEN",
        )
        pos_after, q_after = (
            pose_cache[prim_path] if pose_cache and prim_path in pose_cache else _read_prim_pose_world(prim_path)
        )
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

        slip_status, slip_code, slip_advice = self._evaluate_slip_metrics(
            ctx, rule, iface, prim_path, (pos_after, q_after), metrics
        )
        status: JudgeStatus = "FAIL" if fail_code else "PASS"
        if fail_code is None and slip_status == "FAIL":
            status = "FAIL"
            fail_code = slip_code
            fail_advice = slip_advice
        elif fail_code is None and slip_status == "WARN":
            status = "WARN"
            fail_code = slip_code
            fail_advice = slip_advice

        grip_s = _format_grip_pair(metrics["l_grip"], metrics["r_grip"])
        slip_s = (
            f" slip={metrics['in_hand_slip_pos_m'] * 1000.0:.1f}mm/{metrics.get('in_hand_slip_ori_deg', 0.0):.1f}deg"
            if "in_hand_slip_pos_m" in metrics
            else ""
        )
        summary = fail_advice if fail_advice else f"{grip_s} z={pos_after[2]:.3f}m{slip_s}"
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
        ctx: Any,
        rule: TaskJudgeRule,
        block_label: str,
        iface: Any,
        prim_path: str,
        pre_entry: tuple[str, Vec3, QuatXyzw] | None,
        evidence: Mapping[str, Any],
        *,
        pose_cache: Mapping[str, tuple[Vec3, QuatXyzw]] | None = None,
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
            l_grip, r_grip = self._grips(iface)
            metrics = {"l_grip": l_grip, "r_grip": r_grip, "arms": list(rule.arms)}

        if pre_entry is None:
            raise RuntimeError(f"judge rule {rule.name!r}: missing pre-block pose for {prim_path!r}")
        _, _pos_before, q_before = pre_entry
        pos_after, q_after = (
            pose_cache[prim_path] if pose_cache and prim_path in pose_cache else _read_prim_pose_world(prim_path)
        )
        metrics["after_z_m"] = round(pos_after[2], 4)

        min_z = rule.params.get("min_z_m")
        if fail_code is None and min_z is not None and pos_after[2] < float(min_z):
            fail_code = "TARGET_DROPPED"
            fail_advice = f"翻转期间物体高度 {pos_after[2]:.3f}m 低于 {float(min_z):.3f}m"

        rot_metrics, rot_code, rot_advice = evaluate_rotation_angle(rule, q_before, q_after)
        metrics.update(rot_metrics)
        if fail_code is None and rot_code is not None:
            fail_code = rot_code
            fail_advice = rot_advice

        slip_status, slip_code, slip_advice = self._evaluate_slip_metrics(
            ctx, rule, iface, prim_path, (pos_after, q_after), metrics
        )
        status: JudgeStatus = "FAIL" if fail_code else "PASS"
        if fail_code is None and slip_status == "FAIL":
            status = "FAIL"
            fail_code = slip_code
            fail_advice = slip_advice
        elif fail_code is None and slip_status == "WARN":
            status = "WARN"
            fail_code = slip_code
            fail_advice = slip_advice

        slip_s = (
            f" slip={metrics['in_hand_slip_pos_m'] * 1000.0:.1f}mm/{metrics.get('in_hand_slip_ori_deg', 0.0):.1f}deg"
            if "in_hand_slip_pos_m" in metrics
            else ""
        )
        summary = (
            fail_advice
            if fail_advice
            else f"angle={metrics['actual_angle_deg']:+.1f}deg (exp={metrics['expected_angle_deg']:+.1f}deg)"
            + (f" axis_err={metrics['axis_err_deg']:.1f}deg" if "axis_err_deg" in metrics else "")
            + (f" up_err={metrics['up_axis_err_deg']:.1f}deg" if "up_axis_err_deg" in metrics else "")
            + slip_s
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

    def _eval_slip(
        self,
        ctx: Any,
        rule: TaskJudgeRule,
        block_label: str,
        iface: Any,
        prim_path: str,
        pre_entry: tuple[str, Vec3, QuatXyzw] | None,
        evidence: Mapping[str, Any],
        *,
        pose_cache: Mapping[str, tuple[Vec3, QuatXyzw]] | None = None,
    ) -> JudgeCheckResult:
        del pre_entry
        pos_after, q_after = (
            pose_cache[prim_path] if pose_cache and prim_path in pose_cache else _read_prim_pose_world(prim_path)
        )
        metrics: dict[str, Any] = {"after_z_m": round(pos_after[2], 4), "arms": list(rule.arms)}
        slip_status, slip_code, slip_advice = self._evaluate_slip_metrics(
            ctx, rule, iface, prim_path, (pos_after, q_after), metrics
        )
        status: JudgeStatus = slip_status or "PASS"
        if "in_hand_slip_pos_m" in metrics:
            default_s = (
                f"slip={metrics['in_hand_slip_pos_m'] * 1000.0:.1f}mm/"
                f"{metrics.get('in_hand_slip_ori_deg', 0.0):.1f}deg"
            )
        else:
            default_s = "slip=n/a (no grasp ref or EE pose)"
        summary = slip_advice if slip_advice else default_s
        return self._record(
            rule=rule,
            block_label=block_label,
            status=status,
            summary=summary,
            metrics=metrics,
            failure_code=slip_code,
            advice=slip_advice,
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
        *,
        pose_cache: Mapping[str, tuple[Vec3, QuatXyzw]] | None = None,
    ) -> JudgeCheckResult:
        del pre_entry
        pos_after, q_after = (
            pose_cache[prim_path] if pose_cache and prim_path in pose_cache else _read_prim_pose_world(prim_path)
        )
        l_grip, r_grip = self._grips(iface)
        ref_key = rule.params.get("reference_object_key")
        ref_prim = _resolve_rule_prim_path(
            ctx,
            object_key=str(ref_key).strip() if ref_key else None,
            params=rule.params,
            param_name="reference_object_prim_path",
        )
        ref_pose: tuple[Vec3, QuatXyzw] | None = None
        if ref_prim:
            ref_pose = (
                pose_cache[ref_prim] if pose_cache and ref_prim in pose_cache else _read_prim_pose_world(ref_prim)
            )
            self._note_trace(reference_prim=ref_prim, reference_pose=ref_pose)
        metrics, fail_code, fail_advice = evaluate_place_predicate(
            rule, pos_after, q_after, ref_pose, l_grip, r_grip
        )
        status: JudgeStatus = "FAIL" if fail_code else "PASS"
        if prim_path:
            with self._lock:
                self._grasp_refs.pop(prim_path, None)
        summary = fail_advice if fail_code else format_place_summary(metrics)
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

    # ------------------------------------------------------------------ span guards (undisturbed / base_motion)
    def _start_undisturbed_span(
        self,
        rule: TaskJudgeRule,
        *,
        prim_path: str,
        pose: tuple[Vec3, QuatXyzw],
        t_sim: float,
    ) -> None:
        pos0, q0 = pose
        with self._lock:
            self._undisturbed_spans[rule.name] = {
                "rule": rule,
                "prim_path": prim_path,
                "pos0": pos0,
                "q0": q0,
                "yaw0_deg": _canonical_wrap_deg(math.degrees(_yaw_from_quat_xyzw(q0))),
                "t_start_sim": round(float(t_sim), 4),
                "peak_yaw_delta_deg": 0.0,
                "peak_orient_delta_deg": 0.0,
                "peak_pos_delta_m": 0.0,
                "worst_block": None,
                "samples": 1,
                "last_pose": pose,
            }

    def _update_undisturbed_span_pose(
        self,
        span: dict[str, Any],
        pose: tuple[Vec3, QuatXyzw],
        block_label: str,
    ) -> None:
        pos, q = pose
        pos0 = span["pos0"]
        q0 = span["q0"]
        yaw_deg = _canonical_wrap_deg(math.degrees(_yaw_from_quat_xyzw(q)))
        dyaw = abs(_canonical_wrap_deg(yaw_deg - float(span["yaw0_deg"])))
        dori = _quat_geodesic_deg(q0, q)
        dpos = math.dist(pos0, pos)
        span["samples"] = int(span.get("samples", 0)) + 1
        span["last_pose"] = pose
        if dyaw > float(span["peak_yaw_delta_deg"]):
            span["peak_yaw_delta_deg"] = dyaw
            span["worst_block"] = block_label
        if dori > float(span["peak_orient_delta_deg"]):
            span["peak_orient_delta_deg"] = dori
            if span["worst_block"] is None:
                span["worst_block"] = block_label
        if dpos > float(span["peak_pos_delta_m"]):
            span["peak_pos_delta_m"] = dpos
            if span["worst_block"] is None:
                span["worst_block"] = block_label

    def _sample_active_undisturbed_spans(self, block_label: str) -> None:
        with self._lock:
            items = [(k, s["prim_path"]) for k, s in self._undisturbed_spans.items() if s.get("prim_path")]
        if not items:
            return
        poses, _ = self._read_prim_poses_batch([p for _, p in items])
        with self._lock:
            for name, prim_path in items:
                span = self._undisturbed_spans.get(name)
                pq = poses.get(prim_path)
                if span is not None and pq is not None:
                    self._update_undisturbed_span_pose(span, pq, block_label)

    def _start_base_motion_span(
        self,
        rule: TaskJudgeRule,
        *,
        base_start: tuple[Vec3, QuatXyzw] | None,
        t_sim: float,
    ) -> None:
        with self._lock:
            self._base_motion_spans[rule.name] = {
                "rule": rule,
                "t_start_sim": round(float(t_sim), 4),
                "base_start": base_start,
                "last_base": base_start,
                "cum_travel_xy_m": 0.0,
                "cum_yaw_deg": 0.0,
                "min_body_x_m": None,
                "blocks": [],
            }

    def _update_active_base_motion_spans(
        self,
        block_label: str,
        *,
        base_end: tuple[Vec3, QuatXyzw] | None,
        mon_summary: Mapping[str, Any] | None,
    ) -> None:
        with self._lock:
            spans = list(self._base_motion_spans.values())
            for span in spans:
                span["blocks"].append(block_label)
                if base_end is not None:
                    if span["base_start"] is None:
                        span["base_start"] = base_end
                    last_b = span["last_base"]
                    if last_b is not None:
                        p0, q0 = last_b
                        p1, q1 = base_end
                        span["cum_travel_xy_m"] = float(span["cum_travel_xy_m"]) + math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                        dy = abs(_canonical_wrap_deg(math.degrees(_yaw_from_quat_xyzw(q1) - _yaw_from_quat_xyzw(q0))))
                        span["cum_yaw_deg"] = float(span["cum_yaw_deg"]) + dy
                    span["last_base"] = base_end
                if mon_summary is not None:
                    bx = mon_summary.get("body_x_min_m")
                    if isinstance(bx, (int, float)) and math.isfinite(bx):
                        bx_f = float(bx)
                        cur = span["min_body_x_m"]
                        if cur is None or bx_f < cur:
                            span["min_body_x_m"] = bx_f

    def _eval_undisturbed(
        self,
        ctx: Any,
        rule: TaskJudgeRule,
        block_label: str,
        prim_path: str,
        evidence: Mapping[str, Any],
        *,
        pose_cache: Mapping[str, tuple[Vec3, QuatXyzw]] | None = None,
    ) -> JudgeCheckResult:
        del ctx
        with self._lock:
            span = self._undisturbed_spans.pop(rule.name, None)
        if span is None:
            return self._record(
                rule=rule,
                block_label=block_label,
                status="WARN",
                summary=f"未捕获 {rule.object_key or prim_path} 起始位姿（请确认 from_block）",
                metrics={},
                failure_code="JUDGE_SPAN_NOT_STARTED",
                advice=f"undisturbed rule {rule.name!r} never observed its start block",
                evidence=evidence,
            )
        pq_end = (
            pose_cache[prim_path]
            if pose_cache and prim_path in pose_cache
            else (span.get("last_pose") or (_read_prim_pose_world(prim_path) if prim_path else None))
        )
        if pq_end is not None:
            self._update_undisturbed_span_pose(span, pq_end, block_label)
        peak_yaw = float(span["peak_yaw_delta_deg"])
        peak_ori = float(span["peak_orient_delta_deg"])
        peak_pos = float(span["peak_pos_delta_m"])
        end_yaw = (
            abs(
                _canonical_wrap_deg(
                    math.degrees(_yaw_from_quat_xyzw(pq_end[1])) - float(span["yaw0_deg"])
                )
            )
            if pq_end is not None
            else peak_yaw
        )
        metrics: dict[str, Any] = {
            "from_block": str(rule.params.get("from_block") or rule.after_block),
            "after_block": rule.after_block,
            "start_yaw_deg": round(float(span["yaw0_deg"]), 2),
            "end_yaw_delta_deg": round(end_yaw, 2),
            "peak_yaw_delta_deg": round(peak_yaw, 2),
            "peak_orient_delta_deg": round(peak_ori, 2),
            "peak_pos_delta_m": round(peak_pos, 4),
            "worst_block": span.get("worst_block"),
            "samples": int(span.get("samples", 0)),
        }
        self._note_trace(t_span_start_sim=span.get("t_start_sim"))
        fail_code: str | None = None
        fail_advice: str | None = None
        max_yaw = rule.params.get("max_yaw_delta_deg")
        max_ori = rule.params.get("max_orient_delta_deg")
        max_pos = rule.params.get("max_pos_delta_m")
        wb = span.get("worst_block") or block_label
        if max_yaw is not None and peak_yaw > float(max_yaw):
            fail_code = "UNINTENDED_OBJECT_COLLISION"
            fail_advice = (
                f"{rule.object_key or prim_path} 在 {wb} 期间发生意外碰动："
                f"peak_dyaw={peak_yaw:.2f}deg > tol={float(max_yaw):.2f}deg"
            )
        elif max_ori is not None and peak_ori > float(max_ori):
            fail_code = "UNINTENDED_OBJECT_COLLISION"
            fail_advice = (
                f"{rule.object_key or prim_path} 在 {wb} 期间发生姿态扰动："
                f"peak_dori={peak_ori:.2f}deg > tol={float(max_ori):.2f}deg"
            )
        elif max_pos is not None and peak_pos > float(max_pos):
            fail_code = "UNINTENDED_OBJECT_COLLISION"
            fail_advice = (
                f"{rule.object_key or prim_path} 在 {wb} 期间发生位移碰动："
                f"peak_dpos={peak_pos:.4f}m > tol={float(max_pos):.4f}m"
            )
        status: JudgeStatus = "FAIL" if fail_code else "PASS"
        summary = (
            fail_advice
            if fail_code
            else f"undisturbed peak_dyaw={peak_yaw:.2f}deg peak_dpos={peak_pos * 1000.0:.1f}mm"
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

    def _eval_base_motion(
        self,
        ctx: Any,
        rule: TaskJudgeRule,
        block_label: str,
        evidence: Mapping[str, Any],
        *,
        mon_summary: Mapping[str, Any] | None = None,
    ) -> JudgeCheckResult:
        del ctx
        with self._lock:
            span = self._base_motion_spans.pop(rule.name, None)
        if span is None:
            return self._record(
                rule=rule,
                block_label=block_label,
                status="WARN",
                summary="未捕获底盘起始位姿（请确认 from_block）",
                metrics={},
                failure_code="JUDGE_SPAN_NOT_STARTED",
                advice=f"base_motion rule {rule.name!r} never observed its start block",
                evidence=evidence,
            )
        cum_travel = float(span["cum_travel_xy_m"])
        cum_yaw = float(span["cum_yaw_deg"])
        min_bx = span["min_body_x_m"]
        if mon_summary is not None:
            bx = mon_summary.get("body_x_min_m")
            if isinstance(bx, (int, float)) and math.isfinite(bx):
                min_bx = float(bx) if min_bx is None else min(float(min_bx), float(bx))
        net_travel = 0.0
        net_yaw = 0.0
        if span["base_start"] is not None and span["last_base"] is not None:
            p0, q0 = span["base_start"]
            p1, q1 = span["last_base"]
            net_travel = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            net_yaw = abs(_canonical_wrap_deg(math.degrees(_yaw_from_quat_xyzw(q1) - _yaw_from_quat_xyzw(q0))))
        metrics: dict[str, Any] = {
            "from_block": str(rule.params.get("from_block") or rule.after_block),
            "after_block": rule.after_block,
            "cum_base_travel_m": round(cum_travel, 4),
            "net_base_travel_m": round(net_travel, 4),
            "cum_base_yaw_deg": round(cum_yaw, 2),
            "net_base_yaw_deg": round(net_yaw, 2),
            "min_body_x_m": round(float(min_bx), 4) if min_bx is not None else None,
            "blocks_count": len(span.get("blocks") or ()),
        }
        self._note_trace(t_span_start_sim=span.get("t_start_sim"))
        fail_code: str | None = None
        fail_advice: str | None = None
        max_travel = rule.params.get("max_base_travel_m")
        max_yaw = rule.params.get("max_base_yaw_deg")
        max_back_lean = rule.params.get("max_body_back_lean_m")
        if max_travel is not None and cum_travel > float(max_travel):
            fail_code = "EXCESSIVE_BASE_MOTION"
            fail_advice = (
                f"底盘移动幅度过大：cum_travel={cum_travel:.3f}m > max={float(max_travel):.3f}m"
            )
        elif max_yaw is not None and cum_yaw > float(max_yaw):
            fail_code = "EXCESSIVE_BASE_MOTION"
            fail_advice = (
                f"底盘偏航摆动过大：cum_yaw={cum_yaw:.1f}deg > max={float(max_yaw):.1f}deg"
            )
        elif max_back_lean is not None and min_bx is not None and float(min_bx) < -float(max_back_lean):
            fail_code = "EXCESSIVE_BASE_MOTION"
            fail_advice = (
                f"腰部后仰超限：min_body_x={float(min_bx):.3f}m < -{float(max_back_lean):.3f}m"
            )
        status: JudgeStatus = "FAIL" if fail_code else "PASS"
        summary = (
            fail_advice
            if fail_code
            else f"base_travel={cum_travel:.2f}m base_yaw={cum_yaw:.1f}deg"
            + (f" min_bx={float(min_bx):+.3f}m" if min_bx is not None else "")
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

    # ------------------------------------------------------------------ geometry guards (clearance / suction_contact)
    def _resolve_rule_scene_usd(self, rule: TaskJudgeRule) -> str | None:
        raw = rule.params.get("scene_usd")
        if raw not in (None, ""):
            return str(Path(str(raw)).expanduser().resolve())
        return self._scene_usd

    @staticmethod
    def _infer_robot_root(ctx: Any, rule: TaskJudgeRule, cache: Any) -> str | None:
        explicit = str(rule.params.get("robot_root") or "").strip().rstrip("/")
        if explicit:
            return explicit
        base_path = str(getattr(ctx, "base_link_entity_path", "") or "").strip().rstrip("/")
        if base_path:
            parts = [p for p in base_path.split("/") if p]
            for depth in range(len(parts), 0, -1):
                cand = "/" + "/".join(parts[:depth])
                if (
                    cache.discover_arm_prims(cand, "left").get("arm_root")
                    or cache.discover_arm_prims(cand, "right").get("arm_root")
                ):
                    return cand
        return None

    def _resolve_clearance_geometry(
        self,
        ctx: Any,
        rule: TaskJudgeRule,
    ) -> dict[str, Any]:
        from robot_action_composer.task_runtime.judge_geometry import (  # noqa: PLC0415
            get_stage_geometry_cache,
        )

        scene_usd = self._resolve_rule_scene_usd(rule)
        if not scene_usd:
            raise ValueError(f"clearance rule {rule.name!r} requires scene_usd")
        cache = get_stage_geometry_cache(scene_usd)
        robot_root = self._infer_robot_root(ctx, rule, cache)

        raw_robot_prims = rule.params.get("robot_prims")
        if raw_robot_prims:
            robot_prims = [normalize_prim_path(str(p)) for p in raw_robot_prims if str(p).strip()]
        else:
            if not robot_root:
                raise ValueError(
                    f"clearance rule {rule.name!r}: cannot infer robot_root (set robot_root or robot_prims)"
                )
            link_names = tuple(
                str(n) for n in (rule.params.get("robot_link_names") or ("link5", "link6", "link7"))
            )
            include_gripper = bool(rule.params.get("include_gripper", True))
            robot_prims = []
            for arm in rule.arms:
                info = cache.discover_arm_prims(robot_root, arm)
                links = info.get("links") or {}
                for ln in link_names:
                    if ln in links:
                        robot_prims.append(links[ln])
                if include_gripper and info.get("gripper_base"):
                    robot_prims.append(str(info["gripper_base"]))
        robot_prims = list(dict.fromkeys(robot_prims))

        excl_tokens = tuple(str(t) for t in (rule.params.get("exclude_mesh_tokens") or ()))
        voxel_m = float(rule.params.get("voxel_m", 0.008))
        robot_clouds: dict[str, Any] = {}
        for rp in robot_prims:
            nested = [other for other in robot_prims if other != rp and other.startswith(rp.rstrip("/") + "/")]
            robot_clouds[rp] = cache.get_link_point_cloud_local(
                rp,
                exclude_subpaths=nested,
                exclude_mesh_tokens=excl_tokens,
                voxel_m=voxel_m,
            )

        raw_obs = rule.params.get("obstacle_prims") or ()
        if isinstance(raw_obs, str):
            raw_obs = [raw_obs]
        obstacle_prims = [normalize_prim_path(str(p)) for p in raw_obs if str(p).strip()]
        static_obstacles = [cache.get_static_obstacle(p) for p in obstacle_prims]

        # Only track a dynamic object target when explicitly requested (so static obstacle
        # clearance rules do not accidentally measure distance to ctx.active_object).
        obj_prim = ""
        if rule.object_key or rule.params.get("object_prim_path"):
            obj_prim = _resolve_rule_prim_path(ctx, object_key=rule.object_key, params=rule.params)
        obj_surface = cache.get_object_surface(obj_prim) if obj_prim else None

        if not static_obstacles and obj_surface is None:
            raise ValueError(
                f"clearance rule {rule.name!r} needs obstacle_prims and/or object_key/object_prim_path"
            )
        return {
            "scene_usd": scene_usd,
            "robot_prims": robot_prims,
            "robot_clouds": robot_clouds,
            "obstacle_prims": obstacle_prims,
            "static_obstacles": static_obstacles,
            "object_prim": obj_prim or None,
            "obj_surface": obj_surface,
        }

    def _start_clearance_span(
        self,
        ctx: Any,
        rule: TaskJudgeRule,
        *,
        block_label: str,
        t_sim: float,
    ) -> None:
        try:
            geom = self._resolve_clearance_geometry(ctx, rule)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._clearance_spans[rule.name] = {
                    "rule": rule,
                    "error": str(exc),
                    "t_start_sim": round(float(t_sim), 4),
                    "samples": 0,
                }
            return
        sample_hz = max(1.0, float(rule.params.get("sample_hz", 5.0)))
        span = {
            "rule": rule,
            "ctx": ctx,
            "error": None,
            "t_start_sim": round(float(t_sim), 4),
            "sample_hz": sample_hz,
            "min_clearance_mm": float("inf"),
            "worst_robot_prim": None,
            "worst_target": None,
            "worst_block": None,
            "worst_t_sim": None,
            "samples": 0,
            **geom,
        }
        with self._lock:
            self._clearance_spans[rule.name] = span
            self._clearance_block_label = block_label
        self._ensure_clearance_sampler()

    def _sample_active_clearance_spans(self, block_label: str, *, ctx: Any | None = None) -> None:
        from robot_action_composer.task_runtime.judge_geometry import (  # noqa: PLC0415
            evaluate_clearance_sample,
        )

        with self._lock:
            active = [
                (name, span)
                for name, span in self._clearance_spans.items()
                if not span.get("error")
            ]
        if not active:
            return
        needed: list[str] = []
        for _, span in active:
            needed.extend(span["robot_prims"])
            if span.get("object_prim"):
                needed.append(span["object_prim"])
        poses, _ = self._read_prim_poses_batch(needed)
        if not poses:
            return
        t_now = self._now(ctx) if ctx is not None else None
        with self._lock:
            for name, _ in active:
                span = self._clearance_spans.get(name)
                if span is None or span.get("error"):
                    continue
                dyn = None
                obj_p = span.get("object_prim")
                if obj_p and span.get("obj_surface") is not None:
                    obj_pose = poses.get(obj_p)
                    if obj_pose is None:
                        continue
                    dyn = (obj_p, span["obj_surface"], obj_pose)
                robot_poses = {rp: poses[rp] for rp in span["robot_prims"] if rp in poses}
                if not robot_poses:
                    continue
                c_mm, wr, wt = evaluate_clearance_sample(
                    robot_clouds=span["robot_clouds"],
                    robot_poses=robot_poses,
                    static_obstacles=span["static_obstacles"],
                    dynamic_object=dyn,
                )
                if not math.isfinite(c_mm):
                    continue
                span["samples"] = int(span.get("samples", 0)) + 1
                if c_mm < float(span["min_clearance_mm"]):
                    span["min_clearance_mm"] = c_mm
                    span["worst_robot_prim"] = wr
                    span["worst_target"] = wt
                    span["worst_block"] = block_label
                    ts = t_now if t_now is not None else self._now(span.get("ctx"))
                    span["worst_t_sim"] = round(float(ts), 4)

    def _clearance_worker_tick(self) -> float | None:
        with self._lock:
            hzs = [
                float(s.get("sample_hz", 5.0))
                for s in self._clearance_spans.values()
                if not s.get("error")
            ]
            bl = self._clearance_block_label or "clearance"
        if not hzs:
            return None
        try:
            self._sample_active_clearance_spans(bl)
        except Exception:
            pass
        return 1.0 / max(1.0, max(hzs))

    def _ensure_clearance_sampler(self) -> None:
        with self._lock:
            hzs = [
                float(s.get("sample_hz", 5.0))
                for s in self._clearance_spans.values()
                if not s.get("error")
            ]
        period = 1.0 / max(1.0, max(hzs)) if hzs else 0.20
        if self._async and self._worker is not None:
            # Serialize clearance sampling on the single JudgeWorker thread (no concurrent RPC thread).
            self._worker.set_tick_active(True, period_s=period)
            return
        with self._lock:
            if self._clearance_thread is not None and self._clearance_thread.is_alive():
                return
            self._clearance_stop.clear()
            th = threading.Thread(
                target=self._clearance_sampler_loop,
                name=f"rac-judge-clr-{(self._task_key or 'task')[:16]}",
                daemon=True,
            )
            self._clearance_thread = th
        th.start()

    def _clearance_sampler_loop(self) -> None:
        while not self._clearance_stop.is_set():
            with self._lock:
                hzs = [
                    float(s.get("sample_hz", 5.0))
                    for s in self._clearance_spans.values()
                    if not s.get("error")
                ]
                bl = self._clearance_block_label or "clearance"
            if not hzs:
                self._clearance_stop.wait(0.05)
                continue
            period = 1.0 / max(1.0, max(hzs))
            try:
                self._sample_active_clearance_spans(bl)
            except Exception:
                pass
            self._clearance_stop.wait(period)

    def _stop_clearance_sampler(self) -> None:
        if self._worker is not None:
            self._worker.set_tick_active(False)
        self._clearance_stop.set()
        th = self._clearance_thread
        if th is not None and th.is_alive():
            th.join(timeout=1.0)
        self._clearance_thread = None

    def _eval_clearance(
        self,
        ctx: Any,
        rule: TaskJudgeRule,
        block_label: str,
        evidence: Mapping[str, Any],
    ) -> JudgeCheckResult:
        self._sample_active_clearance_spans(block_label, ctx=ctx)
        with self._lock:
            span = self._clearance_spans.pop(rule.name, None)
        if span is None:
            return self._record(
                rule=rule,
                block_label=block_label,
                status="WARN",
                summary=f"未捕获 {rule.name} 净空监测区间（请确认 from_block）",
                metrics={},
                failure_code="JUDGE_SPAN_NOT_STARTED",
                advice=f"clearance rule {rule.name!r} never observed its start block",
                evidence=evidence,
            )
        if span.get("error"):
            return self._record(
                rule=rule,
                block_label=block_label,
                status="WARN",
                summary=f"净空监测几何加载失败：{span['error']}",
                metrics={},
                failure_code="JUDGE_CLEARANCE_SETUP_ERROR",
                advice=str(span["error"]),
                evidence=evidence,
            )
        self._note_trace(
            t_span_start_sim=span.get("t_start_sim"),
            scene_usd=span.get("scene_usd"),
            robot_prims=list(span.get("robot_prims") or ()),
            obstacle_prims=list(span.get("obstacle_prims") or ()),
            object_prim=span.get("object_prim") or "",
        )
        samples = int(span.get("samples", 0))
        min_mm = float(span.get("min_clearance_mm", float("inf")))
        min_thresh = float(rule.params.get("min_clearance_mm", 5.0))
        warn_thresh = rule.params.get("warn_clearance_mm")
        if samples == 0 or not math.isfinite(min_mm):
            return self._record(
                rule=rule,
                block_label=block_label,
                status="WARN",
                summary=f"净空监测未采集到有效位姿样本 (from={rule.params.get('from_block', rule.after_block)})",
                metrics={"samples": samples},
                failure_code="JUDGE_CLEARANCE_NO_SAMPLES",
                advice="检查 robot_prims / obstacle_prims / object_key 是否可从仿真服务读取",
                evidence=evidence,
            )
        wr = str(span.get("worst_robot_prim") or "")
        wt = str(span.get("worst_target") or "")
        wb = str(span.get("worst_block") or block_label)
        wr_short = wr.rsplit("/", 1)[-1] if wr else "?"
        wt_short = wt.rsplit("/", 1)[-1] if wt else "?"
        metrics: dict[str, Any] = {
            "from_block": str(rule.params.get("from_block") or rule.after_block),
            "after_block": rule.after_block,
            "min_clearance_mm": round(min_mm, 2),
            "threshold_mm": round(min_thresh, 2),
            "worst_robot_prim": wr,
            "worst_target": wt,
            "worst_block": wb,
            "worst_t_sim": span.get("worst_t_sim"),
            "samples": samples,
        }
        if min_mm < min_thresh:
            advice = (
                f"检测到碰撞/穿模风险：在 {wb} 期间 {wr_short} 距 {wt_short} "
                f"最小净空 {min_mm:+.2f}mm < {min_thresh:.2f}mm"
            )
            return self._record(
                rule=rule,
                block_label=block_label,
                status="FAIL",
                summary=advice,
                metrics=metrics,
                failure_code="CLEARANCE_VIOLATION",
                advice=advice,
                evidence=evidence,
            )
        if warn_thresh is not None and min_mm < float(warn_thresh):
            advice = (
                f"净空偏紧：{wr_short} 距 {wt_short} 最小净空 {min_mm:+.2f}mm < warn={float(warn_thresh):.2f}mm"
            )
            return self._record(
                rule=rule,
                block_label=block_label,
                status="WARN",
                summary=advice,
                metrics=metrics,
                failure_code="CLEARANCE_TIGHT_WARN",
                advice=advice,
                evidence=evidence,
            )
        summary = (
            f"clearance min={min_mm:+.2f}mm >= {min_thresh:.1f}mm "
            f"(samples={samples}, worst={wr_short} vs {wt_short})"
        )
        return self._record(
            rule=rule,
            block_label=block_label,
            status="PASS",
            summary=summary,
            metrics=metrics,
            evidence=evidence,
        )

    def _eval_suction_contact(
        self,
        ctx: Any,
        rule: TaskJudgeRule,
        block_label: str,
        prim_path: str,
        evidence: Mapping[str, Any],
        *,
        pose_cache: Mapping[str, tuple[Vec3, QuatXyzw]] | None = None,
    ) -> JudgeCheckResult:
        from robot_action_composer.task_runtime.judge_geometry import (  # noqa: PLC0415
            DEFAULT_YSW_E70_CUP_OFFSETS_XY,
            compose_pose_with_mat,
            evaluate_suction_contact,
            get_stage_geometry_cache,
        )

        scene_usd = self._resolve_rule_scene_usd(rule)
        if not scene_usd or not prim_path:
            return self._record(
                rule=rule,
                block_label=block_label,
                status="WARN",
                summary="suction_contact 缺少 scene_usd 或 object_prim_path",
                metrics={},
                failure_code="JUDGE_SUCTION_SETUP_ERROR",
                advice="配置 scene_usd 与 object_key/object_prim_path",
                evidence=evidence,
            )
        cache = get_stage_geometry_cache(scene_usd)
        surface = cache.get_object_surface(prim_path)
        robot_root = self._infer_robot_root(ctx, rule, cache)

        tcp_prims_cfg = rule.params.get("tcp_prims")
        anchor_prims_cfg = rule.params.get("anchor_prims")
        arm_specs: dict[str, tuple[str, str, Any]] = {}
        for arm in rule.arms:
            tcp_p = (
                normalize_prim_path(str(tcp_prims_cfg.get(arm) or ""))
                if isinstance(tcp_prims_cfg, Mapping)
                else ""
            )
            anc_p = (
                normalize_prim_path(str(anchor_prims_cfg.get(arm) or ""))
                if isinstance(anchor_prims_cfg, Mapping)
                else ""
            )
            if (not tcp_p or not anc_p) and robot_root:
                disc = cache.discover_arm_prims(robot_root, arm)
                if not anc_p and disc.get("gripper_base"):
                    anc_p = str(disc["gripper_base"])
                if not tcp_p and disc.get("suction_tcp"):
                    tcp_p = str(disc["suction_tcp"])
            if not anc_p and tcp_p:
                anc_p = tcp_p
            if not anc_p:
                continue
            T_rel = (
                cache.get_relative_transform(anc_p, tcp_p)
                if (tcp_p and tcp_p != anc_p)
                else None
            )
            arm_specs[arm] = (anc_p, tcp_p or anc_p, T_rel)

        if not arm_specs:
            return self._record(
                rule=rule,
                block_label=block_label,
                status="WARN",
                summary=f"未解析到吸盘 TCP 路径 (arms={list(rule.arms)})",
                metrics={},
                failure_code="JUDGE_SUCTION_SETUP_ERROR",
                advice="在规则中设置 robot_root 或 tcp_prims/anchor_prims",
                evidence=evidence,
            )

        # Read object + all arm anchor poses in ONE atomic batch RPC so relative pose has zero time skew.
        batch_prims = [prim_path] + [anc for anc, _, _ in arm_specs.values()]
        live_poses, _ = self._read_prim_poses_batch(batch_prims)
        obj_pose = live_poses.get(prim_path) or (pose_cache.get(prim_path) if pose_cache else None)
        if obj_pose is None:
            return self._record(
                rule=rule,
                block_label=block_label,
                status="WARN",
                summary=f"无法读取工件 {prim_path} 位姿",
                metrics={},
                failure_code="JUDGE_SUCTION_NO_POSE",
                advice="检查仿真位姿服务",
                evidence=evidence,
            )

        raw_offsets = rule.params.get("cup_offsets_xy")
        cup_offsets = (
            tuple((float(p[0]), float(p[1])) for p in raw_offsets)
            if isinstance(raw_offsets, Sequence) and not isinstance(raw_offsets, (str, bytes))
            else DEFAULT_YSW_E70_CUP_OFFSETS_XY
        )
        cup_radius_m = float(rule.params.get("cup_radius_m", 0.010))
        z_win_raw = rule.params.get("z_window_m")
        z_window_m = (
            (float(z_win_raw[0]), float(z_win_raw[1]))
            if isinstance(z_win_raw, Sequence) and len(z_win_raw) == 2
            else (-0.025, 0.060)
        )
        max_tilt_deg = float(rule.params.get("max_tilt_deg", 8.0))
        max_normal_tilt = rule.params.get("max_normal_tilt_deg")
        max_cup_gap_mm = float(rule.params.get("max_cup_gap_mm", 6.5))
        min_cup_gap_mm = float(rule.params.get("min_cup_gap_mm", -5.0))
        max_mean_gap = rule.params.get("max_mean_gap_mm", 4.5)
        min_cups = rule.params.get("min_cups_on_surface")

        per_arm: dict[str, Any] = {}
        failures: list[str] = []
        trace_anchors: dict[str, dict[str, str]] = {}
        for arm, (anc_p, tcp_p, T_rel) in arm_specs.items():
            trace_anchors[arm] = {"anchor_prim": anc_p, "tcp_prim": tcp_p}
            anc_pose = live_poses.get(anc_p)
            if anc_pose is None:
                failures.append(f"[{arm}] 无法读取吸盘位姿 {anc_p}")
                continue
            tcp_pose = compose_pose_with_mat(anc_pose, T_rel) if T_rel is not None else anc_pose
            arm_metrics, arm_code, arm_adv = evaluate_suction_contact(
                surface,
                obj_pose=obj_pose,
                tcp_pose=tcp_pose,
                cup_offsets_xy=cup_offsets,
                cup_radius_m=cup_radius_m,
                z_window_m=z_window_m,
                max_tilt_deg=max_tilt_deg,
                max_normal_tilt_deg=float(max_normal_tilt) if max_normal_tilt is not None else None,
                max_cup_gap_mm=max_cup_gap_mm,
                min_cup_gap_mm=min_cup_gap_mm,
                max_mean_gap_mm=float(max_mean_gap) if max_mean_gap is not None else None,
                min_cups_on_surface=int(min_cups) if min_cups is not None else None,
            )
            per_arm[arm] = arm_metrics
            if arm_code is not None:
                failures.append(f"[{arm}] {arm_adv}")

        self._note_trace(
            scene_usd=scene_usd,
            object_prim=prim_path,
            tcp_anchors=trace_anchors,
        )
        worst_tilt = max(
            (float(m["tilt_deg"]) for m in per_arm.values() if m.get("tilt_deg") is not None),
            default=None,
        )
        worst_max_gap = max(
            (float(m["max_cup_gap_mm"]) for m in per_arm.values() if m.get("max_cup_gap_mm") is not None),
            default=None,
        )
        metrics = {
            "arms": list(arm_specs.keys()),
            "per_arm": per_arm,
            "worst_tilt_deg": round(worst_tilt, 2) if worst_tilt is not None else None,
            "worst_max_cup_gap_mm": round(worst_max_gap, 2) if worst_max_gap is not None else None,
        }
        if failures:
            advice = " | ".join(failures)
            return self._record(
                rule=rule,
                block_label=block_label,
                status="FAIL",
                summary=advice,
                metrics=metrics,
                failure_code="SUCTION_CONTACT_INVALID",
                advice=advice,
                evidence=evidence,
            )
        arm_parts = [
            f"{a}:tilt={m.get('tilt_deg')}deg,gaps={m.get('cup_gaps_mm')}mm"
            for a, m in per_arm.items()
        ]
        summary = "suction_contact OK (" + "; ".join(arm_parts) + ")"
        return self._record(
            rule=rule,
            block_label=block_label,
            status="PASS",
            summary=summary,
            metrics=metrics,
            evidence=evidence,
        )

    # ------------------------------------------------------------------ async observer
    def _grips(self, iface: Any) -> tuple[float | None, float | None]:
        override = getattr(self._tls, "grips", None)
        if override is not None:
            return override
        return _gripper_open_fractions(iface)

    def _note_trace(self, **fields: Any) -> None:
        entry = getattr(self._tls, "trace", None)
        if entry is None:
            return
        for key, val in fields.items():
            if key == "reference_pose" and val is not None:
                pos, quat = val
                entry[key] = [[round(float(x), 6) for x in pos], [round(float(x), 6) for x in quat]]
            elif key == "metrics" and isinstance(val, Mapping):
                entry[key] = {k: v for k, v in val.items() if k != "settle"}
            else:
                entry[key] = val

    @staticmethod
    def _now(ctx: Any) -> float:
        fn = getattr(getattr(ctx, "sim_time", None), "now_seconds", None)
        if callable(fn):
            try:
                return float(fn())
            except Exception:
                pass
        return time.monotonic()

    def _ensure_worker(self, ctx: Any) -> JudgeWorker:
        if self._worker is None:
            fn = getattr(getattr(ctx, "sim_time", None), "now_seconds", None)
            self._worker = JudgeWorker(
                now_fn=fn if callable(fn) else time.monotonic,
                read_poses=lambda prims: self._read_prim_poses_batch(prims)[0],
                on_resolve=self._on_window_resolved,
                on_tick=self._clearance_worker_tick,
                name=f"rac-judge-{(self._task_key or 'task')[:20]}",
            )
            self._worker.start()
            with _LIVE_LOCK:
                _LIVE_ASYNC_JUDGES.add(self)
        return self._worker

    def pending_abort(self) -> JudgeAbortError | None:
        with self._lock:
            return self._abort_error if not self._abort_raised else None

    def raise_if_aborted(self) -> None:
        """Raise a deferred ``fail_fast`` abort (called at block boundaries only)."""
        with self._lock:
            err = self._abort_error if not self._abort_raised else None
            if err is not None:
                self._abort_raised = True
        if err is not None:
            raise err

    def _on_block_start(self, spec: Any, ctx: Any) -> None:
        """Truncate pending windows whose object the starting block is about to manipulate."""
        worker = self._worker
        if worker is None:
            return
        pending = worker.pending_windows()
        if not pending:
            return
        bid = str(getattr(spec, "id", "") or "").strip().lower()
        skill = str(getattr(spec, "skill", "") or "").strip().lower()
        active_key = str(getattr(ctx, "active_object", "") or "").strip()
        manip_skill = skill.startswith(("single_arm.", "dual_arm."))

        def _match(win: ObservationWindow) -> bool:
            _rule, snap = win.payload
            if win.until_block and win.until_block.strip().lower() in (bid, skill):
                return True
            obj_key = str(snap.get("object_key") or "")
            if _block_mentions(spec, (obj_key, win.prim_path)):
                return True
            return bool(manip_skill and obj_key and active_key == obj_key)

        if any(_match(w) for w in pending):
            worker.submit(lambda: worker.truncate_matching(_match))

    def _pre_block_hook_async(self, ctx: Any, spec: Any) -> None:
        t_wall = time.monotonic()
        worker = self._ensure_worker(ctx)
        with _LIVE_LOCK:
            judges = list(_LIVE_ASYNC_JUDGES)
        for j in judges:
            try:
                j._on_block_start(spec, ctx)
            except Exception as exc:  # noqa: BLE001
                print(f"[Judge] WARN window truncation check failed: {exc}")
        for j in judges:
            j.raise_if_aborted()

        block_label = str(getattr(spec, "id", "") or getattr(spec, "skill", "") or "block")
        skill_name = str(getattr(spec, "skill", "") or "")
        iface = getattr(ctx, "interface", None) or self._interface
        if iface is not None:
            mon = _BlockMonitor(
                block_label=block_label,
                skill=skill_name,
                probe=self._probe,
                monitor_hz=self._spec.monitor_hz,
                base_start=None,
            )
            mon.start()
            with self._lock:
                self._active_monitors[(threading.get_ident(), block_label)] = mon
            worker.submit(lambda m=mon: setattr(m, "_base_start", self._try_read_base_pose(ctx)))

        matching = [r for r in self._spec.rules if _block_matches_rule(spec, r)]
        span_starts = [
            r for r in self._spec.rules
            if r.check in ("undisturbed", "base_motion", "clearance") and _block_starts_span(spec, r)
        ]
        self._clearance_block_label = block_label
        if span_starts:
            t_span = self._now(ctx)
            def _init_spans(starts=span_starts, t_s=t_span, bl=block_label) -> None:
                need_prims: list[tuple[TaskJudgeRule, str]] = []
                for r in starts:
                    if r.check == "base_motion":
                        self._start_base_motion_span(r, base_start=self._try_read_base_pose(ctx), t_sim=t_s)
                    elif r.check == "undisturbed":
                        pp = _resolve_rule_prim_path(ctx, object_key=r.object_key, params=r.params)
                        if pp:
                            need_prims.append((r, pp))
                    elif r.check == "clearance":
                        self._start_clearance_span(ctx, r, block_label=bl, t_sim=t_s)
                if need_prims:
                    poses, _ = self._read_prim_poses_batch([p for _, p in need_prims])
                    for r, pp in need_prims:
                        if pp in poses:
                            self._start_undisturbed_span(r, prim_path=pp, pose=poses[pp], t_sim=t_s)
            worker.submit(_init_spans)
        worker.submit(lambda bl=block_label: self._sample_active_undisturbed_spans(bl))
        worker.submit(lambda bl=block_label, c=ctx: self._sample_active_clearance_spans(bl, ctx=c))
        todo: list[tuple[TaskJudgeRule, str, bool, dict[str, Any]]] = []
        if matching:
            t_block = self._now(ctx)
            for rule in matching:
                if rule.check in ("undisturbed", "base_motion", "clearance", "suction_contact"):
                    continue
                prim_path = _resolve_rule_prim_path(ctx, object_key=rule.object_key, params=rule.params)
                if not prim_path:
                    continue
                with self._lock:
                    has_ref = prim_path in self._grasp_refs
                needs_pose = rule.check in ("grasp", "held", "rotation") or (rule.check == "slip" and not has_ref)
                if not needs_pose:
                    continue
                slot: dict[str, Any] = {"value": None, "t_block": round(t_block, 4), "t_read": None}
                with self._lock:
                    self._pre_slots[rule.name] = slot
                todo.append((rule, prim_path, has_ref, slot))
        if todo:
            worker.submit(lambda: self._capture_pre_async(ctx, iface, todo))
        with self._lock:
            self._hook_wall_s.append(("pre", time.monotonic() - t_wall))

    def _capture_pre_async(
        self,
        ctx: Any,
        iface: Any,
        todo: Sequence[tuple[TaskJudgeRule, str, bool, dict[str, Any]]],
    ) -> None:
        poses, _ = self._read_prim_poses_batch([p for _, p, _, _ in todo])
        t_read = self._now(ctx)
        for rule, prim_path, has_ref, slot in todo:
            slot["t_read"] = round(t_read, 4)
            pq = poses.get(prim_path)
            if pq is None:
                continue
            pos, quat = pq
            slot["value"] = (prim_path, pos, quat)
            with self._lock:
                self._pre_poses[rule.name] = (prim_path, pos, quat)
            if rule.check in ("held", "rotation", "slip") and not has_ref:
                self._capture_grasp_ref(ctx, iface, prim_path, rule.arms, obj_pose=(pos, quat))

    def _summarize_monitor_async(self, ctx: Any, iface: Any, mon: _BlockMonitor, token: str) -> None:
        base_end_pose = self._try_read_base_pose(ctx)
        summary = mon.stop(base_end=base_end_pose)
        with self._lock:
            active_refs = list(self._grasp_refs.items())
        if active_refs and iface is not None:
            prim_held, refs_held = active_refs[-1]
            try:
                obj_pq = _read_prim_pose_world(prim_held)
                ee_w = _read_ee_world_poses(ctx, iface, tuple(refs_held.keys()))
                sp, so, _ = _compute_in_hand_slip(refs_held, ee_w, obj_pq, tuple(refs_held.keys()))
                if sp is not None:
                    summary["in_hand_slip_pos_m"] = round(sp, 5)
                if so is not None:
                    summary["in_hand_slip_ori_deg"] = round(so, 2)
            except Exception:
                pass
        with self._lock:
            self._block_telemetry.append(summary)
            self._mon_summaries[token] = summary
        self._update_active_base_motion_spans(mon.block_label, base_end=base_end_pose, mon_summary=summary)
        self._sample_active_undisturbed_spans(mon.block_label)
        self._sample_active_clearance_spans(mon.block_label, ctx=ctx)

    def _post_block_hook_async(self, ctx: Any, spec: Any) -> None:
        t_wall = time.monotonic()
        worker = self._ensure_worker(ctx)
        t0 = self._now(ctx)
        block_label = str(getattr(spec, "id", "") or getattr(spec, "skill", "") or "block")
        iface = getattr(ctx, "interface", None) or self._interface
        with self._lock:
            self._block_seq += 1
            token = f"{block_label}#{self._block_seq}"
            mon = self._active_monitors.pop((threading.get_ident(), block_label), None)
        if mon is not None:
            mon.request_stop()
            worker.submit(lambda: self._summarize_monitor_async(ctx, iface, mon, token))
        else:
            worker.submit(lambda bl=block_label: self._sample_active_undisturbed_spans(bl))
            worker.submit(lambda bl=block_label, c=ctx: self._sample_active_clearance_spans(bl, ctx=c))
            worker.submit(
                lambda bl=block_label: self._update_active_base_motion_spans(
                    bl, base_end=self._try_read_base_pose(ctx), mon_summary=None
                )
            )

        matching = [r for r in self._spec.rules if _block_matches_rule(spec, r)]
        if matching:
            grips = _gripper_open_fractions(iface)
            try:
                shared_fast = self._probe.sample_fast(step_context=f"block:{block_label}")
            except Exception:  # noqa: BLE001
                shared_fast = {}
            default_poll = 1.0 / max(0.5, float(self._spec.observer_hz))
            for rule in matching:
                prim_path = _resolve_rule_prim_path(ctx, object_key=rule.object_key, params=rule.params)
                with self._lock:
                    slot = self._pre_slots.get(rule.name)
                if not prim_path and slot and slot.get("value"):
                    prim_path = slot["value"][0]
                object_key = (rule.object_key or str(getattr(ctx, "active_object", "") or "")).strip()
                windowed = bool(prim_path) and rule_uses_window(rule)
                trace: dict[str, Any] = {
                    "rule": rule.name,
                    "check": rule.check,
                    "after_block": rule.after_block,
                    "block": block_label,
                    "task_key": self._task_key,
                    "scene": self._scene,
                    "t0_sim": round(t0, 4),
                    "t_block_start_sim": slot.get("t_block") if slot else None,
                    "object_key": object_key,
                    "object_prim": prim_path,
                    "grips": [grips[0], grips[1]],
                    "arms": list(rule.arms),
                    "windowed": windowed,
                    "params": dict(rule.params),
                }
                with self._lock:
                    self._trace.append(trace)
                    if rule.check == "place" and prim_path:
                        self._grasp_refs.pop(prim_path, None)
                snap: dict[str, Any] = {
                    "ctx": ctx,
                    "iface": iface,
                    "block_label": block_label,
                    "token": token,
                    "t0": t0,
                    "grips": grips,
                    "fast": shared_fast,
                    "prim": prim_path,
                    "pre_slot": slot,
                    "object_key": object_key,
                    "trace": trace,
                }
                if windowed:
                    params = SettleParams.from_rule_params(rule.params, default_poll_s=default_poll)
                    until = str(rule.params.get("observe_until_block") or "").strip() or None
                    worker.add_window(
                        ObservationWindow(
                            key=f"{token}:{rule.name}",
                            prim_path=prim_path,
                            t0=t0,
                            params=params,
                            until_block=until,
                            payload=(rule, snap),
                        )
                    )
                else:
                    worker.submit(lambda r=rule, sn=snap: self._eval_async(r, sn, settle=None, pose_cache=None))
        with self._lock:
            self._hook_wall_s.append(("post", time.monotonic() - t_wall))

    def _on_window_resolved(self, win: ObservationWindow) -> None:
        rule, snap = win.payload
        settle = win.settle_info()
        snap["trace"]["settle"] = settle
        cache = {win.prim_path: win.last_pose} if win.last_pose is not None else None
        self._eval_async(rule, snap, settle=settle, pose_cache=cache)

    def _eval_async(
        self,
        rule: TaskJudgeRule,
        snap: Mapping[str, Any],
        *,
        settle: Mapping[str, Any] | None,
        pose_cache: Mapping[str, tuple[Vec3, QuatXyzw]] | None,
    ) -> None:
        ctx = snap["ctx"]
        iface = snap["iface"]
        prim_path = str(snap.get("prim") or "")
        block_label = str(snap["block_label"])
        self._tls.defer_abort = True
        self._tls.grips = snap["grips"]
        self._tls.settle = dict(settle) if settle is not None else None
        self._tls.trace = snap["trace"]
        try:
            cache: dict[str, tuple[Vec3, QuatXyzw]] = dict(pose_cache or {})
            need: list[str] = (
                [prim_path]
                if prim_path and prim_path not in cache and rule.check not in ("base_motion", "clearance", "suction_contact")
                else []
            )
            if rule.check == "place":
                ref_key = rule.params.get("reference_object_key")
                ref_prim = _resolve_rule_prim_path(
                    ctx,
                    object_key=str(ref_key).strip() if ref_key else None,
                    params=rule.params,
                    param_name="reference_object_prim_path",
                )
                if ref_prim and ref_prim not in cache:
                    need.append(ref_prim)
            speeds: dict[str, float] = {}
            if need:
                extra, speeds = self._read_prim_poses_batch(need)
                cache.update(extra)
            sim = getattr(self._probe, "_sim", None)
            sim_override: dict[str, Any] | None = None
            if getattr(sim, "name", None) == "isaac":
                spd = speeds.get(prim_path)
                sim_override = {
                    "contact_available": False,
                    "gripper_contact_active": None,
                    "contacting_gripper_links": [],
                    "all_contacting_links": [],
                    "target_net_contact_force_n": None,
                    "target_net_contact_force_norm_n": None,
                    "target_linear_vel_mps": None,
                    "target_linear_speed_mps": round(float(spd), 5) if spd is not None else None,
                    "velocity_coupled_drag": False,
                }
            evidence = self._probe.sample(
                target_prim=prim_path or None,
                step_context=f"rule:{rule.name}",
                base_fast=snap.get("fast") or None,
                sim_physics_override=sim_override,
            )
            with self._lock:
                mon_summary = self._mon_summaries.get(str(snap["token"]))
            evidence = self._merge_monitor_into_evidence(evidence, mon_summary)
            slot = snap.get("pre_slot")
            pre_entry = slot.get("value") if isinstance(slot, Mapping) else None
            if pre_entry is None:
                with self._lock:
                    pre_entry = self._pre_poses.get(rule.name)
            if rule.check == "grasp":
                self._eval_grasp(ctx, rule, block_label, iface, prim_path, pre_entry, evidence, pose_cache=cache)
            elif rule.check == "held":
                self._eval_held(ctx, rule, block_label, iface, prim_path, pre_entry, evidence, pose_cache=cache)
            elif rule.check == "rotation":
                self._eval_rotation(ctx, rule, block_label, iface, prim_path, pre_entry, evidence, pose_cache=cache)
            elif rule.check == "place":
                self._eval_place(ctx, rule, block_label, iface, prim_path, pre_entry, evidence, pose_cache=cache)
            elif rule.check == "slip":
                self._eval_slip(ctx, rule, block_label, iface, prim_path, pre_entry, evidence, pose_cache=cache)
            elif rule.check == "undisturbed":
                self._eval_undisturbed(ctx, rule, block_label, prim_path, evidence, pose_cache=cache)
            elif rule.check == "base_motion":
                self._eval_base_motion(ctx, rule, block_label, evidence, mon_summary=mon_summary)
            elif rule.check == "clearance":
                self._eval_clearance(ctx, rule, block_label, evidence)
            elif rule.check == "suction_contact":
                self._eval_suction_contact(ctx, rule, block_label, prim_path, evidence, pose_cache=cache)
        except Exception as exc:  # noqa: BLE001
            self._tls.settle = None
            self._record(
                rule=rule,
                block_label=block_label,
                status="WARN",
                summary=f"judge evaluation error: {exc}",
                metrics={},
                failure_code="JUDGE_EVAL_ERROR",
                advice=str(exc),
            )
        finally:
            for attr in ("defer_abort", "grips", "settle", "trace"):
                if hasattr(self._tls, attr):
                    delattr(self._tls, attr)

    def _drain_cap_wall_s(self) -> float:
        timeouts = [
            float(r.params.get("settle_timeout_s", 3.0)) for r in self._spec.rules if rule_uses_window(r)
        ]
        return max(5.0, 3.0 * max(timeouts, default=0.0) + 3.0)

    def drain(self) -> bool:
        """Wait for pending async evaluations (called after the queue finished; never mid-queue)."""
        self._stop_clearance_sampler()
        worker = self._worker
        if worker is None:
            return True
        ok = worker.drain(self._drain_cap_wall_s())
        if not ok:
            print("[Judge] WARN observation windows force-resolved at drain cap (sim clock stalled?)")
        worker.stop()
        with _LIVE_LOCK:
            _LIVE_ASYNC_JUDGES.discard(self)
        return ok

    def _async_stats(self) -> dict[str, Any] | None:
        if not self._async:
            return None
        with self._lock:
            hooks = list(self._hook_wall_s)
        pre = [dt for k, dt in hooks if k == "pre"]
        post = [dt for k, dt in hooks if k == "post"]
        w = self._worker

        def _ms(vals: list[float], fn: Any) -> float | None:
            return round(fn(vals) * 1000.0, 3) if vals else None

        return {
            "pre_hook_wall_ms_max": _ms(pre, max),
            "pre_hook_wall_ms_mean": _ms(pre, lambda v: sum(v) / len(v)),
            "post_hook_wall_ms_max": _ms(post, max),
            "post_hook_wall_ms_mean": _ms(post, lambda v: sum(v) / len(v)),
            "hook_calls": len(hooks),
            "worker_rpc_calls": w.rpc_calls if w else 0,
            "worker_rpc_wall_ms_mean": round(w.rpc_wall_s / w.rpc_calls * 1000.0, 3) if w and w.rpc_calls else None,
            "worker_rpc_wall_ms_max": round(w.max_rpc_wall_s * 1000.0, 3) if w else None,
        }

    def finalize(self) -> TaskJudgeReport:
        if not self._finalized:
            self.drain()
            self._finalized = True
            late = self.pending_abort()
            if late is not None:
                print(f"[Judge] fail_fast verdict resolved after the last block: {late}")
        with self._lock:
            stray = list(self._active_monitors.values())
            self._active_monitors.clear()
        for mon in stray:
            try:
                summary = mon.stop(base_end=None)
                with self._lock:
                    self._block_telemetry.append(summary)
            except Exception:
                pass
        with self._lock:
            checks = tuple(self._checks)
            feedback = tuple(self._feedback)
            block_telemetry = tuple(self._block_telemetry)
            ws_start = self._world_state_start
            ws_end = self._world_state_end
            exec_err = self._execution_error
            trace = [dict(t) for t in self._trace]
        overall: JudgeStatus = "PASS"
        primary_cat: str | None = None
        primary_code: str | None = None
        rec_route: str | None = None
        for chk in checks:
            overall = _worst_status(overall, chk.status)
            if chk.status == "FAIL" and primary_code is None:
                primary_cat = chk.failure_category
                primary_code = chk.failure_code
                rec_route = chk.route_action
        if exec_err and overall == "PASS":
            overall = "FAIL"
            primary_code = primary_code or "EXECUTION_ERROR"
        return TaskJudgeReport(
            task_key=self._task_key,
            scene=self._scene,
            status=overall,
            checks=checks,
            step_feedback=feedback,
            block_telemetry=block_telemetry,
            primary_failure_category=primary_cat,
            primary_failure_code=primary_code,
            recommended_route=rec_route,
            world_state_start=ws_start,
            world_state_end=ws_end,
            execution_error=exec_err,
            created=_dt.datetime.now().isoformat(timespec="seconds"),
            judge_mode="async" if self._async else "blocking",
            judge_trace=tuple(trace),
            async_stats=self._async_stats(),
        )


__all__ = [
    "TASK_JUDGE_SCHEMA_VERSION",
    "CheckKind",
    "TaskJudgeReport",
    "TaskJudgeRule",
    "TaskJudgeSpec",
    "TaskQueueJudge",
    "default_diag_report_path",
    "evaluate_place_predicate",
    "evaluate_rotation_angle",
    "rule_uses_window",
    "parse_task_judge_config",
    "resolve_task_judge_spec",
]
