"""Offline dry-run of a ``task_queue``: real skills, virtual robot, USD world.

Cartesian skills are the production functions (same stage generation, frames and
``ee_tip`` conversions as a live run). Their stages are "executed" by solving the
whole-body IK for every target and interpolated sweep sample, carrying grasped
objects rigidly, and dropping released objects onto the collider below. Navigation,
joint moves, FSM and mode commands are emulated.

Every sample is checked against the scene; findings become :class:`Issue` records.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import asdict, dataclass, field
import io
import math
from typing import Any

import numpy as np

from robot_action_composer.preflight.fake_interface import (
    FakeInterface,
    FakeSimTime,
    ModeState,
    VirtualRobot,
    pose_to_np,
    yaw_of,
)
from robot_action_composer.preflight.robot_model import IkResult, WholeBodyModel, _rotz, log3
from robot_action_composer.preflight.usd_world import (
    OfflineUsdBackend,
    UsdWorld,
    box_penetration,
    orthonormal,
    T_to_pose,
)

Severity = str  # "FAIL" | "WARN" | "INFO"
_SEV_RANK = {"INFO": 0, "WARN": 1, "FAIL": 2}


@dataclass
class PreflightConfig:
    ik_pos_tol: float = 0.003
    ik_ori_tol_deg: float = 1.0
    j67_warn_deg: float = 3.0
    joint_warn_deg: float = 2.0
    penetration_fail: float = 0.005
    clearance_warn: float = 0.01
    chassis_warn: float = 0.03
    visual_warn: float = 0.01
    arm_radius: float = 0.05
    body_radius: float = 0.08
    stretch_pos_fail: float = 0.01
    stretch_ori_fail_deg: float = 3.0
    release_height_warn: float = 0.03
    grasp_center_warn: float = 0.012
    sweep_step: float = 0.02
    sweep_step_deg: float = 5.0
    max_sweep_samples: int = 12
    nav_approach_len: float = 0.4
    fast: bool = False
    visual_obstacles: bool = True
    visual_as_fail: bool = False
    gripper: dict[str, Any] = field(default_factory=dict)
    chassis_prim: str = ""

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "PreflightConfig":
        cfg = cls()
        for k, v in dict(raw or {}).items():
            if k in ("planning_urdf", "ocs2_info", "planning_robot"):
                continue
            if not hasattr(cfg, k):
                raise ValueError(f"unknown preflight option {k!r}")
            setattr(cfg, k, type(getattr(cfg, k))(v) if not isinstance(getattr(cfg, k), dict) else dict(v))
        return cfg


@dataclass
class Issue:
    severity: Severity
    code: str
    message: str
    task: str = ""
    scene: str = ""
    block: str = ""
    stage: str = ""
    value: float | None = None
    subject: str = ""


@dataclass
class StageRecord:
    task: str
    scene: str
    block: str
    skill: str
    stage: str
    base: list[float]
    modes: dict[str, Any]
    ik_pos_err_mm: float | None = None
    ik_ori_err_deg: float | None = None
    j67_margin_deg: float | None = None
    joint_margin_deg: float | None = None
    body_x: float | None = None
    base_shift_m: float | None = None
    min_clearance: dict[str, float] = field(default_factory=dict)
    held: dict[str, str] = field(default_factory=dict)
    grip_open: dict[str, float] = field(default_factory=dict)
    worst: Severity = "INFO"


@dataclass
class SegmentResult:
    task: str
    scene: str
    records: list[StageRecord] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    judge: list[dict[str, Any]] = field(default_factory=list)
    start_state: dict[str, Any] = field(default_factory=dict)
    end_state: dict[str, Any] = field(default_factory=dict)
    log: str = ""

    @property
    def status(self) -> Severity:
        worst = "PASS"
        for i in self.issues:
            if i.severity == "FAIL":
                return "FAIL"
            if i.severity == "WARN":
                worst = "WARN"
        return worst


def _slerp(R0: np.ndarray, R1: np.ndarray, t: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation, Slerp  # noqa: PLC0415

    rots = Rotation.from_matrix(np.stack([R0, R1]))
    return Slerp([0.0, 1.0], rots)([t]).as_matrix()[0]


def _segment_points(a: np.ndarray, b: np.ndarray, step: float = 0.02) -> np.ndarray:
    n = max(2, int(math.ceil(np.linalg.norm(b - a) / step)) + 1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    return a + t * (b - a)


def _box_points(lo: np.ndarray, hi: np.ndarray, step: float = 0.015) -> np.ndarray:
    axes = [np.linspace(lo[i], hi[i], max(2, int(math.ceil((hi[i] - lo[i]) / step)) + 1)) for i in range(3)]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    on_face = np.zeros(len(g), dtype=bool)
    for i in range(3):
        on_face |= np.isclose(g[:, i], lo[i]) | np.isclose(g[:, i], hi[i])
    return g[on_face]


def _point_segment_distance(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return np.linalg.norm(pts - a, axis=1)
    t = np.clip(((pts - a) @ ab) / denom, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.linalg.norm(pts - proj, axis=1)


def _T(p: np.ndarray, R: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


_MODE_TOKENS = {
    "BASE_LOCK": ("base_locked", True),
    "BASE_UNLOCK": ("base_locked", False),
    "ARMS_COUPLED": ("arms_coupled", True),
    "ARMS_INDEPENDENT": ("arms_coupled", False),
    "LEFT_ARM_ENABLE": ("left_arm_active", True),
    "LEFT_ARM_DISABLE": ("left_arm_active", False),
    "RIGHT_ARM_ENABLE": ("right_arm_active", True),
    "RIGHT_ARM_DISABLE": ("right_arm_active", False),
    "BODY_RELATIVE": ("body_mode", "relative"),
    "BODY_FREE": ("body_mode", "free"),
    "BODY_LOCK": ("body_mode", "locked"),
    "BODY_LOCKED": ("body_mode", "locked"),
    "BODY_TRACKING": ("body_mode", "tracking"),
    "BODY_CUSTOM_LOCK": ("body_mode", "custom"),
    "HOME_JOINT_ON": ("home_joint_ref", True),
    "HOME_JOINT_OFF": ("home_joint_ref", False),
}


class DryRun:
    """Stateful dry-run across one or more task segments (chain keeps the world)."""

    def __init__(
        self,
        *,
        world: UsdWorld,
        model: WholeBodyModel,
        robot_cfg: Any,
        cfg: PreflightConfig,
        custom_locked: Sequence[int] = (),
    ) -> None:
        self.world = world
        self.model = model
        self.robot_cfg = robot_cfg
        self.cfg = cfg
        self.custom_locked = set(int(i) for i in custom_locked)
        base_path = str(getattr(robot_cfg, "base_link_entity_path", "") or "")
        self.base_path = base_path
        T_base = world.T0(base_path) if base_path else np.eye(4)
        base0 = np.array([T_base[0, 3], T_base[1, 3], yaw_of(T_base[:3, :3])])
        q0 = np.clip(np.zeros(model.nq), model.lower, model.upper)
        self.robot = VirtualRobot(model=model, q=q0, base=base0)
        self.robot.sync_targets()
        self.iface = FakeInterface(self.robot)
        self.backend = OfflineUsdBackend(world)
        world.robot_pose_fn = self._robot_prim_T
        self._robot_rel_cache: dict[str, np.ndarray] = {}
        self.attach: dict[str, tuple[str, np.ndarray]] = {}
        self.holders: dict[str, list[str]] = {}
        self.pair_rel: dict[str, np.ndarray] = {}
        self._tip_from_parent: dict[str, np.ndarray] = {}
        for side, pair in (world.ee_tip or {}).items():
            if side in world.grippers:
                self._tip_from_parent[side] = world.grippers[side].tip_from_parent
            else:
                parent = str(getattr(pair, "parent_prim", "") or "")
                tip = str(getattr(pair, "tip_prim", "") or "")
                if parent and tip:
                    try:
                        Tp = orthonormal(world.T0(parent))
                        Tt = orthonormal(world.T0(tip))
                        self._tip_from_parent[side] = np.linalg.inv(Tp) @ Tt
                    except KeyError:
                        pass
        self._seg: SegmentResult | None = None
        self._block = ""
        self._skill = ""
        self._stage = ""
        self._issue_keys: dict[tuple[str, str, str, str], Issue] = {}
        self._clear_acc: dict[str, float] = {}
        self._prev_body_x: float | None = None

    # -------------------------------------------------------- robot prims
    def _robot_prim_T(self, path: str) -> np.ndarray | None:
        if path == self.base_path:
            b = self.robot.base
            return _T(np.array([b[0], b[1], 0.0]), _rotz(float(b[2])))
        for side, pair in (self.world.ee_tip or {}).items():
            parent = str(getattr(pair, "parent_prim", "") or "")
            tip = str(getattr(pair, "tip_prim", "") or "")
            if path in (parent, tip):
                p, R = self.robot.ee_world(side)
                T = _T(p, R)
                if path == tip and side in self._tip_from_parent:
                    T = T @ self._tip_from_parent[side]
                return T
        if not self.base_path:
            return None
        rel = self._robot_rel_cache.get(path)
        if rel is None:
            rel = np.linalg.inv(orthonormal(self.world.T0(self.base_path))) @ orthonormal(self.world.T0(path))
            self._robot_rel_cache[path] = rel
        return self._robot_prim_T(self.base_path) @ rel

    def tip_T(self, side: str) -> np.ndarray:
        tip_rel = self._tip_from_parent.get(side)
        if tip_rel is None:
            p, R = self.robot.ee_world(side)
            return _T(p, R)
        ee_tip_cfg = getattr(self.robot_cfg, "ee_tip", None) or {}
        pair = ee_tip_cfg.get(side) if isinstance(ee_tip_cfg, dict) else None
        raw_parent = str(getattr(pair, "parent_frame", "") or "").strip() if pair is not None else ""
        if raw_parent:
            pframe = raw_parent.replace("{arm}", side)
            if self.robot.model.has_frame(pframe):
                return self.robot.T_world_frame(pframe) @ tip_rel
        p, R = self.robot.ee_world(side)
        return _T(p, R) @ tip_rel

    # ------------------------------------------------------------ issues
    def _issue(
        self,
        severity: Severity,
        code: str,
        message: str,
        value: float | None = None,
        *,
        lower_worse: bool = True,
        subject: str = "",
    ) -> None:
        seg = self._seg
        if seg is None:
            return
        key = (self._block, self._stage, code, subject)
        prev = self._issue_keys.get(key)
        if prev is not None:
            worse = value is not None and prev.value is not None and (value < prev.value if lower_worse else value > prev.value)
            if _SEV_RANK[severity] > _SEV_RANK[prev.severity] or worse:
                prev.severity = max(prev.severity, severity, key=lambda s: _SEV_RANK[s])
                prev.message = message
                prev.value = value
            return
        issue = Issue(severity, code, message, seg.task, seg.scene, self._block, self._stage, value, subject)
        self._issue_keys[key] = issue
        seg.issues.append(issue)

    def _acc(self, name: str, value: float) -> None:
        if math.isfinite(value):
            self._clear_acc[name] = min(self._clear_acc.get(name, math.inf), value)

    # ------------------------------------------------------------- checks
    def _check_state(self, res: IkResult | None, *, check_held_env: bool = True) -> None:
        cfg = self.cfg
        if res is not None:
            if res.max_pos_err > cfg.ik_pos_tol or res.max_ori_err_deg > cfg.ik_ori_tol_deg:
                sides = ", ".join(
                    f"{s}={res.pos_err[s] * 1000:.1f}mm/{res.ori_err_deg[s]:.1f}deg" for s in res.pos_err
                )
                hint = []
                if res.min_j67_margin_deg < 1.5:
                    hint.append("j6/j7 octagon saturated")
                if res.tight_joints:
                    hint.append("tight: " + "; ".join(res.tight_joints[:3]))
                if res.body_x is not None:
                    hint.append(f"body_x={res.body_x:.3f}")
                self._issue("FAIL", "IK_UNREACHABLE", f"target not reachable ({sides}) {' | '.join(hint)}", res.max_pos_err, lower_worse=False)
            if res.j67_margin_deg and res.min_j67_margin_deg < cfg.j67_warn_deg:
                self._issue("WARN", "WRIST_J67_LIMIT", f"joint67 octagon margin {res.min_j67_margin_deg:.1f}deg", res.min_j67_margin_deg)
            if res.joint_margin_deg < cfg.joint_warn_deg:
                self._issue("WARN", "JOINT_LIMIT", f"joint margin {res.joint_margin_deg:.1f}deg: {'; '.join(res.tight_joints[:4])}", res.joint_margin_deg)
            if res.body_x is not None:
                if res.body_x < -0.06:
                    self._issue(
                        "WARN",
                        "BODY_BACK_LEAN",
                        f"torso leans backward body_x={res.body_x:+.3f}m (awkward posture / snap risk on mode switch)",
                        res.body_x,
                        subject="body",
                    )
                if self._prev_body_x is not None and abs(res.body_x - self._prev_body_x) > 0.16:
                    delta_bx = res.body_x - self._prev_body_x
                    self._issue(
                        "WARN",
                        "BODY_POSTURE_SNAP",
                        f"torso jumps Δbody_x={delta_bx:+.3f}m ({self._prev_body_x:+.3f} -> {res.body_x:+.3f})",
                        abs(delta_bx),
                        lower_worse=False,
                        subject="body",
                    )
                self._prev_body_x = float(res.body_x)
        q, base = self.robot.q, self.robot.base
        w = self.world
        # chassis
        if w.chassis_box is not None:
            lo, hi = w.chassis_box
            pts_b = _box_points(lo, hi, 0.03)
            pts = (pts_b @ _rotz(float(base[2])).T) + np.array([base[0], base[1], 0.0])
            d, name = w.obstacle_clearance(pts)
            self._acc("chassis", d)
            if d < -cfg.penetration_fail:
                self._issue("FAIL", "CHASSIS_COLLISION", f"chassis penetrates {name} by {-d * 1000:.0f}mm", d, subject="chassis")
            elif d < cfg.chassis_warn:
                self._issue("WARN", "CHASSIS_CLEARANCE", f"chassis {d * 1000:.0f}mm from {name}", d, subject="chassis")
            dv, vname, vpt = w.visual_clearance(pts)
            self._acc("chassis_visual", dv)
            if dv < cfg.visual_warn:
                at = f" @({vpt[0]:+.2f},{vpt[1]:+.2f},{vpt[2]:.2f})" if vpt is not None else ""
                self._issue("FAIL" if cfg.visual_as_fail else "WARN", "CHASSIS_NEAR_VISUAL", f"chassis {dv * 1000:.0f}mm from visual {vname}{at}", dv, subject="chassis")
        # body + arms capsules
        segs = self.model.capsule_segments_world(q, base)
        for chain, lst in segs.items():
            radius = cfg.body_radius if chain == "body" else cfg.arm_radius
            if not lst:
                continue
            pts = np.vstack([_segment_points(a, b) for a, b in lst])
            d, name = w.obstacle_clearance(pts)
            d -= radius
            tag = "body" if chain == "body" else f"{chain}_arm"
            self._acc(tag, d)
            code = "BODY_COLLISION" if chain == "body" else "ARM_COLLISION"
            if d < -cfg.penetration_fail:
                self._issue("FAIL", code, f"{tag} penetrates {name} by {-d * 1000:.0f}mm", d, subject=tag)
            elif d < cfg.clearance_warn:
                self._issue("WARN", code + "_NEAR", f"{tag} {d * 1000:.0f}mm from {name}", d, subject=tag)
            dv, vname, vpt = w.visual_clearance(pts)
            dv -= radius
            self._acc(tag + "_visual", dv)
            if dv < cfg.visual_warn:
                at = f" @({vpt[0]:+.2f},{vpt[1]:+.2f},{vpt[2]:.2f})" if vpt is not None else ""
                self._issue("FAIL" if cfg.visual_as_fail else "WARN", "ROBOT_NEAR_VISUAL", f"{tag} {dv * 1000:.0f}mm from visual {vname}{at}", dv, subject=tag)
        # grippers
        for side, g in w.grippers.items():
            Ttip = self.tip_T(side)
            frac = self.robot.grip_open.get(side, 1.0)
            boxes = g.finger_boxes(frac) + [g.body_box]
            pts_t = np.vstack([_box_points(lo, hi, 0.012) for lo, hi in boxes])
            pts = pts_t @ Ttip[:3, :3].T + Ttip[:3, 3]
            d, name = w.obstacle_clearance(pts)
            self._acc(f"{side}_gripper", d)
            if d < -cfg.penetration_fail:
                self._issue("FAIL", "GRIPPER_COLLISION", f"{side} gripper penetrates {name} by {-d * 1000:.0f}mm", d, subject=side)
            elif d < cfg.clearance_warn:
                self._issue("WARN", "GRIPPER_CLEARANCE", f"{side} gripper {d * 1000:.0f}mm from {name}", d, subject=side)
            held_by_side = self.attach.get(side, (None,))[0]
            Tinv = np.linalg.inv(Ttip)
            for body in w.bodies:
                if body == held_by_side:
                    continue
                pw = w.body_points_world(body)
                pl = pw @ Tinv[:3, :3].T + Tinv[:3, 3]
                near = np.all(np.abs(pl) < 0.3, axis=1)
                if not np.any(near):
                    continue
                pl = pl[near]
                depth = 0.0
                for lo, hi in boxes:
                    sd = box_penetration(pl, lo, hi)
                    depth = max(depth, float(-sd.min()))
                self._acc(f"{side}_gripper_vs_object", -depth)
                if depth > cfg.penetration_fail:
                    self._issue("FAIL", "GRIPPER_HITS_OBJECT", f"{side} gripper cuts into {body.rsplit('/', 1)[-1]} by {depth * 1000:.0f}mm (open={frac:.2f})", -depth, subject=f"{side}:{body}")
        # held objects
        body_segs = segs.get("body", [])
        for body, holders in self.holders.items():
            if not holders:
                continue
            pts = w.body_points_world(body)
            short = body.rsplit("/", 1)[-1]
            if check_held_env:
                d, name = w.obstacle_clearance(pts)
                self._acc(f"object:{short}", d)
                if d < -cfg.penetration_fail:
                    self._issue("FAIL", "OBJECT_COLLISION", f"held {short} penetrates {name} by {-d * 1000:.0f}mm", d, subject=short)
                elif d < cfg.clearance_warn:
                    self._issue("WARN", "OBJECT_CLEARANCE", f"held {short} {d * 1000:.0f}mm from {name}", d, subject=short)
                pts_c = w.body_points_world(body, coarse=True)
                dv, vname, vpt = w.visual_clearance(pts_c)
                self._acc(f"object:{short}_visual", dv)
                if dv < cfg.visual_warn:
                    at = f" @({vpt[0]:+.2f},{vpt[1]:+.2f},{vpt[2]:.2f})" if vpt is not None else ""
                    self._issue("FAIL" if cfg.visual_as_fail else "WARN", "OBJECT_NEAR_VISUAL", f"held {short} {dv * 1000:.0f}mm from visual {vname}{at}", dv, subject=short)
            if body_segs:
                dmin = min(float(_point_segment_distance(pts, a, b).min()) for a, b in body_segs) - cfg.body_radius
                self._acc(f"object:{short}_vs_torso", dmin)
                if dmin < -cfg.penetration_fail:
                    self._issue("FAIL", "OBJECT_HITS_ROBOT", f"held {short} hits torso/legs by {-dmin * 1000:.0f}mm", dmin, subject=short)
            if len(holders) >= 2 and body in self.pair_rel:
                a, b = holders[0], holders[1]
                Ta, Tb = _T(*self.robot.ee_world(a)), _T(*self.robot.ee_world(b))
                rel = np.linalg.inv(Ta) @ Tb
                ref = self.pair_rel[body]
                dp = float(np.linalg.norm(rel[:3, 3] - ref[:3, 3]))
                da = math.degrees(float(np.linalg.norm(log3(ref[:3, :3].T @ rel[:3, :3]))))
                if dp > cfg.stretch_pos_fail or da > cfg.stretch_ori_fail_deg:
                    self._issue("FAIL", "BIMANUAL_STRETCH", f"hands holding {short} drift apart {dp * 1000:.0f}mm/{da:.1f}deg (object would slip/tear)", dp, lower_worse=False)

    # ------------------------------------------------------- held objects
    def _update_held(self) -> None:
        for body, holders in self.holders.items():
            if not holders:
                continue
            side = holders[0]
            _b, T_tip_obj = self.attach[side]
            self.world.set_body_T(body, self.tip_T(side) @ T_tip_obj)

    def _grasp(self, side: str, open_before: float) -> None:
        g = self.world.grippers.get(side)
        if g is None:
            return
        Ttip = self.tip_T(side)
        Tinv = np.linalg.inv(Ttip)
        lo, hi = g.gap_box(max(open_before, 0.05))
        best, best_n, best_pts = None, 0, None
        for body in self.world.bodies:
            if self.attach.get(side, (None,))[0] == body:
                return
            pl = self.world.body_points_world(body) @ Tinv[:3, :3].T + Tinv[:3, 3]
            inside = np.all((pl >= lo) & (pl <= hi), axis=1)
            n = int(inside.sum())
            if n > best_n:
                best, best_n, best_pts = body, n, pl[inside]
        if best is None or best_n < 3:
            sev = "FAIL" if "pick" in self._skill or "carry" in self._skill else "WARN"
            self._issue(sev, "GRASP_EMPTY", f"{side} gripper closes on nothing (no object between fingers)")
            return
        ax = g.gap_axis
        ap = g.approach_axis
        center = 0.5 * (float(best_pts[:, ax].min()) + float(best_pts[:, ax].max()))
        thickness = float(best_pts[:, ax].max() - best_pts[:, ax].min())
        engage = float(best_pts[:, ap].max() - best_pts[:, ap].min())
        if abs(center) > self.cfg.grasp_center_warn:
            self._issue("WARN", "GRASP_OFF_CENTER", f"{side}: object centred {center * 1000:+.0f}mm off the finger mid-plane (closing will shove it)", abs(center), lower_worse=False)
        if thickness > 2.0 * g.open_half_gap * max(open_before, 0.05) - 0.002:
            self._issue("WARN", "GRASP_TIGHT", f"{side}: object {thickness * 1000:.0f}mm wide vs opening {2000 * g.open_half_gap * open_before:.0f}mm")
        if engage < 0.015:
            self._issue("WARN", "GRASP_SHALLOW", f"{side}: only {engage * 1000:.0f}mm of finger engages the object", engage)
        self.attach[side] = (best, Tinv @ self.world.body_T(best))
        holders = self.holders.setdefault(best, [])
        if side not in holders:
            holders.append(side)
        if len(holders) >= 2:
            Ta, Tb = _T(*self.robot.ee_world(holders[0])), _T(*self.robot.ee_world(holders[1]))
            self.pair_rel[best] = np.linalg.inv(Ta) @ Tb

    def _release(self, side: str) -> None:
        entry = self.attach.pop(side, None)
        if entry is None:
            return
        body = entry[0]
        holders = self.holders.get(body, [])
        if side in holders:
            holders.remove(side)
        self.pair_rel.pop(body, None)
        if holders:
            return
        self._drop(body)

    def _drop(self, body: str) -> None:
        w = self.world
        short = body.rsplit("/", 1)[-1]
        pts = w.body_points_world(body)
        tops, owners = w.support_height(pts)
        gaps = pts[:, 2] - tops
        k = int(np.argmin(gaps))
        drop = float(gaps[k])
        if drop < -self.cfg.penetration_fail:
            self._issue("WARN", "RELEASE_BELOW_SUPPORT", f"{short} released {-drop * 1000:.0f}mm inside {owners[k] or 'floor'} (pressed into support)", drop)
        T = w.body_T(body).copy()
        T[2, 3] -= max(drop, 0.0)
        w.set_body_T(body, T)
        if drop > self.cfg.release_height_warn:
            self._issue("WARN", "RELEASE_HEIGHT", f"{short} dropped {drop * 1000:.0f}mm onto {owners[k] or 'floor'}", drop, lower_worse=False)
        pts = w.body_points_world(body)
        tops, owners = w.support_height(pts)
        contact_idx = np.nonzero((pts[:, 2] - tops) < 0.008)[0]
        supports = {owners[i] for i in contact_idx if owners[i]}
        if not supports:
            self._issue("FAIL", "OBJECT_FALLS_TO_FLOOR", f"{short} has no collider under it after release")
            return
        # Support footprint on the resting collider(s): all vertices over those colliders
        # (a tapered/curved body settles slightly under gravity until both ends rest, so
        # testing only the zero-tilt 6mm slice falsely flags stable objects as tipping).
        primary_top = float(np.max(tops[contact_idx])) if len(contact_idx) else 0.0
        supported_mask = np.array(
            [bool(owners[i]) and abs(float(tops[i]) - primary_top) <= 0.025 for i in range(len(pts))],
            dtype=bool,
        )
        supported_pts = pts[supported_mask]
        com = (T[:3, :3] @ w.bodies[body].mass_center_local) + T[:3, 3]
        inside, margin = _com_inside(supported_pts[:, :2], com[:2])
        if not inside:
            self._issue("FAIL", "PLACE_UNSTABLE", f"{short} centre of mass {margin * 1000:.0f}mm outside its support footprint (will tip/fall)", -margin)
        elif margin < 0.02:
            self._issue("WARN", "PLACE_MARGINAL", f"{short} centre of mass only {margin * 1000:.0f}mm inside its support footprint", margin)

    def _set_gripper(self, side: str, frac: float) -> None:
        prev = self.robot.grip_open.get(side, 1.0)
        self.robot.grip_open[side] = frac
        if frac < prev - 0.3:
            self._grasp(side, prev)
        elif frac > prev + 0.3:
            self._release(side)

    def _grasp_dex_hand(self, sides: Sequence[str]) -> None:
        """Attach nearest movable rigid body engaged by dex-hand palm/fingers."""
        active = [s for s in sides if s in ("left", "right")]
        if not active or not self.world.bodies:
            return
        tips = {s: self.tip_T(s) for s in active}
        best: str | None = None
        best_score = math.inf
        for body in self.world.bodies:
            pts = self.world.body_points_world(body)
            if len(pts) == 0:
                continue
            if len(active) == 2:
                p_l, p_r = tips["left"][:3, 3], tips["right"][:3, 3]
                d_l = float(np.linalg.norm(pts - p_l, axis=1).min())
                d_r = float(np.linalg.norm(pts - p_r, axis=1).min())
                mid = 0.5 * (p_l + p_r)
                T_b = self.world.body_T(body)
                d_mid = float(np.linalg.norm(T_b[:3, 3] - mid))
                if d_l <= 0.085 and d_r <= 0.085 and d_mid <= 0.16:
                    score = max(d_l, d_r) + 0.5 * d_mid
                    if score < best_score:
                        best, best_score = body, score
            else:
                s = active[0]
                p_s = tips[s][:3, 3]
                d_s = float(np.linalg.norm(pts - p_s, axis=1).min())
                if d_s <= 0.085 and d_s < best_score:
                    best, best_score = body, d_s
        if best is None:
            self._issue("WARN", "GRASP_EMPTY", f"dex_hand ({'+'.join(active)}) closes on nothing (no object near palm)")
            return
        for s in active:
            Tinv = np.linalg.inv(tips[s])
            self.attach[s] = (best, Tinv @ self.world.body_T(best))
            holders = self.holders.setdefault(best, [])
            if s not in holders:
                holders.append(s)
        holders = self.holders.get(best, [])
        if len(holders) >= 2:
            Ta, Tb = _T(*self.robot.ee_world(holders[0])), _T(*self.robot.ee_world(holders[1]))
            self.pair_rel[best] = np.linalg.inv(Ta) @ Tb

    def _emulate_dex_hand(self, params: Mapping[str, Any]) -> None:
        from robot_action_composer.task_runtime.skills.dex_hand import _resolve_hand_pose_positions  # noqa: PLC0415

        arm = str(params.get("arm") or "both").strip().lower()
        if arm not in ("left", "right", "both"):
            raise ValueError(f"dex_hand.set_pose: invalid arm {arm!r}")
        sides = ("left", "right") if arm == "both" else (arm,)
        pose_name = str(params.get("pose") or "").strip().lower()
        closing_sides: list[str] = []
        opening_sides: list[str] = []
        for side in sides:
            q = _resolve_hand_pose_positions(params, side=side)
            side_pose = str(params.get(f"{side}_pose") or pose_name).strip().lower()
            if side_pose in ("open", "open_flat"):
                is_open = True
            elif side_pose in ("palm_clamp", "clamp", "power_grasp", "close", "pinch_edge"):
                is_open = False
            else:
                finger_vals = q[3:] if len(q) > 3 else q
                is_open = (sum(abs(float(v)) for v in finger_vals) / max(len(finger_vals), 1)) < 0.12
            prev = self.robot.grip_open.get(side, 1.0)
            target_open = 1.0 if is_open else 0.2
            self.robot.grip_open[side] = target_open
            if target_open < prev - 0.3:
                closing_sides.append(side)
            elif target_open > prev + 0.3:
                opening_sides.append(side)
        self._stage = f"dex_hand:{pose_name or 'custom'}({arm})"
        self._clear_acc = {}
        if closing_sides:
            self._grasp_dex_hand(closing_sides)
            self._check_state(None, check_held_env=False)
        for s in opening_sides:
            self._release(s)
        if opening_sides:
            self._check_state(None, check_held_env=True)
        self._record(None)

    # --------------------------------------------------------------- motion
    def _base_free(self) -> bool:
        m = self.robot.modes
        return self.model.settings.mobile_base and not m.base_locked

    def _move_to(
        self,
        targets: dict[str, tuple[np.ndarray, np.ndarray]],
        *,
        coupled_follow: tuple[str, str, np.ndarray] | None = None,
    ) -> IkResult | None:
        cfg = self.cfg
        start = {s: self.robot.ee_world(s) for s in targets}
        n = 1
        if not cfg.fast:
            for s, (p1, R1) in targets.items():
                p0, R0 = start[s]
                dist = float(np.linalg.norm(p1 - p0))
                ang = math.degrees(float(np.linalg.norm(log3(R1 @ R0.T))))
                n = max(n, int(math.ceil(max(dist / cfg.sweep_step, ang / cfg.sweep_step_deg))))
            n = max(1, min(cfg.max_sweep_samples, n))
        m = self.robot.modes
        body_mode = {"relative": "relative", "free": "free", "locked": "locked", "tracking": "free"}.get(m.body_mode, "free")
        locked = set(self.custom_locked) if m.body_mode == "custom" else set()
        if not m.left_arm_active:
            locked.update(self.model.arm_idx["left"])
        if not m.right_arm_active:
            locked.update(self.model.arm_idx["right"])
        res: IkResult | None = None
        for k in range(1, n + 1):
            t = k / n
            interp: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            if coupled_follow is not None:
                master, follower, T_m_to_f = coupled_follow
                p0, R0 = start[master]
                p1, R1 = targets[master]
                pm = p0 + t * (p1 - p0)
                Rm = _slerp(R0, R1, t) if t < 1.0 else R1
                interp[master] = (pm, Rm)
                Tf = _T(pm, Rm) @ T_m_to_f
                interp[follower] = (Tf[:3, 3].copy(), Tf[:3, :3].copy())
            else:
                for s, (p1, R1) in targets.items():
                    p0, R0 = start[s]
                    interp[s] = (p0 + t * (p1 - p0), _slerp(R0, R1, t) if t < 1.0 else R1)
            res = self.model.solve(interp, self.robot.q, self.robot.base, base_free=self._base_free(), body_mode=body_mode, locked_joints=locked)
            self.robot.q, self.robot.base = res.q, res.base
            self._update_held()
            self._check_state(res)
        self.robot.targets.update(targets)
        return res

    def _exec_stages(self, stages: Sequence[Any], meta: Any, ctx: Any) -> None:
        open_v, closed_v = float(ctx.gripper_open), float(ctx.gripper_closed)
        span = open_v - closed_v if abs(open_v - closed_v) > 1e-9 else 1.0
        m = self.robot.modes
        if m.fsm not in ("OCS2", "UNKNOWN"):
            prev = m.fsm
            self._enter_ocs2()
            if m.home_joint_ref and not m.base_locked:
                self._issue("WARN", "IMPLICIT_OCS2_ENTRY", f"Cartesian command auto-switches FSM {prev}->OCS2, which re-enables homeJointReference")
        if m.home_joint_ref and not m.base_locked and self.model.settings.mobile_base:
            self._issue("WARN", "HOME_JOINT_REFERENCE_ACTIVE", "homeJointReference active with BASE_UNLOCK: posture is pulled to HOME and the base may drive (send HOME_JOINT_OFF after entering OCS2)")
        for st in stages:
            self._stage = str(getattr(st, "name", "") or "stage")
            self._clear_acc = {}
            frame = str(getattr(st, "frame_id", None) or getattr(meta, "frame_id", None) or ctx.frame_id)
            given: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            grips: dict[str, float] = {}
            for side in ("left", "right"):
                tgt = getattr(st, side, None)
                if tgt is None:
                    continue
                cur_p, cur_R = self.robot.ee_world(side)
                if getattr(st, "hold_current_pose", False):
                    p, R = cur_p.copy(), cur_R
                    p[2] += float(getattr(st, "hold_current_pose_dz", 0.0) or 0.0)
                    spread = float(getattr(st, "hold_current_pose_spread_half", 0.0) or 0.0)
                    if abs(spread) > 1e-9:
                        lp, rp = self.robot.ee_world("left")[0], self.robot.ee_world("right")[0]
                        u = (lp - rp)[:2]
                        u = u / max(np.linalg.norm(u), 1e-9)
                        p[:2] += (spread if side == "left" else -spread) * u
                else:
                    T_w = self.robot.T_world_frame(frame) @ _T(*pose_to_np(tgt.pose))
                    p, R = T_w[:3, 3].copy(), T_w[:3, :3]
                    if getattr(st, "hold_current_z", False):
                        p[2] = cur_p[2]
                given[side] = (p, R)
                if not getattr(st, "skip_gripper_command", False) and not getattr(tgt, "skip_gripper_command", False):
                    grips[side] = max(0.0, min(1.0, (float(tgt.gripper) - closed_v) / span))
            coupled_follow: tuple[str, str, np.ndarray] | None = None
            if m.arms_coupled and len(given) == 1:
                s = next(iter(given))
                o = "right" if s == "left" else "left"
                T_s_old, T_o_old = _T(*self.robot.ee_world(s)), _T(*self.robot.ee_world(o))
                T_s_to_o = np.linalg.inv(T_s_old) @ T_o_old
                T_o_new = _T(*given[s]) @ T_s_to_o
                given[o] = (T_o_new[:3, 3], T_o_new[:3, :3])
                coupled_follow = (s, o, T_s_to_o)
            elif (
                len(given) == 2
                and "left" in self.attach
                and "right" in self.attach
                and self.attach["left"][0] == self.attach["right"][0]
            ):
                # Single shared rigid body moved by both arms (e.g. dual_arm.place object-aligned):
                # keep exact rigid inter-hand arc during sweep interpolation only when target preserves
                # the full relative transform T_l_to_r (so endpoint matches T_r1 identically).
                T_l0, T_r0 = _T(*self.robot.ee_world("left")), _T(*self.robot.ee_world("right"))
                T_l1, T_r1 = _T(*given["left"]), _T(*given["right"])
                T_l_to_r = np.linalg.inv(T_l0) @ T_r0
                T_r1_pred = T_l1 @ T_l_to_r
                pos_diff = float(np.linalg.norm(T_r1_pred[:3, 3] - T_r1[:3, 3]))
                ori_diff_deg = math.degrees(float(np.linalg.norm(log3(T_r1_pred[:3, :3] @ T_r1[:3, :3].T))))
                if pos_diff < 0.002 and ori_diff_deg < 1.0:
                    coupled_follow = ("left", "right", T_l_to_r)
            res = None
            if given:
                active_sides = [
                    s
                    for s in ("left", "right")
                    if (m.left_arm_active if s == "left" else m.right_arm_active)
                ]
                targets = {s: given.get(s, self.robot.targets.get(s, self.robot.ee_world(s))) for s in active_sides}
                if targets:
                    res = self._move_to(targets, coupled_follow=coupled_follow)
            closing = any(frac < self.robot.grip_open.get(side, 1.0) - 0.3 for side, frac in grips.items())
            for side, frac in grips.items():
                self._set_gripper(side, frac)
            if grips:
                # Immediately after closing on a resting object, it still sits on its support (0mm clearance).
                self._check_state(None, check_held_env=not closing)
            self._record(res)

    def _record(self, res: IkResult | None) -> None:
        seg = self._seg
        if seg is None:
            return
        rec = StageRecord(
            task=seg.task,
            scene=seg.scene,
            block=self._block,
            skill=self._skill,
            stage=self._stage,
            base=[round(float(v), 4) for v in self.robot.base],
            modes=self.robot.modes.as_dict(),
            min_clearance={k: round(v, 4) for k, v in self._clear_acc.items()},
            held={s: b.rsplit("/", 1)[-1] for s, (b, _t) in self.attach.items()},
            grip_open={k: round(v, 2) for k, v in self.robot.grip_open.items()},
        )
        if res is not None:
            rec.ik_pos_err_mm = round(res.max_pos_err * 1000.0, 2)
            rec.ik_ori_err_deg = round(res.max_ori_err_deg, 2)
            rec.j67_margin_deg = round(res.min_j67_margin_deg, 1) if res.j67_margin_deg else None
            rec.joint_margin_deg = round(res.joint_margin_deg, 1)
            rec.body_x = round(res.body_x, 3) if res.body_x is not None else None
            rec.base_shift_m = round(res.base_shift, 3)
        worst = "INFO"
        for i in seg.issues:
            if i.block == self._block and i.stage == self._stage and _SEV_RANK[i.severity] > _SEV_RANK[worst]:
                worst = i.severity
        rec.worst = worst
        seg.records.append(rec)

    # ------------------------------------------------------- emulated skills
    def _enter_ocs2(self) -> None:
        m = self.robot.modes
        if m.fsm != "OCS2":
            m.home_joint_ref = bool(self.model.settings.home_joint_reference_default)
        m.fsm = "OCS2"
        self.robot.sync_targets()

    def _emulate_fsm(self, params: Mapping[str, Any]) -> None:
        raw = params.get("state", params.get("target"))
        state = {"1": "HOME", "2": "HOLD", "3": "OCS2", "4": "MOVEJ"}.get(str(raw).strip(), str(raw).strip().upper())
        if state == "OCS2":
            self._enter_ocs2()
        else:
            self.robot.modes.fsm = state
        self._stage = f"fsm->{state}"
        self._record(None)

    def _emulate_modes(self, params: Mapping[str, Any]) -> None:
        cmds = params.get("commands")
        if cmds is None:
            raw = params.get("command", params.get("mode"))
            cmds = [raw] if raw is not None else []
        m = self.robot.modes
        for c in cmds:
            tok = str(c).strip().upper()
            if tok in _MODE_TOKENS:
                attr, val = _MODE_TOKENS[tok]
                setattr(m, attr, val)
                if tok == "LEFT_ARM_ENABLE":
                    self.robot.targets["left"] = self.robot.ee_world("left")
                elif tok == "RIGHT_ARM_ENABLE":
                    self.robot.targets["right"] = self.robot.ee_world("right")
            elif tok.startswith("HEAD_"):
                m.head_mode = tok
        self._stage = "modes:" + ",".join(str(c) for c in cmds)
        self._record(None)

    def _emulate_movej(self, params: Mapping[str, Any]) -> None:
        q1 = self.robot.q.copy()
        groups = {
            "body": self.model.body_idx,
            "left_arm": self.model.arm_idx["left"],
            "right_arm": self.model.arm_idx["right"],
            "head": self.model.head_idx,
        }
        for g, idx in groups.items():
            absv = params.get(f"{g}_positions")
            if absv is not None:
                for i, v in zip(idx, absv):
                    q1[i] = float(v)
            dv = params.get(f"{g}_position_deltas")
            if dv is not None:
                for i, v in zip(idx, dv):
                    q1[i] += float(v)
        out_of_range = [
            f"{self.model.joint_names[i]}={q1[i]:+.3f}"
            for i in range(self.model.nq)
            if q1[i] < self.model.lower[i] - 1e-4 or q1[i] > self.model.upper[i] + 1e-4
        ]
        self._stage = "movej"
        self._clear_acc = {}
        if out_of_range:
            self._issue("FAIL", "MOVEJ_OUT_OF_LIMITS", "joint targets beyond URDF limits: " + ", ".join(out_of_range))
        q0 = self.robot.q.copy()
        n = 1 if self.cfg.fast else 6
        for k in range(1, n + 1):
            self.robot.q = q0 + (k / n) * (np.clip(q1, self.model.lower, self.model.upper) - q0)
            self._update_held()
            self._check_state(None)
        if not bool(params.get("skip_fsm_change", False)):
            self.robot.modes.fsm = "MOVEJ"
        self._prev_body_x = None
        self.robot.sync_targets()
        self._record(None)

    def _emulate_nav(self, skill: str, params: Mapping[str, Any], ctx: Any) -> None:
        from robot_action_composer.task_runtime.object_binding import resolve_object_prim_path  # noqa: PLC0415

        base = self.robot.base.copy()
        if skill == "nav.navigate_to_object":
            path = resolve_object_prim_path(
                params, objects=getattr(ctx, "objects", None), prim_param="object_prim_path", key_params="object_key", required=True, label=skill
            )
            T = self.world.world_T(str(path))
            ox = float(params.get("approach_offset_x", -0.20))
            oy = float(params.get("approach_offset_y", 0.0))
            oyaw = float(params.get("yaw", 0.0))
            offset_frame = str(params.get("offset_frame", "world") or "world").strip().lower()
            if offset_frame == "object":
                obj_yaw = math.atan2(float(T[1, 0]), float(T[0, 0]))
                c, s = math.cos(obj_yaw), math.sin(obj_yaw)
                gx = float(T[0, 3]) + c * ox - s * oy
                gy = float(T[1, 3]) + s * ox + c * oy
                gyaw = math.atan2(math.sin(obj_yaw + oyaw), math.cos(obj_yaw + oyaw))
                goal = np.array([gx, gy, gyaw])
            else:
                goal = np.array([float(T[0, 3]) + ox, float(T[1, 3]) + oy, oyaw])
        elif skill == "nav.navigate_to_pose":
            goal = np.array([float(params["x"]), float(params["y"]), float(params.get("yaw", 0.0))])
        elif skill == "nav.navigate_relative":
            dx, dy, dyaw = (float(v) for v in params["relative_position"])
            c, s = math.cos(base[2]), math.sin(base[2])
            goal = np.array([base[0] + c * dx - s * dy, base[1] + s * dx + c * dy, base[2] + dyaw])
        else:
            self._issue("INFO", "SKILL_EMULATION_SKIPPED", f"{skill} not emulated; robot base unchanged")
            return
        if self.robot.modes.fsm == "OCS2":
            self._issue("WARN", "NAV_DURING_OCS2", "navigation while FSM=OCS2: Nav2 /cmd_vel competes with the WBC base (switch to HOLD first)")
        self._stage = f"nav->({goal[0]:.2f},{goal[1]:.2f},{math.degrees(goal[2]):.0f}deg)"
        self._clear_acc = {}
        heading = np.array([math.cos(goal[2]), math.sin(goal[2])])
        n = 1 if self.cfg.fast else 5
        for k in range(n + 1):
            back = self.cfg.nav_approach_len * (1.0 - k / n) if n else 0.0
            self.robot.base = np.array([goal[0] - back * heading[0], goal[1] - back * heading[1], goal[2]])
            self._update_held()
            self._check_state(None)
        self._prev_body_x = None
        self.robot.sync_targets()
        if str(getattr(ctx, "frame_id", "") or "").strip().lower() != "world" and self.base_path:
            p_b, q_b = T_to_pose(self._robot_prim_T(self.base_path))
            ctx.base_world_pos = p_b
            ctx.base_world_quat = q_b
        self._record(None)

    # ------------------------------------------------------------ segments
    def run_segment(
        self,
        *,
        task_entry: Mapping[str, Any],
        scene: str,
        runtime: Any,
        merged_queue: Sequence[Any],
        judge_rules: Sequence[Any] = (),
        judge_eval: Callable[..., list[dict[str, Any]]] | None = None,
        segment: Any = None,
    ) -> SegmentResult:
        from robot_action_composer.sim_backend.base import use_sim_backend  # noqa: PLC0415
        from robot_action_composer.task_runtime.registry import get_skill  # noqa: PLC0415
        from robot_action_composer.task_runtime.runner import (  # noqa: PLC0415
            _block_skip_reason,
            build_queue_runtime_context,
        )
        import robot_action_composer.task_runtime.skills  # noqa: F401,PLC0415  (registers skills)
        from robot_action_composer.task_runtime.types import (  # noqa: PLC0415
            BlockSpec,
            ParallelSpec,
            SkillPlan,
            block_spec_from_mapping,
        )

        task_key = str(task_entry.get("task_key") or "")
        seg = SegmentResult(task=task_key, scene=scene)
        self._seg = seg
        self._issue_keys = {}
        seg.start_state = self.world_state()
        log_buf = io.StringIO()
        with use_sim_backend(self.backend):
            with contextlib.redirect_stdout(log_buf):
                ctx = build_queue_runtime_context(
                    interface=self.iface,
                    robot_cfg=self.robot_cfg,
                    sim_time=FakeSimTime(),
                    runtime=runtime,
                    use_stamped=bool(task_entry.get("use_stamped", True)),
                    task_key=task_key,
                    scene=scene,
                    segment=segment,
                )
            specs = [b if isinstance(b, (BlockSpec, ParallelSpec)) else block_spec_from_mapping(b) for b in merged_queue]
            flat: list[BlockSpec] = []
            for sp in specs:
                if _block_skip_reason(ctx, sp) is not None:
                    continue
                if isinstance(sp, ParallelSpec):
                    flat.extend(s for s in sp.skills if _block_skip_reason(ctx, s) is None)
                else:
                    flat.append(sp)
            for spec in flat:
                self._block = str(spec.id or spec.skill)
                self._skill = spec.skill
                self._stage = ""
                pre = self.world.snapshot()
                params = dict(spec.params)
                try:
                    if spec.skill.startswith("nav."):
                        self._emulate_nav(spec.skill, params, ctx)
                    elif spec.skill == "joint.movej_to_config":
                        self._emulate_movej(params)
                    elif spec.skill == "robot.send_mode_command":
                        self._emulate_modes(params)
                    elif spec.skill == "robot.fsm_command":
                        self._emulate_fsm(params)
                    elif spec.skill == "dex_hand.set_pose":
                        self._emulate_dex_hand(params)
                    elif spec.skill.startswith(("robot.", "env.", "joint.")):
                        self._stage = "skipped"
                        self._issue("INFO", "SKILL_EMULATION_SKIPPED", f"{spec.skill} has no offline model; ignored")
                        self._record(None)
                    else:
                        with contextlib.redirect_stdout(log_buf):
                            result = get_skill(spec.skill)(ctx, params)
                        plan = result if isinstance(result, SkillPlan) else SkillPlan(stages=result[0], meta=result[1])
                        for _phase in range(16):
                            self._exec_stages(plan.stages, plan.meta, ctx)
                            if plan.replan is None:
                                break
                            with contextlib.redirect_stdout(log_buf):
                                nxt = plan.replan()
                            plan = nxt if isinstance(nxt, SkillPlan) else SkillPlan(nxt, plan.meta)
                except Exception as exc:  # noqa: BLE001
                    self._stage = self._stage or "skill"
                    self._issue("FAIL", "SKILL_ERROR", f"{type(exc).__name__}: {exc}")
                    self._record(None)
                if judge_eval is not None:
                    seg.judge.extend(judge_eval(self, spec, pre, judge_rules))
        seg.end_state = self.world_state()
        seg.log = log_buf.getvalue()
        self._seg = None
        return seg

    def world_state(self) -> dict[str, Any]:
        out: dict[str, Any] = {"bodies": [], "robot_base": [round(float(v), 4) for v in self.robot.base]}
        for body in self.world.bodies:
            p, q = T_to_pose(self.world.body_T(body))
            out["bodies"].append({"prim": body, "position": [round(v, 5) for v in p], "orientation": [round(v, 6) for v in q]})
        return out


def _com_inside(contact_xy: np.ndarray, com_xy: np.ndarray) -> tuple[bool, float]:
    """Is the CoM inside the convex hull of contact points; signed margin (m)."""
    if len(contact_xy) < 3:
        return False, float(np.min(np.linalg.norm(contact_xy - com_xy, axis=1))) if len(contact_xy) else 1.0
    try:
        from scipy.spatial import ConvexHull  # noqa: PLC0415

        hull = ConvexHull(contact_xy)
    except Exception:  # noqa: BLE001 - collinear contacts
        return False, float(np.min(np.linalg.norm(contact_xy - com_xy, axis=1)))
    # hull.equations: n·x + d <= 0 inside
    dist = hull.equations[:, :2] @ com_xy + hull.equations[:, 2]
    worst = float(dist.max())
    return worst <= 0.0, abs(worst)


__all__ = ["DryRun", "Issue", "PreflightConfig", "SegmentResult", "StageRecord"]
