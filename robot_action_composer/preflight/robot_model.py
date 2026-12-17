"""Whole-body kinematics + OCS2-like weighted IK for the offline preflight.

The model mirrors the live ``ocs2_wbc_controller`` problem closely enough to predict
reachability, not trajectories:

* state = optional wheeled base (x, y, yaw) + every non-head joint in the planning URDF;
* each IK call is a *minimal weighted change* from the previous state, with weights
  taken from the task file ``inputCost`` (base vs. waist vs. arm), so redundant
  resolution (e.g. how far an unlocked base drives) follows the same preference
  as the MPC;
* hard joint limits from the URDF, ``joint67Coupling`` octagon and ``bodyRelative``
  as stiff penalties (they are soft barriers in OCS2 but nearly never violated).

Environment collision is *not* part of the IK (OCS2 does not know the scene); the
preflight checks it afterwards, which is exactly how the real failures happen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np

from robot_action_composer.preflight.info_file import info_diag, info_get, info_list, load_info_file


def _rotz(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def log3(R: np.ndarray) -> np.ndarray:
    cos_t = max(-1.0, min(1.0, (np.trace(R) - 1.0) * 0.5))
    theta = math.acos(cos_t)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if theta < 1e-9:
        return 0.5 * w
    if math.pi - theta < 1e-6:
        # near pi: pick axis from the diagonal
        diag = np.clip((np.diag(R) + 1.0) * 0.5, 0.0, None)
        axis = np.sqrt(diag)
        idx = int(np.argmax(axis))
        if axis[idx] > 1e-9:
            for j in range(3):
                if j != idx:
                    axis[j] = math.copysign(axis[j], R[idx, j] + R[j, idx])
        return axis / max(np.linalg.norm(axis), 1e-12) * theta
    return w * (theta / (2.0 * math.sin(theta)))


@dataclass
class OcsModelSettings:
    """Parsed subset of the OCS2 task file."""

    mobile_base: bool = True
    base_frame: str = "base_footprint"
    ee_frames: dict[str, str] = field(default_factory=lambda: {"left": "left_tcp", "right": "right_tcp"})
    body_frame: str = ""
    head_frame: str = ""
    base_weights: tuple[float, float] = (0.08, 0.08)
    joint_weights: dict[int, float] = field(default_factory=dict)
    body_relative_bounds: tuple[float, float] | None = (0.0, 0.25)
    j67: dict[str, Any] | None = None
    home_joint_reference_default: bool = False
    self_collision_pairs: list[tuple[str, str]] = field(default_factory=list)
    source: str = "defaults"

    @classmethod
    def from_info(cls, path: str | Path | None) -> "OcsModelSettings":
        out = cls()
        if path is None:
            return out
        data = load_info_file(path)
        out.source = str(path)
        mtype = info_get(data, "model_information.manipulatorModelType", 1.0)
        out.mobile_base = int(float(mtype)) == 1
        out.base_frame = str(info_get(data, "model_information.baseFrame", out.base_frame))
        out.ee_frames = {
            "left": str(info_get(data, "model_information.eeFrame", "left_tcp")),
            "right": str(info_get(data, "model_information.eeFrame1", "right_tcp")),
        }
        out.body_frame = str(info_get(data, "model_information.bodyFrame", "") or "")
        out.head_frame = str(info_get(data, "model_information.headFrame", "") or "")
        base_r = info_get(data, "inputCost.R.base.wheelBasedMobileManipulator", {}) or {}
        base_scale = float(base_r.get("scaling", 1.0)) if isinstance(base_r, dict) else 1.0
        bd = info_diag(base_r)
        if bd:
            out.base_weights = (base_scale * bd.get(0, 1.0), base_scale * bd.get(1, 1.0))
        arm_r = info_get(data, "inputCost.R.arm", {}) or {}
        arm_scale = float(arm_r.get("scaling", 1.0)) if isinstance(arm_r, dict) else 1.0
        out.joint_weights = {i: arm_scale * v for i, v in info_diag(arm_r).items()}
        if bool(info_get(data, "bodyRelative.activate", False)):
            lo = info_get(data, "bodyRelative.xLowerBound")
            hi = info_get(data, "bodyRelative.xUpperBound")
            out.body_relative_bounds = (float(lo), float(hi)) if lo is not None and hi is not None else (0.0, 0.0)
        else:
            out.body_relative_bounds = None
        if bool(info_get(data, "joint67Coupling.activate", False)):
            j = info_get(data, "joint67Coupling", {})
            out.j67 = {
                "j6_limit_deg": float(j.get("j6LimitDeg", 58.0)),
                "j7_limit_deg": float(j.get("j7LimitDeg", 78.0)),
                "diag_limit_deg": float(j.get("diagonalLimitDeg", 110.5)),
                "slope": float(j.get("slope", 1.025)),
                "margin_deg": float(j.get("safetyMarginDeg", 1.0)),
                "left": (int(info_get(j, "left.j6Index", -1)), int(info_get(j, "left.j7Index", -1))),
                "right": (int(info_get(j, "right.j6Index", -1)), int(info_get(j, "right.j7Index", -1))),
            }
        out.home_joint_reference_default = bool(info_get(data, "homeJointReference.activate", False)) and bool(
            info_get(data, "homeJointReference.activateDefault", False)
        )
        pairs = []
        for raw in info_list(info_get(data, "selfCollision.collisionLinkPairs", {})):
            parts = [p.strip() for p in str(raw).split(",") if p.strip()]
            if len(parts) == 2:
                pairs.append((parts[0], parts[1]))
        out.self_collision_pairs = pairs
        return out


@dataclass
class IkResult:
    q: np.ndarray
    base: np.ndarray  # (x, y, yaw)
    pos_err: dict[str, float]
    ori_err_deg: dict[str, float]
    j67_margin_deg: dict[str, float]
    joint_margin_deg: float
    tight_joints: list[str]
    body_x: float | None
    body_tilt_deg: float | None
    base_shift: float
    base_yaw_shift_deg: float
    iterations: int

    @property
    def max_pos_err(self) -> float:
        return max(self.pos_err.values()) if self.pos_err else 0.0

    @property
    def max_ori_err_deg(self) -> float:
        return max(self.ori_err_deg.values()) if self.ori_err_deg else 0.0

    @property
    def min_j67_margin_deg(self) -> float:
        return min(self.j67_margin_deg.values()) if self.j67_margin_deg else 999.0


class WholeBodyModel:
    """Pinocchio model of the planning URDF plus the OCS2 settings."""

    def __init__(self, urdf_path: str | Path, settings: OcsModelSettings) -> None:
        import pinocchio as pin  # noqa: PLC0415

        self.pin = pin
        self.settings = settings
        self.model = pin.buildModelFromUrdf(str(urdf_path))
        self.data = self.model.createData()
        m = self.model
        if m.nq != m.nv:
            raise ValueError("planning URDF must contain only 1-DoF joints (nq == nv)")
        self.joint_names = [m.names[i] for i in range(1, m.njoints)]
        self.nq = m.nq
        self.lower = np.array(m.lowerPositionLimit, dtype=float)
        self.upper = np.array(m.upperPositionLimit, dtype=float)
        self.frame_ids: dict[str, int] = {}
        for side, name in settings.ee_frames.items():
            self.frame_ids[side] = self._frame(name)
        self.body_fid = self._frame(settings.body_frame) if settings.body_frame else -1
        self.head_idx = [i for i, n in enumerate(self.joint_names) if n.startswith("head")]
        self.body_idx = [i for i, n in enumerate(self.joint_names) if n.startswith(("body", "waist", "torso"))]
        self.arm_idx = {
            side: [i for i, n in enumerate(self.joint_names) if n.startswith(f"{side}_")] for side in ("left", "right")
        }
        w = settings.joint_weights
        self.joint_w = np.array([w.get(i, 1e-3) for i in range(self.nq)], dtype=float)
        # segment chains for capsule collision: joint origins from base to each EE frame
        self.chains = {side: self._chain_joints(self.frame_ids[side]) for side in ("left", "right")}

    def _frame(self, name: str) -> int:
        fid = self.model.getFrameId(name)
        if fid >= self.model.nframes:
            raise KeyError(f"frame {name!r} not in planning URDF")
        return int(fid)

    def has_frame(self, name: str) -> bool:
        return self.model.getFrameId(name) < self.model.nframes

    def _chain_joints(self, fid: int) -> list[int]:
        jid = int(self.model.frames[fid].parentJoint)
        chain: list[int] = []
        while jid > 0:
            chain.append(jid)
            jid = int(self.model.parents[jid])
        return list(reversed(chain))

    # ------------------------------------------------------------------ FK
    def fk(self, q: np.ndarray) -> None:
        self.pin.forwardKinematics(self.model, self.data, q)
        self.pin.updateFramePlacements(self.model, self.data)

    def frame_pose_base(self, q: np.ndarray, name_or_id: str | int) -> tuple[np.ndarray, np.ndarray]:
        self.fk(q)
        fid = name_or_id if isinstance(name_or_id, int) else self._frame(name_or_id)
        M = self.data.oMf[fid]
        return np.array(M.translation), np.array(M.rotation)

    @staticmethod
    def base_to_world(base: np.ndarray, p: np.ndarray, R: np.ndarray | None = None):
        Rz = _rotz(float(base[2]))
        pw = Rz @ p + np.array([base[0], base[1], 0.0])
        return (pw, Rz @ R) if R is not None else pw

    def ee_pose_world(self, q: np.ndarray, base: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray]:
        p, R = self.frame_pose_base(q, self.frame_ids[side])
        return self.base_to_world(base, p, R)

    def frame_pose_world(self, q: np.ndarray, base: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
        p, R = self.frame_pose_base(q, name)
        return self.base_to_world(base, p, R)

    def capsule_segments_world(self, q: np.ndarray, base: np.ndarray) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
        """Line segments between consecutive joint origins (+ EE frame) per chain."""
        self.fk(q)
        out: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        body_set = set()
        for side, chain in self.chains.items():
            pts = [np.array(self.data.oMi[j].translation) for j in chain]
            pts.append(np.array(self.data.oMf[self.frame_ids[side]].translation))
            names = [self.model.names[j] for j in chain] + ["ee"]
            body_pts: list[np.ndarray] = []
            arm_pts: list[np.ndarray] = []
            for n, p in zip(names, pts):
                if n.startswith(side) or n == "ee":
                    arm_pts.append(p)
                else:
                    body_pts.append(p)
            if body_pts:
                arm_pts.insert(0, body_pts[-1])
            out[side] = self._segments(arm_pts, base)
            key = tuple(round(float(x), 6) for p in body_pts for x in p)
            if key not in body_set:
                body_set.add(key)
                out.setdefault("body", self._segments(body_pts, base))
        return out

    def _segments(self, pts: list[np.ndarray], base: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        segs = []
        world = [self.base_to_world(base, p) for p in pts]
        for a, b in zip(world[:-1], world[1:]):
            if np.linalg.norm(b - a) > 1e-4:
                segs.append((a, b))
        return segs

    # ------------------------------------------------------------- margins
    def j67_margins(self, q: np.ndarray) -> dict[str, float]:
        cfg = self.settings.j67
        if not cfg:
            return {}
        out = {}
        for side in ("left", "right"):
            i6, i7 = cfg[side]
            if i6 < 0 or i7 < 0 or i6 >= self.nq or i7 >= self.nq:
                continue
            a6, a7 = abs(math.degrees(q[i6])), abs(math.degrees(q[i7]))
            out[side] = min(
                cfg["j6_limit_deg"] - a6,
                cfg["j7_limit_deg"] - a7,
                cfg["diag_limit_deg"] - (cfg["slope"] * a6 + a7),
            )
        return out

    def joint_margins(self, q: np.ndarray, *, warn_deg: float = 3.0) -> tuple[float, list[str]]:
        mins = np.minimum(q - self.lower, self.upper - q)
        idx = [i for i in range(self.nq) if i not in self.head_idx]
        tight = [
            f"{self.joint_names[i]}={math.degrees(q[i]):+.1f}deg(m={math.degrees(mins[i]):.1f})"
            for i in idx
            if math.degrees(mins[i]) < warn_deg
        ]
        return (math.degrees(float(np.min(mins[idx]))) if idx else 999.0), tight

    def body_state(self, q: np.ndarray) -> tuple[float | None, float | None]:
        if self.body_fid < 0:
            return None, None
        p, R = self.frame_pose_base(q, self.body_fid)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))
        return float(p[0]), tilt

    # ------------------------------------------------------------------ IK
    def solve(
        self,
        targets: dict[str, tuple[np.ndarray, np.ndarray]],
        q0: np.ndarray,
        base0: np.ndarray,
        *,
        base_free: bool,
        body_mode: str = "relative",
        max_iter: int = 120,
        locked_joints: set[int] | None = None,
    ) -> IkResult:
        pin = self.pin
        m, d = self.model, self.data
        s = self.settings
        nq = self.nq
        n_base = 3 if base_free and s.mobile_base else 0
        free = [i for i in range(nq) if i not in self.head_idx and i not in (locked_joints or set())]
        if body_mode == "locked":
            free = [i for i in free if i not in self.body_idx]
        nx = n_base + len(free)
        q = q0.astype(float).copy()
        base = base0.astype(float).copy()
        x_lo = np.full(nx, -np.inf)
        x_hi = np.full(nx, np.inf)
        for k, i in enumerate(free):
            lo, hi = self.lower[i], self.upper[i]
            x_lo[n_base + k] = lo
            x_hi[n_base + k] = hi
        j67 = s.j67
        if j67:
            for side in ("left", "right"):
                for idx_j, lim in zip(j67[side], (j67["j6_limit_deg"], j67["j7_limit_deg"])):
                    if idx_j in free:
                        k = n_base + free.index(idx_j)
                        lim_r = math.radians(lim - j67["margin_deg"])
                        x_lo[k] = max(x_lo[k], -lim_r)
                        x_hi[k] = min(x_hi[k], lim_r)
        # weights
        w_pos, w_ori = 1000.0, 200.0
        reg = np.zeros(nx)
        if n_base:
            fwd, yaw_w = s.base_weights
            reg[0] = reg[1] = math.sqrt(fwd)  # rotated into base frame below
            reg[2] = math.sqrt(yaw_w)
        for k, i in enumerate(free):
            reg[n_base + k] = math.sqrt(self.joint_w[i])
        lateral_w = math.sqrt(s.base_weights[0]) * 30.0  # non-holonomic: lateral drift is expensive
        x_ref = np.concatenate([base[:n_base], q[free]]) if n_base else q[free].copy()
        lam = 1e-3
        yaw0 = float(base0[2])

        def pack(qv: np.ndarray, bv: np.ndarray) -> np.ndarray:
            return np.concatenate([bv[:n_base], qv[free]]) if n_base else qv[free].copy()

        def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            qv = q.copy()
            bv = base.copy()
            if n_base:
                bv[:3] = x[:3]
            qv[free] = x[n_base:]
            return qv, bv

        def residual(x: np.ndarray, with_jac: bool):
            qv, bv = unpack(x)
            pin.computeJointJacobians(m, d, qv)
            pin.updateFramePlacements(m, d)
            Rz = _rotz(float(bv[2]))
            rows_r: list[np.ndarray] = []
            rows_j: list[np.ndarray] = []
            for side, (p_des, R_des) in targets.items():
                fid = self.frame_ids[side]
                M = d.oMf[fid]
                p_b = np.array(M.translation)
                p_w = Rz @ p_b + np.array([bv[0], bv[1], 0.0])
                R_w = Rz @ np.array(M.rotation)
                e_p = p_w - p_des
                e_o = log3(R_w @ R_des.T)
                rows_r.append(np.concatenate([w_pos * e_p, w_ori * e_o]))
                if with_jac:
                    J6 = np.array(pin.getFrameJacobian(m, d, fid, pin.LOCAL_WORLD_ALIGNED))
                    J = np.zeros((6, nx))
                    J[:3, n_base:] = w_pos * (Rz @ J6[:3, free])
                    J[3:, n_base:] = w_ori * (Rz @ J6[3:, free])
                    if n_base:
                        J[0, 0] = w_pos
                        J[1, 1] = w_pos
                        J[:3, 2] = w_pos * np.cross(np.array([0.0, 0.0, 1.0]), p_w - np.array([bv[0], bv[1], 0.0]))
                        J[5, 2] = w_ori
                    rows_j.append(J)
            # bodyRelative
            if body_mode == "relative" and self.body_fid >= 0 and s.body_relative_bounds is not None:
                Mb = d.oMf[self.body_fid]
                Rb = np.array(Mb.rotation)
                z = Rb[:, 2]
                pb = np.array(Mb.translation)
                lo, hi = s.body_relative_bounds
                viol = max(0.0, lo - pb[0]) + max(0.0, pb[0] - hi)
                wb = 300.0
                rows_r.append(np.array([wb * z[0], wb * z[1], wb * viol]))
                if with_jac:
                    Jb = np.array(pin.getFrameJacobian(m, d, self.body_fid, pin.LOCAL_WORLD_ALIGNED))
                    dz = -_skew(z) @ Jb[3:, :]
                    J = np.zeros((3, nx))
                    J[0, n_base:] = wb * dz[0, free]
                    J[1, n_base:] = wb * dz[1, free]
                    if pb[0] < lo:
                        J[2, n_base:] = -wb * Jb[0, free]
                    elif pb[0] > hi:
                        J[2, n_base:] = wb * Jb[0, free]
                    rows_j.append(J)
            # joint67 octagon diagonal
            if j67:
                for side in ("left", "right"):
                    i6, i7 = j67[side]
                    if i6 not in free or i7 not in free:
                        continue
                    a6, a7 = math.degrees(qv[i6]), math.degrees(qv[i7])
                    g = j67["slope"] * abs(a6) + abs(a7) - (j67["diag_limit_deg"] - j67["margin_deg"])
                    wj = 20.0
                    rows_r.append(np.array([wj * max(0.0, g)]))
                    if with_jac:
                        J = np.zeros((1, nx))
                        if g > 0:
                            J[0, n_base + free.index(i6)] = wj * j67["slope"] * math.copysign(1.0, a6) * 180.0 / math.pi
                            J[0, n_base + free.index(i7)] = wj * math.copysign(1.0, a7) * 180.0 / math.pi
                        rows_j.append(J)
            # minimal weighted change (base displacement expressed in the start heading)
            dx = x - x_ref
            r_reg = reg * dx
            J_reg = np.diag(reg)
            if n_base:
                c, sn = math.cos(yaw0), math.sin(yaw0)
                fwd = c * dx[0] + sn * dx[1]
                lat = -sn * dx[0] + c * dx[1]
                r_reg[0] = reg[0] * fwd
                r_reg[1] = lateral_w * lat
                J_reg[0, 0], J_reg[0, 1] = reg[0] * c, reg[0] * sn
                J_reg[1, 0], J_reg[1, 1] = -lateral_w * sn, lateral_w * c
            rows_r.append(r_reg)
            rows_j.append(J_reg)
            r = np.concatenate(rows_r)
            return (r, np.vstack(rows_j)) if with_jac else (r, None)

        x = pack(q, base)
        r, J = residual(x, True)
        cost = float(r @ r)
        it = 0
        for it in range(1, max_iter + 1):
            H = J.T @ J
            g = J.T @ r
            step = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), g)
            x_new = np.clip(x + step, x_lo, x_hi)
            r_new, _ = residual(x_new, False)
            c_new = float(r_new @ r_new)
            if c_new < cost:
                improvement = cost - c_new
                x = x_new
                r, J = residual(x, True)
                cost = c_new
                lam = max(lam * 0.3, 1e-7)
                if improvement < 1e-10 * max(1.0, cost) and np.linalg.norm(step) < 1e-7:
                    break
            else:
                lam = min(lam * 10.0, 1e8)
                if lam >= 1e8:
                    break
        q_sol, base_sol = unpack(x)
        self.fk(q_sol)
        pos_err: dict[str, float] = {}
        ori_err: dict[str, float] = {}
        for side, (p_des, R_des) in targets.items():
            p_w, R_w = self.base_to_world(base_sol, np.array(self.data.oMf[self.frame_ids[side]].translation),
                                          np.array(self.data.oMf[self.frame_ids[side]].rotation))
            pos_err[side] = float(np.linalg.norm(p_w - p_des))
            ori_err[side] = math.degrees(float(np.linalg.norm(log3(R_w @ R_des.T))))
        jm, tight = self.joint_margins(q_sol)
        bx, tilt = self.body_state(q_sol)
        c, sn = math.cos(yaw0), math.sin(yaw0)
        dxy = base_sol[:2] - base0[:2]
        return IkResult(
            q=q_sol,
            base=base_sol,
            pos_err=pos_err,
            ori_err_deg=ori_err,
            j67_margin_deg=self.j67_margins(q_sol),
            joint_margin_deg=jm,
            tight_joints=tight,
            body_x=bx,
            body_tilt_deg=tilt,
            base_shift=float(c * dxy[0] + sn * dxy[1]),
            base_yaw_shift_deg=math.degrees(float(base_sol[2] - base0[2])),
            iterations=it,
        )


__all__ = ["IkResult", "OcsModelSettings", "WholeBodyModel", "log3"]
