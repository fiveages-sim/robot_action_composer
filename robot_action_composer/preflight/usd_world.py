"""Offline USD world: static obstacles, movable objects and a pxr-backed SimBackend.

The preflight never talks to a simulator. Object / grasp / tip poses that the skills
normally query through ROS services are answered here from the env USD, with movable
rigid bodies overridden by the dry-run (attach / carry / drop), and robot prims
answered by the virtual robot (planning URDF FK).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np

Vec3 = tuple[float, float, float]
QuatXyzw = tuple[float, float, float, float]


def gf_to_np(m: Any) -> np.ndarray:
    """USD row-vector ``Gf.Matrix4d`` → column-vector 4x4 numpy transform."""
    return np.array(m, dtype=float).T


def orthonormal(T: np.ndarray) -> np.ndarray:
    """Strip scale/shear from a 4x4 (keeps translation)."""
    out = np.eye(4)
    U, _s, Vt = np.linalg.svd(T[:3, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    out[:3, :3] = R
    out[:3, 3] = T[:3, 3]
    return out


def mat_to_quat_xyzw(R: np.ndarray) -> QuatXyzw:
    from scipy.spatial.transform import Rotation  # noqa: PLC0415

    q = Rotation.from_matrix(R).as_quat()
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def quat_xyzw_to_mat(q: Sequence[float]) -> np.ndarray:
    from scipy.spatial.transform import Rotation  # noqa: PLC0415

    return Rotation.from_quat([float(q[0]), float(q[1]), float(q[2]), float(q[3])]).as_matrix()


def pose_to_T(pos: Sequence[float], quat_xyzw: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_xyzw_to_mat(quat_xyzw)
    T[:3, 3] = [float(pos[0]), float(pos[1]), float(pos[2])]
    return T


def T_to_pose(T: np.ndarray) -> tuple[Vec3, QuatXyzw]:
    R = orthonormal(T)[:3, :3]
    return (float(T[0, 3]), float(T[1, 3]), float(T[2, 3])), mat_to_quat_xyzw(R)


@dataclass
class Obb:
    """Oriented box obstacle: world center, rotation (columns = box axes), half extents."""

    name: str
    center: np.ndarray
    R: np.ndarray
    half: np.ndarray
    kind: str = "cube"

    def signed_distance(self, pts: np.ndarray) -> np.ndarray:
        local = (pts - self.center) @ self.R
        q = np.abs(local) - self.half
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(np.max(q, axis=1), 0.0)
        return outside + inside

    @property
    def top_z(self) -> float:
        corners = self.corners()
        return float(corners[:, 2].max())

    def corners(self) -> np.ndarray:
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
        return self.center + (signs * self.half) @ self.R.T

    def contains_xy(self, pts: np.ndarray, margin: float = 0.0) -> np.ndarray:
        local = (pts - self.center) @ self.R
        z_ax = int(np.argmax(np.abs(self.R[2, :])))
        horiz = [a for a in (0, 1, 2) if a != z_ax]
        return np.all(np.abs(local[:, horiz]) <= self.half[horiz] + margin, axis=1)


class MeshSurfaceObstacle:
    """Hollow/concave mesh collider (e.g. ``convexDecomposition`` hopper/chute).

    Represented by surface samples + a KDTree instead of a single solid OBB so
    reaching over or into a hollow bin does not trigger false penetrations.
    """

    def __init__(self, name: str, points_world: np.ndarray, *, thickness: float = 0.005, kind: str = "mesh_surface") -> None:
        from scipy.spatial import cKDTree  # noqa: PLC0415

        self.name = name
        self.points = np.asarray(points_world, dtype=float)
        self.thickness = float(thickness)
        self.kind = kind
        self._tree = cKDTree(self.points)
        self._xy_tree = cKDTree(self.points[:, :2])
        self._z = self.points[:, 2]

    def signed_distance(self, pts: np.ndarray) -> np.ndarray:
        d, _ = self._tree.query(pts, k=1)
        return np.asarray(d, dtype=float) - self.thickness

    def support_z_under(self, pts: np.ndarray, *, z_tol: float = 0.01, xy_radius: float = 0.03) -> np.ndarray:
        out = np.full(len(pts), -math.inf, dtype=float)
        neighbors = self._xy_tree.query_ball_point(pts[:, :2], r=xy_radius)
        for i, idx in enumerate(neighbors):
            if not idx:
                continue
            zs = self._z[idx]
            below = zs[zs <= float(pts[i, 2]) + z_tol]
            if len(below):
                out[i] = float(below.max())
        return out


@dataclass
class MovableObject:
    path: str
    T0: np.ndarray
    points_local: np.ndarray  # surface samples in body frame (8mm voxel)
    points_coarse_local: np.ndarray  # coarser samples for fast visual KDTree queries (25mm voxel)
    mass_center_local: np.ndarray


@dataclass
class GripperModel:
    """Parallel gripper envelope in the ee_tip (pad) frame, open/closed."""

    tip_from_parent: np.ndarray  # T_parent_tip (tcp -> pad)
    finger_x_half: float
    finger_z: tuple[float, float]
    gap_axis: int
    open_half_gap: float
    finger_thickness: float
    body_box: tuple[np.ndarray, np.ndarray]  # palm box min/max in tip frame
    approach_axis: int = 2

    def _width_axis(self) -> int:
        return next(a for a in (0, 1, 2) if a != self.gap_axis and a != self.approach_axis)

    def finger_boxes(self, open_frac: float) -> list[tuple[np.ndarray, np.ndarray]]:
        half_gap = max(0.0, min(1.0, open_frac)) * self.open_half_gap
        w_ax = self._width_axis()
        boxes = []
        for sign in (1.0, -1.0):
            lo = np.zeros(3, dtype=float)
            hi = np.zeros(3, dtype=float)
            lo[w_ax], hi[w_ax] = -self.finger_x_half, self.finger_x_half
            lo[self.approach_axis], hi[self.approach_axis] = self.finger_z[0], self.finger_z[1]
            inner, outer = half_gap, half_gap + self.finger_thickness
            a, b = (inner, outer) if sign > 0 else (-outer, -inner)
            lo[self.gap_axis], hi[self.gap_axis] = a, b
            boxes.append((lo, hi))
        return boxes

    def gap_box(self, open_frac: float) -> tuple[np.ndarray, np.ndarray]:
        half_gap = max(0.0, min(1.0, open_frac)) * self.open_half_gap
        w_ax = self._width_axis()
        lo = np.zeros(3, dtype=float)
        hi = np.zeros(3, dtype=float)
        lo[w_ax], hi[w_ax] = -self.finger_x_half, self.finger_x_half
        lo[self.approach_axis], hi[self.approach_axis] = self.finger_z[0], self.finger_z[1]
        lo[self.gap_axis], hi[self.gap_axis] = -half_gap, half_gap
        return lo, hi


def box_penetration(pts_local: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Signed distance of points to an axis-aligned box (negative inside)."""
    c = 0.5 * (lo + hi)
    h = 0.5 * (hi - lo)
    q = np.abs(pts_local - c) - h
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.minimum(np.max(q, axis=1), 0.0)
    return outside + inside


def _mesh_triangles(mesh: Any) -> tuple[np.ndarray, np.ndarray] | None:
    pts = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    idx = mesh.GetFaceVertexIndicesAttr().Get()
    if not pts or not counts or not idx:
        return None
    P = np.asarray(pts, dtype=float)
    counts_a = np.asarray(counts, dtype=int)
    idx_a = np.asarray(idx, dtype=int)
    tris: list[np.ndarray] = []
    start = 0
    # fan triangulation, vectorised per polygon size
    starts = np.concatenate([[0], np.cumsum(counts_a)[:-1]])
    for n in np.unique(counts_a):
        if n < 3:
            continue
        sel = starts[counts_a == n]
        for k in range(1, n - 1):
            tris.append(np.stack([idx_a[sel], idx_a[sel + k], idx_a[sel + k + 1]], axis=1))
    del start
    if not tris:
        return None
    return P, np.concatenate(tris, axis=0)


def sample_surface(P: np.ndarray, tris: np.ndarray, spacing: float, max_points: int, rng: np.random.Generator) -> np.ndarray:
    a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    total = float(area.sum())
    if total <= 1e-12:
        return P.copy()
    n_total = int(min(max_points, max(len(P), total / (spacing * spacing))))
    counts = rng.multinomial(n_total, area / total)
    sel = np.repeat(np.arange(len(tris)), counts)
    u = rng.random(len(sel))
    v = rng.random(len(sel))
    flip = u + v > 1.0
    u[flip], v[flip] = 1.0 - u[flip], 1.0 - v[flip]
    samples = a[sel] + u[:, None] * (b[sel] - a[sel]) + v[:, None] * (c[sel] - a[sel])
    return np.vstack([samples, P])


def voxel_downsample(pts: np.ndarray, voxel: float) -> np.ndarray:
    if len(pts) == 0:
        return pts
    keys = np.floor(pts / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[np.sort(idx)]


class UsdWorld:
    """Static + movable geometry of an env USD stage."""

    def __init__(
        self,
        env_usd: str | Path,
        *,
        robot_root: str,
        ee_tip: Mapping[str, Any] | None = None,
        base_prim: str = "",
        chassis_prim: str = "",
        gripper_cfg: Mapping[str, Any] | None = None,
        visual_obstacles: bool = True,
        visual_spacing: float = 0.02,
        rng_seed: int = 0,
    ) -> None:
        from pxr import Usd, UsdGeom, UsdPhysics  # noqa: PLC0415

        self._Usd, self._UsdGeom, self._UsdPhysics = Usd, UsdGeom, UsdPhysics
        self.env_usd = str(env_usd)
        self.stage = Usd.Stage.Open(self.env_usd)
        if self.stage is None:
            raise FileNotFoundError(f"cannot open USD stage: {env_usd}")
        self.xc = UsdGeom.XformCache()
        self.robot_root = robot_root.rstrip("/")
        self.base_prim = base_prim
        self._rng = np.random.default_rng(rng_seed)
        self.overrides: dict[str, np.ndarray] = {}
        self.robot_pose_fn: Callable[[str], np.ndarray | None] | None = None
        self.bodies: dict[str, MovableObject] = {}
        self.obstacles: list[Obb] = []
        self.visual_points: np.ndarray = np.zeros((0, 3))
        self.visual_owner: list[str] = []
        self._visual_owner_idx: np.ndarray = np.zeros(0, dtype=int)
        self._visual_tree: Any = None
        self.notes: list[str] = []
        self._scan_bodies()
        self._scan_obstacles()
        if visual_obstacles:
            self._scan_visual(spacing=visual_spacing)
        self.ee_tip = dict(ee_tip or {})
        self.grippers: dict[str, GripperModel] = {}
        for side, pair in self.ee_tip.items():
            try:
                self.grippers[side] = self._gripper_model(pair, gripper_cfg or {})
            except Exception as exc:  # noqa: BLE001
                self.notes.append(f"gripper model for {side} unavailable: {exc}")
        self.chassis_box = self._chassis_box(chassis_prim)

    # ----------------------------------------------------------- helpers
    def T0(self, path: str) -> np.ndarray:
        prim = self.stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            raise KeyError(f"prim not found: {path}")
        return gf_to_np(self.xc.GetLocalToWorldTransform(prim))

    def _under(self, path: str, root: str) -> bool:
        return path == root or path.startswith(root + "/")

    def _is_robot(self, path: str) -> bool:
        return bool(self.robot_root) and self._under(path, self.robot_root)

    def body_of(self, path: str) -> str | None:
        best = None
        for b in self.bodies:
            if self._under(path, b) and (best is None or len(b) > len(best)):
                best = b
        return best

    def _scan_bodies(self) -> None:
        UsdPhysics, UsdGeom = self._UsdPhysics, self._UsdGeom
        for prim in self.stage.Traverse():
            path = str(prim.GetPath())
            if self._is_robot(path) or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            rb = UsdPhysics.RigidBodyAPI(prim)
            if rb.GetRigidBodyEnabledAttr().Get() is False or rb.GetKinematicEnabledAttr().Get() is True:
                continue
            if any(self._under(path, b) for b in self.bodies):
                continue
            T0 = orthonormal(self.T0(path))
            Tinv = np.linalg.inv(T0)
            clouds: list[np.ndarray] = []
            for sub in self._Usd.PrimRange(prim):
                if not sub.IsA(UsdGeom.Mesh):
                    continue
                tri = _mesh_triangles(UsdGeom.Mesh(sub))
                if tri is None:
                    continue
                P, tris = tri
                Tm = gf_to_np(self.xc.GetLocalToWorldTransform(sub))
                Pw = (Tm[:3, :3] @ P.T).T + Tm[:3, 3]
                s = sample_surface(Pw, tris, 0.008, 60000, self._rng)
                clouds.append((Tinv[:3, :3] @ s.T).T + Tinv[:3, 3])
            if not clouds:
                continue
            pts = voxel_downsample(np.vstack(clouds), 0.008)
            pts_coarse = voxel_downsample(pts, 0.025)
            self.bodies[path] = MovableObject(
                path=path,
                T0=T0,
                points_local=pts,
                points_coarse_local=pts_coarse,
                mass_center_local=pts.mean(axis=0),
            )

    def _scan_obstacles(self) -> None:
        UsdPhysics, UsdGeom = self._UsdPhysics, self._UsdGeom
        for prim in self.stage.Traverse():
            path = str(prim.GetPath())
            if self._is_robot(path) or self.body_of(path) is not None:
                continue
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                continue
            if prim.IsA(UsdGeom.Plane) or "groundplane" in path.lower():
                continue
            if prim.IsA(UsdGeom.Cube):
                T = gf_to_np(self.xc.GetLocalToWorldTransform(prim))
                size = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0)
                scale = np.linalg.norm(T[:3, :3], axis=0)
                Tn = orthonormal(T)
                self.obstacles.append(Obb(path, Tn[:3, 3].copy(), Tn[:3, :3].copy(), 0.5 * size * scale, "cube"))
                continue
            T = gf_to_np(self.xc.GetLocalToWorldTransform(prim))
            if prim.IsA(UsdGeom.Mesh) and UsdGeom.Mesh(prim).GetPointsAttr().Get():
                approx = str(prim.GetAttribute("physics:approximation").Get() or "").strip()
                if approx in ("convexDecomposition", "none", "meshSimplification"):
                    tri = _mesh_triangles(UsdGeom.Mesh(prim))
                    if tri is not None:
                        P_m, tris_m = tri
                        Pw = (T[:3, :3] @ P_m.T).T + T[:3, 3]
                        samp = voxel_downsample(sample_surface(Pw, tris_m, 0.015, 12000, self._rng), 0.015)
                        if len(samp) > 0:
                            self.obstacles.append(MeshSurfaceObstacle(path, samp, kind="mesh_surface"))
                            continue
                P = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
                lo, hi = P.min(axis=0), P.max(axis=0)
                scale = np.linalg.norm(T[:3, :3], axis=0)
                Tn = orthonormal(T)
                center = T[:3, :3] @ (0.5 * (lo + hi)) + T[:3, 3]
                self.obstacles.append(Obb(path, center, Tn[:3, :3].copy(), 0.5 * (hi - lo) * scale, "mesh_obb"))
                continue
            bound = UsdGeom.BBoxCache(self._Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(prim)
            rng = bound.ComputeAlignedRange()
            if rng.IsEmpty():
                continue
            lo, hi = np.array(rng.GetMin(), float), np.array(rng.GetMax(), float)
            self.obstacles.append(Obb(path, 0.5 * (lo + hi), np.eye(3), 0.5 * (hi - lo), "aabb"))
            self.notes.append(f"collider {path} ({prim.GetTypeName()}) approximated by its world AABB")

    def _scan_visual(self, *, spacing: float) -> None:
        UsdGeom = self._UsdGeom
        collider_roots = {o.name.rsplit("/", 1)[0] for o in self.obstacles}
        clouds: list[np.ndarray] = []
        owners: list[str] = []
        for prim in self.stage.Traverse():
            path = str(prim.GetPath())
            if self._is_robot(path) or self.body_of(path) is not None or not prim.IsA(UsdGeom.Mesh):
                continue
            if "ground" in path.lower() or "floor" in path.lower():
                continue
            img = UsdGeom.Imageable(prim)
            if img.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            if img.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
                continue
            tri = _mesh_triangles(UsdGeom.Mesh(prim))
            if tri is None:
                continue
            P, tris = tri
            Tm = gf_to_np(self.xc.GetLocalToWorldTransform(prim))
            Pw = (Tm[:3, :3] @ P.T).T + Tm[:3, 3]
            if Pw[:, 2].max() < 0.03:
                continue
            s = sample_surface(Pw, tris, spacing, 400000, self._rng)
            s = s[s[:, 2] > 0.02]
            if len(s) == 0:
                continue
            s = voxel_downsample(s, spacing)
            clouds.append(s)
            owners.append(path)
        del collider_roots
        if clouds:
            from scipy.spatial import cKDTree  # noqa: PLC0415

            self.visual_points = np.vstack(clouds)
            self.visual_owner = owners
            self._visual_owner_idx = np.concatenate([np.full(len(c), i) for i, c in enumerate(clouds)])
            self._visual_tree = cKDTree(self.visual_points)

    def _gripper_model(self, pair: Any, cfg: Mapping[str, Any]) -> GripperModel:
        UsdGeom = self._UsdGeom
        parent = str(getattr(pair, "parent_prim", "") or "")
        tip = str(getattr(pair, "tip_prim", "") or "")
        T_parent = orthonormal(self.T0(parent))
        T_tip = orthonormal(self.T0(tip))
        T_pt = np.linalg.inv(T_parent) @ T_tip
        Tinv_tip = np.linalg.inv(T_tip)
        finger_pts: list[np.ndarray] = []
        body_pts: list[np.ndarray] = []
        search_roots = [self.stage.GetPrimAtPath(parent)]
        tip_prim = self.stage.GetPrimAtPath(tip)
        if tip_prim and tip_prim.IsValid():
            tip_parent = tip_prim.GetParent()
            if tip_parent and tip_parent.IsValid() and str(tip_parent.GetPath()) != parent:
                search_roots.append(tip_parent)
        for root_prim in search_roots:
            if not root_prim or not root_prim.IsValid():
                continue
            for sub in self._Usd.PrimRange(root_prim, self._Usd.TraverseInstanceProxies()):
                if not sub.IsA(UsdGeom.Mesh):
                    continue
                pts = UsdGeom.Mesh(sub).GetPointsAttr().Get()
                if not pts:
                    continue
                Tm = gf_to_np(self.xc.GetLocalToWorldTransform(sub))
                Pw = (Tm[:3, :3] @ np.asarray(pts, float).T).T + Tm[:3, 3]
                Pt = (Tinv_tip[:3, :3] @ Pw.T).T + Tinv_tip[:3, 3]
                (finger_pts if "finger" in str(sub.GetPath()).lower() else body_pts).append(Pt)
            if finger_pts:
                break
        if not finger_pts:
            raise ValueError(f"no finger meshes under {parent}")
        F = np.vstack(finger_pts)
        B = np.vstack(body_pts) if body_pts else F
        axis_map = {"x": 0, "y": 1, "z": 2}
        if "gap_axis" in cfg and cfg["gap_axis"] is not None:
            gap_axis = axis_map.get(str(cfg["gap_axis"]).lower(), 1)
        else:
            # Infer gap axis from finger prismatic joint axis (in tip frame) when available.
            inferred_gap: int | None = None
            for root_prim in search_roots:
                if not root_prim or not root_prim.IsValid():
                    continue
                for sub in self._Usd.PrimRange(root_prim, self._Usd.TraverseInstanceProxies()):
                    if sub.GetTypeName() != "PhysicsPrismaticJoint":
                        continue
                    ax_tok = str(sub.GetAttribute("physics:axis").Get() or "").strip().upper()
                    local_ax = {"X": np.array([1.0, 0.0, 0.0]), "Y": np.array([0.0, 1.0, 0.0]), "Z": np.array([0.0, 0.0, 1.0])}.get(ax_tok)
                    if local_ax is None:
                        continue
                    Tj = gf_to_np(self.xc.GetLocalToWorldTransform(sub))
                    dir_tip = Tinv_tip[:3, :3] @ (Tj[:3, :3] @ local_ax)
                    inferred_gap = int(np.argmax(np.abs(dir_tip)))
                    break
                if inferred_gap is not None:
                    break
            gap_axis = inferred_gap if inferred_gap is not None else 1
        if "approach_axis" in cfg and cfg["approach_axis"] is not None:
            approach_axis = axis_map.get(str(cfg["approach_axis"]).lower(), 2)
        elif gap_axis != 2:
            approach_axis = 2
        else:
            # When gap_axis is Z, pick the non-Z axis along which body -> finger extends.
            delta = np.abs(F.mean(axis=0) - B.mean(axis=0))
            delta[gap_axis] = -1.0
            approach_axis = int(np.argmax(delta))
        width_axis = next(a for a in (0, 1, 2) if a != gap_axis and a != approach_axis)
        finger_x_half = float(cfg.get("finger_width_half", max(abs(F[:, width_axis].min()), abs(F[:, width_axis].max()))))
        z = (float(F[:, approach_axis].min()), float(F[:, approach_axis].max()))
        return GripperModel(
            tip_from_parent=T_pt,
            finger_x_half=finger_x_half,
            finger_z=(float(cfg.get("finger_z_min", z[0])), float(cfg.get("finger_z_max", z[1]))),
            gap_axis=gap_axis,
            open_half_gap=float(cfg.get("open_gap", 0.075)) * 0.5,
            finger_thickness=float(cfg.get("finger_thickness", 0.028)),
            body_box=(B.min(axis=0), B.max(axis=0)),
            approach_axis=approach_axis,
        )

    def _chassis_box(self, chassis_prim: str) -> tuple[np.ndarray, np.ndarray] | None:
        UsdGeom = self._UsdGeom
        base = self.base_prim
        if not base:
            return None
        prim_path = chassis_prim or base.rsplit("/", 1)[0]
        prim = self.stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid() or prim_path == self.robot_root:
            return None
        Tb_inv = np.linalg.inv(orthonormal(self.T0(base)))
        pts: list[np.ndarray] = []
        for sub in self._Usd.PrimRange(prim):
            if not sub.IsA(UsdGeom.Mesh):
                continue
            p = UsdGeom.Mesh(sub).GetPointsAttr().Get()
            if not p:
                continue
            Tm = gf_to_np(self.xc.GetLocalToWorldTransform(sub))
            Pw = (Tm[:3, :3] @ np.asarray(p, float).T).T + Tm[:3, 3]
            pts.append((Tb_inv[:3, :3] @ Pw.T).T + Tb_inv[:3, 3])
        if not pts:
            return None
        P = np.vstack(pts)
        return P.min(axis=0), P.max(axis=0)

    # ------------------------------------------------------- dynamic state
    def world_T(self, path: str) -> np.ndarray:
        if self._is_robot(path):
            if self.robot_pose_fn is not None:
                T = self.robot_pose_fn(path)
                if T is not None:
                    return T
            return orthonormal(self.T0(path))
        body = self.body_of(path)
        if body is not None and body in self.overrides:
            T0b = self.bodies[body].T0
            return self.overrides[body] @ np.linalg.inv(T0b) @ orthonormal(self.T0(path))
        return orthonormal(self.T0(path))

    def body_T(self, body: str) -> np.ndarray:
        return self.overrides.get(body, self.bodies[body].T0)

    def set_body_T(self, body: str, T: np.ndarray) -> None:
        self.overrides[body] = orthonormal(T)

    def body_points_world(self, body: str, *, coarse: bool = False) -> np.ndarray:
        T = self.body_T(body)
        pts = self.bodies[body].points_coarse_local if coarse else self.bodies[body].points_local
        return (T[:3, :3] @ pts.T).T + T[:3, 3]

    def snapshot(self) -> dict[str, np.ndarray]:
        return {b: self.body_T(b).copy() for b in self.bodies}

    def restore(self, snap: Mapping[str, np.ndarray]) -> None:
        self.overrides = {b: np.array(T) for b, T in snap.items()}

    # ------------------------------------------------------------ queries
    def obstacle_clearance(
        self, pts: np.ndarray, *, exclude: Sequence[str] = ()
    ) -> tuple[float, str]:
        best, name = math.inf, ""
        if len(pts) == 0:
            return best, name
        for obb in self.obstacles:
            if obb.name in exclude:
                continue
            d = float(obb.signed_distance(pts).min())
            if d < best:
                best, name = d, obb.name
        return best, name

    def visual_clearance(self, pts: np.ndarray, *, exclude_prefixes: Sequence[str] = ()) -> tuple[float, str, np.ndarray | None]:
        if self._visual_tree is None or len(pts) == 0:
            return math.inf, "", None
        d, idx = self._visual_tree.query(pts, k=1)
        order = np.argsort(d)
        for k in order[:200]:
            vidx = int(idx[k])
            owner = self.visual_owner[int(self._visual_owner_idx[vidx])]
            if any(owner.startswith(p) for p in exclude_prefixes):
                continue
            return float(d[k]), owner, self.visual_points[vidx]
        return math.inf, "", None

    def support_height(self, pts: np.ndarray, *, z_tol: float = 0.01) -> tuple[np.ndarray, list[str]]:
        """Top of the highest collider under each point (floor = 0)."""
        tops = np.zeros(len(pts))
        owner = [""] * len(pts)
        for obb in self.obstacles:
            if isinstance(obb, MeshSurfaceObstacle):
                zs = obb.support_z_under(pts, z_tol=z_tol)
                mask = zs > tops
                if np.any(mask):
                    tops[mask] = zs[mask]
                    for i in np.nonzero(mask)[0]:
                        owner[i] = obb.name
                continue
            top = obb.top_z
            mask = obb.contains_xy(pts) & (top <= pts[:, 2] + z_tol) & (top > tops)
            if np.any(mask):
                tops[mask] = top
                for i in np.nonzero(mask)[0]:
                    owner[i] = obb.name
        return tops, owner


class OfflineUsdBackend:
    """``SimBackend`` implementation answering from :class:`UsdWorld`."""

    name = "offline_usd"

    def __init__(self, world: UsdWorld) -> None:
        self.world = world

    # poses
    def get_entity_pose_world(self, entity: str, *, timeout: float = 8.0, retries: int = 3, retry_delay: float = 0.2):
        del timeout, retries, retry_delay
        return T_to_pose(self.world.world_T(str(entity)))

    def get_entity_poses_world(self, entities: Sequence[str] | None = None, *, prefix: str | None = None, timeout: float = 8.0):
        del prefix, timeout
        out = {}
        for e in entities or ():
            p, q = self.get_entity_pose_world(e)
            out[e] = (p, q, 0.0)
        return out

    def get_prim_relative_pose(self, parent_prim_path: str, tip_prim_path: str, *, timeout: float = 8.0, live: bool = False, **_kwargs: Any):
        del live, _kwargs
        del timeout
        Tp = orthonormal(self.world.T0(parent_prim_path))
        Tt = orthonormal(self.world.T0(tip_prim_path))
        return T_to_pose(np.linalg.inv(Tp) @ Tt)

    def ensure_get_prim_attribute_service(self, *, timeout: float = 2.0) -> None:
        del timeout

    def try_get_prim_attribute(self, path: str, attribute: str, *, timeout: float = 2.0, retries: int = 1, retry_delay: float = 0.2):
        del timeout, retries, retry_delay
        prim = self.world.stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            return None
        attr = prim.GetAttribute(attribute)
        if not attr or not attr.IsValid():
            return None
        val = attr.Get()
        return None if val is None else str(val)

    def _local(self, path: str) -> np.ndarray | None:
        prim = self.world.stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            return None
        xf = self.world._UsdGeom.Xformable(prim)
        if not xf:
            return None
        return gf_to_np(xf.GetLocalTransformation())

    def get_prim_translate_local(self, path: str, *, timeout: float = 8.0, retries: int = 3, retry_delay: float = 0.2) -> Vec3:
        out = self.try_get_prim_translate_local(path)
        if out is None:
            raise RuntimeError(f"offline USD: no local translate for {path}")
        return out

    def try_get_prim_translate_local(self, path: str, *, timeout: float = 2.0, retries: int = 1, retry_delay: float = 0.2):
        del timeout, retries, retry_delay
        T = self._local(path)
        return None if T is None else (float(T[0, 3]), float(T[1, 3]), float(T[2, 3]))

    def try_get_prim_orient_local_xyzw(self, path: str, *, timeout: float = 2.0, retries: int = 1, retry_delay: float = 0.2):
        del timeout, retries, retry_delay
        T = self._local(path)
        return None if T is None else mat_to_quat_xyzw(orthonormal(T)[:3, :3])

    def try_get_prim_local_rotation_xyzw(self, path: str, *, timeout: float = 2.0, retries: int = 1, retry_delay: float = 0.2):
        return self.try_get_prim_orient_local_xyzw(path)

    # mutation
    def set_prim_translate_local(self, path: str, xyz: Vec3, **_: Any) -> None:
        body = self.world.body_of(path)
        if body is not None:
            T = self.world.body_T(body).copy()
            T[:3, 3] = xyz
            self.world.set_body_T(body, T)

    def set_prim_orientation_local(self, path: str, quat_wxyz: Sequence[float], **_: Any) -> None:
        body = self.world.body_of(path)
        if body is not None:
            T = self.world.body_T(body).copy()
            w, x, y, z = (float(v) for v in quat_wxyz)
            T[:3, :3] = quat_xyzw_to_mat((x, y, z, w))
            self.world.set_body_T(body, T)

    def set_simulation_state(self, state: int, **_: Any) -> None:
        del state

    def reset_simulation(self, **_: Any) -> None:
        self.world.overrides.clear()

    def randomize_object_local_xyz(self, object_prim_path: str, **_: Any) -> None:
        del object_prim_path

    def list_prims(self, prefix: str = "/World", *, limit: int = 200, timeout: float = 8.0):
        del timeout
        out: list[str] = []
        for prim in self.world.stage.Traverse():
            p = str(prim.GetPath())
            if p.startswith(prefix):
                out.append(p)
                if len(out) >= limit:
                    break
        return {"prims": out}

    def set_body_poses_world(self, bodies: Sequence[Mapping[str, Any]], *, zero_velocity: bool = True, settle_seconds: float = 0.1, timeout: float = 15.0):
        del zero_velocity, settle_seconds, timeout
        n = 0
        for b in bodies:
            prim = str(b.get("prim") or b.get("entity") or b.get("path") or "")
            body = self.world.body_of(prim)
            if body is None:
                continue
            self.world.set_body_T(body, pose_to_T(b["position"], b.get("orientation") or (0, 0, 0, 1)))
            n += 1
        return {"ok": True, "updated": n}

    def query_contacts(self, target_prim: str, **_: Any) -> dict[str, Any]:
        return {"available": False, "backend": self.name, "target_link": target_prim}

    def get_body_velocities(self, entities: Sequence[str] | None = None, **_: Any) -> dict[str, dict[str, Any]]:
        return {str(e): {"linear_velocity": [0.0, 0.0, 0.0], "angular_velocity": [0.0, 0.0, 0.0], "linear_speed": 0.0} for e in entities or ()}

    def close(self) -> None:
        return None


__all__ = [
    "GripperModel",
    "MovableObject",
    "Obb",
    "OfflineUsdBackend",
    "UsdWorld",
    "T_to_pose",
    "box_penetration",
    "mat_to_quat_xyzw",
    "orthonormal",
    "pose_to_T",
    "quat_xyzw_to_mat",
]
