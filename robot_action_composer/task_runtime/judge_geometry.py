"""USD geometry-backed clearance and suction-contact evaluation for :class:`TaskQueueJudge`.

Provides two pure, deterministic geometry evaluators shared by the online runtime
judge (blocking & async) and offline 60Hz ``motion-verify --rejudge``:

1. ``evaluate_clearance_sample``: exact signed distance from robot link / gripper
   visual mesh clouds to static obstacle OBBs (``UsdGeom.Cube``) / mesh KDTrees,
   or to a live dynamic object's surface mesh ``cKDTree``.
2. ``evaluate_suction_contact``: per-cup surface contact gap, cup hit count, and
   suction-pad perpendicularity (both area-weighted front-skin normal tilt and
   multi-cup contact-plane tilt) against a workpiece's actual CAD triangle mesh.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import threading
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

Vec3 = tuple[float, float, float]
QuatXyzw = tuple[float, float, float, float]

DEFAULT_YSW_E70_CUP_OFFSETS_XY: tuple[tuple[float, float], ...] = (
    (-0.018, -0.018),
    (-0.018, 0.018),
    (0.018, -0.018),
    (0.018, 0.018),
)


# ------------------------------------------------------------------ pose math
def quat_xyzw_to_rotmat(q: QuatXyzw) -> np.ndarray:
    """Convert unit quaternion ``(x, y, z, w)`` to a 3x3 rotation matrix."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n <= 1e-12:
        return np.eye(3, dtype=np.float64)
    x /= n
    y /= n
    z /= n
    w /= n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def pose_to_mat(pos: Vec3, quat_xyzw: QuatXyzw) -> np.ndarray:
    """Build 4x4 homogeneous transform from ``(pos, quat_xyzw)``."""
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = quat_xyzw_to_rotmat(quat_xyzw)
    M[:3, 3] = (float(pos[0]), float(pos[1]), float(pos[2]))
    return M


def mat_to_pose(M: np.ndarray) -> tuple[Vec3, QuatXyzw]:
    """Extract ``(pos, quat_xyzw)`` from a rigid 4x4 homogeneous transform."""
    R = np.asarray(M[:3, :3], dtype=np.float64)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    pos = (float(M[0, 3]), float(M[1, 3]), float(M[2, 3]))
    return pos, (x / n, y / n, z / n, w / n)


def compose_pose_with_mat(
    pose: tuple[Vec3, QuatXyzw],
    T_local: np.ndarray,
) -> tuple[Vec3, QuatXyzw]:
    """Return world pose of a child frame given ``pose`` of its anchor and ``T_anchor_child``."""
    M = pose_to_mat(pose[0], pose[1]) @ T_local
    return mat_to_pose(M)


# ------------------------------------------------------------------ geometry primitives
@dataclass(frozen=True)
class ObbPrimitive:
    """Oriented bounding box in world coordinates with exact Euclidean SDF."""

    name: str
    center: np.ndarray  # (3,)
    axes: np.ndarray  # (3, 3) orthonormal columns
    half_extents: np.ndarray  # (3,) positive half-sizes

    def signed_distance_points(self, pts_world: np.ndarray) -> np.ndarray:
        """Signed distance (m) for each row of ``pts_world (N, 3)``; negative inside."""
        if len(pts_world) == 0:
            return np.empty(0, dtype=np.float64)
        rel = (pts_world - self.center) @ self.axes
        q = np.abs(rel) - self.half_extents
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(np.max(q, axis=1), 0.0)
        return outside + inside


@dataclass(frozen=True)
class StaticObstacle:
    """Static world-frame obstacle: OBBs (exact SDF) and/or surface-point KDTree."""

    prim_path: str
    obbs: tuple[ObbPrimitive, ...] = ()
    surface_tree: cKDTree | None = None
    surface_points_count: int = 0

    def min_distance_m(self, pts_world: np.ndarray) -> float:
        """Minimum distance (m) from ``pts_world`` to this obstacle (negative when penetrating an OBB)."""
        if len(pts_world) == 0:
            return float("inf")
        best = float("inf")
        for obb in self.obbs:
            d = float(np.min(obb.signed_distance_points(pts_world)))
            if d < best:
                best = d
        if self.surface_tree is not None:
            dists, _ = self.surface_tree.query(pts_world, workers=1)
            d_mesh = float(np.min(dists))
            if d_mesh < best:
                best = d_mesh
        return best


@dataclass(frozen=True)
class ObjectSurface:
    """Dynamic object's local-frame CAD triangle surface + spatial index."""

    prim_path: str
    tri_centers: np.ndarray  # (M, 3)
    tri_normals: np.ndarray  # (M, 3) unit vectors
    tri_areas: np.ndarray  # (M,)
    surface_tree: cKDTree
    surface_points_count: int

    def min_distance_from_world_points(
        self,
        pts_world: np.ndarray,
        obj_pose: tuple[Vec3, QuatXyzw],
    ) -> float:
        """Minimum Euclidean distance (m) from ``pts_world (N, 3)`` to the object surface."""
        if len(pts_world) == 0 or self.surface_points_count == 0:
            return float("inf")
        obj_pos = np.asarray(obj_pose[0], dtype=np.float64)
        R_obj = quat_xyzw_to_rotmat(obj_pose[1])
        pts_local = (pts_world - obj_pos) @ R_obj
        dists, _ = self.surface_tree.query(pts_local, workers=1)
        return float(np.min(dists))


# ------------------------------------------------------------------ mesh helpers
def _triangulate_usd_mesh(mesh_prim: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(verts (V,3), tris (M,3) int32)`` in ``mesh_prim``'s local frame."""
    from pxr import UsdGeom  # noqa: PLC0415

    mesh = UsdGeom.Mesh(mesh_prim)
    pts_raw = mesh.GetPointsAttr().Get()
    counts_raw = mesh.GetFaceVertexCountsAttr().Get()
    idx_raw = mesh.GetFaceVertexIndicesAttr().Get()
    if not pts_raw or not counts_raw or not idx_raw:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    verts = np.asarray(pts_raw, dtype=np.float64)
    counts = np.asarray(counts_raw, dtype=np.int32)
    idx = np.asarray(idx_raw, dtype=np.int32)
    if np.all(counts == 3):
        tris = idx.reshape(-1, 3)
    else:
        tri_list: list[tuple[int, int, int]] = []
        off = 0
        for c in counts:
            ci = int(c)
            if ci >= 3:
                v0 = int(idx[off])
                for k in range(1, ci - 1):
                    tri_list.append((v0, int(idx[off + k]), int(idx[off + k + 1])))
            off += ci
        tris = np.asarray(tri_list, dtype=np.int32) if tri_list else np.zeros((0, 3), dtype=np.int32)
    return verts, tris


def _subdivide_and_dedup_points(
    verts: np.ndarray,
    tris: np.ndarray,
    *,
    max_edge_m: float = 0.015,
    voxel_m: float = 0.004,
) -> np.ndarray:
    """Sample vertices, triangle centers, and subdivided long edges, then voxel-deduplicate."""
    if len(verts) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    chunks = [verts]
    if len(tris) > 0:
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        chunks.append((v0 + v1 + v2) / 3.0)
        if max_edge_m > 0.0:
            for a, b in ((v0, v1), (v1, v2), (v2, v0)):
                lens = np.linalg.norm(b - a, axis=1)
                long_mask = lens > max_edge_m
                if np.any(long_mask):
                    a_l = a[long_mask]
                    b_l = b[long_mask]
                    l_l = lens[long_mask]
                    # Cap subdivisions per edge so giant coarse meshes remain fast.
                    max_n = min(12, max(2, int(math.ceil(float(np.max(l_l)) / max_edge_m))))
                    for step in range(1, max_n):
                        t = step / float(max_n)
                        chunks.append(a_l * (1.0 - t) + b_l * t)
    all_pts = np.vstack(chunks)
    if voxel_m <= 0.0 or len(all_pts) <= 64:
        return all_pts
    # Preserve exact AABB extreme vertices plus one representative point per voxel.
    keys = np.floor(all_pts / voxel_m).astype(np.int64)
    _, uniq_idx = np.unique(keys, axis=0, return_index=True)
    extreme_idx = [
        int(np.argmin(all_pts[:, 0])),
        int(np.argmax(all_pts[:, 0])),
        int(np.argmin(all_pts[:, 1])),
        int(np.argmax(all_pts[:, 1])),
        int(np.argmin(all_pts[:, 2])),
        int(np.argmax(all_pts[:, 2])),
    ]
    keep = np.unique(np.concatenate([uniq_idx, np.asarray(extreme_idx, dtype=np.int64)]))
    return np.ascontiguousarray(all_pts[keep], dtype=np.float64)


def _sample_box_points(half_extents: np.ndarray, *, step_m: float = 0.015) -> np.ndarray:
    """Sample surface grid points on a box centered at origin with ``half_extents``."""
    hx, hy, hz = float(half_extents[0]), float(half_extents[1]), float(half_extents[2])
    nx = max(2, min(12, int(math.ceil(2.0 * hx / max(step_m, 1e-3))) + 1))
    ny = max(2, min(12, int(math.ceil(2.0 * hy / max(step_m, 1e-3))) + 1))
    nz = max(2, min(12, int(math.ceil(2.0 * hz / max(step_m, 1e-3))) + 1))
    xs = np.linspace(-hx, hx, nx)
    ys = np.linspace(-hy, hy, ny)
    zs = np.linspace(-hz, hz, nz)
    pts: list[np.ndarray] = []
    for sx in (-hx, hx):
        yy, zz = np.meshgrid(ys, zs, indexing="ij")
        pts.append(np.column_stack([np.full(yy.size, sx), yy.ravel(), zz.ravel()]))
    for sy in (-hy, hy):
        xx, zz = np.meshgrid(xs, zs, indexing="ij")
        pts.append(np.column_stack([xx.ravel(), np.full(xx.size, sy), zz.ravel()]))
    for sz in (-hz, hz):
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        pts.append(np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, sz)]))
    return np.unique(np.vstack(pts), axis=0)


def _obb_from_cube_prim(prim: Any, M_world: np.ndarray) -> ObbPrimitive:
    """Extract an exact world-frame OBB from a ``UsdGeom.Cube`` prim."""
    from pxr import UsdGeom  # noqa: PLC0415

    cube = UsdGeom.Cube(prim)
    size = float(cube.GetSizeAttr().Get() or 2.0)
    M3 = np.asarray(M_world[:3, :3], dtype=np.float64)
    col_norms = np.linalg.norm(M3, axis=0)
    col_norms = np.where(col_norms > 1e-12, col_norms, 1.0)
    axes = M3 / col_norms[None, :]
    # Orthonormalize defensively in case of tiny numerical shear.
    U, _, Vt = np.linalg.svd(axes)
    axes_ortho = U @ Vt
    half_extents = 0.5 * size * col_norms
    return ObbPrimitive(
        name=str(prim.GetPath()),
        center=np.asarray(M_world[:3, 3], dtype=np.float64),
        axes=axes_ortho,
        half_extents=half_extents,
    )


def _is_guide_or_invisible(prim: Any) -> bool:
    """Return True if ``prim`` (or an ancestor up to its root) is marked invisible or guide."""
    from pxr import UsdGeom  # noqa: PLC0415

    img = UsdGeom.Imageable(prim)
    if not img:
        return False
    purpose = img.ComputePurpose()
    if purpose in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
        return True
    vis = img.ComputeVisibility()
    if vis == UsdGeom.Tokens.invisible:
        return True
    return False


# ------------------------------------------------------------------ USD stage cache
class UsdStageGeometryCache:
    """Cached USD geometry extractor for one ``scene_usd`` file."""

    def __init__(self, scene_usd: str | Path) -> None:
        from pxr import Usd, UsdGeom  # noqa: PLC0415

        self.scene_usd = Path(scene_usd).expanduser().resolve()
        if not self.scene_usd.is_file():
            raise FileNotFoundError(f"Judge geometry USD not found: {self.scene_usd}")
        self._stage = Usd.Stage.Open(str(self.scene_usd))
        if self._stage is None:
            raise RuntimeError(f"Failed to open USD stage: {self.scene_usd}")
        self._xc = UsdGeom.XformCache()
        self._lock = threading.Lock()
        self._link_clouds: dict[tuple[str, tuple[str, ...], tuple[str, ...], float], np.ndarray] = {}
        self._obstacles: dict[str, StaticObstacle] = {}
        self._surfaces: dict[str, ObjectSurface] = {}
        self._rel_xforms: dict[tuple[str, str], np.ndarray] = {}
        self._arm_discovery: dict[tuple[str, str], dict[str, Any]] = {}

    def _world_mat(self, prim: Any) -> np.ndarray:
        return np.array(self._xc.GetLocalToWorldTransform(prim), dtype=np.float64).T

    def has_prim(self, prim_path: str) -> bool:
        with self._lock:
            p = self._stage.GetPrimAtPath(str(prim_path))
            return bool(p and p.IsValid())

    def get_relative_transform(self, parent_prim_path: str, child_prim_path: str) -> np.ndarray:
        """Return ``T_parent_child`` (4x4) from the rest USD stage."""
        key = (str(parent_prim_path), str(child_prim_path))
        with self._lock:
            cached = self._rel_xforms.get(key)
            if cached is not None:
                return cached
            p_par = self._stage.GetPrimAtPath(key[0])
            p_chd = self._stage.GetPrimAtPath(key[1])
            if not (p_par and p_par.IsValid()):
                raise KeyError(f"Parent prim not found in {self.scene_usd}: {key[0]}")
            if not (p_chd and p_chd.IsValid()):
                raise KeyError(f"Child prim not found in {self.scene_usd}: {key[1]}")
            M_par = self._world_mat(p_par)
            M_chd = self._world_mat(p_chd)
            T_rel = np.linalg.inv(M_par) @ M_chd
            self._rel_xforms[key] = T_rel
            return T_rel

    def discover_arm_prims(self, robot_root: str, arm: str) -> dict[str, Any]:
        """Auto-discover arm link prims, gripper anchor prim, and suction TCP prim under ``robot_root``."""
        from pxr import Usd  # noqa: PLC0415

        root_norm = str(robot_root).rstrip("/")
        arm_norm = arm.strip().lower()
        key = (root_norm, arm_norm)
        with self._lock:
            cached = self._arm_discovery.get(key)
            if cached is not None:
                return dict(cached)
            arm_candidates = (
                [f"{root_norm}/Left_Arm", f"{root_norm}/left_arm", f"{root_norm}/Arm_L"]
                if arm_norm == "left"
                else [f"{root_norm}/Right_Arm", f"{root_norm}/right_arm", f"{root_norm}/Arm_R"]
            )
            arm_root_prim = None
            for cand in arm_candidates:
                p = self._stage.GetPrimAtPath(cand)
                if p and p.IsValid():
                    arm_root_prim = p
                    break
            links_by_name: dict[str, str] = {}
            gripper_base: str | None = None
            suction_tcp: str | None = None
            if arm_root_prim is not None:
                for p in Usd.PrimRange(arm_root_prim, Usd.TraverseInstanceProxies()):
                    pp = str(p.GetPath())
                    nm = p.GetName()
                    if p.GetParent() == arm_root_prim and nm.lower().startswith("link"):
                        links_by_name[nm] = pp
                    if nm == "gripper_base" and gripper_base is None:
                        gripper_base = pp
                    if nm == "suction_tcp" and suction_tcp is None:
                        suction_tcp = pp
            res = {
                "arm_root": str(arm_root_prim.GetPath()) if arm_root_prim is not None else None,
                "links": links_by_name,
                "gripper_base": gripper_base,
                "suction_tcp": suction_tcp,
            }
            self._arm_discovery[key] = res
            return dict(res)

    def get_link_point_cloud_local(
        self,
        prim_path: str,
        *,
        exclude_subpaths: Sequence[str] = (),
        exclude_mesh_tokens: Sequence[str] = (),
        voxel_m: float = 0.008,
    ) -> np.ndarray:
        """Sample visual mesh points of ``prim_path`` in its own local frame."""
        from pxr import Usd  # noqa: PLC0415

        excl_sub = tuple(sorted({str(s).rstrip("/") for s in exclude_subpaths if s}))
        excl_tok = tuple(sorted({str(t).lower() for t in exclude_mesh_tokens if t}))
        key = (str(prim_path), excl_sub, excl_tok, float(voxel_m))
        with self._lock:
            cached = self._link_clouds.get(key)
            if cached is not None:
                return cached
            root = self._stage.GetPrimAtPath(str(prim_path))
            if not (root and root.IsValid()):
                raise KeyError(f"Robot link prim not found in {self.scene_usd}: {prim_path}")
            M_root_inv = np.linalg.inv(self._world_mat(root))
            pts_chunks: list[np.ndarray] = []
            for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                pp = str(p.GetPath())
                if pp != str(prim_path) and any(pp == ex or pp.startswith(ex + "/") for ex in excl_sub):
                    continue
                if "/collisions" in pp.lower() or "/collider" in pp.lower():
                    continue
                if excl_tok and any(tok in pp.lower() for tok in excl_tok):
                    continue
                if p.GetTypeName() != "Mesh":
                    continue
                if _is_guide_or_invisible(p):
                    continue
                verts, tris = _triangulate_usd_mesh(p)
                if len(verts) == 0:
                    continue
                M_rel = M_root_inv @ self._world_mat(p)
                verts_local = verts @ M_rel[:3, :3].T + M_rel[:3, 3]
                sampled = _subdivide_and_dedup_points(verts_local, tris, max_edge_m=0.015, voxel_m=voxel_m)
                if len(sampled) > 0:
                    pts_chunks.append(sampled)
            if pts_chunks:
                merged = np.vstack(pts_chunks)
                # Final dedup across sub-meshes of the same link.
                keys = np.floor(merged / max(voxel_m, 1e-4)).astype(np.int64)
                _, uniq_idx = np.unique(keys, axis=0, return_index=True)
                ext = [
                    int(np.argmin(merged[:, 0])),
                    int(np.argmax(merged[:, 0])),
                    int(np.argmin(merged[:, 1])),
                    int(np.argmax(merged[:, 1])),
                    int(np.argmin(merged[:, 2])),
                    int(np.argmax(merged[:, 2])),
                ]
                keep = np.unique(np.concatenate([uniq_idx, np.asarray(ext, dtype=np.int64)]))
                cloud = np.ascontiguousarray(merged[keep], dtype=np.float64)
            else:
                cloud = np.zeros((0, 3), dtype=np.float64)
            self._link_clouds[key] = cloud
            return cloud

    def get_static_obstacle(self, prim_path: str) -> StaticObstacle:
        """Extract static world-frame OBBs and/or mesh KDTree for ``prim_path``."""
        from pxr import Usd  # noqa: PLC0415

        key = str(prim_path)
        with self._lock:
            cached = self._obstacles.get(key)
            if cached is not None:
                return cached
            root = self._stage.GetPrimAtPath(key)
            if not (root and root.IsValid()):
                raise KeyError(f"Obstacle prim not found in {self.scene_usd}: {key}")
            obbs: list[ObbPrimitive] = []
            mesh_chunks: list[np.ndarray] = []
            is_collider_target = (
                root.GetTypeName() == "Cube"
                or "/collider" in key.lower()
                or "/collision" in key.lower()
            )
            for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                tname = p.GetTypeName()
                if tname == "Cube":
                    obbs.append(_obb_from_cube_prim(p, self._world_mat(p)))
                elif tname == "Mesh":
                    if not is_collider_target and _is_guide_or_invisible(p):
                        continue
                    verts, tris = _triangulate_usd_mesh(p)
                    if len(verts) == 0:
                        continue
                    M_w = self._world_mat(p)
                    verts_w = verts @ M_w[:3, :3].T + M_w[:3, 3]
                    sampled = _subdivide_and_dedup_points(verts_w, tris, max_edge_m=0.010, voxel_m=0.003)
                    if len(sampled) > 0:
                        mesh_chunks.append(sampled)
            tree: cKDTree | None = None
            n_pts = 0
            if mesh_chunks:
                pts_w = np.ascontiguousarray(np.vstack(mesh_chunks), dtype=np.float64)
                tree = cKDTree(pts_w)
                n_pts = int(len(pts_w))
            obs = StaticObstacle(
                prim_path=key,
                obbs=tuple(obbs),
                surface_tree=tree,
                surface_points_count=n_pts,
            )
            self._obstacles[key] = obs
            return obs

    def get_object_surface(self, prim_path: str) -> ObjectSurface:
        """Extract dynamic object's local-frame visual triangles and surface KDTree."""
        from pxr import Usd  # noqa: PLC0415

        key = str(prim_path)
        with self._lock:
            cached = self._surfaces.get(key)
            if cached is not None:
                return cached
            root = self._stage.GetPrimAtPath(key)
            if not (root and root.IsValid()):
                raise KeyError(f"Object prim not found in {self.scene_usd}: {key}")
            M_root_inv = np.linalg.inv(self._world_mat(root))
            centers_list: list[np.ndarray] = []
            normals_list: list[np.ndarray] = []
            areas_list: list[np.ndarray] = []
            cloud_list: list[np.ndarray] = []
            for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                pp = str(p.GetPath())
                if "/collisions" in pp.lower() or "/collider" in pp.lower():
                    continue
                if p.GetTypeName() != "Mesh":
                    continue
                if _is_guide_or_invisible(p):
                    continue
                verts, tris = _triangulate_usd_mesh(p)
                if len(verts) == 0 or len(tris) == 0:
                    continue
                M_rel = M_root_inv @ self._world_mat(p)
                v_loc = verts @ M_rel[:3, :3].T + M_rel[:3, 3]
                v0 = v_loc[tris[:, 0]]
                v1 = v_loc[tris[:, 1]]
                v2 = v_loc[tris[:, 2]]
                cross = np.cross(v1 - v0, v2 - v0)
                twice_area = np.linalg.norm(cross, axis=1)
                valid = twice_area > 1e-11
                if not np.any(valid):
                    continue
                c = (v0[valid] + v1[valid] + v2[valid]) / 3.0
                n = cross[valid] / twice_area[valid, None]
                a = 0.5 * twice_area[valid]
                centers_list.append(c)
                normals_list.append(n)
                areas_list.append(a)
                cloud_list.append(_subdivide_and_dedup_points(v_loc, tris, max_edge_m=0.012, voxel_m=0.0025))
            if centers_list:
                tri_centers = np.ascontiguousarray(np.vstack(centers_list), dtype=np.float64)
                tri_normals = np.ascontiguousarray(np.vstack(normals_list), dtype=np.float64)
                tri_areas = np.ascontiguousarray(np.concatenate(areas_list), dtype=np.float64)
                surf_pts = np.ascontiguousarray(np.vstack(cloud_list), dtype=np.float64)
            else:
                tri_centers = np.zeros((0, 3), dtype=np.float64)
                tri_normals = np.zeros((0, 3), dtype=np.float64)
                tri_areas = np.zeros((0,), dtype=np.float64)
                surf_pts = np.zeros((0, 3), dtype=np.float64)
            tree = cKDTree(surf_pts) if len(surf_pts) > 0 else cKDTree(np.zeros((1, 3), dtype=np.float64))
            surf = ObjectSurface(
                prim_path=key,
                tri_centers=tri_centers,
                tri_normals=tri_normals,
                tri_areas=tri_areas,
                surface_tree=tree,
                surface_points_count=int(len(surf_pts)),
            )
            self._surfaces[key] = surf
            return surf


_STAGE_CACHE_LOCK = threading.Lock()
_STAGE_CACHES: dict[tuple[str, float], UsdStageGeometryCache] = {}


def get_stage_geometry_cache(scene_usd: str | Path) -> UsdStageGeometryCache:
    """Return a cached :class:`UsdStageGeometryCache` keyed by resolved path and mtime."""
    p = Path(scene_usd).expanduser().resolve()
    mtime = p.stat().st_mtime if p.is_file() else 0.0
    key = (str(p), mtime)
    with _STAGE_CACHE_LOCK:
        cached = _STAGE_CACHES.get(key)
        if cached is not None:
            return cached
        # Drop stale entries for the same file path after an in-place edit.
        for old_k in [k for k in _STAGE_CACHES if k[0] == str(p)]:
            _STAGE_CACHES.pop(old_k, None)
        cache = UsdStageGeometryCache(p)
        _STAGE_CACHES[key] = cache
        return cache


# ------------------------------------------------------------------ pure evaluators
def evaluate_clearance_sample(
    *,
    robot_clouds: Mapping[str, np.ndarray],
    robot_poses: Mapping[str, tuple[Vec3, QuatXyzw]],
    static_obstacles: Sequence[StaticObstacle] = (),
    dynamic_object: tuple[str, ObjectSurface, tuple[Vec3, QuatXyzw]] | None = None,
) -> tuple[float, str | None, str | None]:
    """Evaluate one instant's minimum clearance (mm) across all tracked robot links and targets.

    Returns ``(min_clearance_mm, worst_robot_prim, worst_target_prim)``.
    Negative values indicate OBB penetration depth.
    """
    best_m = float("inf")
    worst_robot: str | None = None
    worst_target: str | None = None
    for r_prim, pts_local in robot_clouds.items():
        if len(pts_local) == 0:
            continue
        r_pose = robot_poses.get(r_prim)
        if r_pose is None:
            continue
        R_r = quat_xyzw_to_rotmat(r_pose[1])
        pos_r = np.asarray(r_pose[0], dtype=np.float64)
        pts_world = pts_local @ R_r.T + pos_r
        for obs in static_obstacles:
            d_m = obs.min_distance_m(pts_world)
            if d_m < best_m:
                best_m = d_m
                worst_robot = r_prim
                worst_target = obs.prim_path
        if dynamic_object is not None:
            obj_name, obj_surf, obj_pose = dynamic_object
            d_m = obj_surf.min_distance_from_world_points(pts_world, obj_pose)
            if d_m < best_m:
                best_m = d_m
                worst_robot = r_prim
                worst_target = obj_name
    return (best_m * 1000.0 if math.isfinite(best_m) else float("inf")), worst_robot, worst_target


def evaluate_suction_contact(
    surface: ObjectSurface,
    *,
    obj_pose: tuple[Vec3, QuatXyzw],
    tcp_pose: tuple[Vec3, QuatXyzw],
    cup_offsets_xy: Sequence[tuple[float, float]] = DEFAULT_YSW_E70_CUP_OFFSETS_XY,
    cup_radius_m: float = 0.010,
    z_window_m: tuple[float, float] = (-0.025, 0.060),
    max_tilt_deg: float = 8.0,
    max_normal_tilt_deg: float | None = None,
    max_cup_gap_mm: float = 6.5,
    min_cup_gap_mm: float = -5.0,
    max_mean_gap_mm: float | None = 4.5,
    min_cups_on_surface: int | None = None,
) -> tuple[dict[str, Any], str | None, str | None]:
    """Audit suction-cup surface perpendicularity and flushness against ``surface``.

    Convention: ``+Z`` of ``tcp_pose`` points OUT of the rubber cups into the workpiece.
    A gap of ``0.0 mm`` means the rubber cup face sits flush on the sheet-metal skin;
    positive gap means hovering/floating in air; negative gap means intersecting into metal.
    """
    n_cups = len(cup_offsets_xy)
    req_cups = n_cups if min_cups_on_surface is None else int(min_cups_on_surface)
    if surface.surface_points_count == 0 or len(surface.tri_centers) == 0:
        return (
            {"cups_total": n_cups, "cups_on_surface": 0},
            "SUCTION_CONTACT_INVALID",
            "工件表面三角网格为空，无法校验吸盘贴合",
        )

    M_obj = pose_to_mat(obj_pose[0], obj_pose[1])
    M_tcp = pose_to_mat(tcp_pose[0], tcp_pose[1])
    M_tcp_in_obj = np.linalg.inv(M_obj) @ M_tcp
    M_obj_in_tcp = np.linalg.inv(M_tcp_in_obj)

    # Fast local bounding-sphere filter around TCP origin in object frame.
    max_cup_r = max((math.hypot(cx, cy) for cx, cy in cup_offsets_xy), default=0.0) + float(cup_radius_m)
    search_r = math.hypot(max_cup_r, max(abs(z_window_m[0]), abs(z_window_m[1]))) + 0.03
    tcp_pos_obj = M_tcp_in_obj[:3, 3]
    diff_obj = surface.tri_centers - tcp_pos_obj
    near_mask = np.einsum("ij,ij->i", diff_obj, diff_obj) <= (search_r * search_r)
    near_centers = surface.tri_centers[near_mask]
    near_normals = surface.tri_normals[near_mask]
    near_areas = surface.tri_areas[near_mask]

    if len(near_centers) == 0:
        return (
            {
                "cups_total": n_cups,
                "cups_on_surface": 0,
                "cup_gaps_mm": [None] * n_cups,
            },
            "SUCTION_CONTACT_INVALID",
            f"吸盘附近 {search_r * 1000.0:.0f}mm 内未检测到工件表面（悬空/脱靶）",
        )

    R_ot = M_obj_in_tcp[:3, :3]
    t_ot = M_obj_in_tcp[:3, 3]
    pts_tcp = near_centers @ R_ot.T + t_ot
    nrm_tcp = near_normals @ R_ot.T

    z_min_w, z_max_w = float(z_window_m[0]), float(z_window_m[1])
    r2 = float(cup_radius_m) ** 2
    cup_gaps_mm: list[float | None] = []
    hit_pts: list[tuple[float, float, float]] = []
    patch_normals: list[np.ndarray] = []
    patch_weights: list[np.ndarray] = []

    z_ok_all = (pts_tcp[:, 2] >= z_min_w) & (pts_tcp[:, 2] <= z_max_w)
    for cx, cy in cup_offsets_xy:
        dx = pts_tcp[:, 0] - float(cx)
        dy = pts_tcp[:, 1] - float(cy)
        in_cup = z_ok_all & ((dx * dx + dy * dy) <= r2)
        if not np.any(in_cup):
            cup_gaps_mm.append(None)
            continue
        z_cup = pts_tcp[in_cup, 2]
        n_cup = nrm_tcp[in_cup]
        a_cup = near_areas[in_cup]
        if float(np.sum(a_cup)) < 1e-7:
            cup_gaps_mm.append(None)
            continue
        # Front-most skin along +Z_tcp (5th percentile ignores back skin / deeper flanges).
        z_front = float(np.percentile(z_cup, 5))
        cup_gaps_mm.append(round(z_front * 1000.0, 2))
        hit_pts.append((float(cx), float(cy), z_front))
        front_mask = z_cup <= (z_front + 0.0018)
        n_f = n_cup[front_mask]
        a_f = a_cup[front_mask]
        # Orient normals into the +Z hemisphere to avoid front/back-skin cancellation.
        flip = np.where(n_f[:, 2:3] < 0.0, -1.0, 1.0)
        n_f_pos = n_f * flip
        # Weight by area projected onto the suction cup plane (suppresses vertical rim edges),
        # and normalize per cup so tessellation density does not bias one cup over another.
        w_f = a_f * np.maximum(np.abs(n_f[:, 2]), 0.05)
        cup_n = np.sum(n_f_pos * w_f[:, None], axis=0)
        cup_n_norm = float(np.linalg.norm(cup_n))
        if cup_n_norm > 1e-12:
            patch_normals.append(cup_n / cup_n_norm)
            patch_weights.append(np.array([1.0], dtype=np.float64))

    cups_hit = len(hit_pts)
    normal_tilt_deg: float | None = None
    if patch_normals:
        all_n = np.vstack(patch_normals)
        mean_n = np.mean(all_n, axis=0)
        mn_norm = float(np.linalg.norm(mean_n))
        if mn_norm > 1e-12:
            cos_t = max(-1.0, min(1.0, abs(float(mean_n[2]) / mn_norm)))
            normal_tilt_deg = math.degrees(math.acos(cos_t))

    plane_tilt_deg: float | None = None
    if cups_hit >= 3:
        H = np.asarray(hit_pts, dtype=np.float64)
        A = np.column_stack([H[:, 0], H[:, 1], np.ones(cups_hit, dtype=np.float64)])
        # Check rank of XY layout (only meaningful when cups span 2D, not collinear).
        if np.linalg.matrix_rank(A) >= 3:
            coef, _, _, _ = np.linalg.lstsq(A, H[:, 2], rcond=None)
            plane_tilt_deg = math.degrees(math.atan(math.hypot(float(coef[0]), float(coef[1]))))

    # For a multi-cup pad spanning 2D, plane_tilt_deg directly measures pad-vs-surface
    # perpendicularity without false positives on crowned/embossed ridges; fall back to
    # normal_tilt_deg when fewer than 3 non-collinear cups hit.
    tilt_deg = plane_tilt_deg if plane_tilt_deg is not None else normal_tilt_deg

    valid_gaps = [g for g in cup_gaps_mm if g is not None]
    mean_gap_mm = (sum(valid_gaps) / len(valid_gaps)) if valid_gaps else None
    max_gap_mm = max(valid_gaps) if valid_gaps else None
    min_gap_mm = min(valid_gaps) if valid_gaps else None

    metrics: dict[str, Any] = {
        "cups_total": n_cups,
        "cups_on_surface": cups_hit,
        "cup_gaps_mm": cup_gaps_mm,
        "mean_gap_mm": round(mean_gap_mm, 2) if mean_gap_mm is not None else None,
        "max_cup_gap_mm": round(max_gap_mm, 2) if max_gap_mm is not None else None,
        "min_cup_gap_mm": round(min_gap_mm, 2) if min_gap_mm is not None else None,
        "normal_tilt_deg": round(normal_tilt_deg, 2) if normal_tilt_deg is not None else None,
        "plane_tilt_deg": round(plane_tilt_deg, 2) if plane_tilt_deg is not None else None,
        "tilt_deg": round(tilt_deg, 2) if tilt_deg is not None else None,
    }

    reasons: list[str] = []
    if cups_hit < req_cups:
        reasons.append(f"有效吸附吸盘数 {cups_hit}/{n_cups} < {req_cups} (gaps={cup_gaps_mm}mm)")
    if tilt_deg is not None and tilt_deg > float(max_tilt_deg):
        reasons.append(
            f"吸盘倾斜角过大 tilt={tilt_deg:.1f}deg (plane={plane_tilt_deg if plane_tilt_deg is not None else -1.0:.1f}deg, "
            f"normal={normal_tilt_deg if normal_tilt_deg is not None else -1.0:.1f}deg) > max={float(max_tilt_deg):.1f}deg"
        )
    if (
        max_normal_tilt_deg is not None
        and normal_tilt_deg is not None
        and normal_tilt_deg > float(max_normal_tilt_deg)
    ):
        reasons.append(
            f"局部法向倾角过大 normal_tilt={normal_tilt_deg:.1f}deg > max={float(max_normal_tilt_deg):.1f}deg"
        )
    if max_gap_mm is not None and max_gap_mm > float(max_cup_gap_mm):
        reasons.append(f"吸盘悬空 max_gap={max_gap_mm:.2f}mm > max={float(max_cup_gap_mm):.2f}mm (gaps={cup_gaps_mm})")
    if min_gap_mm is not None and min_gap_mm < float(min_cup_gap_mm):
        reasons.append(f"吸盘穿插工件 min_gap={min_gap_mm:.2f}mm < min={float(min_cup_gap_mm):.2f}mm (gaps={cup_gaps_mm})")
    if max_mean_gap_mm is not None and mean_gap_mm is not None and mean_gap_mm > float(max_mean_gap_mm):
        reasons.append(f"吸盘平均悬浮间隙过大 mean_gap={mean_gap_mm:.2f}mm > max={float(max_mean_gap_mm):.2f}mm")

    if reasons:
        return metrics, "SUCTION_CONTACT_INVALID", "；".join(reasons)
    return metrics, None, None


__all__ = [
    "DEFAULT_YSW_E70_CUP_OFFSETS_XY",
    "ObbPrimitive",
    "ObjectSurface",
    "StaticObstacle",
    "UsdStageGeometryCache",
    "compose_pose_with_mat",
    "evaluate_clearance_sample",
    "evaluate_suction_contact",
    "get_stage_geometry_cache",
    "mat_to_pose",
    "pose_to_mat",
    "quat_xyzw_to_rotmat",
]
