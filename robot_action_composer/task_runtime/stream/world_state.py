"""Live world-state observer mapping tracked items onto pallet grids."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from fnmatch import fnmatch
import math
import threading
import time
from typing import Any

from robot_action_composer.sim_backend.base import QuatXyzw, SimBackend, Vec3, get_sim_backend
from robot_action_composer.task_runtime.object_binding import normalize_prim_path, resolve_object_prim_path
from robot_action_composer.task_runtime.pallet_grid import (
    cell_center,
    cell_containing,
    edge_prim_path,
    pallet_frame_from_edges,
    parent_xy,
)
from robot_action_composer.task_runtime.stream.models import (
    ItemState,
    PalletGeometry,
    PalletOccupancy,
    PalletZoneSpec,
    StreamConfig,
    WorkzoneSpec,
    WorldSnapshot,
    parking_slot_index,
)


def _quat_z_cos(quat_xyzw: QuatXyzw) -> float:
    """Cosine between local +Z and world +Z for unit/near-unit quaternion ``xyzw``."""
    qx, qy, qz, qw = (
        float(quat_xyzw[0]),
        float(quat_xyzw[1]),
        float(quat_xyzw[2]),
        float(quat_xyzw[3]),
    )
    n2 = qx * qx + qy * qy + qz * qz + qw * qw
    if n2 < 1e-12:
        return 1.0
    inv_n2 = 1.0 / n2
    return 1.0 - 2.0 * (qx * qx + qy * qy) * inv_n2


def waybill_world_normal(quat_xyzw: QuatXyzw, local_axis: Vec3 = (0.0, 0.0, 1.0)) -> Vec3:
    """Rotate ``local_axis`` by quaternion ``xyzw`` into world coordinates."""
    qx, qy, qz, qw = (
        float(quat_xyzw[0]),
        float(quat_xyzw[1]),
        float(quat_xyzw[2]),
        float(quat_xyzw[3]),
    )
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        ax, ay, az = float(local_axis[0]), float(local_axis[1]), float(local_axis[2])
        an = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
        return (ax / an, ay / an, az / an)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    ax, ay, az = float(local_axis[0]), float(local_axis[1]), float(local_axis[2])
    an = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
    ax, ay, az = ax / an, ay / an, az / an
    # v' = v + 2*w*(q_xyz x v) + 2*(q_xyz x (q_xyz x v))
    tx = 2.0 * (qy * az - qz * ay)
    ty = 2.0 * (qz * ax - qx * az)
    tz = 2.0 * (qx * ay - qy * ax)
    rx = ax + qw * tx + (qy * tz - qz * ty)
    ry = ay + qw * ty + (qz * tx - qx * tz)
    rz = az + qw * tz + (qx * ty - qy * tx)
    return (rx, ry, rz)


def point_in_workzone(pos: Vec3, wz: WorkzoneSpec) -> bool:
    """Check whether world point ``pos`` lies inside ``wz`` ROI and outside its exclude box."""
    x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    if not (wz.roi_x[0] <= x <= wz.roi_x[1] and wz.roi_y[0] <= y <= wz.roi_y[1] and wz.roi_z[0] <= z <= wz.roi_z[1]):
        return False
    if wz.exclude_oriented_box is not None:
        ox, oy, yaw, umin, umax, vmin, vmax = wz.exclude_oriented_box
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = x - ox, y - oy
        u = c * dx + s * dy
        v = -s * dx + c * dy
        if umin <= u <= umax and vmin <= v <= vmax:
            return False
    return True


def _yaw_from_quat_xyzw(q: QuatXyzw) -> float:
    x, y, z, w = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _classify_category(name: str, rules: Mapping[str, str]) -> str:
    lower = name.lower()
    for token, cat in rules.items():
        if token.lower() in lower:
            return str(cat)
    return "default"


class WorldStateObserver:
    """Observes live robot pose, item poses, and pallet grid occupancy via :class:`SimBackend`."""

    def __init__(
        self,
        config: StreamConfig,
        *,
        objects: Mapping[str, Any] | None,
        base_link_entity_path: str,
        backend: SimBackend | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._config = config
        self._objects = objects or {}
        self._base_link_entity_path = normalize_prim_path(base_link_entity_path)
        self._backend = backend
        self._clock_fn = clock_fn or time.monotonic
        self._geometries: dict[str, PalletGeometry] | None = None
        self._tracked_items: list[tuple[str, str, str]] | None = None  # (key, prim_path, category)
        self._settled_since: dict[str, float] = {}
        self._obs_lock = threading.Lock()

    def _sim(self) -> SimBackend:
        return self._backend if self._backend is not None else get_sim_backend()

    def _item_size_from_objects(self, key: str) -> Vec3 | None:
        entry = self._objects.get(key)
        if isinstance(entry, Mapping):
            raw = entry.get("size")
            if isinstance(raw, (list, tuple)) and len(raw) == 3:
                return (float(raw[0]), float(raw[1]), float(raw[2]))
        return None

    def _ensure_pallet_geometries(self) -> dict[str, PalletGeometry]:
        if self._geometries is not None:
            return self._geometries
        if self._config.mode == "workzone":
            self._geometries = {}
            return self._geometries
        sim = self._sim()
        geoms: dict[str, PalletGeometry] = {}
        for zone in (*self._config.sources, *self._config.sinks):
            pallet_path = resolve_object_prim_path(
                {"object_key": zone.object_key},
                objects=self._objects,
                required=True,
                label=f"stream.zone({zone.zone_id})",
            )
            assert pallet_path
            edges: dict[str, tuple[float, float]] = {}
            for side in ("+x", "-x", "+y", "-y"):
                ep, _ = sim.get_entity_pose_world(edge_prim_path(pallet_path, side))
                edges[side] = (float(ep[0]), float(ep[1]))
            frame = pallet_frame_from_edges(edges["+x"], edges["-x"], edges["+y"], edges["-y"])
            top_pos, _ = sim.get_entity_pose_world(f"{pallet_path.rstrip('/')}/top")
            geoms[zone.zone_id] = PalletGeometry(
                zone=zone,
                prim_path=pallet_path,
                frame=frame,
                top_z=float(top_pos[2]),
            )
        self._geometries = geoms
        return geoms

    def _ensure_tracked_items(self) -> list[tuple[str, str, str]]:
        if self._tracked_items is not None:
            return self._tracked_items
        sim = self._sim()
        items_cfg = self._config.items
        by_prim: dict[str, tuple[str, str, str]] = {}

        for raw in items_cfg.explicit_items:
            prim = normalize_prim_path(str(raw.get("prim_path") or raw.get("object_prim_path") or ""))
            if not prim:
                continue
            key = str(raw.get("key") or raw.get("object_key") or prim.rsplit("/", 1)[-1]).strip()
            cat = str(
                raw.get("category") or _classify_category(key, items_cfg.category_rules)
            ).strip()
            by_prim[prim] = (key, prim, cat)

        if items_cfg.prim_prefix:
            prefix = normalize_prim_path(items_cfg.prim_prefix)
            listing = sim.list_prims(prefix, limit=256)
            links = listing.get("links") or []
            prefix_slash = prefix.rstrip("/") + "/"
            for raw_link in links:
                prim = normalize_prim_path(raw_link)
                if not prim.startswith(prefix_slash):
                    continue
                leaf = prim.rsplit("/", 1)[-1]
                if not fnmatch(leaf, items_cfg.name_pattern):
                    continue
                if prim not in by_prim:
                    cat = _classify_category(leaf, items_cfg.category_rules)
                    by_prim[prim] = (leaf, prim, cat)

        if not by_prim:
            raise RuntimeError(
                "WorldStateObserver found zero tracked items "
                f"(prefix={items_cfg.prim_prefix!r}, pattern={items_cfg.name_pattern!r})"
            )

        self._tracked_items = sorted(by_prim.values(), key=lambda t: t[0])
        return self._tracked_items

    @property
    def pallet_geometries(self) -> dict[str, PalletGeometry]:
        return self._ensure_pallet_geometries()

    def _classify_pallet_placement(
        self,
        geoms: Mapping[str, PalletGeometry],
        pos: Vec3,
    ) -> tuple[str | None, tuple[int, int] | None, int | None]:
        item_h = max(0.05, float(self._config.items.item_height))
        for zone_id, geom in geoms.items():
            zone = geom.zone
            if pos[2] < geom.top_z - 0.08:
                continue
            max_z = geom.top_z + (zone.max_layers + 0.75) * item_h
            if pos[2] > max_z:
                continue
            try:
                slot = cell_containing(
                    geom.frame,
                    zone.layout,
                    (float(pos[0]), float(pos[1])),
                    margin_m=zone.grid_margin_m,
                )
            except ValueError:
                continue
            layer = max(0, int(round((float(pos[2]) - geom.top_z) / item_h)))
            return zone_id, slot, layer
        return None, None, None

    def observe(self) -> WorldSnapshot:
        """Capture one atomic snapshot of robot, tracked items, and pallet occupancy."""
        with self._obs_lock:
            return self._observe_unlocked()

    def _observe_unlocked(self) -> WorldSnapshot:
        sim = self._sim()
        geoms = self._ensure_pallet_geometries()
        tracked = self._ensure_tracked_items()

        robot_pos, robot_quat = sim.get_entity_pose_world(self._base_link_entity_path)
        robot_xy = (float(robot_pos[0]), float(robot_pos[1]))
        robot_yaw = _yaw_from_quat_xyzw(robot_quat)

        prim_list = [prim for _k, prim, _c in tracked]
        raw_poses = sim.get_entity_poses_world(prim_list)

        wf = self._config.world_flow
        wz = self._config.workzone if self._config.mode == "workzone" else None
        now = float(self._clock_fn())
        stacks_by_zone: dict[str, dict[tuple[int, int], list[ItemState]]] = {
            zid: {} for zid in geoms
        }
        items_map: dict[str, ItemState] = {}

        for key, prim, category in tracked:
            if prim not in raw_poses:
                continue
            pos, quat, speed = raw_poses[prim]
            upright = _quat_z_cos(quat) >= self._config.items.upright_cos_min
            settled_s = 0.0
            if wz is not None:
                in_wz = point_in_workzone(pos, wz)
                zone_id = wz.zone_id if in_wz else None
                slot, layer = ((0, 0), 0) if in_wz else (None, None)
                if in_wz and speed <= self._config.items.settled_speed_max:
                    t0 = self._settled_since.get(key)
                    if t0 is None:
                        self._settled_since[key] = now
                        settled_s = 0.0
                    else:
                        settled_s = max(0.0, now - t0)
                else:
                    self._settled_since.pop(key, None)
                in_parking = False
            else:
                zone_id, slot, layer = self._classify_pallet_placement(geoms, pos)
                # Off-pallet items sitting on a parking grid cell are pool inventory; a crate knocked onto
                # the floor elsewhere is not.
                in_parking = (
                    zone_id is None
                    and wf.enabled
                    and upright
                    and speed <= self._config.items.settled_speed_max
                    and parking_slot_index(wf, pos) is not None
                )
            state = ItemState(
                key=key,
                prim_path=prim,
                category=category,
                position=pos,
                orientation=quat,
                linear_speed=speed,
                upright=upright,
                zone_id=zone_id,
                slot=slot,
                layer=layer,
                in_parking=in_parking,
                settled_s=settled_s,
                size=self._item_size_from_objects(key),
            )
            items_map[key] = state
            if wz is None and zone_id is not None and slot is not None:
                stacks_by_zone[zone_id].setdefault(slot, []).append(state)

        # Sort stacks bottom-to-top by Z and assign clean contiguous stack layer indices.
        pallets: dict[str, PalletOccupancy] = {}
        for zone_id, geom in geoms.items():
            raw_stacks = stacks_by_zone[zone_id]
            clean_stacks: dict[tuple[int, int], list[ItemState]] = {}
            for slot, slot_items in raw_stacks.items():
                ordered = sorted(slot_items, key=lambda it: float(it.position[2]))
                reindexed: list[ItemState] = []
                for idx, it in enumerate(ordered):
                    updated = ItemState(
                        key=it.key,
                        prim_path=it.prim_path,
                        category=it.category,
                        position=it.position,
                        orientation=it.orientation,
                        linear_speed=it.linear_speed,
                        upright=it.upright,
                        zone_id=it.zone_id,
                        slot=it.slot,
                        layer=idx,
                        in_parking=it.in_parking,
                    )
                    reindexed.append(updated)
                    items_map[it.key] = updated
                clean_stacks[slot] = reindexed

            robot_dist = math.hypot(
                robot_xy[0] - geom.frame.center[0],
                robot_xy[1] - geom.frame.center[1],
            )
            pallets[zone_id] = PalletOccupancy(
                geometry=geom,
                stacks=clean_stacks,
                robot_distance_m=robot_dist,
            )

        return WorldSnapshot(
            robot_xy=robot_xy,
            robot_yaw=robot_yaw,
            items=items_map,
            pallets=pallets,
        )

    def verify_item_in_slot(
        self,
        snapshot: WorldSnapshot,
        *,
        item_key: str,
        sink_zone_id: str,
        expected_slot: tuple[int, int],
        expected_layer: int,
    ) -> tuple[bool, str]:
        """Verify placed item landed upright in the target pallet slot and layer."""
        item = snapshot.items.get(item_key)
        if item is None:
            return False, f"item {item_key!r} missing from snapshot"
        if not item.upright:
            return False, f"item {item_key!r} tipped over (not upright)"
        if item.zone_id != sink_zone_id:
            return (
                False,
                f"item {item_key!r} zone={item.zone_id!r}, expected {sink_zone_id!r} "
                f"(pos=({item.position[0]:.3f},{item.position[1]:.3f},{item.position[2]:.3f}))",
            )

        occ = snapshot.pallets[sink_zone_id]
        geom = occ.geometry
        cx, cy = parent_xy(geom.frame, cell_center(geom.frame, geom.zone.layout, expected_slot))
        dx = float(item.position[0]) - cx
        dy = float(item.position[1]) - cy
        err_xy = math.hypot(dx, dy)
        expected_z = geom.top_z + expected_layer * float(self._config.items.item_height)
        err_z = abs(float(item.position[2]) - expected_z)
        pol = self._config.policy
        if err_xy > pol.verify_tol_xy:
            return (
                False,
                f"item {item_key!r} XY offset {err_xy:.3f}m > {pol.verify_tol_xy:.3f}m "
                f"(actual_slot={item.slot}, expected={expected_slot})",
            )
        if err_z > pol.verify_tol_z:
            return (
                False,
                f"item {item_key!r} Z offset {err_z:.3f}m > {pol.verify_tol_z:.3f}m "
                f"(z={item.position[2]:.3f}, expected={expected_z:.3f})",
            )
        return True, f"slot={list(expected_slot)} layer={expected_layer} err_xy={err_xy:.3f}m err_z={err_z:.3f}m"

    def verify_workzone_outcome(
        self,
        snapshot: WorldSnapshot,
        *,
        item_key: str,
        wz: WorkzoneSpec,
    ) -> tuple[bool, str]:
        """Verify processed workzone item left the workbench upright with waybill UP."""
        item = snapshot.items.get(item_key)
        if item is None:
            return False, f"item {item_key!r} missing from snapshot"
        if float(item.position[2]) < 0.40:
            return False, f"item {item_key!r} dropped to floor (z={item.position[2]:.3f}m)"
        if wz.verify_left_workzone and point_in_workzone(item.position, wz):
            return (
                False,
                f"item {item_key!r} still inside workzone {wz.zone_id!r} "
                f"(pos=({item.position[0]:.3f},{item.position[1]:.3f},{item.position[2]:.3f}))",
            )
        wn = waybill_world_normal(item.orientation, wz.waybill_local_axis)
        cos_z = float(wn[2])
        if wz.verify_waybill_up and cos_z < wz.verify_waybill_cos_min:
            return (
                False,
                f"item {item_key!r} waybill not facing up (cos_z={cos_z:+.3f} < {wz.verify_waybill_cos_min:.2f})",
            )
        return True, f"left_workzone=True waybill_cos_z={cos_z:+.3f} pos=({item.position[0]:.3f},{item.position[1]:.3f},{item.position[2]:.3f})"
