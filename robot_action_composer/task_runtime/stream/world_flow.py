"""Simulation-side WorldFlow engine: full-sink recycle & empty-source replenish."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Any

from robot_action_composer.sim_backend.base import SimBackend, get_sim_backend
from robot_action_composer.task_runtime.pallet_grid import cell_center, parent_xy
from robot_action_composer.task_runtime.stream.models import (
    ItemState,
    StreamConfig,
    WorldSnapshot,
)


@dataclass
class WorldFlowResult:
    """Summary of one ``WorldFlowController.tick`` evaluation."""

    cleared_sinks: list[str] = field(default_factory=list)
    replenished_sources: list[str] = field(default_factory=list)
    moved_bodies: int = 0
    blocked_by_robot_zones: list[str] = field(default_factory=list)


class WorldFlowController:
    """Safety-zone-aware pallet swap & object-pool replenisher."""

    def __init__(
        self,
        config: StreamConfig,
        *,
        backend: SimBackend | None = None,
    ) -> None:
        self._config = config
        self._backend = backend

    def _sim(self) -> SimBackend:
        return self._backend if self._backend is not None else get_sim_backend()

    def _next_parking_position(self, occupied_slots: set[int]) -> tuple[int, tuple[float, float, float]]:
        wf = self._config.world_flow
        ox, oy, oz = wf.parking_origin
        sx, sy = wf.parking_spacing
        cols = wf.parking_cols
        idx = 0
        while idx in occupied_slots:
            idx += 1
        occupied_slots.add(idx)
        row, col = divmod(idx, cols)
        return idx, (ox + col * sx, oy + row * sy, oz)

    def _occupied_parking_indices(self, snapshot: WorldSnapshot) -> set[int]:
        wf = self._config.world_flow
        ox, oy, _oz = wf.parking_origin
        sx, sy = wf.parking_spacing
        cols = wf.parking_cols
        occupied: set[int] = set()
        for item in snapshot.items.values():
            if not item.in_parking:
                continue
            col = int(round((float(item.position[0]) - ox) / max(sx, 1e-4)))
            row = int(round((float(item.position[1]) - oy) / max(sy, 1e-4)))
            if 0 <= col < cols and row >= 0:
                px = ox + col * sx
                py = oy + row * sy
                if math.hypot(float(item.position[0]) - px, float(item.position[1]) - py) <= 0.35:
                    occupied.add(row * cols + col)
        return occupied

    def tick(self, snapshot: WorldSnapshot) -> WorldFlowResult:
        """Clear full sink pallets & replenish depleted source pallets when robot is safe."""
        result = WorldFlowResult()
        wf = self._config.world_flow
        if not wf.enabled:
            return result

        occupied_park_slots = self._occupied_parking_indices(snapshot)
        recycled_items: list[ItemState] = [
            it for it in snapshot.items.values() if it.in_parking
        ]
        body_moves: dict[str, dict[str, Any]] = {}

        # 1) Identify depleted sources first vs full sinks; compute available pool items.
        # Clear full sinks first so recycled crates become immediately available if a source is empty.
        cleared_prim_set: set[str] = set()
        for zone in self._config.sinks:
            occ = snapshot.pallets.get(zone.zone_id)
            if occ is None or occ.count < zone.effective_recycle_at:
                continue
            if occ.robot_distance_m < zone.safety_radius_m:
                result.blocked_by_robot_zones.append(zone.zone_id)
                continue
            sink_items = occ.all_items()
            for item in sink_items:
                _idx, park_pos = self._next_parking_position(occupied_park_slots)
                body_moves[item.prim_path] = {
                    "prim": item.prim_path,
                    "position": [float(park_pos[0]), float(park_pos[1]), float(park_pos[2])],
                    "orientation": [0.0, 0.0, 0.0, 1.0],
                }
                recycled_items.append(item)
                cleared_prim_set.add(item.prim_path)
            result.cleared_sinks.append(zone.zone_id)

        # 2) Replenish empty or low sources from parking / freshly cleared items.
        pool_iter = iter(recycled_items)
        item_h = float(self._config.items.item_height)
        jitter = wf.replenish_jitter_xy
        for zone in self._config.sources:
            occ = snapshot.pallets.get(zone.zone_id)
            if occ is None or occ.count > zone.replenish_below_count:
                continue
            if occ.robot_distance_m < zone.safety_radius_m:
                result.blocked_by_robot_zones.append(zone.zone_id)
                continue

            geom = occ.geometry
            slots = occ.ordered_slots()
            target_layers = max(1, min(zone.replenish_layers, zone.max_layers))
            placed_any = False
            for layer in range(target_layers):
                for slot in slots:
                    existing = occ.stacks.get(slot) or []
                    if len(existing) > layer:
                        continue
                    try:
                        item = next(pool_iter)
                    except StopIteration:
                        break
                    lx, ly = cell_center(geom.frame, zone.layout, slot)
                    wx, wy = parent_xy(geom.frame, (lx, ly))
                    if jitter > 0.0:
                        wx += random.uniform(-jitter, jitter)
                        wy += random.uniform(-jitter, jitter)
                    wz = geom.top_z + layer * item_h + 0.005
                    # Overwrite parking move if this item was cleared in the same tick.
                    body_moves[item.prim_path] = {
                        "prim": item.prim_path,
                        "position": [float(wx), float(wy), float(wz)],
                        "orientation": [0.0, 0.0, 0.0, 1.0],
                    }
                    placed_any = True
            if placed_any:
                result.replenished_sources.append(zone.zone_id)

        if body_moves:
            moves = list(body_moves.values())
            self._sim().set_body_poses_world(
                moves,
                zero_velocity=True,
                settle_seconds=wf.settle_seconds,
            )
            result.moved_bodies = len(moves)
            print(
                f"[WorldFlow] moved={result.moved_bodies} "
                f"cleared_sinks={result.cleared_sinks} "
                f"replenished_sources={result.replenished_sources}"
            )
        return result
