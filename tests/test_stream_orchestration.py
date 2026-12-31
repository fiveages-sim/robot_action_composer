"""Unit tests for Phase 1 & Phase 2 streaming crate/pallet orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import pytest

from robot_action_composer.sim_backend.base import QuatXyzw, Vec3
from robot_action_composer.task_runtime.stream import (
    StreamScheduler,
    WorldFlowController,
    WorldStateObserver,
    build_job_runtime,
    compute_bimanual_crate_pick_binding,
    parse_stream_config,
    render_template_value,
    run_stream_task,
)


class FakeSimBackend:
    """In-memory mock SimBackend simulating two 2x2 pallets, 16 crates, and a robot."""

    name = "fake"

    def __init__(self) -> None:
        self.poses: dict[str, tuple[Vec3, QuatXyzw, float]] = {}
        self.static_prims: dict[str, tuple[Vec3, QuatXyzw]] = {}
        self.set_body_calls: list[list[dict[str, Any]]] = []

        # Robot starting at (-2.3, 1.3, 0.04)
        self.robot_prim = "/World/FiveAges_W2/Linkhou_S2/base_footprint"
        self.poses[self.robot_prim] = ((-2.3, 1.3, 0.04), (0.0, 0.0, 0.0, 1.0), 0.0)

        # Pallet A (source) centered at (0, 0), half_x=0.6, half_y=0.4, top_z=0.15
        self._add_pallet("/World/default/pallet", (0.0, 0.0, 0.15))
        # Pallet B (sink) centered at (0, 2.867), top_z=0.15
        self._add_pallet("/World/default/pallet_01", (0.0, 2.867, 0.15))
        # Optional Pallet C centered at (2.5, 2.867), top_z=0.15
        self._add_pallet("/World/default/pallet_02", (2.5, 2.867, 0.15))

        # Populate 16 crates on source pallet (2x2 x 4 layers)
        crate_specs = [
            # layer 0 (z = 0.15)
            ("crate_yellow", 0.3, 0.2, 0.15),
            ("crate_gray", -0.3, 0.2, 0.15),
            ("crate_blue", 0.3, -0.2, 0.15),
            ("crate_blue_03", -0.3, -0.2, 0.15),
            # layer 1 (z = 0.38)
            ("crate_yellow_01", 0.3, 0.2, 0.38),
            ("crate_gray_01", -0.3, 0.2, 0.38),
            ("crate_blue_01", 0.3, -0.2, 0.38),
            ("crate_gray_03", -0.3, -0.2, 0.38),
            # layer 2 (z = 0.61)
            ("crate_yellow_02", 0.3, 0.2, 0.61),
            ("crate_gray_02", -0.3, 0.2, 0.61),
            ("crate_blue_02", 0.3, -0.2, 0.61),
            ("crate_yellow_03", -0.3, -0.2, 0.61),
            # layer 3 (z = 0.84)
            ("crate_yellow_04", 0.3, 0.2, 0.84),
            ("crate_gray_04", -0.3, 0.2, 0.84),
            ("crate_blue_04", 0.3, -0.2, 0.84),
            ("crate_yellow_05", -0.3, -0.2, 0.84),
        ]
        self.crate_links: list[str] = []
        for name, x, y, z in crate_specs:
            prim = f"/World/default/crates/{name}"
            self.crate_links.append(prim)
            self.poses[prim] = ((x, y, z), (0.0, 0.0, 0.0, 1.0), 0.0)

    def _add_pallet(self, root: str, center_top: Vec3) -> None:
        cx, cy, tz = center_top
        id_q: QuatXyzw = (0.0, 0.0, 0.0, 1.0)
        self.static_prims[f"{root}/edge_mid_pos_x"] = ((cx + 0.6, cy, tz), id_q)
        self.static_prims[f"{root}/edge_mid_neg_x"] = ((cx - 0.6, cy, tz), id_q)
        self.static_prims[f"{root}/edge_mid_pos_y"] = ((cx, cy + 0.4, tz), id_q)
        self.static_prims[f"{root}/edge_mid_neg_y"] = ((cx, cy - 0.4, tz), id_q)
        self.static_prims[f"{root}/top"] = ((cx, cy, tz), id_q)

    def get_entity_pose_world(self, entity: str, **_kw: Any) -> tuple[Vec3, QuatXyzw]:
        if entity in self.static_prims:
            return self.static_prims[entity]
        if entity in self.poses:
            pos, quat, _spd = self.poses[entity]
            return pos, quat
        raise KeyError(f"Unknown entity {entity!r}")

    def list_prims(self, prefix: str = "/World", **_kw: Any) -> dict[str, list[str]]:
        links = [p for p in self.crate_links if p.startswith(prefix)]
        return {"links": links, "prims": list(links)}

    def get_entity_poses_world(
        self,
        entities: Sequence[str] | None = None,
        *,
        prefix: str | None = None,
        **_kw: Any,
    ) -> dict[str, tuple[Vec3, QuatXyzw, float]]:
        targets = list(entities) if entities is not None else [
            p for p in self.crate_links if not prefix or p.startswith(prefix)
        ]
        return {p: self.poses[p] for p in targets}

    def set_body_poses_world(
        self,
        bodies: Sequence[Mapping[str, Any]],
        *,
        zero_velocity: bool = True,
        settle_seconds: float = 0.1,
        **_kw: Any,
    ) -> dict[str, Any]:
        del zero_velocity, settle_seconds
        batch = [dict(b) for b in bodies]
        self.set_body_calls.append(batch)
        for b in batch:
            prim = str(b["prim"])
            pos = tuple(float(v) for v in b["position"])
            ori = tuple(float(v) for v in (b.get("orientation") or (0.0, 0.0, 0.0, 1.0)))
            self.poses[prim] = (pos, ori, 0.0)  # type: ignore[assignment]
        return {"ok": True, "updated": len(batch), "sim_time": 1.0, "settle_steps": 1}


def _sample_task_entry() -> dict[str, Any]:
    return {
        "task_key": "stream_pallet_transfer",
        "runtime_defaults": {
            "base_link_entity_path": "/World/FiveAges_W2/Linkhou_S2/base_footprint",
            "max_stage_duration": 10.0,
            "pose_tol_pos": 0.01,
            "pose_tol_ori": 0.03,
        },
        "objects": {
            "pallet": {"object_prim_path": "/World/default/pallet"},
            "pallet_01": {"object_prim_path": "/World/default/pallet_01"},
            "pallet_02": {"object_prim_path": "/World/default/pallet_02"},
        },
        "task_queue": [
            {"skill": "nav.navigate_to_pallet", "id": "nav_to_pallet"},
            {"skill": "single_arm.pick", "id": "first_pick"},
            {"skill": "dual_arm.place_on_pallet", "id": "place_on_sink"},
        ],
        "skill_defaults": {
            "nav_to_pallet": {
                "object_key": "${source_object_key}",
                "approach_side": "${pick_side}",
                "slot": "${pick_slot}",
                "layout": "${source_layout}",
                "approach_distance": 0.5,
            },
            "first_pick": {
                "arm": "${first_arm}",
                "object_key": "${item_key}",
                "grasp_id": "${first_grasp_id}",
                "object_position_offset": "${first_object_offset}",
                "prepare_offset": "${first_prepare_offset}",
                "ee_base_orientation": "${pick_ee_base_orientation}",
            },
            "place_on_sink": {
                "object_key": "${sink_object_key}",
                "crate_object_key": "${item_key}",
                "layout": "${sink_layout}",
                "slot": "${place_slot}",
                "layer": "${place_layer}",
                "crate_height": "${crate_height}",
            },
        },
        "stream": {
            "items": {
                "prim_prefix": "/World/default/crates",
                "name_pattern": "crate_*",
                "grasps": {"handle_01": "handle_01", "handle_02": "handle_02"},
                "category_rules": {"gray": "crate_gray", "yellow": "crate_yellow", "blue": "crate_blue"},
                "item_height": 0.23,
            },
            "sources": [
                {
                    "zone_id": "pallet",
                    "object_key": "pallet",
                    "layout": "2x2",
                    "max_layers": 4,
                    "approach_sides": ["+y", "-y"],
                    "safety_radius_m": 1.45,
                    "replenish_below_count": 0,
                    "replenish_layers": 1,
                }
            ],
            "sinks": [
                {
                    "zone_id": "pallet_01",
                    "object_key": "pallet_01",
                    "layout": "2x2",
                    "max_layers": 1,
                    "approach_sides": ["-y", "+y"],
                    "safety_radius_m": 1.45,
                    "recycle_at_count": 4,
                    "slot_order": ((1, 0), (0, 0), (1, 1), (0, 1)),
                }
            ],
            "policy": {
                "pick_order": "top_layer_first",
                "routing": "fill_first",
                "max_jobs": None,
                "verify_placement": True,
                "park_pose_world": (-1.8, 1.4, 0.0),
            },
            "world_flow": {
                "enabled": True,
                "parking_origin": (7.5, 8.0, 0.02),
                "parking_spacing": (0.9, 0.7),
                "parking_cols": 4,
                "settle_seconds": 0.05,
            },
        },
        "scene_presets": {
            "default": {"skill_params": {}},
            "fast_cycle": {
                "skill_params": {},
                "stream": {
                    "sinks": [
                        {
                            "zone_id": "pallet_01",
                            "object_key": "pallet_01",
                            "layout": "2x2",
                            "max_layers": 1,
                            "approach_sides": ["-y", "+y"],
                            "safety_radius_m": 1.45,
                            "recycle_at_count": 2,
                            "slot_order": ((1, 0), (0, 0), (1, 1), (0, 1)),
                        }
                    ]
                },
            },
        },
    }


def test_parse_stream_config_scene_override_and_max_jobs() -> None:
    entry = _sample_task_entry()
    cfg = parse_stream_config(entry, scene="fast_cycle", max_jobs_override=3)
    assert cfg.sinks[0].effective_recycle_at == 2
    assert cfg.policy.max_jobs == 3
    assert cfg.world_flow.enabled is True
    assert cfg.sinks[0].slot_order == ((1, 0), (0, 0), (1, 1), (0, 1))


def test_world_state_observer_and_scheduler_pick_order() -> None:
    entry = _sample_task_entry()
    cfg = parse_stream_config(entry, scene="default")
    sim = FakeSimBackend()
    obs = WorldStateObserver(
        cfg,
        objects=entry["objects"],
        base_link_entity_path=sim.robot_prim,
        backend=sim,
    )
    snap = obs.observe()
    src = snap.pallets["pallet"]
    sink = snap.pallets["pallet_01"]
    assert src.count == 16
    assert sink.count == 0
    assert snap.items["crate_gray_04"].slot == (0, 1)
    assert snap.items["crate_gray_04"].layer == 3
    assert snap.items["crate_gray_04"].category == "crate_gray"

    sched = StreamScheduler(cfg)
    job1 = sched.next_job(snap, 1)
    assert job1 is not None
    assert job1.item.key == "crate_gray_04"
    assert job1.pick_slot == (0, 1)
    assert job1.pick_layer == 3
    assert job1.place_slot == (1, 0)
    assert job1.place_layer == 0
    assert job1.bindings["pick_side"] == "+y"
    assert job1.bindings["first_arm"] == "right"
    assert job1.bindings["first_grasp_id"] == "handle_02"
    assert job1.bindings["second_arm"] == "left"
    assert job1.bindings["second_grasp_id"] == "handle_01"

    # Simulate gray_04 moved to pallet_01 -> next job picks yellow_04 (+y, left-first!)
    sim.poses["/World/default/crates/crate_gray_04"] = ((0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    snap2 = obs.observe()
    ok, _msg = obs.verify_item_in_slot(
        snap2,
        item_key="crate_gray_04",
        sink_zone_id="pallet_01",
        expected_slot=(1, 0),
        expected_layer=0,
    )
    assert ok is True

    job2 = sched.next_job(snap2, 2)
    assert job2 is not None
    assert job2.item.key == "crate_yellow_04"
    assert job2.pick_slot == (1, 1)
    assert job2.bindings["pick_side"] == "+y"
    assert job2.bindings["first_arm"] == "left"
    assert job2.bindings["first_grasp_id"] == "handle_01"
    assert job2.bindings["second_arm"] == "right"
    assert job2.bindings["second_grasp_id"] == "handle_02"
    assert job2.place_slot == (0, 0)


def test_bimanual_binding_neg_y_approach_and_template_rendering() -> None:
    b = compute_bimanual_crate_pick_binding(
        pick_side="-y",
        pick_slot=(1, 0),
        source_layout=(2, 2),
        pick_layer=2,
        place_side="-y",
        place_slot=(1, 0),
        place_layer=1,
        item_key="crate_blue_04",
        source_object_key="pallet",
        sink_object_key="pallet_01",
        source_layout_str="2x2",
        sink_layout_str="2x2",
        item_height=0.23,
    )
    assert b["first_arm"] == "right"
    assert b["first_grasp_id"] == "handle_01"
    assert b["first_object_offset"] == [0.011, 0.0, 0.0]
    assert b["second_arm"] == "left"
    assert b["second_grasp_id"] == "handle_02"
    assert b["pick_ee_base_orientation"] == [0.0, 0.0, 1.0, 0.0]
    assert b["pre_pick_body_positions"] == [-0.65, -1.3, -0.65, 0.0]
    assert b["place_fold_waist_positions"] == [-1.0, -2.0, -1.0, 0.0]

    rendered = render_template_value({"slot": "${pick_slot}", "tag": "item_${item_key}"}, b)
    assert rendered == {"slot": [1, 0], "tag": "item_crate_blue_04"}
    assert isinstance(rendered["slot"], list)

    entry = _sample_task_entry()
    cfg = parse_stream_config(entry, scene="default")
    sim = FakeSimBackend()
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    job = StreamScheduler(cfg).next_job(obs.observe(), 1)
    assert job is not None
    runtime, merged_queue = build_job_runtime(entry, scene="default", job=job, item_pool=cfg.items)
    assert runtime.active_object == "crate_gray_04"
    assert merged_queue[1]["params"]["arm"] == "right"
    assert merged_queue[1]["params"]["grasp_id"] == "handle_02"
    assert merged_queue[2]["params"]["slot"] == [1, 0]


def test_by_category_multi_pallet_routing() -> None:
    entry = _sample_task_entry()
    entry["stream"]["sinks"] = [
        {"zone_id": "pallet_01", "object_key": "pallet_01", "layout": "2x2", "max_layers": 2},
        {"zone_id": "pallet_02", "object_key": "pallet_02", "layout": "2x2", "max_layers": 2},
    ]
    entry["stream"]["policy"]["routing"] = "by_category"
    entry["stream"]["policy"]["category_map"] = {
        "crate_gray": "pallet_01",
        "crate_yellow": "pallet_02",
    }
    cfg = parse_stream_config(entry, scene="default")
    sim = FakeSimBackend()
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    sched = StreamScheduler(cfg)

    snap1 = obs.observe()
    j1 = sched.next_job(snap1, 1)
    assert j1 is not None and j1.item.key == "crate_gray_04"
    assert j1.sink_zone.zone_id == "pallet_01"

    sim.poses["/World/default/crates/crate_gray_04"] = ((0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    snap2 = obs.observe()
    j2 = sched.next_job(snap2, 2)
    assert j2 is not None and j2.item.key == "crate_yellow_04"
    assert j2.sink_zone.zone_id == "pallet_02"


def test_world_flow_safety_zone_clear_and_replenish() -> None:
    entry = _sample_task_entry()
    cfg = parse_stream_config(entry, scene="fast_cycle")
    sim = FakeSimBackend()
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    wf = WorldFlowController(cfg, backend=sim)

    # Move two crates to sink and park robot inside sink safety radius -> must block clear
    sim.poses["/World/default/crates/crate_gray_04"] = ((0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    sim.poses["/World/default/crates/crate_yellow_04"] = ((-0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    sim.poses[sim.robot_prim] = ((0.0, 2.0, 0.04), (0.0, 0.0, 0.0, 1.0), 0.0)
    res_blocked = wf.tick(obs.observe())
    assert res_blocked.moved_bodies == 0
    assert "pallet_01" in res_blocked.blocked_by_robot_zones

    # Also empty remaining source crates into parking, move robot far away, verify clear + replenish
    sim.poses[sim.robot_prim] = ((-2.3, 1.3, 0.04), (0.0, 0.0, 0.0, 1.0), 0.0)
    res_clear = wf.tick(obs.observe())
    assert res_clear.cleared_sinks == ["pallet_01"]
    assert res_clear.moved_bodies == 2
    assert obs.observe().pallets["pallet_01"].count == 0


def test_in_parking_requires_a_parking_cell() -> None:
    entry = _sample_task_entry()
    cfg = parse_stream_config(entry, scene="default")
    sim = FakeSimBackend()
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    q = (0.0, 0.0, 0.0, 1.0)
    sim.poses["/World/default/crates/crate_gray_04"] = ((7.5 + 0.9, 8.0 + 0.7, 0.02), q, 0.0)
    # Knocked onto the floor next to the source pallet, within 10 m of parking_origin.
    sim.poses["/World/default/crates/crate_yellow_04"] = ((1.2, 0.0, 0.0), q, 0.0)
    # Between two parking cells.
    sim.poses["/World/default/crates/crate_blue_04"] = ((7.5 + 0.45, 8.0, 0.02), q, 0.0)
    snap = obs.observe()
    assert snap.items["crate_gray_04"].in_parking
    assert not snap.items["crate_yellow_04"].in_parking
    assert not snap.items["crate_blue_04"].in_parking


@dataclass
class _DummySimTime:
    t: float = 0.0

    def now_seconds(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += float(dt)

    def shutdown(self) -> None:
        return None


class _DummyInterface:
    def __init__(self, sim: FakeSimBackend) -> None:
        self.sim = sim
        self.fsm_commands: list[Any] = []
        self.nav_calls: list[tuple[float, float, float]] = []

    def send_fsm_command(self, cmd: Any) -> None:
        self.fsm_commands.append(cmd)

    def navigate_to_pose(self, x: float, y: float, yaw: float, **_kw: Any) -> bool:
        self.nav_calls.append((x, y, yaw))
        # Move robot to world park pose directly in mock sim
        self.sim.poses[self.sim.robot_prim] = ((-1.8, 1.4, 0.04), (0.0, 0.0, 0.0, 1.0), 0.0)
        return True

    def lookup_transform(self, *_args: Any, **_kw: Any) -> None:
        return None


def test_run_stream_task_fast_cycle_full_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    entry = _sample_task_entry()
    sim = FakeSimBackend()
    iface = _DummyInterface(sim)
    sim_time = _DummySimTime()

    # Use monkeypatched get_entity_pose_world_service for park-pose helper in runner.
    import robot_action_composer.task_runtime.stream.runner as stream_runner

    monkeypatch.setattr(
        stream_runner,
        "get_entity_pose_world_service",
        lambda p: sim.get_entity_pose_world(p),
    )

    cfg = parse_stream_config(entry, scene="fast_cycle", max_jobs_override=3)
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    wf = WorldFlowController(cfg, backend=sim)

    def fake_executor(*, runtime: Any, blocks: Any, **_kw: Any) -> None:
        item_key = runtime.active_object
        place_block = blocks[-1]["params"]
        slot = tuple(place_block["slot"])
        layer = int(place_block["layer"])
        # Simulate placing onto pallet_01 center of target slot, robot left near pallet_01 (inside 1.45m)
        cx = -0.3 if slot[0] == 0 else 0.3
        cy = 2.867 + (-0.2 if slot[1] == 0 else 0.2)
        cz = 0.15 + layer * 0.23
        sim.poses[f"/World/default/crates/{item_key}"] = ((cx, cy, cz), (0.0, 0.0, 0.0, 1.0), 0.0)
        sim.poses[sim.robot_prim] = ((cx, 1.6, 0.04), (0.0, 0.0, 0.0, 1.0), 0.0)

    @dataclass
    class _DummyRobotCfg:
        base_link_entity_path: str = sim.robot_prim
        post_reset_wait: float = 0.0

    summary = run_stream_task(
        robot_cfg=_DummyRobotCfg(),
        task_entry=entry,
        scene="fast_cycle",
        reset_env=False,
        max_jobs_override=3,
        interface=iface,
        sim_time=sim_time,
        observer=obs,
        world_flow=wf,
        job_executor=fake_executor,
    )
    assert summary.completed_jobs == 3
    assert summary.failed_jobs == 0
    assert summary.cleared_sinks >= 1
    assert summary.stop_reason == "max_jobs"
    assert len(iface.nav_calls) >= 1  # Backed off to park pose so WorldFlow could clear pallet_01


def test_bimanual_binding_adjacent_occupied_pull_distance_and_scheduler() -> None:
    b_occ = compute_bimanual_crate_pick_binding(
        pick_side="+y",
        pick_slot=(1, 1),
        source_layout=(2, 2),
        pick_layer=3,
        place_side="-y",
        place_slot=(1, 0),
        place_layer=1,
        item_key="crate_yellow_04",
        source_object_key="pallet",
        sink_object_key="pallet_01",
        source_layout_str="2x2",
        sink_layout_str="2x2",
        item_height=0.23,
        adjacent_occupied=True,
    )
    b_free = compute_bimanual_crate_pick_binding(
        pick_side="+y",
        pick_slot=(1, 1),
        source_layout=(2, 2),
        pick_layer=3,
        place_side="-y",
        place_slot=(1, 0),
        place_layer=1,
        item_key="crate_yellow_04",
        source_object_key="pallet",
        sink_object_key="pallet_01",
        source_layout_str="2x2",
        sink_layout_str="2x2",
        item_height=0.23,
        adjacent_occupied=False,
    )
    assert b_occ["first_pull_delta"] == [0.0, 0.16, 0.0]
    assert b_occ["needs_lateral_pull"] is True
    assert b_occ["can_bimanual_pick"] is False
    assert abs(b_occ["pre_pick_left_arm_positions"][0]) == pytest.approx(0.55)
    assert abs(b_occ["pre_pick_right_arm_positions"][0]) != pytest.approx(0.55)

    assert b_free["first_pull_delta"] == [0.0, 0.0, 0.0]
    assert b_free["needs_lateral_pull"] is False
    assert b_free["can_bimanual_pick"] is True
    assert b_free["pick_approach_distance"] == pytest.approx(0.52)
    assert abs(b_free["pre_pick_left_arm_positions"][0]) == pytest.approx(0.55)
    assert abs(b_free["pre_pick_right_arm_positions"][0]) == pytest.approx(0.55)
    assert b_free["left_grasp_id"] == "handle_01"
    assert b_free["right_grasp_id"] == "handle_02"
    assert b_free["left_object_offset"] == [0.0125, 0.0, 0.0]
    assert b_free["right_object_offset"] == [-0.0125, 0.0, 0.0]
    assert b_free["first_object_offset"] == [0.011, 0.0, 0.0]
    assert b_free["second_object_offset"] == [-0.011, 0.0, 0.0]
    assert b_free["left_prepare_offset"] == [0.10, 0.0, 0.08]
    assert b_free["right_prepare_offset"] == [-0.10, 0.0, 0.08]

    b_free_neg = compute_bimanual_crate_pick_binding(
        pick_side="-y",
        pick_slot=(1, 0),
        source_layout=(2, 2),
        pick_layer=0,
        place_side="-y",
        place_slot=(1, 0),
        place_layer=1,
        item_key="crate_blue_04",
        source_object_key="pallet",
        sink_object_key="pallet_01",
        source_layout_str="2x2",
        sink_layout_str="2x2",
        item_height=0.23,
        adjacent_occupied=False,
    )
    assert b_free_neg["pick_approach_distance"] == pytest.approx(0.45)
    assert b_free_neg["can_bimanual_pick"] is True
    assert b_free_neg["left_grasp_id"] == "handle_02"
    assert b_free_neg["right_grasp_id"] == "handle_01"
    assert b_free_neg["left_object_offset"] == [-0.0125, 0.0, 0.0]
    assert b_free_neg["right_object_offset"] == [0.0125, 0.0, 0.0]
    assert b_free_neg["first_object_offset"] == [0.011, 0.0, 0.0]
    assert b_free_neg["second_object_offset"] == [-0.011, 0.0, 0.0]

    entry = _sample_task_entry()
    cfg = parse_stream_config(entry, scene="default")
    sim = FakeSimBackend()
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    sched = StreamScheduler(cfg)

    job1 = sched.next_job(obs.observe(), 1)
    assert job1 is not None
    assert job1.bindings["first_pull_delta"] == [0.0, -0.16, 0.0]
    assert job1.bindings["needs_lateral_pull"] is True
    assert job1.bindings["can_bimanual_pick"] is False

    # Once crate_gray_04 leaves [0, 1] L3, crate_yellow_04 at [1, 1] L3 has an empty neighbor.
    sim.poses["/World/default/crates/crate_gray_04"] = ((0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    job2 = sched.next_job(obs.observe(), 2)
    assert job2 is not None
    assert job2.bindings["first_pull_delta"] == [0.0, 0.0, 0.0]
    assert job2.bindings["needs_lateral_pull"] is False
    assert job2.bindings["can_bimanual_pick"] is True


def test_template_when_filters_conditional_blocks() -> None:
    entry = _sample_task_entry()
    entry["task_queue"] = [
        {"skill": "nav.navigate_to_pallet", "id": "nav_to_pallet"},
        {"skill": "single_arm.pick", "id": "first_pick"},
        {"skill": "single_arm.move_relative", "id": "first_pull_out", "when": "${needs_lateral_pull}"},
        {
            "parallel": [
                {"skill": "robot.head_recenter", "id": "always_recenter"},
                {"skill": "single_arm.move_relative", "id": "conditional_sub", "when": "${needs_lateral_pull}"},
            ]
        },
        {"skill": "dual_arm.place_on_pallet", "id": "place_on_sink"},
    ]
    entry["skill_defaults"]["first_pull_out"] = {
        "arm": "${first_arm}",
        "position_delta": "${first_pull_delta}",
    }
    cfg = parse_stream_config(entry, scene="default")
    sim = FakeSimBackend()
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    sched = StreamScheduler(cfg)

    job1 = sched.next_job(obs.observe(), 1)
    assert job1 is not None
    assert job1.bindings["needs_lateral_pull"] is True
    _, q1 = build_job_runtime(entry, scene="default", job=job1, item_pool=cfg.items)
    assert [b.get("id") for b in q1 if "id" in b] == ["nav_to_pallet", "first_pick", "first_pull_out", "place_on_sink"]
    assert "when" not in q1[2]
    assert q1[2]["params"]["position_delta"] == [0.0, -0.16, 0.0]
    assert [s["id"] for s in q1[3]["parallel"]] == ["always_recenter", "conditional_sub"]
    assert all("when" not in s for s in q1[3]["parallel"])

    # Empty neighbor -> first_pull_out dropped and 1-item parallel unwrapped
    sim.poses["/World/default/crates/crate_gray_04"] = ((0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    job2 = sched.next_job(obs.observe(), 2)
    assert job2 is not None
    assert job2.bindings["needs_lateral_pull"] is False
    _, q2 = build_job_runtime(entry, scene="default", job=job2, item_pool=cfg.items)
    assert [b.get("id") for b in q2] == ["nav_to_pallet", "first_pick", "always_recenter", "place_on_sink"]
    assert "when" not in q2[2]


def test_bimanual_parallel_pick_selection_and_sync_grasp_flags() -> None:
    from geometry_msgs.msg import Pose
    from robot_action_composer.motion_generation.sequence.cartesian_stages import (
        build_single_arm_pick_sequence,
        compose_bimanual_synchronized_sequence,
    )

    p = Pose()
    p.orientation.w = 1.0
    left_seq = build_single_arm_pick_sequence(
        target_pose=p,
        ee_base_orientation=(0.0, 0.0, 0.0, 1.0),
        prepare_offset=(0.1, 0.0, 0.08),
        pick_clearance=0.0,
        gripper_open=1.0,
        gripper_closed=0.0,
    )
    right_seq = build_single_arm_pick_sequence(
        target_pose=p,
        ee_base_orientation=(0.0, 0.0, 0.0, 1.0),
        prepare_offset=(-0.1, 0.0, 0.08),
        pick_clearance=0.0,
        gripper_open=1.0,
        gripper_closed=0.0,
    )
    merged = compose_bimanual_synchronized_sequence(left_seq, right_seq)
    assert len(merged) == 3
    assert merged[2].wait_gripper_settle is True
    assert merged[2].skip_arrival_check is True
    assert merged[2].hold_current_pose is True

    entry = _sample_task_entry()
    entry["task_queue"] = [
        {"skill": "nav.navigate_to_pallet", "id": "nav_to_pallet"},
        {"skill": "single_arm.pick", "id": "first_pull_handle", "when": "${needs_lateral_pull}"},
        {"skill": "single_arm.move_relative", "id": "first_pull_out", "when": "${needs_lateral_pull}"},
        {"skill": "robot.send_mode_command", "id": "enable_second_arm", "when": "${needs_lateral_pull}"},
        {"skill": "single_arm.pick", "id": "second_grasp_handle", "when": "${needs_lateral_pull}"},
        {"skill": "dual_arm.parallel_pick", "id": "bimanual_pick_handles", "when": "${can_bimanual_pick}"},
        {"skill": "dual_arm.place_on_pallet", "id": "place_on_sink"},
    ]
    entry["skill_defaults"]["bimanual_pick_handles"] = {
        "left_pick": {
            "object_key": "${item_key}",
            "grasp_id": "${left_grasp_id}",
            "object_position_offset": "${left_object_offset}",
            "prepare_offset": "${left_prepare_offset}",
        },
        "right_pick": {
            "object_key": "${item_key}",
            "grasp_id": "${right_grasp_id}",
            "object_position_offset": "${right_object_offset}",
            "prepare_offset": "${right_prepare_offset}",
        },
    }
    cfg = parse_stream_config(entry, scene="default")
    sim = FakeSimBackend()
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    sched = StreamScheduler(cfg)

    # Job 1 (adjacent_occupied=True) -> sequential pull path, drops bimanual_pick_handles
    j1 = sched.next_job(obs.observe(), 1)
    assert j1 is not None
    _, q1 = build_job_runtime(entry, scene="default", job=j1, item_pool=cfg.items)
    assert [b.get("id") for b in q1] == [
        "nav_to_pallet",
        "first_pull_handle",
        "first_pull_out",
        "enable_second_arm",
        "second_grasp_handle",
        "place_on_sink",
    ]

    # Job 2 (adjacent_occupied=False) -> simultaneous bimanual_pick_handles, drops 4 sequential blocks
    sim.poses["/World/default/crates/crate_gray_04"] = ((0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    j2 = sched.next_job(obs.observe(), 2)
    assert j2 is not None
    _, q2 = build_job_runtime(entry, scene="default", job=j2, item_pool=cfg.items)
    assert [b.get("id") for b in q2] == [
        "nav_to_pallet",
        "bimanual_pick_handles",
        "place_on_sink",
    ]
    assert q2[1]["params"]["left_pick"]["grasp_id"] == "handle_01"
    assert q2[1]["params"]["right_pick"]["grasp_id"] == "handle_02"


def test_place_on_pallet_max_held_crate_distance_guard() -> None:
    from types import SimpleNamespace
    from geometry_msgs.msg import Pose
    from robot_action_composer.task_runtime.skills.dual_arm import _pallet_hand_mid_target

    def _pose(x: float, y: float, z: float) -> Pose:
        p = Pose()
        p.position.x = x
        p.position.y = y
        p.position.z = z
        p.orientation.w = 1.0
        return p

    sim = FakeSimBackend()
    # Place held crate far behind robot hands (0.7m mid vs -1.5m crate -> 2.2m > 0.65m)
    prims = {
        "/World/default/pallet_01/edge_mid_pos_x": _pose(1.0, 0.6, 0.15),
        "/World/default/pallet_01/edge_mid_neg_x": _pose(1.0, -0.6, 0.15),
        "/World/default/pallet_01/edge_mid_pos_y": _pose(1.4, 0.0, 0.15),
        "/World/default/pallet_01/edge_mid_neg_y": _pose(0.6, 0.0, 0.15),
        "/World/default/pallet_01/top": _pose(1.0, 0.0, 0.15),
        "/World/default/crates/crate_yellow_04/bottom": _pose(-1.5, 0.0, 0.0),
    }

    class _FakeRes:
        def resolve(self, prim_path: str, **_kw: Any) -> Pose:
            return prims[prim_path]

    ctx = SimpleNamespace(
        frame_id="base_footprint",
        base_world_pos=(0.0, 0.0, 0.0),
        base_world_quat=(0.0, 0.0, 0.0, 1.0),
        objects={
            "pallet_01": {"object_prim_path": "/World/default/pallet_01"},
            "crate_yellow_04": {"object_prim_path": "/World/default/crates/crate_yellow_04"},
        },
        object_resolution=None,
        interface=SimpleNamespace(),
    )
    # Monkeypatch-free: call resolve via get_object_pose_from_service? Better: check ValidationError on missing mock
    del _FakeRes, sim
    import robot_action_composer.task_runtime.skills.dual_arm as dual_arm_mod

    orig_fn = dual_arm_mod.get_object_pose_from_service
    dual_arm_mod.get_object_pose_from_service = (
        lambda _bp, _bq, prim_path, **_kw: prims[prim_path]
    )
    try:
        with pytest.raises(RuntimeError, match="held crate .* aborting place"):
            _pallet_hand_mid_target(
                ctx,  # type: ignore[arg-type]
                {
                    "object_key": "pallet_01",
                    "crate_object_key": "crate_yellow_04",
                    "layout": "2x2",
                    "slot": [1, 0],
                    "layer": 0,
                    "max_held_crate_distance": 0.65,
                },
                "base_footprint",
                _pose(0.7, 0.4, 0.8),
                _pose(0.7, -0.4, 0.8),
            )
    finally:
        dual_arm_mod.get_object_pose_from_service = orig_fn


def test_scheduler_place_via_waypoints_same_corridor_vs_cross_pallet() -> None:
    import math

    entry = _sample_task_entry()
    cfg = parse_stream_config(entry, scene="default")
    sim = FakeSimBackend()
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    sched = StreamScheduler(cfg)

    # Same-corridor Job #1 (+y on pallet -> pallet_01 at +Y): empty via waypoints
    j1 = sched.next_job(obs.observe(), 1)
    assert j1 is not None
    assert j1.bindings["place_via_waypoints"] == []

    # Empty the +y L3 row so next pick comes from -y (crate_yellow_05 at [0, 0] L3)
    sim.poses["/World/default/crates/crate_gray_04"] = ((7.5, 8.0, 0.02), (0.0, 0.0, 0.0, 1.0), 0.0)
    sim.poses["/World/default/crates/crate_yellow_04"] = ((8.4, 8.0, 0.02), (0.0, 0.0, 0.0, 1.0), 0.0)
    j3 = sched.next_job(obs.observe(), 3)
    assert j3 is not None
    assert j3.bindings["pick_side"] == "-y"
    wps = j3.bindings["place_via_waypoints"]
    assert len(wps) == 2
    assert wps[0] == pytest.approx([-1.85, -1.65, math.pi * 0.5])
    assert wps[1] == pytest.approx([-1.85, 2.867 * 0.5, 0.0])


def test_place_slide_in_binding_all_quadrants_and_4quad_waypoints() -> None:
    import math

    cases = [
        ("-y", (0, 0), True, "left", 0.22),
        ("-y", (1, 0), True, "right", 0.22),
        ("+y", (0, 1), True, "right", 0.22),
        ("+y", (1, 1), True, "left", 0.22),
        ("-y", (0, 0), False, "", 0.0),
    ]
    for p_side, p_slot, occ, exp_arm, exp_off in cases:
        b = compute_bimanual_crate_pick_binding(
            pick_side="+y",
            pick_slot=(0, 1),
            source_layout=(2, 2),
            pick_layer=3,
            place_side=p_side,
            place_slot=p_slot,
            place_layer=0,
            item_key="crate_gray_04",
            source_object_key="pallet",
            sink_object_key="pallet_01",
            source_layout_str="2x2",
            sink_layout_str="2x2",
            item_height=0.23,
            adjacent_occupied=True,
            sink_layout=(2, 2),
            place_adjacent_occupied=occ,
        )
        assert b["place_adjacent_occupied"] is occ
        assert b["place_slide_in_arm"] == exp_arm
        assert b["place_slide_in_offset"] == pytest.approx(exp_off)
        expected_lat = 0.0 if not occ else (0.18 if exp_arm == "left" else -0.18)
        assert b["place_lateral_offset"] == pytest.approx(expected_lat)
        assert abs(b["second_prepare_offset"][0]) == pytest.approx(0.12)
        assert b["second_prepare_offset"][2] == pytest.approx(0.14)

    # Full 2x2 slot_order on pallet_01 -> verifies slide-in on [0, 0] & [0, 1] + (+y -> +y) / (-y -> +y) waypoints
    entry = _sample_task_entry()
    entry["stream"]["sinks"][0]["slot_order"] = [[1, 0], [0, 0], [1, 1], [0, 1]]
    entry["stream"]["sinks"][0]["max_layers"] = 4
    cfg = parse_stream_config(entry, scene="default")
    sim = FakeSimBackend()
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    sched = StreamScheduler(cfg)

    j1 = sched.next_job(obs.observe(), 1)
    assert j1 is not None
    assert j1.place_slot == (1, 0)
    assert j1.bindings["place_adjacent_occupied"] is False
    assert j1.bindings["place_slide_in_arm"] == ""

    # Place crate_gray_04 onto pallet_01 [1, 0] L0 -> next job places at [0, 0] with left slide-in
    sim.poses["/World/default/crates/crate_gray_04"] = ((0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    j2 = sched.next_job(obs.observe(), 2)
    assert j2 is not None
    assert j2.place_slot == (0, 0)
    assert j2.bindings["place_side"] == "-y"
    assert j2.bindings["place_adjacent_occupied"] is True
    assert j2.bindings["place_slide_in_arm"] == "left"
    assert j2.bindings["place_slide_in_offset"] == pytest.approx(0.22)
    assert j2.bindings["place_lateral_offset"] == pytest.approx(0.18)

    # Fill [0, 0] L0 with crate_yellow_04 -> next job picks [0, 0] L3 (-y) and places [1, 1] (+y) via full -X aisle
    sim.poses["/World/default/crates/crate_yellow_04"] = ((-0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    j3 = sched.next_job(obs.observe(), 3)
    assert j3 is not None
    assert j3.bindings["pick_side"] == "-y"
    assert j3.place_slot == (1, 1)
    assert j3.bindings["place_side"] == "+y"
    assert j3.bindings["place_adjacent_occupied"] is False
    assert j3.bindings["place_via_waypoints"] == [
        pytest.approx([-1.85, -1.65, math.pi * 0.5]),
        pytest.approx([-1.85, 2.867 + 1.65, 0.0]),
    ]

    # Fill [1, 1] L0 -> next job places [0, 1] (+y) with right slide-in
    sim.poses["/World/default/crates/crate_yellow_05"] = ((0.3, 3.067, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    j4 = sched.next_job(obs.observe(), 4)
    assert j4 is not None
    assert j4.place_slot == (0, 1)
    assert j4.bindings["place_side"] == "+y"
    assert j4.bindings["place_adjacent_occupied"] is True
    assert j4.bindings["place_slide_in_arm"] == "right"
    assert j4.bindings["place_slide_in_offset"] == pytest.approx(0.22)
    assert j4.bindings["place_lateral_offset"] == pytest.approx(-0.18)


def test_fine_align_base_cmd_vel_body_frame_signs_stop_and_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    import math
    from types import SimpleNamespace
    import robot_action_composer.task_runtime.skills.navigation as nav_mod

    # 1) Robot facing -Y (yaw = -pi/2) at x=0.20, y=3.70, target=(0.305, 3.716, -pi/2):
    #    world error = (+0.105, +0.016) -> in body frame facing -Y:
    #    dx_b = -0.016 (slightly back), dy_b = +0.105 (leftward!).
    published: list[tuple[float, float, float]] = []
    pose_state = {"bx": 0.20, "by": 3.70, "yaw": -math.pi * 0.5}

    class _FakePub:
        def publish(self, msg: Any) -> None:
            lx = float(msg.linear.x)
            ly = float(msg.linear.y)
            az = float(msg.angular.z)
            published.append((lx, ly, az))
            if lx != 0.0 or ly != 0.0 or az != 0.0:
                c, s = math.cos(pose_state["yaw"]), math.sin(pose_state["yaw"])
                pose_state["bx"] += (c * lx - s * ly) * 0.15
                pose_state["by"] += (s * lx + c * ly) * 0.15
                pose_state["yaw"] += az * 0.15

    class _FakeNode:
        def create_publisher(self, _msg_t: Any, topic: str, _qos: int) -> _FakePub:
            assert topic == "cmd_vel"
            return _FakePub()

    def _fake_get_pose(_prim: str) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        half = pose_state["yaw"] * 0.5
        return (pose_state["bx"], pose_state["by"], 0.0), (0.0, 0.0, math.sin(half), math.cos(half))

    monkeypatch.setattr(nav_mod, "get_entity_pose_world_service", _fake_get_pose)
    clock = {"t": 0.0}
    sim_time = SimpleNamespace(
        now_seconds=lambda: clock["t"],
        sleep=lambda dt: clock.__setitem__("t", clock["t"] + float(dt)),
    )
    ctx = SimpleNamespace(
        base_link_entity_path="/World/FiveAges_W2/Linkhou_S2/base_footprint",
        interface=SimpleNamespace(robot_node=_FakeNode()),
        sim_time=sim_time,
    )

    nav_mod._fine_align_base_cmd_vel(
        ctx,  # type: ignore[arg-type]
        target_x=0.305,
        target_y=3.716,
        target_yaw=-math.pi * 0.5,
        pos_tol_m=0.025,
    )
    # First Twist command should move +dy_b (left) because +X_w is robot left when facing -Y
    assert published[0][1] > 0.05
    # Ends with two zero-Twist stop commands
    assert published[-1] == (0.0, 0.0, 0.0)
    assert published[-2] == (0.0, 0.0, 0.0)
    assert math.hypot(0.305 - pose_state["bx"], 3.716 - pose_state["by"]) <= 0.025

    # 2) Robot facing +Y (yaw = +pi/2) with +0.10m +X_w error -> -dy_b (right)
    published.clear()
    pose_state.update({"bx": 0.205, "by": 2.016, "yaw": math.pi * 0.5})
    nav_mod._fine_align_base_cmd_vel(
        ctx,  # type: ignore[arg-type]
        target_x=0.305,
        target_y=2.016,
        target_yaw=math.pi * 0.5,
        pos_tol_m=0.025,
    )
    assert published[0][1] < -0.05
    assert math.hypot(0.305 - pose_state["bx"], 2.016 - pose_state["by"]) <= 0.025

    # 3) Safety guard skips if initial error > max_initial_err_m (0.30m)
    published.clear()
    pose_state.update({"bx": -0.5, "by": 2.0, "yaw": 0.0})
    nav_mod._fine_align_base_cmd_vel(
        ctx,  # type: ignore[arg-type]
        target_x=0.305,
        target_y=2.016,
        target_yaw=0.0,
        pos_tol_m=0.025,
    )
    assert published == []


def test_navigate_to_pallet_applies_lateral_offset_to_nav_and_fine_align(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import math
    from types import SimpleNamespace
    from geometry_msgs.msg import Pose
    import robot_action_composer.task_runtime.skills.navigation as nav_mod

    def _pose(x: float, y: float) -> Pose:
        p = Pose()
        p.position.x = x
        p.position.y = y
        p.orientation.w = 1.0
        return p

    edge_map = {
        "nav_edge_pos_x": _pose(0.6, 2.867),
        "nav_edge_neg_x": _pose(-0.6, 2.867),
        "nav_edge_pos_y": _pose(0.0, 3.267),
        "nav_edge_neg_y": _pose(0.0, 2.467),
    }

    def _fake_resolve_pose(_ctx: Any, *, object_role: str, **_kw: Any) -> Pose:
        return edge_map[object_role]

    nav_calls: list[tuple[float, float, float]] = []
    fine_calls: list[tuple[float, float, float]] = []

    monkeypatch.setattr(nav_mod, "resolve_nav_object_pose_for_task", _fake_resolve_pose)
    monkeypatch.setattr(
        nav_mod,
        "_execute_world_nav",
        lambda _ctx, *, nav_x, nav_y, yaw, **_kw: (
            nav_calls.append((nav_x, nav_y, yaw)),
            ([], SimpleNamespace(frame_id="base_footprint")),
        )[1],
    )
    monkeypatch.setattr(
        nav_mod,
        "_fine_align_base_cmd_vel",
        lambda _ctx, *, target_x, target_y, target_yaw, **_kw: fine_calls.append(
            (target_x, target_y, target_yaw)
        ),
    )

    ctx = SimpleNamespace(
        objects={"pallet_01": {"object_prim_path": "/World/default/pallet_01"}},
        base_link_entity_path="/World/FiveAges_W2/Linkhou_S2/base_footprint",
    )

    # -y approach: yaw = +pi/2; +Y_base = (-1, 0) world, so lateral_offset_m=+0.15 shifts X by -0.15
    nav_mod.skill_navigate_to_pallet(
        ctx,  # type: ignore[arg-type]
        {
            "object_key": "pallet_01",
            "approach_side": "-y",
            "align_distance": 0.80,
            "approach_distance": 0.45,
            "layout": "2x2",
            "slot": [0, 0],
            "lateral_offset_m": 0.15,
            "fine_align_tol_m": 0.025,
        },
    )
    assert len(nav_calls) == 2
    assert nav_calls[0] == pytest.approx((-0.45, 1.667, math.pi * 0.5), abs=1e-4)
    assert nav_calls[1] == pytest.approx((-0.45, 2.017, math.pi * 0.5), abs=1e-4)
    assert fine_calls == [pytest.approx((-0.45, 2.017, math.pi * 0.5), abs=1e-4)]

    # +y approach: yaw = -pi/2; +Y_base = (+1, 0) world, so lateral_offset_m=-0.15 shifts X by -0.15
    nav_calls.clear()
    fine_calls.clear()
    nav_mod.skill_navigate_to_pallet(
        ctx,  # type: ignore[arg-type]
        {
            "object_key": "pallet_01",
            "approach_side": "+y",
            "approach_distance": 0.45,
            "layout": "2x2",
            "slot": [0, 1],
            "lateral_offset_m": -0.15,
            "fine_align_tol_m": 0.025,
        },
    )
    assert nav_calls == [pytest.approx((-0.45, 3.717, -math.pi * 0.5), abs=1e-4)]
    assert fine_calls == [pytest.approx((-0.45, 3.717, -math.pi * 0.5), abs=1e-4)]


def test_bimanual_align_square_yaw_rotates_rigidly_around_midpoint() -> None:
    import math
    from types import SimpleNamespace
    from geometry_msgs.msg import Pose
    from ros2_robot_interface.utils.quat_pose import euler_rpy_to_quat_xyzw
    import robot_action_composer.task_runtime.skills.dual_arm as dual_mod

    span = 0.80
    yaw = math.radians(10.0)
    dx = -0.5 * span * math.sin(yaw)
    dy = 0.5 * span * math.cos(yaw)
    q_init = euler_rpy_to_quat_xyzw(0.0, 0.0, yaw)

    def _arm_pose(x: float, y: float, z: float) -> Pose:
        p = Pose()
        p.position.x = x
        p.position.y = y
        p.position.z = z
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = q_init
        return p

    l0 = _arm_pose(0.85 + dx, 0.05 + dy, 1.20)
    r0 = _arm_pose(0.85 - dx, 0.05 - dy, 1.20)

    class _ArmH:
        def __init__(self, pose: Pose) -> None:
            self._p = pose

        def get_pose(self) -> Pose:
            return self._p

        def get_frame_id(self) -> str:
            return "base_footprint"

    iface = SimpleNamespace(
        left_arm_handler=_ArmH(l0),
        right_arm_handler=_ArmH(r0),
        get_ocs2_config=lambda: {},
        set_ocs2_config=lambda _cfg: True,
        supports_dual_arm_stamped=lambda: True,
    )
    ctx = SimpleNamespace(
        interface=iface,
        objects=None,
        frame_id="base_footprint",
        use_stamped=True,
        carry_task_cfg=None,
        gripper_closed=0.0,
    )
    stages, _meta = dual_mod.skill_bimanual_align(
        ctx,  # type: ignore[arg-type]
        {
            "align_position": [None, 0.0, None],
            "position_delta": [-0.10, 0.0, 0.10],
            "square_yaw": True,
            "motion_frame_id": "base_footprint",
        },
    )
    assert len(stages) == 1
    l1 = stages[0].left.pose
    r1 = stages[0].right.pose
    assert l1.position.x == pytest.approx(0.75, abs=1e-5)
    assert r1.position.x == pytest.approx(0.75, abs=1e-5)
    assert math.hypot(l1.position.x - r1.position.x, l1.position.y - r1.position.y) == pytest.approx(
        span, abs=1e-6
    )
    assert l1.position.y == pytest.approx(0.40, abs=1e-5)
    assert r1.position.y == pytest.approx(-0.40, abs=1e-5)
    # Rotating by -yaw cancels the +10 deg initial yaw -> near identity quaternion
    assert abs(l1.orientation.z) < 1e-5
    assert abs(l1.orientation.w) == pytest.approx(1.0, abs=1e-5)
    assert abs(r1.orientation.z) < 1e-5
    assert abs(r1.orientation.w) == pytest.approx(1.0, abs=1e-5)


def test_stream_scheduler_agibot_g2_and_yaml_posture_overrides() -> None:
    base_task = {
        "task_key": "stream_test",
        "stream": {
            "items": {"prim_prefix": "/World/default/crates", "name_pattern": "crate_*"},
            "sources": [
                {
                    "zone_id": "pallet",
                    "object_key": "pallet",
                    "layout": "2x2",
                    "max_layers": 4,
                    "approach_sides": ["+y", "-y"],
                }
            ],
            "sinks": [
                {
                    "zone_id": "pallet_01",
                    "object_key": "pallet_01",
                    "layout": "2x2",
                    "max_layers": 2,
                    "approach_sides": ["-y"],
                }
            ],
        },
    }
    cfg = parse_stream_config(base_task)
    sim = FakeSimBackend()
    obs = WorldStateObserver(
        cfg,
        objects={
            "pallet": {"object_prim_path": "/World/default/pallet"},
            "pallet_01": {"object_prim_path": "/World/default/pallet_01"},
        },
        base_link_entity_path=sim.robot_prim,
        backend=sim,
    )
    snap = obs.observe()

    w2_sched = StreamScheduler(cfg, robot_key="fiveages_w2")
    w2_job = w2_sched.next_job(snap, 1)
    assert w2_job is not None
    assert len(w2_job.bindings["pre_pick_body_positions"]) == 4
    assert len(w2_job.bindings["retract_body_positions"]) == 4
    assert len(w2_job.bindings["pre_pick_head_positions"]) == 2
    assert len(w2_job.bindings["retract_head_positions"]) == 2
    assert w2_job.bindings["pick_approach_distance"] == 0.52
    assert abs(w2_job.bindings["left_object_offset"][0]) == pytest.approx(0.0125)
    assert abs(w2_job.bindings["right_object_offset"][0]) == pytest.approx(0.0125)

    g2_sched = StreamScheduler(cfg, robot_key="agibot_g2")
    g2_job = g2_sched.next_job(snap, 1)
    assert g2_job is not None
    assert len(g2_job.bindings["pre_pick_body_positions"]) == 5
    assert len(g2_job.bindings["retract_body_positions"]) == 5
    assert len(g2_job.bindings["place_fold_waist_positions"]) == 5
    assert len(g2_job.bindings["pre_pick_left_arm_positions"]) == 7
    assert len(g2_job.bindings["pre_pick_right_arm_positions"]) == 7
    assert len(g2_job.bindings["retract_left_arm_positions"]) == 7
    assert len(g2_job.bindings["retract_right_arm_positions"]) == 7
    assert len(g2_job.bindings["pre_pick_head_positions"]) == 3
    assert len(g2_job.bindings["retract_head_positions"]) == 3
    # G2 torso pitch sum j1+j2+j3 == 0 keeps torso upright
    b = g2_job.bindings["pre_pick_body_positions"]
    assert sum(b[:3]) == pytest.approx(0.0, abs=1e-6)
    assert abs(g2_job.bindings["left_object_offset"][0]) == pytest.approx(0.0095)
    assert abs(g2_job.bindings["right_object_offset"][0]) == pytest.approx(0.0095)

    # Explicit YAML stream.robot_postures overrides built-in table
    override_task = {
        "task_key": "stream_test",
        "stream": {
            **base_task["stream"],
            "robot_postures": {
                "agibot_g2": {
                    "layer_body_positions": {
                        0: [-1.0, 2.0, -1.0, 0.0, 0.0],
                        3: [-0.1, 0.2, -0.1, 0.0, 0.0],
                    },
                    "retract_body_positions": [-1.0, 2.0, -1.0, 0.0, 0.0],
                    "retract_left_arm_positions": [-0.5, 1.5, 1.5, -1.6, 0.0, -0.7, 0.0],
                    "retract_right_arm_positions": [0.5, 1.5, -1.5, -1.6, 0.0, -0.7, 0.0],
                    "pre_pick_left_arm_positions": [-0.5, 1.0, 0.8, -1.8, -0.9, -0.5, -0.4],
                    "pre_pick_right_arm_positions": [0.5, 1.0, -0.8, -1.8, 0.9, -0.5, 0.4],
                    "pre_pick_head_positions": [0.0, 0.0, 0.2],
                    "retract_head_positions": [0.0, 0.0, 0.0],
                    "pick_approach_distance": 0.55,
                    "bimanual_pick_offset_x": 0.010,
                    "place_slide_in_offset": 0.25,
                    "place_lateral_offset": 0.21,
                }
            },
        },
    }
    cfg2 = parse_stream_config(override_task)
    g2_override = StreamScheduler(cfg2, robot_key="agibot_g2").next_job(snap, 1)
    assert g2_override is not None
    assert g2_override.bindings["pre_pick_body_positions"] == [-0.1, 0.2, -0.1, 0.0, 0.0]
    assert g2_override.bindings["pick_approach_distance"] == 0.55
    assert abs(g2_override.bindings["left_object_offset"][0]) == pytest.approx(0.010)

    # Custom place_slide_in_offset & place_lateral_offset apply only when place_adjacent_occupied=True
    custom_postures = cfg2.robot_postures["agibot_g2"]
    assert custom_postures.place_slide_in_offset == pytest.approx(0.25)
    assert custom_postures.place_lateral_offset == pytest.approx(0.21)
    b_left = compute_bimanual_crate_pick_binding(
        pick_side="+y",
        pick_slot=(0, 1),
        source_layout=(2, 2),
        pick_layer=3,
        place_side="-y",
        place_slot=(0, 0),
        place_layer=0,
        item_key="crate_gray_04",
        source_object_key="pallet",
        sink_object_key="pallet_01",
        source_layout_str="2x2",
        sink_layout_str="2x2",
        item_height=0.23,
        adjacent_occupied=True,
        sink_layout=(2, 2),
        place_adjacent_occupied=True,
        postures=custom_postures,
    )
    assert b_left["place_slide_in_arm"] == "left"
    assert b_left["place_slide_in_offset"] == pytest.approx(0.25)
    assert b_left["place_lateral_offset"] == pytest.approx(0.21)

    b_right = compute_bimanual_crate_pick_binding(
        pick_side="+y",
        pick_slot=(0, 1),
        source_layout=(2, 2),
        pick_layer=3,
        place_side="+y",
        place_slot=(0, 1),
        place_layer=0,
        item_key="crate_gray_04",
        source_object_key="pallet",
        sink_object_key="pallet_01",
        source_layout_str="2x2",
        sink_layout_str="2x2",
        item_height=0.23,
        adjacent_occupied=True,
        sink_layout=(2, 2),
        place_adjacent_occupied=True,
        postures=custom_postures,
    )
    assert b_right["place_slide_in_arm"] == "right"
    assert b_right["place_slide_in_offset"] == pytest.approx(0.25)
    assert b_right["place_lateral_offset"] == pytest.approx(-0.21)

    b_clear = compute_bimanual_crate_pick_binding(
        pick_side="+y",
        pick_slot=(0, 1),
        source_layout=(2, 2),
        pick_layer=3,
        place_side="-y",
        place_slot=(0, 0),
        place_layer=0,
        item_key="crate_gray_04",
        source_object_key="pallet",
        sink_object_key="pallet_01",
        source_layout_str="2x2",
        sink_layout_str="2x2",
        item_height=0.23,
        adjacent_occupied=True,
        sink_layout=(2, 2),
        place_adjacent_occupied=False,
        postures=custom_postures,
    )
    assert b_clear["place_slide_in_offset"] == pytest.approx(0.0)
    assert b_clear["place_lateral_offset"] == pytest.approx(0.0)


def test_source_pick_slots_restrict_candidates_and_active_count() -> None:
    entry = _sample_task_entry()
    entry["stream"]["sources"][0]["approach_sides"] = ["+y"]
    entry["stream"]["sources"][0]["pick_slots"] = ((0, 1), (1, 1))
    entry["stream"]["sources"][0]["replenish_below_count"] = 6
    cfg = parse_stream_config(entry, scene="default")
    assert cfg.sources[0].pick_slots == ((0, 1), (1, 1))

    sim = FakeSimBackend()
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    sched = StreamScheduler(cfg)
    snap = obs.observe()
    src = snap.pallets["pallet"]
    assert src.count == 16
    assert src.active_count == 8  # only the reachable (+y) row counts

    # Drain the whole reachable row: scheduler must not fall back to the unreachable row.
    for key, prim in list(snap.items.items()):
        if prim.slot in ((0, 1), (1, 1)):
            sim.poses[prim.prim_path] = ((9.0, 9.0, 0.0), (0.0, 0.0, 0.0, 1.0), 0.0)
    snap2 = obs.observe()
    assert snap2.pallets["pallet"].active_count == 0
    assert sched.next_job(snap2, 1) is None


def test_world_flow_replenish_uses_active_count_and_defers_while_sink_blocked() -> None:
    entry = _sample_task_entry()
    entry["stream"]["sources"][0]["pick_slots"] = ((0, 1), (1, 1))
    entry["stream"]["sources"][0]["replenish_below_count"] = 6
    entry["stream"]["sources"][0]["replenish_layers"] = 4
    cfg = parse_stream_config(entry, scene="fast_cycle")
    sim = FakeSimBackend()
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    wf = WorldFlowController(cfg, backend=sim)

    # 8 reachable crates + 8 unreachable: not below threshold -> nothing happens.
    assert wf.tick(obs.observe()).replenished_sources == []

    # Two reachable crates end up in the (full, recycle_at=2) sink while the robot stands next to it.
    sim.poses["/World/default/crates/crate_gray_04"] = ((0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    sim.poses["/World/default/crates/crate_yellow_04"] = ((-0.3, 2.667, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
    sim.poses[sim.robot_prim] = ((0.0, 2.0, 0.04), (0.0, 0.0, 0.0, 1.0), 0.0)
    blocked = wf.tick(obs.observe())
    assert "pallet_01" in blocked.blocked_by_robot_zones
    assert blocked.replenished_sources == []  # wait for the sink to be pooled first

    # Robot backs off: sink is recycled and the freed crates refill the source top layer in the same tick.
    sim.poses[sim.robot_prim] = ((-2.3, 1.3, 0.04), (0.0, 0.0, 0.0, 1.0), 0.0)
    done = wf.tick(obs.observe())
    assert done.cleared_sinks == ["pallet_01"]
    assert done.replenished_sources == ["pallet"]
    assert obs.observe().pallets["pallet"].active_count == 8


def test_object_defaults_and_place_plain_binding() -> None:
    entry = _sample_task_entry()
    entry["stream"]["items"]["object_defaults"] = {"height": 0.230, "stack_pitch": 0.219}
    cfg = parse_stream_config(entry, scene="default")
    assert cfg.items.object_defaults == {"height": 0.230, "stack_pitch": 0.219}

    sim = FakeSimBackend()
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    job = StreamScheduler(cfg).next_job(obs.observe(), 1)
    assert job is not None
    runtime, _queue = build_job_runtime(entry, scene="default", job=job, item_pool=cfg.items)
    obj = runtime.objects[job.item.key]
    assert obj["height"] == 0.230 and obj["stack_pitch"] == 0.219
    assert obj["object_prim_path"] == job.item.prim_path

    # Plain placement vs. slide-in placement are mutually exclusive.
    assert job.bindings["place_plain"] is (not job.bindings["place_adjacent_occupied"])


def _drain_order(entry: dict[str, Any], n: int) -> list[tuple[int, int]]:
    cfg = parse_stream_config(entry, scene="default")
    sim = FakeSimBackend()
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    sched = StreamScheduler(cfg)
    order: list[tuple[int, int]] = []
    for i in range(n):
        job = sched.next_job(obs.observe(), i + 1)
        assert job is not None
        order.append(job.pick_slot)
        sim.poses[job.item.prim_path] = ((9.0, 9.0, 0.0), (0.0, 0.0, 0.0, 1.0), 0.0)
    return order


def test_pick_col_order_right_first_keeps_free_side_on_the_right() -> None:
    entry = _sample_task_entry()
    assert _drain_order(entry, 4) == [(0, 1), (1, 1), (0, 0), (1, 0)]
    entry["stream"]["policy"]["pick_col_order"] = "right_first"
    # +y row: col asc; -y row (robot faces +y, world +X is on its right): col desc.
    assert _drain_order(entry, 4) == [(0, 1), (1, 1), (1, 0), (0, 0)]
    entry["stream"]["policy"]["pick_col_order"] = "bogus"
    with pytest.raises(ValueError):
        parse_stream_config(entry, scene="default")


def test_lateral_first_arm_skips_unsupported_candidates() -> None:
    entry = _sample_task_entry()
    entry["stream"]["sources"][0]["approach_sides"] = ["-y"]  # facing +y: col 0 with a neighbour is left-first
    sim = FakeSimBackend()
    cfg = parse_stream_config(entry, scene="default")
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    job = StreamScheduler(cfg).next_job(obs.observe(), 1)
    assert job is not None and job.bindings["first_arm"] == "left" and job.pick_slot == (0, 1)

    entry["stream"]["policy"]["lateral_first_arm"] = "right"
    cfg = parse_stream_config(entry, scene="default")
    job = StreamScheduler(cfg).next_job(obs.observe(), 1)
    assert job is not None and job.bindings["first_arm"] == "right" and job.pick_slot == (1, 1)


def test_binding_variants_selected_by_existing_binding_value() -> None:
    entry = _sample_task_entry()
    entry["stream"]["binding_variants"] = {
        "pick_side": {"+y": {"profile": "right", "sign": -0.006}, "-y": {"profile": "right_posx", "sign": 0.006}}
    }
    sim = FakeSimBackend()
    cfg = parse_stream_config(entry, scene="default")
    assert cfg.binding_variants["pick_side"]["-y"]["sign"] == 0.006
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    job = StreamScheduler(cfg).next_job(obs.observe(), 1)
    assert job is not None and job.bindings["pick_side"] == "+y"
    assert job.bindings["profile"] == "right" and job.bindings["sign"] == -0.006

    entry["stream"]["sources"][0]["approach_sides"] = ["-y"]
    job = StreamScheduler(parse_stream_config(entry, scene="default")).next_job(obs.observe(), 1)
    assert job is not None and job.bindings["profile"] == "right_posx" and job.bindings["sign"] == 0.006


class _Fake3x3SimBackend(FakeSimBackend):
    """In-memory mock SimBackend simulating two 1.2x0.9m 3x3 pallets with 3x3x4 = 36 crates."""

    def __init__(self, layers: int = 4) -> None:
        self.poses = {}
        self.static_prims = {}
        self.set_body_calls = []
        self.robot_prim = "/World/FiveAges_W2/Linkhou_S2/base_footprint"
        self.poses[self.robot_prim] = ((-2.3, 1.3, 0.04), (0.0, 0.0, 0.0, 1.0), 0.0)
        self._add_pallet_3x3("/World/default/pallet", (0.0, 0.0, 0.15))
        self._add_pallet_3x3("/World/default/pallet_01", (0.0, 2.867, 0.15))
        self.crate_links = []
        colors = ("yellow", "gray", "blue")
        for layer in range(layers):
            z = 0.15 + layer * 0.219
            for row in range(3):
                y = (row - 1) * 0.300
                for col in range(3):
                    x = (col - 1) * 0.400
                    color = colors[(col + row + layer) % 3]
                    prim = f"/World/default/crates/crate_{color}_l{layer}_c{col}_r{row}"
                    self.crate_links.append(prim)
                    self.poses[prim] = ((x, y, z), (0.0, 0.0, 0.0, 1.0), 0.0)

    def _add_pallet_3x3(self, root: str, center_top: Vec3) -> None:
        cx, cy, tz = center_top
        id_q: QuatXyzw = (0.0, 0.0, 0.0, 1.0)
        self.static_prims[f"{root}/edge_mid_pos_x"] = ((cx + 0.60, cy, tz), id_q)
        self.static_prims[f"{root}/edge_mid_neg_x"] = ((cx - 0.60, cy, tz), id_q)
        self.static_prims[f"{root}/edge_mid_pos_y"] = ((cx, cy + 0.45, tz), id_q)
        self.static_prims[f"{root}/edge_mid_neg_y"] = ((cx, cy - 0.45, tz), id_q)
        self.static_prims[f"{root}/top"] = ((cx, cy, tz), id_q)


def _sample_3x3_entry() -> dict[str, Any]:
    entry = _sample_task_entry()
    entry["stream"]["items"]["item_height"] = 0.219
    entry["stream"]["sources"] = [
        {
            "zone_id": "pallet",
            "object_key": "pallet",
            "layout": "3x3",
            "max_layers": 4,
            "approach_sides": ["+y", "-y"],
            "safety_radius_m": 1.45,
            "replenish_below_count": 0,
            "replenish_layers": 4,
        }
    ]
    entry["stream"]["sinks"] = [
        {
            "zone_id": "pallet_01",
            "object_key": "pallet_01",
            "layout": "3x3",
            "max_layers": 1,
            "approach_sides": ["-y", "+y"],
            "safety_radius_m": 1.65,
            "recycle_at_count": 9,
            "slot_order": [
                [2, 1], [1, 1], [0, 1],
                [2, 0], [1, 0], [0, 0],
                [0, 2], [1, 2], [2, 2],
            ],
        }
    ]
    entry["stream"]["policy"]["pick_col_order"] = "right_first"
    entry["stream"]["policy"]["lateral_first_arm"] = "right"
    entry["stream"]["world_flow"].update(
        {
            "parking_origin": (4.3, -1.3, 0.02),
            "parking_spacing": (0.65, 0.55),
            "parking_cols": 6,
        }
    )
    entry["stream"]["robot_postures"] = {
        "fiveages_w2": {
            "layer_body_positions": {
                0: [-1.3, -2.6, -1.3, 0.0],
                1: [-1.0, -2.0, -1.0, 0.0],
                2: [-0.65, -1.3, -0.65, 0.0],
                3: [-0.3, -0.6, -0.35, 0.0],
            },
            "retract_body_positions": [-1.3, -2.6, -1.3, 0.0],
            "retract_left_arm_positions": [-0.638, 1.528, 1.562, -1.680, 0.0, -0.787, 0.0],
            "retract_right_arm_positions": [0.638, 1.528, -1.562, -1.680, 0.0, -0.787, 0.0],
            "pre_pick_left_arm_positions": [-0.55, 1.0266, 0.8165, -1.8487, -0.9908, -0.5437, -0.4515],
            "pre_pick_right_arm_positions": [0.55, 1.0266, -0.8165, -1.8487, 0.9908, -0.5437, 0.4515],
            "pre_pick_head_positions": [0.0, 0.18],
            "retract_head_positions": [0.0, 0.0],
            "pick_approach_distance_l0": 0.45,
            "pick_approach_distance": 0.50,
            "pick_approach_distance_inner": 0.38,
            "place_approach_distance": 0.45,
            "place_approach_distance_inner": 0.38,
            "place_slide_in_offset": 0.19,
            "place_lateral_offset": 0.16,
        }
    }
    return entry


def test_3x3_full_layer_schedule_pick_order_slide_in_and_inner_approach() -> None:
    entry = _sample_3x3_entry()
    cfg = parse_stream_config(entry, scene="default")
    sim = _Fake3x3SimBackend(layers=4)
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    sched = StreamScheduler(cfg, robot_key="fiveages_w2")

    picked: list[tuple[tuple[int, int], str, bool, str, bool, float]] = []
    placed: list[tuple[tuple[int, int], str, bool, str, bool, float]] = []

    for job_idx in range(1, 10):
        snap = obs.observe()
        job = sched.next_job(snap, job_idx)
        assert job is not None, f"Deadlock on 3x3 job {job_idx}"
        b = job.bindings
        picked.append((
            job.pick_slot,
            b["pick_side"],
            b["needs_lateral_pull"],
            b["first_arm"],
            b["pick_is_inner_row"],
            b["pick_approach_distance"],
        ))
        placed.append((
            job.place_slot,
            b["place_side"],
            b["place_adjacent_occupied"],
            b["place_slide_in_arm"],
            b["place_is_inner_row"],
            b["place_approach_distance"],
        ))
        # Simulate moving the picked crate into the sink target slot on layer 0
        sc, sr = job.place_slot
        tx = (sc - 1) * 0.400
        ty = 2.867 + (sr - 1) * 0.300
        sim.poses[job.item.prim_path] = ((tx, ty, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)

    # Row 2 (+y) -> Row 1 (+y, inner) -> Row 0 (-y); first 2 cols right-pull, 3rd col bimanual
    assert [p[0] for p in picked] == [
        (0, 2), (1, 2), (2, 2),
        (0, 1), (1, 1), (2, 1),
        (2, 0), (1, 0), (0, 0),
    ]
    assert [p[1] for p in picked] == ["+y"] * 6 + ["-y"] * 3
    assert [p[2] for p in picked] == [True, True, False, True, True, False, True, True, False]
    for _slot, _side, pull, arm, _inner, _dist in picked:
        if pull:
            assert arm == "right"
    assert [p[4] for p in picked] == [False, False, False, True, True, True, False, False, False]
    assert [p[5] for p in picked] == [0.50, 0.50, 0.50, 0.38, 0.38, 0.38, 0.50, 0.50, 0.50]

    # Sink order: Row 1 (-y, inner) -> Row 0 (-y) -> Row 2 (+y); col 1st plain, 2nd & 3rd slide-in left
    assert [p[0] for p in placed] == [
        (2, 1), (1, 1), (0, 1),
        (2, 0), (1, 0), (0, 0),
        (0, 2), (1, 2), (2, 2),
    ]
    assert [p[1] for p in placed] == ["-y"] * 6 + ["+y"] * 3
    assert [p[2] for p in placed] == [False, True, True, False, True, True, False, True, True]
    assert [p[3] for p in placed] == ["", "left", "left", "", "left", "left", "", "left", "left"]
    assert [p[4] for p in placed] == [True, True, True, False, False, False, False, False, False]
    assert [p[5] for p in placed] == [0.38, 0.38, 0.38, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45]


def test_3x3_blocks_sandwiched_middle_column_and_inner_row_until_clear() -> None:
    entry = _sample_3x3_entry()
    entry["stream"]["sources"][0]["pick_slots"] = [[1, 2], [1, 1]]  # only sandwiched mid-col & blocked mid-row
    cfg = parse_stream_config(entry, scene="default")
    sim = _Fake3x3SimBackend(layers=1)
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    sched = StreamScheduler(cfg, robot_key="fiveages_w2")
    assert sched.next_job(obs.observe(), 1) is None

    # Remove (0, 2): now (1, 2) has right side free and becomes pickable via right-arm pull!
    sim.poses["/World/default/crates/crate_blue_l0_c0_r2"] = ((4.3, -1.3, 0.02), (0.0, 0.0, 0.0, 1.0), 0.0)
    job = sched.next_job(obs.observe(), 1)
    assert job is not None
    assert job.pick_slot == (1, 2)
    assert job.bindings["needs_lateral_pull"] is True
    assert job.bindings["first_arm"] == "right"


def test_3x3_world_flow_recycle_and_replenish_36_crates() -> None:
    entry = _sample_3x3_entry()
    cfg = parse_stream_config(entry, scene="default")
    sim = _Fake3x3SimBackend(layers=4)
    obs = WorldStateObserver(cfg, objects=entry["objects"], base_link_entity_path=sim.robot_prim, backend=sim)
    wf = WorldFlowController(cfg, backend=sim)

    # Park 27 crates and place 9 crates onto sink pallet_01 (full sink + empty source)
    for idx, prim in enumerate(sim.crate_links):
        if idx < 9:
            c, r = divmod(idx, 3)
            sim.poses[prim] = (((c - 1) * 0.4, 2.867 + (r - 1) * 0.3, 0.15), (0.0, 0.0, 0.0, 1.0), 0.0)
        else:
            pidx = idx - 9
            pr, pc = divmod(pidx, 6)
            sim.poses[prim] = ((4.3 + pc * 0.65, -1.3 + pr * 0.55, 0.02), (0.0, 0.0, 0.0, 1.0), 0.0)

    res = wf.tick(obs.observe())
    assert res.cleared_sinks == ["pallet_01"]
    assert res.replenished_sources == ["pallet"]
    snap_after = obs.observe()
    assert snap_after.pallets["pallet"].count == 36
    assert snap_after.pallets["pallet_01"].count == 0


@pytest.fixture(autouse=True)
def _skip_nav2_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake backends have no Nav2 stack; the readiness gate would otherwise wait ~120 s."""
    import robot_action_composer.task_runtime.stream.runner as stream_runner

    monkeypatch.setattr(stream_runner, "_require_nav2_ready_for_stream", lambda *_a, **_k: None)
