"""Unit tests for USD geometry-backed ``clearance`` and ``suction_contact`` judge rules."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.spatial import cKDTree

from robot_action_composer.sim_backend import base as sim_backend_base
from robot_action_composer.task_runtime import judge as judge_mod
from robot_action_composer.task_runtime.judge import TaskQueueJudge, resolve_task_judge_spec
from robot_action_composer.task_runtime.judge_geometry import (
    ObbPrimitive,
    ObjectSurface,
    StaticObstacle,
    evaluate_clearance_sample,
    evaluate_suction_contact,
    mat_to_pose,
)
from robot_action_composer.task_runtime.judge_rejudge import rejudge_take

IDENT = (0.0, 0.0, 0.0, 1.0)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sim_backend_base, "get_sim_backend", lambda: None)
    monkeypatch.delenv("RAC_JUDGE_MODE", raising=False)


def _flat_plate_surface(
    *,
    width_x: float = 0.20,
    width_y: float = 0.20,
    z_plane: float = 0.0,
    nx: int = 20,
    ny: int = 20,
) -> ObjectSurface:
    xs = np.linspace(-0.5 * width_x, 0.5 * width_x, nx)
    ys = np.linspace(-0.5 * width_y, 0.5 * width_y, ny)
    centers: list[list[float]] = []
    normals: list[list[float]] = []
    areas: list[float] = []
    dx = width_x / (nx - 1)
    dy = width_y / (ny - 1)
    a_tri = 0.5 * dx * dy
    for i in range(nx - 1):
        for j in range(ny - 1):
            x0, x1 = xs[i], xs[i + 1]
            y0, y1 = ys[j], ys[j + 1]
            centers.append([(x0 + x1 + x0) / 3.0, (y0 + y0 + y1) / 3.0, z_plane])
            centers.append([(x1 + x1 + x0) / 3.0, (y0 + y1 + y1) / 3.0, z_plane])
            normals.extend([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
            areas.extend([a_tri, a_tri])
    c_arr = np.asarray(centers, dtype=np.float64)
    n_arr = np.asarray(normals, dtype=np.float64)
    a_arr = np.asarray(areas, dtype=np.float64)
    return ObjectSurface(
        prim_path="/World/plate",
        tri_centers=c_arr,
        tri_normals=n_arr,
        tri_areas=a_arr,
        surface_tree=cKDTree(c_arr),
        surface_points_count=len(c_arr),
    )


def _q_rot_x(deg: float) -> tuple[float, float, float, float]:
    rad = math.radians(deg) * 0.5
    return (math.sin(rad), 0.0, 0.0, math.cos(rad))


def _q_rot_y(deg: float) -> tuple[float, float, float, float]:
    rad = math.radians(deg) * 0.5
    return (0.0, math.sin(rad), 0.0, math.cos(rad))


# ------------------------------------------------------------------ pure geometry tests
def test_obb_signed_distance_outside_and_penetration() -> None:
    obb = ObbPrimitive(
        name="/World/signboard",
        center=np.array([0.0, 0.0, 0.0]),
        axes=np.eye(3),
        half_extents=np.array([0.01, 0.08, 0.05]),
    )
    obs = StaticObstacle(prim_path="/World/signboard", obbs=(obb,))
    pts_clear = np.array([[0.025, 0.0, 0.0]])  # 15mm outside +X face
    assert obs.min_distance_m(pts_clear) == pytest.approx(0.015, abs=1e-6)
    pts_inside = np.array([[0.004, 0.0, 0.0]])  # 6mm inside +X face
    assert obs.min_distance_m(pts_inside) == pytest.approx(-0.006, abs=1e-6)

    c_mm, wr, wt = evaluate_clearance_sample(
        robot_clouds={"/World/arm/gripper": np.array([[0.0, 0.0, 0.0]])},
        robot_poses={"/World/arm/gripper": ((0.004, 0.0, 0.0), IDENT)},
        static_obstacles=[obs],
    )
    assert c_mm == pytest.approx(-6.0, abs=1e-4)
    assert wr == "/World/arm/gripper"
    assert wt == "/World/signboard"


def test_suction_contact_flush_vs_tilted_hovering_penetrating_and_off_edge() -> None:
    surf = _flat_plate_surface(width_x=0.20, width_y=0.20, z_plane=0.0)
    # Approach from +Z looking down (-Z): rotate 180 deg about X so +Z_tcp = (0,0,-1)
    q_down = _q_rot_x(180.0)

    # 1. Flush & perpendicular (1mm above sheet) -> PASS
    met, code, _ = evaluate_suction_contact(
        surf, obj_pose=((0.0, 0.0, 0.0), IDENT), tcp_pose=((0.0, 0.0, 0.001), q_down)
    )
    assert code is None
    assert met["cups_on_surface"] == 4
    assert met["tilt_deg"] == pytest.approx(0.0, abs=0.2)
    assert met["mean_gap_mm"] == pytest.approx(1.0, abs=0.2)

    # 2. Tilted 16 deg -> FAIL
    # Rotate around X by 180 + 16 deg
    met_t, code_t, adv_t = evaluate_suction_contact(
        surf, obj_pose=((0.0, 0.0, 0.0), IDENT), tcp_pose=((0.0, 0.0, 0.006), _q_rot_x(196.0))
    )
    assert code_t == "SUCTION_CONTACT_INVALID"
    assert met_t["tilt_deg"] == pytest.approx(16.0, abs=1.0)
    assert "倾斜" in (adv_t or "")

    # 3. Hovering 15mm -> FAIL
    met_h, code_h, adv_h = evaluate_suction_contact(
        surf, obj_pose=((0.0, 0.0, 0.0), IDENT), tcp_pose=((0.0, 0.0, 0.015), q_down)
    )
    assert code_h == "SUCTION_CONTACT_INVALID"
    assert met_h["max_cup_gap_mm"] == pytest.approx(15.0, abs=0.2)
    assert "悬空" in (adv_h or "")

    # 4. Penetrating -8mm -> FAIL
    met_p, code_p, adv_p = evaluate_suction_contact(
        surf, obj_pose=((0.0, 0.0, 0.0), IDENT), tcp_pose=((0.0, 0.0, -0.008), q_down)
    )
    assert code_p == "SUCTION_CONTACT_INVALID"
    assert met_p["min_cup_gap_mm"] == pytest.approx(-8.0, abs=0.2)
    assert "穿插" in (adv_p or "")

    # 5. Half off plate edge (x=0.10 -> 2 cups miss) -> FAIL
    met_e, code_e, adv_e = evaluate_suction_contact(
        surf, obj_pose=((0.0, 0.0, 0.0), IDENT), tcp_pose=((0.10, 0.0, 0.001), q_down)
    )
    assert code_e == "SUCTION_CONTACT_INVALID"
    assert met_e["cups_on_surface"] == 2
    assert "有效吸附吸盘数" in (adv_e or "")


# ------------------------------------------------------------------ USD + TaskQueueJudge + rejudge integration
def _write_synthetic_scene_usd(tmp_path: Path) -> Path:
    from pxr import Gf, Usd, UsdGeom  # noqa: PLC0415

    usd_path = tmp_path / "scene.usda"
    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/Robot")
    UsdGeom.Xform.Define(stage, "/World/Robot/base_link")
    UsdGeom.Xform.Define(stage, "/World/Robot/Right_Arm")
    UsdGeom.Xform.Define(stage, "/World/Robot/Right_Arm/link7")
    UsdGeom.Xform.Define(stage, "/World/Robot/Right_Arm/link7/tcp")
    UsdGeom.Xform.Define(stage, "/World/Robot/Right_Arm/link7/tcp/ysw_e70")

    gb = UsdGeom.Xform.Define(stage, "/World/Robot/Right_Arm/link7/tcp/ysw_e70/gripper_base")
    # Small 20mm cube mesh for gripper_base visual (centered at origin)
    gmesh = UsdGeom.Mesh.Define(stage, "/World/Robot/Right_Arm/link7/tcp/ysw_e70/gripper_base/visual")
    s = 0.01
    gmesh.CreatePointsAttr([
        Gf.Vec3f(-s, -s, -s), Gf.Vec3f(s, -s, -s), Gf.Vec3f(s, s, -s), Gf.Vec3f(-s, s, -s),
        Gf.Vec3f(-s, -s, s), Gf.Vec3f(s, -s, s), Gf.Vec3f(s, s, s), Gf.Vec3f(-s, s, s),
    ])
    gmesh.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
    gmesh.CreateFaceVertexIndicesAttr([
        0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 5, 4, 2, 3, 7, 6, 0, 3, 7, 4, 1, 2, 6, 5
    ])

    # suction_tcp sits +0.05m along +Z of gripper_base
    tcp = UsdGeom.Xform.Define(stage, "/World/Robot/Right_Arm/link7/tcp/ysw_e70/suction_tcp")
    tcp.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.05))

    # Static obstacle cube (signboard) at x=0, y=0, z=0.5, size 0.02 x 0.16 x 0.10
    sb = UsdGeom.Cube.Define(stage, "/World/Rack/front_signboard")
    sb.CreateSizeAttr(1.0)
    sb.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.50))
    sb.AddScaleOp().Set(Gf.Vec3f(0.02, 0.16, 0.10))

    # Workpiece flat sheet mesh (20x20 grid at z=0 in local frame)
    UsdGeom.Xform.Define(stage, "/World/Part")
    pmesh = UsdGeom.Mesh.Define(stage, "/World/Part/visual")
    nx, ny = 12, 12
    xs = np.linspace(-0.10, 0.10, nx)
    ys = np.linspace(-0.10, 0.10, ny)
    pts = [Gf.Vec3f(float(x), float(y), 0.0) for x in xs for y in ys]
    fvc: list[int] = []
    fvi: list[int] = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            b = (i + 1) * ny + j
            c = (i + 1) * ny + (j + 1)
            d = i * ny + (j + 1)
            fvc.extend([3, 3])
            fvi.extend([a, b, c, a, c, d])
    pmesh.CreatePointsAttr(pts)
    pmesh.CreateFaceVertexCountsAttr(fvc)
    pmesh.CreateFaceVertexIndicesAttr(fvi)

    stage.GetRootLayer().Save()
    return usd_path


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def now_seconds(self) -> float:
        return self.t

    def sleep(self, dur: float) -> None:
        self.t += dur


@pytest.mark.parametrize("mode", ["blocking", "async"])
def test_task_queue_judge_clearance_and_suction_contact_plus_rejudge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    usd_path = _write_synthetic_scene_usd(tmp_path)
    gb_prim = "/World/Robot/Right_Arm/link7/tcp/ysw_e70/gripper_base"
    part_prim = "/World/Part"
    sb_prim = "/World/Rack/front_signboard"

    q_down = _q_rot_x(180.0)
    # Gripper_base at z=0.051 with q_down puts suction_tcp (+0.05 along +Z_gb = -Z_world) at z=0.001 (flush!)
    live_poses: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = {
        gb_prim: ((0.10, 0.0, 0.50), IDENT),  # 80mm clear of signboard (x=[-0.01,0.01])
        part_prim: ((0.0, 0.0, 0.0), IDENT),
    }

    monkeypatch.setattr(judge_mod, "get_entity_pose_world_service", lambda p: live_poses[p])
    clock = _Clock()
    ctx = SimpleNamespace(
        interface=None,
        sim_time=clock,
        active_object="part",
        base_link_entity_path="/World/Robot/base_link",
        objects={"part": {"object_prim_path": part_prim}},
    )
    blk = lambda name: SimpleNamespace(id=name, skill="single_arm.pick", params={})

    spec = resolve_task_judge_spec(
        {
            "judge": {
                "enabled": True,
                "fail_fast": False,
                "mode": mode,
                "monitor_hz": 0.0,
                "rules": [
                    {
                        "name": "signboard_ok",
                        "check": "clearance",
                        "from_block": "move_start",
                        "after_block": "move_end",
                        "arms": ["right"],
                        "obstacle_prims": [sb_prim],
                        "min_clearance_mm": 5.0,
                        "sample_hz": 50.0,
                    },
                    {
                        "name": "suction_ok",
                        "check": "suction_contact",
                        "after_block": "grasp_part",
                        "object_key": "part",
                        "arms": ["right"],
                        "max_tilt_deg": 6.0,
                        "max_cup_gap_mm": 5.0,
                        "min_cups_on_surface": 4,
                    },
                    {
                        "name": "suction_bad_hover",
                        "check": "suction_contact",
                        "after_block": "grasp_hover",
                        "object_key": "part",
                        "arms": ["right"],
                        "max_tilt_deg": 6.0,
                        "max_cup_gap_mm": 5.0,
                        "min_cups_on_surface": 4,
                    },
                ],
            }
        },
        scene="default",
    )

    judge = TaskQueueJudge(spec, task_key="t_geom", scene="default", scene_usd=usd_path)

    # 1. Clearance PASS
    clock.t = 1.0
    judge.pre_block_hook(ctx, blk("move_start"))
    if mode == "async":
        import time

        time.sleep(0.08)
    clock.t = 2.0
    judge.post_block_hook(ctx, blk("move_start"))
    clock.t = 3.0
    judge.pre_block_hook(ctx, blk("move_end"))
    live_poses[gb_prim] = ((0.035, 0.0, 0.50), IDENT)  # 15mm clear (0.035 - 0.01 - 0.01 = 0.015m)
    clock.t = 4.0
    judge.post_block_hook(ctx, blk("move_end"))
    if mode == "async":
        time.sleep(0.08)

    # 2. Suction flush PASS
    live_poses[gb_prim] = ((0.0, 0.0, 0.051), q_down)
    clock.t = 5.0
    judge.pre_block_hook(ctx, blk("grasp_part"))
    clock.t = 6.0
    judge.post_block_hook(ctx, blk("grasp_part"))

    # Wait briefly if async before mutating live_poses for the next block
    if mode == "async":
        import time

        time.sleep(0.05)

    # 3. Suction hovering 20mm FAIL
    live_poses[gb_prim] = ((0.0, 0.0, 0.070), q_down)
    clock.t = 7.0
    judge.pre_block_hook(ctx, blk("grasp_hover"))
    clock.t = 8.0
    judge.post_block_hook(ctx, blk("grasp_hover"))

    rep = judge.finalize()
    by_name = {c.phase: c for c in rep.checks}
    assert by_name["signboard_ok"].status == "PASS"
    assert by_name["signboard_ok"].metrics["min_clearance_mm"] == pytest.approx(15.0, abs=0.5)
    assert by_name["suction_ok"].status == "PASS"
    assert by_name["suction_bad_hover"].status == "FAIL"
    assert by_name["suction_bad_hover"].failure_code == "SUCTION_CONTACT_INVALID"

    # Also test offline rejudge_take on async trace with a recorded stage_track.npz!
    if mode == "async":
        take_dir = tmp_path / "take"
        take_dir.mkdir()
        sim_times = np.linspace(0.0, 10.0, 101)
        track_paths = [gb_prim, part_prim]
        transforms = np.zeros((len(sim_times), 2, 7), dtype=np.float64)
        for i, ts in enumerate(sim_times):
            transforms[i, 1] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
            if ts < 3.0:
                transforms[i, 0] = [0.10, 0.0, 0.50, 0.0, 0.0, 0.0, 1.0]
            elif ts < 4.5:
                # Clip into signboard at t=3.5s -> offline rejudge MUST catch FAIL!
                transforms[i, 0] = [0.005, 0.0, 0.50, 0.0, 0.0, 0.0, 1.0]
            elif ts < 6.5:
                transforms[i, 0] = [0.0, 0.0, 0.051, *q_down]
            else:
                transforms[i, 0] = [0.0, 0.0, 0.070, *q_down]
        np.savez(take_dir / "stage_track.npz", paths=np.array(track_paths), sim_times=sim_times, transforms=transforms)
        (take_dir / "cues.json").write_text(
            json.dumps({"meta": {"scene_usd": str(usd_path)}, "cues": []}), encoding="utf-8"
        )
        re = rejudge_take(take_dir, [rep.to_dict()])
        r_by = {r["rule"]: r for r in re["rules"]}
        assert r_by["signboard_ok"]["offline_status"] == "FAIL"
        assert r_by["signboard_ok"]["offline_code"] == "CLEARANCE_VIOLATION"
        assert r_by["suction_ok"]["offline_status"] == "PASS"
        assert r_by["suction_bad_hover"]["offline_status"] == "FAIL"
        assert r_by["suction_bad_hover"]["offline_code"] == "SUCTION_CONTACT_INVALID"


def test_clearance_detects_penetration_in_blocking_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    usd_path = _write_synthetic_scene_usd(tmp_path)
    gb_prim = "/World/Robot/Right_Arm/link7/tcp/ysw_e70/gripper_base"
    sb_prim = "/World/Rack/front_signboard"
    live_poses = {gb_prim: ((0.005, 0.0, 0.50), IDENT)}  # penetrating signboard by -15mm
    monkeypatch.setattr(judge_mod, "get_entity_pose_world_service", lambda p: live_poses[p])
    ctx = SimpleNamespace(
        interface=None,
        sim_time=_Clock(),
        active_object="",
        base_link_entity_path="/World/Robot/base_link",
        objects={},
    )
    blk = lambda name: SimpleNamespace(id=name, skill="nav.navigate_relative", params={})
    spec = resolve_task_judge_spec(
        {
            "judge": {
                "enabled": True,
                "fail_fast": False,
                "mode": "blocking",
                "monitor_hz": 0.0,
                "rules": [
                    {
                        "name": "signboard_clip",
                        "check": "clearance",
                        "after_block": "slide",
                        "arms": ["right"],
                        "obstacle_prims": [sb_prim],
                        "min_clearance_mm": 5.0,
                    }
                ],
            }
        },
        scene="default",
    )
    judge = TaskQueueJudge(spec, task_key="t_clip", scene="default", scene_usd=usd_path)
    judge.pre_block_hook(ctx, blk("slide"))
    judge.post_block_hook(ctx, blk("slide"))
    rep = judge.finalize()
    assert rep.status == "FAIL"
    assert rep.checks[0].failure_code == "CLEARANCE_VIOLATION"
    assert rep.checks[0].metrics["min_clearance_mm"] < 0.0
