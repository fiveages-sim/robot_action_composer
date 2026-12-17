"""Unit tests for ``dual_arm.parallel_place`` and deep-merge in ``block_params``."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
from geometry_msgs.msg import Pose
from ros2_robot_interface.utils.quat_pose import (
    euler_rpy_to_quat_xyzw,
    quat_conjugate,
    quat_multiply,
    quat_normalize,
    rotate_vector_by_quat,
)

from robot_action_composer.task_runtime.context import QueueRuntimeContext
from robot_action_composer.task_runtime.merge.block_params import merge_task_queue_skill_params
from robot_action_composer.task_runtime.placement.geometry import (
    pose_quat_xyzw,
    set_pose_quat_xyzw,
)
from robot_action_composer.task_runtime.skills import dual_arm as dual_arm_mod
from robot_action_composer.task_runtime.types import BlockSpec


def _pose(
    xyz: tuple[float, float, float],
    quat_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = float(xyz[0]), float(xyz[1]), float(xyz[2])
    set_pose_quat_xyzw(p, quat_normalize(quat_xyzw))
    return p


def _compose_pose(
    p_a: tuple[float, float, float],
    q_a: tuple[float, float, float, float],
    p_b: tuple[float, float, float],
    q_b: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    r = rotate_vector_by_quat(p_b, q_a)
    p = (p_a[0] + r[0], p_a[1] + r[1], p_a[2] + r[2])
    q = quat_normalize(quat_multiply(q_a, q_b))
    return p, q


def _invert_pose(
    p: tuple[float, float, float],
    q: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    q_inv = quat_conjugate(quat_normalize(q))
    p_inv = rotate_vector_by_quat((-p[0], -p[1], -p[2]), q_inv)
    return p_inv, q_inv


def _make_ctx(
    *,
    left_pose: Pose,
    right_pose: Pose,
    objects: dict[str, dict[str, Any]],
    active_object: str | None = None,
    body_pose: Pose | None = None,
    frame_id: str = "base_footprint",
) -> QueueRuntimeContext:
    class _ArmHandler:
        def __init__(self, p: Pose, fid: str) -> None:
            self._p = p
            self._fid = fid

        def get_pose(self) -> Pose:
            return self._p

        def get_frame_id(self) -> str:
            return self._fid

    iface = SimpleNamespace(
        left_arm_handler=_ArmHandler(left_pose, frame_id),
        right_arm_handler=_ArmHandler(right_pose, frame_id),
        arm_controller="",
        get_body_current_pose=lambda: body_pose,
        body_current_pose_frame_id=frame_id,
    )
    return QueueRuntimeContext(
        interface=iface,
        robot_cfg=SimpleNamespace(),
        sim_time=SimpleNamespace(sleep=lambda _s: None),
        task_cfg=SimpleNamespace(common=SimpleNamespace(arm="right")),
        base_link_entity_path="/World/robot/base_footprint",
        gripper_open=1.0,
        gripper_closed=0.0,
        use_stamped=True,
        frame_id=frame_id,
        base_world_pos=(0.0, 0.0, 0.0),
        base_world_quat=(0.0, 0.0, 0.0, 1.0),
        objects=objects,
        active_object=active_object,
    )


def _patch_sim_queries(
    monkeypatch: pytest.MonkeyPatch,
    *,
    entity_poses: dict[str, Pose],
    grasp_offsets: dict[tuple[str, str], tuple[float, float, float]],
    grasp_orients: dict[tuple[str, str], tuple[float, float, float, float]],
) -> dict[str, int]:
    call_counts: dict[str, int] = {}

    def _fake_get_entity_pose(
        _base_pos: Any,
        _base_quat: Any,
        prim_path: str,
        include_orientation: bool = True,
        **_kwargs: Any,
    ) -> Pose:
        call_counts[prim_path] = call_counts.get(prim_path, 0) + 1
        return entity_poses[prim_path]

    monkeypatch.setattr(dual_arm_mod, "_refresh_live_base_pose_if_available", lambda _ctx: None)
    monkeypatch.setattr(dual_arm_mod, "get_object_pose_from_service", _fake_get_entity_pose)
    monkeypatch.setattr(
        dual_arm_mod,
        "resolve_object_local_orient_from_grasp_prim",
        lambda obj, grasp: grasp_orients.get((obj, grasp), (0.0, 0.0, 0.0, 1.0)),
    )
    monkeypatch.setattr(
        "robot_action_composer.task_runtime.object_binding.resolve_object_local_offset_from_grasp_prim",
        lambda obj, grasp, cache=None: grasp_offsets.get((obj, grasp), (0.0, 0.0, 0.0)),
    )
    return call_counts


def test_parallel_place_independent_boxes_full_align_with_perturbed_stop_poses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    box_l = "/World/scene/box_l"
    box_r = "/World/scene/box_r"
    shelf = "/World/scene/shelf1"
    objects = {
        "box_l": {"object_prim_path": box_l, "grasps": {"bottom": "bottom"}},
        "box_r": {"object_prim_path": box_r, "grasps": {"bottom": "bottom"}},
        "shelf1": {
            "object_prim_path": shelf,
            "grasps": {
                "place_l": "place_l",
                "place_r": "place_r",
            },
        },
    }

    q_l_box = quat_normalize(euler_rpy_to_quat_xyzw(0.18, -0.22, 0.35))
    q_r_box = quat_normalize(euler_rpy_to_quat_xyzw(-0.15, 0.31, -0.28))
    q_target_l = quat_normalize(euler_rpy_to_quat_xyzw(0.0, 0.0, math.pi / 2))
    q_target_r = quat_normalize(euler_rpy_to_quat_xyzw(0.0, 0.08, math.pi / 2))

    # Intentionally perturbed/drifted EE poses (different yaw/tilt/positions per hand).
    p_ee_l0 = (0.42, 0.33, 1.12)
    q_ee_l0 = quat_normalize(euler_rpy_to_quat_xyzw(0.2, 0.3, -0.4))
    p_ee_r0 = (0.29, -0.28, 0.94)
    q_ee_r0 = quat_normalize(euler_rpy_to_quat_xyzw(-0.1, -0.2, 0.5))

    _patch_sim_queries(
        monkeypatch,
        entity_poses={
            box_l: _pose((0.40, 0.29, 0.99), q_l_box),
            box_r: _pose((0.31, -0.24, 0.81), q_r_box),
            shelf: _pose((0.95, 0.0, 0.13), (0.0, 0.0, 0.0, 1.0)),
        },
        grasp_offsets={
            (box_l, f"{box_l}/bottom"): (0.0, 0.0, -0.05),
            (box_r, f"{box_r}/bottom"): (0.0, 0.0, -0.05),
            (shelf, f"{shelf}/place_l"): (0.0, 0.18, 0.54),
            (shelf, f"{shelf}/place_r"): (0.0, -0.18, 0.54),
        },
        grasp_orients={
            (box_l, f"{box_l}/bottom"): (0.0, 0.0, 0.0, 1.0),
            (box_r, f"{box_r}/bottom"): (0.0, 0.0, 0.0, 1.0),
            (shelf, f"{shelf}/place_l"): q_target_l,
            (shelf, f"{shelf}/place_r"): q_target_r,
        },
    )

    ctx = _make_ctx(
        left_pose=_pose(p_ee_l0, q_ee_l0),
        right_pose=_pose(p_ee_r0, q_ee_r0),
        objects=objects,
    )
    stages, meta = dual_arm_mod.skill_parallel_place(
        ctx,
        {
            "motion_frame_id": "base_footprint",
            "align_orientation": "full",
            "place_clearance": 0.008,
            "prepare_offset": [0.0, 0.18, 0.06],
            "spread_offset": 0.08,
            "retreat_offset": [0.0, 0.25, -0.05],
            "left_place": {
                "held_object_key": "box_l",
                "held_grasp_id": "bottom",
                "object_key": "shelf1",
                "grasp_id": "place_l",
            },
            "right_place": {
                "held_object_key": "box_r",
                "held_grasp_id": "bottom",
                "object_key": "shelf1",
                "grasp_id": "place_r",
            },
        },
    )

    assert meta.frame_id == "base_footprint"
    assert [s.name for s in stages] == [
        "ParallelPlace-1-Prepare",
        "ParallelPlace-2-Seat",
        "ParallelPlace-3-Release",
        "ParallelPlace-4-Spread",
        "ParallelPlace-5-Retreat",
    ]
    assert stages[0].left.gripper == pytest.approx(0.0)
    assert stages[1].left.gripper == pytest.approx(0.0)
    assert stages[2].left.gripper == pytest.approx(1.0)
    assert stages[2].skip_arrival_check is True
    assert stages[3].left.gripper == pytest.approx(1.0)
    assert stages[4].left.gripper == pytest.approx(1.0)

    # Verify exact rigid-body invariant: T_ee_seat * inv(T_ee_cur) * T_held_cur == T_seat
    for arm_attr, box_pos, box_q, p_ee0, q_ee0, target_local_xyz, q_t in (
        ("left", (0.40, 0.29, 0.99), q_l_box, p_ee_l0, q_ee_l0, (0.0, 0.18, 0.54), q_target_l),
        ("right", (0.31, -0.24, 0.81), q_r_box, p_ee_r0, q_ee_r0, (0.0, -0.18, 0.54), q_target_r),
    ):
        p_h, q_h = _compose_pose(box_pos, box_q, (0.0, 0.0, -0.05), (0.0, 0.0, 0.0, 1.0))
        inv_ee = _invert_pose(p_ee0, q_ee0)
        rel_ee_to_h = _compose_pose(inv_ee[0], inv_ee[1], p_h, q_h)

        seat_arm = getattr(stages[1], arm_attr)
        p_ee_seat = (seat_arm.pose.position.x, seat_arm.pose.position.y, seat_arm.pose.position.z)
        q_ee_seat = pose_quat_xyzw(seat_arm.pose)
        result_p, result_q = _compose_pose(p_ee_seat, q_ee_seat, rel_ee_to_h[0], rel_ee_to_h[1])

        clr = rotate_vector_by_quat((0.0, 0.0, 0.008), q_t)
        expected_p = (
            0.95 + target_local_xyz[0] + clr[0],
            0.0 + target_local_xyz[1] + clr[1],
            0.13 + target_local_xyz[2] + clr[2],
        )
        assert result_p == pytest.approx(expected_p, abs=1e-9)
        assert abs(sum(a * b for a, b in zip(result_q, q_t))) == pytest.approx(1.0, abs=1e-9)

    # Spread offset along target +X (left) and -X (right) rotated by q_target_l/r
    s_l = rotate_vector_by_quat((0.08, 0.0, 0.0), q_target_l)
    s_r = rotate_vector_by_quat((-0.08, 0.0, 0.0), q_target_r)
    assert (
        stages[3].left.pose.position.x - stages[1].left.pose.position.x,
        stages[3].left.pose.position.y - stages[1].left.pose.position.y,
        stages[3].left.pose.position.z - stages[1].left.pose.position.z,
    ) == pytest.approx(s_l, abs=1e-9)
    assert (
        stages[3].right.pose.position.x - stages[1].right.pose.position.x,
        stages[3].right.pose.position.y - stages[1].right.pose.position.y,
        stages[3].right.pose.position.z - stages[1].right.pose.position.z,
    ) == pytest.approx(s_r, abs=1e-9)


def test_parallel_place_shared_box_preserves_hand_spacing_and_caches_live_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = "/World/scene/black_box"
    shelf2 = "/World/scene/shelf2"
    objects = {
        "box_black_01": {"object_prim_path": box, "grasps": {"bottom": "bottom"}},
        "shelf2": {"object_prim_path": shelf2, "grasps": {"place_level2": "place_level2"}},
    }

    q_box = quat_normalize(euler_rpy_to_quat_xyzw(0.05, -0.10, 0.25))
    # Tilted roller rack surface (~5.4 deg pitch)
    q_rack = quat_normalize(euler_rpy_to_quat_xyzw(0.0, -0.095, 1.57))

    p_ee_l0 = (0.45, 0.30, 0.90)
    q_ee_l0 = quat_normalize(euler_rpy_to_quat_xyzw(0.1, 0.2, 0.3))
    p_ee_r0 = (0.45, -0.30, 0.90)
    q_ee_r0 = quat_normalize(euler_rpy_to_quat_xyzw(-0.1, 0.2, -0.3))

    calls = _patch_sim_queries(
        monkeypatch,
        entity_poses={
            box: _pose((0.45, 0.0, 0.85), q_box),
            shelf2: _pose((1.35, 0.0, 0.10), (0.0, 0.0, 1.0, 0.0)),
        },
        grasp_offsets={
            (box, f"{box}/bottom"): (0.0, 0.0, -0.147),
            (shelf2, f"{shelf2}/place_level2"): (-0.57, 0.0, 0.6448),
        },
        grasp_orients={
            (box, f"{box}/bottom"): (0.0, 0.0, 0.0, 1.0),
            (shelf2, f"{shelf2}/place_level2"): q_rack,
        },
    )

    ctx = _make_ctx(
        left_pose=_pose(p_ee_l0, q_ee_l0),
        right_pose=_pose(p_ee_r0, q_ee_r0),
        objects=objects,
        active_object="box_black_01",
    )
    stages, _ = dual_arm_mod.skill_parallel_place(
        ctx,
        {
            "motion_frame_id": "base_footprint",
            "align_orientation": "full",
            "retreat_xyz": [-0.2, 0.0, 0.0],
            "left_place": {"held_grasp_id": "bottom", "object_key": "shelf2", "grasp_id": "place_level2"},
            "right_place": {"held_grasp_id": "bottom", "object_key": "shelf2", "grasp_id": "place_level2"},
        },
    )

    # Same held object queried only once across left and right arms
    assert calls[box] == 1
    assert [s.name for s in stages] == [
        "ParallelPlace-2-Seat",
        "ParallelPlace-3-Release",
        "ParallelPlace-5-Retreat",
    ]

    seat = stages[0]
    d0 = math.dist(p_ee_l0, p_ee_r0)
    d1 = math.dist(
        (seat.left.pose.position.x, seat.left.pose.position.y, seat.left.pose.position.z),
        (seat.right.pose.position.x, seat.right.pose.position.y, seat.right.pose.position.z),
    )
    assert d1 == pytest.approx(d0, abs=1e-9)

    q_rel_0 = quat_normalize(quat_multiply(quat_conjugate(q_ee_l0), q_ee_r0))
    q_rel_1 = quat_normalize(
        quat_multiply(quat_conjugate(pose_quat_xyzw(seat.left.pose)), pose_quat_xyzw(seat.right.pose))
    )
    assert abs(sum(a * b for a, b in zip(q_rel_0, q_rel_1))) == pytest.approx(1.0, abs=1e-9)

    # Retreat in motion_frame via retreat_xyz
    ret = stages[-1]
    assert ret.left.pose.position.x - seat.left.pose.position.x == pytest.approx(-0.2, abs=1e-9)


def test_parallel_place_level_none_max_dist_and_body_tracking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = "/World/scene/box"
    shelf = "/World/scene/shelf"
    objects = {
        "box": {"object_prim_path": box, "grasps": {"bottom": "bottom"}},
        "shelf": {"object_prim_path": shelf, "grasps": {"slot": "slot"}},
    }
    q_tilt = quat_normalize(euler_rpy_to_quat_xyzw(0.25, -0.35, 0.8))
    _patch_sim_queries(
        monkeypatch,
        entity_poses={
            box: _pose((0.4, 0.0, 0.8), q_tilt),
            shelf: _pose((0.9, 0.0, 0.2), (0.0, 0.0, 0.0, 1.0)),
        },
        grasp_offsets={
            (box, f"{box}/bottom"): (0.0, 0.0, 0.0),
            (shelf, f"{shelf}/slot"): (0.0, 0.0, 0.4),
        },
        grasp_orients={},
    )
    body = _pose((0.0, 0.0, 0.7))
    ctx = _make_ctx(
        left_pose=_pose((0.4, 0.2, 0.8), q_tilt),
        right_pose=_pose((0.4, -0.2, 0.8), q_tilt),
        objects=objects,
        body_pose=body,
    )

    # Level mode aligns +Z upward while keeping minimal tilt, plus body_tracking attaches body_pose
    stages_lvl, _ = dual_arm_mod.skill_parallel_place(
        ctx,
        {
            "align_orientation": "level",
            "body_tracking": True,
            "left_place": {"held_object_key": "box", "held_grasp_id": "bottom", "object_key": "shelf", "grasp_id": "slot"},
            "right_place": {"held_object_key": "box", "held_grasp_id": "bottom", "object_key": "shelf", "grasp_id": "slot"},
        },
    )
    for st in stages_lvl:
        assert st.body_pose == body
        assert st.body_frame_id == "base_footprint"
    # Verify leveled box +Z points along (0, 0, 1)
    q_ee_seat = pose_quat_xyzw(stages_lvl[0].left.pose)
    q_delta = quat_normalize(quat_multiply(q_ee_seat, quat_conjugate(q_tilt)))
    z_after = rotate_vector_by_quat((0.0, 0.0, 1.0), quat_normalize(quat_multiply(q_delta, q_tilt)))
    assert z_after == pytest.approx((0.0, 0.0, 1.0), abs=1e-9)

    # None mode preserves initial EE orientation exactly
    stages_none, _ = dual_arm_mod.skill_parallel_place(
        ctx,
        {
            "align_orientation": "none",
            "spread_offset": [0.05, 0.02, 0.0],
            "left_place": {"held_object_key": "box", "held_grasp_id": "bottom", "object_key": "shelf", "grasp_id": "slot"},
            "right_place": {"held_object_key": "box", "held_grasp_id": "bottom", "object_key": "shelf", "grasp_id": "slot"},
        },
    )
    assert abs(sum(a * b for a, b in zip(pose_quat_xyzw(stages_none[0].left.pose), q_tilt))) == pytest.approx(1.0, abs=1e-9)
    assert stages_none[2].left.pose.position.x - stages_none[0].left.pose.position.x == pytest.approx(0.05, abs=1e-9)
    assert stages_none[2].right.pose.position.x - stages_none[0].right.pose.position.x == pytest.approx(-0.05, abs=1e-9)

    # max_held_distance guard triggers
    with pytest.raises(RuntimeError, match="max_held_distance|aborting parallel_place"):
        dual_arm_mod.skill_parallel_place(
            ctx,
            {
                "max_held_distance": 0.10,
                "left_place": {"held_object_key": "box", "held_grasp_id": "bottom", "object_key": "shelf", "grasp_id": "slot"},
                "right_place": {"held_object_key": "box", "held_grasp_id": "bottom", "object_key": "shelf", "grasp_id": "slot"},
            },
        )


def test_block_params_deep_merges_parallel_place() -> None:
    blocks = [BlockSpec(skill="dual_arm.parallel_place", id=None, params={})]
    skill_defaults = {
        "dual_arm.parallel_place": {
            "motion_frame_id": "base_footprint",
            "place_clearance": 0.008,
            "left_place": {
                "held_object_key": "box_blue_01",
                "held_grasp_id": "bottom",
                "object_key": "shelf1",
                "grasp_id": "place_level2_left",
            },
            "right_place": {
                "held_object_key": "box_blue_03",
                "held_grasp_id": "bottom",
                "object_key": "shelf1",
                "grasp_id": "place_level2_right",
            },
        }
    }
    scene_skill_params = {
        "dual_arm.parallel_place": {
            "left_place": {"held_object_key": "box_blue", "grasp_id": "place_level3_left"},
            "right_place": {"held_object_key": "box_blue_02", "grasp_id": "place_level3_right"},
        }
    }
    merged = merge_task_queue_skill_params(blocks, skill_defaults, scene_skill_params)
    p = merged[0].params
    assert p["place_clearance"] == pytest.approx(0.008)
    assert p["left_place"] == {
        "held_object_key": "box_blue",
        "held_grasp_id": "bottom",
        "object_key": "shelf1",
        "grasp_id": "place_level3_left",
    }
    assert p["right_place"] == {
        "held_object_key": "box_blue_02",
        "held_grasp_id": "bottom",
        "object_key": "shelf1",
        "grasp_id": "place_level3_right",
    }


def test_dual_arm_place_single_object_rigid_body_alignment_and_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blade = "/World/scene/wind_turbo_blade/turbo_blade"
    bench = "/World/scene/bg_cube"
    objects = {
        "wind_turbo_blade": {"object_prim_path": blade},
        "bg_cube": {"object_prim_path": bench},
    }

    # Simulated held blade after flip: accumulated -9 deg yaw + 8.5 deg roll + XY drift
    q_target_ideal = quat_normalize(euler_rpy_to_quat_xyzw(math.pi / 2, 0.0, math.pi))
    q_drift = quat_normalize(euler_rpy_to_quat_xyzw(math.radians(8.5), math.radians(-2.0), math.radians(-9.0)))
    q_blade_live = quat_normalize(quat_multiply(q_drift, q_target_ideal))
    p_blade_live = (0.31, -1.24, 0.96)

    # Hands rigidly gripping two handles of the blade
    p_l_local, q_l_local = (-0.02, -0.05, 0.04), quat_normalize(euler_rpy_to_quat_xyzw(0.3, -0.2, 0.4))
    p_r_local, q_r_local = (0.45, -0.04, -0.03), quat_normalize(euler_rpy_to_quat_xyzw(-0.1, 0.5, -0.7))
    p_ee_l0, q_ee_l0 = _compose_pose(p_blade_live, q_blade_live, p_l_local, q_l_local)
    p_ee_r0, q_ee_r0 = _compose_pose(p_blade_live, q_blade_live, p_r_local, q_r_local)

    bench_pos = (0.0635, -1.558, 0.6985)
    call_counts = _patch_sim_queries(
        monkeypatch,
        entity_poses={
            blade: _pose(p_blade_live, q_blade_live),
            bench: _pose(bench_pos, (0.0, 0.0, 0.0, 1.0)),
        },
        grasp_offsets={},
        grasp_orients={},
    )
    ctx = _make_ctx(
        left_pose=_pose(p_ee_l0, q_ee_l0),
        right_pose=_pose(p_ee_r0, q_ee_r0),
        objects=objects,
        active_object="wind_turbo_blade",
        frame_id="world",
    )

    target_off = (0.24, 0.30, 0.25)
    stages, meta = dual_arm_mod.skill_place(
        ctx,
        {
            "motion_frame_id": "world",
            "align_orientation": "full",
            "held_object_key": "wind_turbo_blade",
            "reference_object_key": "bg_cube",
            "object_position_offset": list(target_off),
            "target_orientation_rpy": [math.pi / 2, 0.0, math.pi],
            "prepare_offset": [0.0, 0.0, 0.08],
            "retreat_xyz": [0.0, 0.18, 0.0],
            "retreat_lift_xyz": [0.0, -0.10, 0.18],
        },
    )

    assert meta.frame_id == "world"
    assert call_counts[blade] == 1
    assert [s.name for s in stages] == [
        "PlaceObj-1-Prepare",
        "PlaceObj-2-Seat",
        "PlaceObj-3-Release",
        "PlaceObj-5-Retreat",
        "PlaceObj-6-RetreatLift",
    ]
    assert stages[0].left.gripper == pytest.approx(0.0)
    assert stages[1].left.gripper == pytest.approx(0.0)
    assert stages[2].left.gripper == pytest.approx(1.0)
    assert stages[2].skip_arrival_check is True

    # 1. Exact rigid inter-hand distance & relative orientation preserved
    l_seat = stages[1].left.pose
    r_seat = stages[1].right.pose
    p_l1 = (l_seat.position.x, l_seat.position.y, l_seat.position.z)
    p_r1 = (r_seat.position.x, r_seat.position.y, r_seat.position.z)
    q_l1 = pose_quat_xyzw(l_seat)
    q_r1 = pose_quat_xyzw(r_seat)
    d0 = math.dist(p_ee_l0, p_ee_r0)
    d1 = math.dist(p_l1, p_r1)
    assert d1 == pytest.approx(d0, abs=1e-9)

    rel_q0 = quat_normalize(quat_multiply(quat_conjugate(q_ee_l0), q_ee_r0))
    rel_q1 = quat_normalize(quat_multiply(quat_conjugate(q_l1), q_r1))
    assert abs(sum(a * b for a, b in zip(rel_q0, rel_q1))) == pytest.approx(1.0, abs=1e-9)

    # 2. Both hands map the single held blade to exact target (p_seat, q_target_ideal)
    expected_p = (
        bench_pos[0] + target_off[0],
        bench_pos[1] + target_off[1],
        bench_pos[2] + target_off[2],
    )
    for p_ee0, q_ee0, p_ee1, q_ee1 in ((p_ee_l0, q_ee_l0, p_l1, q_l1), (p_ee_r0, q_ee_r0, p_r1, q_r1)):
        inv_ee = _invert_pose(p_ee0, q_ee0)
        rel_ee_to_blade = _compose_pose(inv_ee[0], inv_ee[1], p_blade_live, q_blade_live)
        res_p, res_q = _compose_pose(p_ee1, q_ee1, rel_ee_to_blade[0], rel_ee_to_blade[1])
        assert res_p == pytest.approx(expected_p, abs=1e-9)
        assert abs(sum(a * b for a, b in zip(res_q, q_target_ideal))) == pytest.approx(1.0, abs=1e-9)

    # 3. Prepare offset is in reference frame (straight +Z above bench, NOT rotated by blade target_orientation_rpy)
    assert stages[0].left.pose.position.x == pytest.approx(p_l1[0], abs=1e-9)
    assert stages[0].left.pose.position.y == pytest.approx(p_l1[1], abs=1e-9)
    assert stages[0].left.pose.position.z == pytest.approx(p_l1[2] + 0.08, abs=1e-9)

    # 4. Sequential retreat_xyz then retreat_lift_xyz in motion_frame
    assert stages[3].left.pose.position.y == pytest.approx(p_l1[1] + 0.18, abs=1e-9)
    assert stages[4].left.pose.position.y == pytest.approx(p_l1[1] + 0.08, abs=1e-9)
    assert stages[4].left.pose.position.z == pytest.approx(p_l1[2] + 0.18, abs=1e-9)


def test_dual_arm_place_legacy_midpoint_mode_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench = "/World/scene/bg_cube"
    objects = {"bg_cube": {"object_prim_path": bench}}
    _patch_sim_queries(
        monkeypatch,
        entity_poses={bench: _pose((0.0, -1.5, 0.7), (0.0, 0.0, 0.0, 1.0))},
        grasp_offsets={},
        grasp_orients={},
    )
    ctx = _make_ctx(
        left_pose=_pose((0.2, -1.0, 1.0)),
        right_pose=_pose((-0.2, -1.0, 1.0)),
        objects=objects,
        frame_id="world",
    )
    stages, _ = dual_arm_mod.skill_place(
        ctx,
        {
            "motion_frame_id": "world",
            "reference_object_key": "bg_cube",
            "object_position_offset": [0.0, 0.3, 0.2],
            "retreat_xyz": [0.0, 0.15, 0.0],
        },
    )
    assert stages[0].name.startswith("PlaceRel-")
    mid_y = 0.5 * (stages[0].left.pose.position.y + stages[0].right.pose.position.y)
    assert mid_y == pytest.approx(-1.2, abs=1e-9)
