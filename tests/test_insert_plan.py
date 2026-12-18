"""Unit tests for pure insert planning (no ROS calls)."""

from __future__ import annotations

import math

import pytest
from geometry_msgs.msg import Pose

from robot_action_composer.task_runtime.placement import (
    align_correction,
    align_ee_to_object_axis,
    align_ee_to_object_pose,
    compute_insert_geometry,
    object_axis_in_world,
    retreat_point,
    tilt_deg,
    vec_norm,
    vec_sub,
)


def _pose_with_quat(qx: float, qy: float, qz: float, qw: float) -> Pose:
    p = Pose()
    p.orientation.x = qx
    p.orientation.y = qy
    p.orientation.z = qz
    p.orientation.w = qw
    return p


def _approx(a: tuple[float, ...], b: tuple[float, ...], tol: float = 1e-9) -> bool:
    return all(abs(x - y) <= tol for x, y in zip(a, b, strict=True))


def test_insert_axis_comes_from_target_object_orientation() -> None:
    # +90° about X maps object-local +Z to (0, -1, 0)
    s = math.sin(math.pi / 4)
    c = math.cos(math.pi / 4)
    pose = _pose_with_quat(s, 0.0, 0.0, c)

    up = object_axis_in_world(pose, "+z")
    down = object_axis_in_world(pose, "-z")

    assert _approx(up, (0.0, -1.0, 0.0), 1e-9)
    assert _approx(down, (0.0, 1.0, 0.0), 1e-9)
    assert tilt_deg(up, down) == pytest.approx(0.0)


def test_insert_geometry_uses_object_axis_for_approach_and_depth() -> None:
    geom = compute_insert_geometry(
        rim=(1.0, 2.0, 3.0),
        insert_dir=(0.0, 0.0, -1.0),
        insert_depth=0.06,
        approach_distance=0.08,
    )

    assert _approx(geom.approach, (1.0, 2.0, 3.08))
    assert _approx(geom.rim, (1.0, 2.0, 3.0))
    assert _approx(geom.deep, (1.0, 2.0, 2.94))
    assert _approx(geom.insert_dir, (0.0, 0.0, -1.0))


def test_insert_geometry_rejects_bad_depth() -> None:
    with pytest.raises(ValueError):
        compute_insert_geometry(
            rim=(0.0, 0.0, 0.0),
            insert_dir=(0.0, 0.0, -1.0),
            insert_depth=0.0,
            approach_distance=0.05,
        )
    with pytest.raises(ValueError):
        compute_insert_geometry(
            rim=(0.0, 0.0, 0.0),
            insert_dir=(0.0, 0.0, -1.0),
            insert_depth=0.31,
            approach_distance=0.05,
        )


def test_align_ee_to_object_axis_levels_held_axis_and_keeps_bottom_on_rim() -> None:
    s = math.sin(math.pi / 24)  # half-angle → 15° rotation about X
    c = math.cos(math.pi / 24)

    ee = Pose()
    ee.position.x, ee.position.y, ee.position.z = 0.0, 0.0, 0.0
    ee.orientation.w = 1.0

    held = Pose()
    held.position.x, held.position.y, held.position.z = 0.0, 0.0, -0.1
    held.orientation.x = s
    held.orientation.w = c

    aligned = align_ee_to_object_axis(
        ee_pose=ee,
        held_pose=held,
        rim_bottom=(1.0, 2.0, 3.0),
        desired_object_axis=(0.0, 0.0, 1.0),
    )

    assert aligned.correction_deg == pytest.approx(15.0, abs=1e-6)
    assert _approx(aligned.object_axis_after, (0.0, 0.0, 1.0), 1e-6)
    # the object bottom is 0.1 m from the EE, so the EE must stay 0.1 m from the rim
    assert vec_norm(vec_sub(aligned.rim, (1.0, 2.0, 3.0))) == pytest.approx(0.1, abs=1e-6)


def test_retreat_point_moves_opposite_the_insert_axis() -> None:
    deep = (1.0, 2.0, 2.94)
    retreat = retreat_point(deep=deep, insert_dir=(0.0, 0.0, -1.0), distance=0.08)
    assert _approx(retreat, (1.0, 2.0, 3.02))
    # zero distance stays at the seat
    assert retreat_point(deep=deep, insert_dir=(0.0, 0.0, -1.0), distance=0.0) == deep


def test_align_correction_returns_delta_and_guards_limit() -> None:
    corr = align_correction(
        target_bottom_rim=(1.0, 0.0, 0.0),
        bottom_now=(0.99, 0.0, 0.0),
        max_corr=0.03,
    )
    assert _approx(corr, (0.01, 0.0, 0.0), 1e-6)

    with pytest.raises(RuntimeError):
        align_correction(
            target_bottom_rim=(1.0, 0.0, 0.0),
            bottom_now=(0.9, 0.0, 0.0),
            max_corr=0.03,
        )


def test_tilt_deg_treats_opposite_axes_as_aligned() -> None:
    assert tilt_deg((0.0, 0.0, 1.0), (0.0, 0.0, -1.0)) == pytest.approx(0.0)
    assert tilt_deg((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)) == pytest.approx(90.0)


def _yaw_quat(deg: float) -> tuple[float, float, float, float]:
    h = math.radians(deg) * 0.5
    return (0.0, 0.0, math.sin(h), math.cos(h))


def test_align_ee_to_object_pose_corrects_yaw_that_axis_mode_keeps() -> None:
    # Held box is yawed 90deg relative to the slot: axis mode keeps yaw, full mode fixes it.
    ee = Pose()
    ee.orientation.w = 1.0
    held = Pose()
    held.position.z = -0.2
    held.orientation.z, held.orientation.w = _yaw_quat(90.0)[2], _yaw_quat(90.0)[3]

    axis = align_ee_to_object_axis(
        ee_pose=ee, held_pose=held, rim_bottom=(0.5, 0.0, 1.0), desired_object_axis=(0.0, 0.0, 1.0)
    )
    assert axis.correction_deg == pytest.approx(0.0, abs=1e-6)

    full = align_ee_to_object_pose(
        ee_pose=ee, held_pose=held, rim_bottom=(0.5, 0.0, 1.0), target_object_quat=(0.0, 0.0, 0.0, 1.0)
    )
    assert full.correction_deg == pytest.approx(90.0, abs=1e-6)
    # EE yaw must rotate -90deg so the held box ends at identity
    assert _approx(full.orientation, _yaw_quat(-90.0), 1e-9) or _approx(
        tuple(-v for v in full.orientation), _yaw_quat(-90.0), 1e-9
    )
    # grip point (0.2 m below EE) lands on the rim
    assert _approx(full.rim, (0.5, 0.0, 1.2), 1e-9)


def test_align_ee_to_object_pose_uses_symmetry_to_minimise_rotation() -> None:
    ee = Pose()
    ee.orientation.w = 1.0
    held = Pose()
    held.orientation.z, held.orientation.w = _yaw_quat(170.0)[2], _yaw_quat(170.0)[3]

    plain = align_ee_to_object_pose(
        ee_pose=ee, held_pose=held, rim_bottom=(0.0, 0.0, 0.0), target_object_quat=(0.0, 0.0, 0.0, 1.0)
    )
    sym = align_ee_to_object_pose(
        ee_pose=ee,
        held_pose=held,
        rim_bottom=(0.0, 0.0, 0.0),
        target_object_quat=(0.0, 0.0, 0.0, 1.0),
        symmetry_axis=(0.0, 0.0, 1.0),
        symmetry_deg=180.0,
    )
    assert plain.correction_deg == pytest.approx(170.0, abs=1e-6)
    assert sym.correction_deg == pytest.approx(10.0, abs=1e-6)


def test_skill_move_held_to_registered_and_plans_prepare_and_target(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from robot_action_composer.task_runtime.registry import get_skill
    from robot_action_composer.task_runtime.skills import single_arm as sa

    fn = get_skill("single_arm.move_held_to")
    assert fn is sa.skill_move_held_to

    ee_now = Pose()
    ee_now.position.x, ee_now.position.y, ee_now.position.z = 0.40, -0.20, 1.30
    ee_now.orientation.w = 1.0
    held_now = Pose()
    held_now.position.x, held_now.position.y, held_now.position.z = 0.40, -0.20, 1.25
    held_now.orientation.w = 1.0
    target_now = Pose()
    target_now.position.x, target_now.position.y, target_now.position.z = 0.70, -0.30, 1.32
    target_now.orientation.w = 1.0

    monkeypatch.setattr(sa, "_refresh_live_base_pose_if_available", lambda _ctx: None)
    monkeypatch.setattr(sa, "resolve_pick_object_binding", lambda *_a, **_k: ("/World/hopper", (0.0, 0.0, 0.0)))
    monkeypatch.setattr(
        sa,
        "_resolve_object_target_pose_from_pick_like_params",
        lambda **_k: (target_now, target_now, "base_footprint"),
    )
    monkeypatch.setattr(sa, "resolve_grasp_prim_path", lambda *_a, **_k: None)
    monkeypatch.setattr(sa, "read_current_ee_pose_in_motion_frame", lambda *_a, **_k: (ee_now, "base_footprint"))
    monkeypatch.setattr(sa, "feedback_pose_as_eef", lambda *_a, **_k: ee_now)
    monkeypatch.setattr(sa, "_held_marker_pose", lambda *_a, **_k: (held_now, "/World/box/mouth"))
    monkeypatch.setattr(sa, "_stages_in_command_ee_frame", lambda _c, stages, **_k: stages)
    monkeypatch.setattr(sa, "_apply_arm_movel_duration", lambda *_a, **_k: None)

    ctx = SimpleNamespace(
        interface=SimpleNamespace(right_arm_handler=object(), left_arm_handler=None),
        frame_id="base_footprint",
        objects={},
        grasp_offset_cache={},
        use_stamped=True,
        gripper_closed=0.0,
    )
    stages, meta = fn(
        ctx,
        {
            "arm": "right",
            "held_object_key": "black_box_01",
            "held_grasp_id": "mouth",
            "object_key": "bg1_release",
            "grasp_id": "pour_pre",
            "align_orientation": "full",
            "prepare_offset": [0.0, 0.0, 0.05],
            "gripper": 0.0,
        },
    )
    assert meta.frame_id == "base_footprint"
    assert [s.name for s in stages] == ["TaskQ-MoveHeld-1-Prepare", "TaskQ-MoveHeld-2-Target"]
    # EE is +0.05m above held mouth -> target EE z = 1.32 + 0.05 = 1.37, prepare z = 1.42
    assert stages[0].right.pose.position.z == pytest.approx(1.42)
    assert stages[1].right.pose.position.z == pytest.approx(1.37)

    # Guard against excessive rotation when max_rotation_deg is set
    with pytest.raises(ValueError, match="max_rotation_deg"):
        fn(
            ctx,
            {
                "arm": "right",
                "held_object_key": "black_box_01",
                "object_key": "bg1_release",
                "target_orientation_rpy": [1.5, 0.0, 0.0],
                "max_rotation_deg": 30.0,
            },
        )


def test_skill_insert_uses_grasp_frame_for_sloped_axis(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from robot_action_composer.task_runtime.skills import single_arm as sa

    ee_now = Pose()
    ee_now.position.x, ee_now.position.y, ee_now.position.z = 0.0, 0.0, 1.0
    ee_now.orientation.w = 1.0

    held_now = Pose()
    held_now.position.x, held_now.position.y, held_now.position.z = 0.0, 0.0, 1.0
    held_now.orientation.w = 1.0

    slot_pose = Pose()
    slot_pose.position.x, slot_pose.position.y, slot_pose.position.z = 0.5, 0.0, 1.0
    slot_pose.orientation.w = 1.0

    # Grasp marker tilted +45 deg around Y: local +Z maps to (+sin45, 0, +cos45)
    s45 = math.sin(math.pi / 8)
    c45 = math.cos(math.pi / 8)
    q_grasp_local = (0.0, s45, 0.0, c45)

    monkeypatch.setattr(sa, "_refresh_live_base_pose_if_available", lambda _ctx: None)
    monkeypatch.setattr(sa, "resolve_pick_object_binding", lambda *_a, **_k: ("/World/slot", (0.0, 0.0, 0.0)))
    monkeypatch.setattr(
        sa,
        "_resolve_object_target_pose_from_pick_like_params",
        lambda **_k: (slot_pose, slot_pose, "base_footprint"),
    )
    monkeypatch.setattr(sa, "resolve_grasp_prim_path", lambda *_a, **_k: "/World/slot/entry")
    monkeypatch.setattr(sa, "resolve_object_local_orient_from_grasp_prim", lambda *_a, **_k: q_grasp_local)
    monkeypatch.setattr(sa, "read_current_ee_pose_in_motion_frame", lambda *_a, **_k: (ee_now, "base_footprint"))
    monkeypatch.setattr(sa, "feedback_pose_as_eef", lambda *_a, **_k: ee_now)
    monkeypatch.setattr(sa, "resolve_held_object_pose", lambda *_a, **_k: (held_now, "/World/part/grasp"))
    monkeypatch.setattr(sa, "_stages_in_command_ee_frame", lambda _c, stages, **_k: stages)
    monkeypatch.setattr(sa, "_apply_arm_movel_duration", lambda *_a, **_k: None)

    ctx = SimpleNamespace(
        task_cfg=sa.QueueSingleArmSlice.from_overrides({}),
        interface=SimpleNamespace(left_arm_handler=object(), right_arm_handler=None),
        frame_id="base_footprint",
        objects={},
        grasp_offset_cache={},
        use_stamped=True,
        gripper_closed=0.0,
        gripper_open=1.0,
    )
    plan = sa.skill_insert(
        ctx,
        {
            "arm": "left",
            "held_object_key": "part",
            "held_grasp_id": "grasp",
            "object_key": "slot",
            "grasp_id": "entry",
            "insert_axis_frame": "grasp",
            "insert_axis": "+z",
            "align_orientation": "full",
            "approach_distance": 0.10,
            "insert_depth": 0.04,
            "retreat_distance": 0.06,
            "live_align_compensate": False,
        },
    )
    stages, meta = plan.stages, plan.meta
    assert meta.frame_id == "base_footprint"
    by_name = {s.name: s.left.pose.position for s in stages}
    d = math.sqrt(0.5)
    # Approach is -0.10 along (+d, 0, +d) from rim (0.5, 0, 1.0)
    assert by_name["TaskQ-Insert-1-Approach"].x == pytest.approx(0.5 - 0.10 * d, abs=1e-6)
    assert by_name["TaskQ-Insert-1-Approach"].z == pytest.approx(1.0 - 0.10 * d, abs=1e-6)
    # Deep seat is +0.04 along (+d, 0, +d) from rim (0.5, 0, 1.0)
    assert by_name["TaskQ-Insert-4-Insert"].x == pytest.approx(0.5 + 0.04 * d, abs=1e-6)
    assert by_name["TaskQ-Insert-4-Insert"].z == pytest.approx(1.0 + 0.04 * d, abs=1e-6)
    # Retreat is -0.06 along (+d, 0, +d) from deep seat
    assert by_name["TaskQ-Insert-6-Retreat"].x == pytest.approx(0.5 - 0.02 * d, abs=1e-6)
    assert by_name["TaskQ-Insert-6-Retreat"].z == pytest.approx(1.0 - 0.02 * d, abs=1e-6)


def test_skill_insert_release_unhook_offsets_and_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from robot_action_composer.task_runtime.skills import single_arm as sa

    ee_now = Pose()
    ee_now.position.x, ee_now.position.y, ee_now.position.z = 0.0, 0.0, 1.0
    ee_now.orientation.w = 1.0

    held_now = Pose()
    held_now.position.x, held_now.position.y, held_now.position.z = 0.0, 0.0, 1.0
    held_now.orientation.w = 1.0

    slot_pose = Pose()
    slot_pose.position.x, slot_pose.position.y, slot_pose.position.z = 0.5, 0.0, 1.0
    slot_pose.orientation.w = 1.0

    monkeypatch.setattr(sa, "_refresh_live_base_pose_if_available", lambda _ctx: None)
    monkeypatch.setattr(sa, "resolve_pick_object_binding", lambda *_a, **_k: ("/World/slot", (0.0, 0.0, 0.0)))
    monkeypatch.setattr(
        sa,
        "_resolve_object_target_pose_from_pick_like_params",
        lambda **_k: (slot_pose, slot_pose, "base_footprint"),
    )
    monkeypatch.setattr(sa, "resolve_grasp_prim_path", lambda *_a, **_k: None)
    monkeypatch.setattr(sa, "read_current_ee_pose_in_motion_frame", lambda *_a, **_k: (ee_now, "base_footprint"))
    monkeypatch.setattr(sa, "feedback_pose_as_eef", lambda *_a, **_k: ee_now)
    monkeypatch.setattr(sa, "resolve_held_object_pose", lambda *_a, **_k: (held_now, "/World/part/bottom"))
    monkeypatch.setattr(sa, "_stages_in_command_ee_frame", lambda _c, stages, **_k: stages)
    monkeypatch.setattr(sa, "_apply_arm_movel_duration", lambda *_a, **_k: None)

    ctx = SimpleNamespace(
        task_cfg=sa.QueueSingleArmSlice.from_overrides({}),
        interface=SimpleNamespace(left_arm_handler=None, right_arm_handler=object()),
        frame_id="base_footprint",
        objects={},
        grasp_offset_cache={},
        use_stamped=True,
        gripper_closed=0.0,
        gripper_open=1.0,
    )
    plan = sa.skill_insert(
        ctx,
        {
            "arm": "right",
            "held_object_key": "part",
            "held_grasp_id": "bottom",
            "object_key": "slot",
            "insert_axis": "-z",
            "align_orientation": "none",
            "approach_distance": 0.10,
            "insert_depth": 0.05,
            "release_unhook_offsets": [[0.0, -0.006, 0.010]],
            "release_unhook_movel_duration": 0.7,
            "arm_movel_duration": 2.0,
            "retreat_distance": 0.10,
            "live_align_compensate": False,
        },
    )
    by_name = {s.name: s for s in plan.stages}
    assert "TaskQ-Insert-5b-Unhook-1" in by_name
    unhook = by_name["TaskQ-Insert-5b-Unhook-1"]
    retreat = by_name["TaskQ-Insert-6-Retreat"]
    assert unhook.movel_duration == pytest.approx(0.7)
    assert retreat.movel_duration == pytest.approx(2.0)
    assert unhook.right.pose.position.y == pytest.approx(-0.006, abs=1e-6)
    assert unhook.right.pose.position.z == pytest.approx(1.0 - 0.05 + 0.010, abs=1e-6)
    assert retreat.right.pose.position.z == pytest.approx(1.0 - 0.05 + 0.010 + 0.10, abs=1e-6)

    # World/motion frame unhook ignores tilted EE orientation
    ee_now.orientation.y = math.sin(math.radians(15.0) / 2.0)
    ee_now.orientation.w = math.cos(math.radians(15.0) / 2.0)
    plan_w = sa.skill_insert(
        ctx,
        {
            "arm": "right",
            "held_object_key": "part",
            "held_grasp_id": "bottom",
            "object_key": "slot",
            "insert_axis": "-z",
            "align_orientation": "none",
            "approach_distance": 0.10,
            "insert_depth": 0.05,
            "release_unhook_frame": "world",
            "release_unhook_offsets": [[-0.16, 0.022, 0.010]],
            "retreat_distance": 0.0,
            "live_align_compensate": False,
        },
    )
    uh_w = {s.name: s for s in plan_w.stages}["TaskQ-Insert-5b-Unhook-1"]
    assert uh_w.right.pose.position.x == pytest.approx(0.5 - 0.16, abs=1e-6)
    assert uh_w.right.pose.position.y == pytest.approx(0.022, abs=1e-6)
    assert uh_w.right.pose.position.z == pytest.approx(1.0 - 0.05 + 0.010, abs=1e-6)
