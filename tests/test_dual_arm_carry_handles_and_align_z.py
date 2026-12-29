"""Unit tests for handle-based dual_arm.carry and Z-leveling in dual_arm.bimanual_align."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

from geometry_msgs.msg import Pose
import pytest

from robot_action_composer.motion_generation.sequence.cartesian_stages import CARRY_STAGE_SUFFIXES
from robot_action_composer.task_runtime.config.merged import build_merged_queue_config
from robot_action_composer.task_runtime.placement import frames as frames_mod
from robot_action_composer.task_runtime.skills import dual_arm as dual_arm_mod
from robot_action_composer.task_runtime.skills import single_arm as single_arm_mod
from robot_action_composer.task_runtime import object_binding as object_binding_mod


def _pose(
    x: float,
    y: float,
    z: float,
    q: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
) -> Pose:
    p = Pose()
    p.position.x = float(x)
    p.position.y = float(y)
    p.position.z = float(z)
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = q
    return p


def test_carry_handles_with_pregrasp_lift_and_ee_tip(monkeypatch: pytest.MonkeyPatch) -> None:
    box_prim = "/World/scene/port7/box_black_01/black_box"
    handle_01_prim = f"{box_prim}/handle_01"
    handle_02_prim = f"{box_prim}/handle_02"
    s2 = math.sqrt(0.5)
    q_rz_90 = (0.0, 0.0, s2, s2)

    monkeypatch.setattr(
        single_arm_mod,
        "get_object_pose_from_service",
        lambda _bp, _bq, prim, include_orientation=True: _pose(0.60, 0.0, 0.917, q_rz_90),
    )

    def _fake_local_offset(obj: str, grasp: str, *, cache: Any = None) -> tuple[float, float, float]:
        assert obj == box_prim
        if grasp == handle_01_prim:
            return (0.3034, 0.0032, -0.0070)
        if grasp == handle_02_prim:
            return (-0.3034, 0.0032, -0.0070)
        raise AssertionError(f"unexpected grasp {grasp!r}")

    monkeypatch.setattr(object_binding_mod, "resolve_object_local_offset_from_grasp_prim", _fake_local_offset)
    monkeypatch.setattr(
        single_arm_mod,
        "resolve_object_local_orient_from_grasp_prim",
        lambda obj, grasp, *, cache=None: (0.0, 0.0, 0.0, 1.0),
    )

    # Mock pad_tcp -> mount_link (left/right symmetric along +/-Y in mount_link, R = Rz(+90°))
    def _fake_rel_pose(parent: str, tip: str, *, cache: Any = None, live: bool = False):
        sign = -1.0 if "/left_" in parent else 1.0
        return (0.10995, sign * 0.035, -0.078), q_rz_90

    monkeypatch.setattr(frames_mod, "resolve_prim_relative_pose", _fake_rel_pose)

    def _fake_convert_ee(pose: Pose, src_frame: str, dst_frame: str, timeout: float = 2.0) -> Pose:
        # Pure translation from {arm}_end_effector_mount_link -> {arm}_fixed_contact_link with R=I
        assert src_frame.endswith("_end_effector_mount_link")
        assert dst_frame.endswith("_fixed_contact_link")
        sign = -1.0 if src_frame.startswith("left_") else 1.0
        return _pose(
            pose.position.x + 0.10995,
            pose.position.y + sign * 0.03185,
            pose.position.z - 0.1329,
            (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w),
        )

    set_params_calls: list[tuple[str, dict[str, Any]]] = []
    iface = SimpleNamespace(
        arm_controller="/arm_controller",
        set_node_parameters=lambda *, full_node_name, parameters: set_params_calls.append((full_node_name, parameters))
        or True,
        convert_ee_frame_pose=_fake_convert_ee,
    )
    pair_l = SimpleNamespace(
        parent_prim="/World/Galbot_S1/Arms/left_link7/left_end_effector_mount_link",
        tip_prim="/World/Galbot_S1/Arms/left_link7/left_end_effector_mount_link/Gripper_Ge103In/pad_tcp",
        parent_frame="{arm}_end_effector_mount_link",
    )
    pair_r = SimpleNamespace(
        parent_prim="/World/Galbot_S1/Arms/right_link7/right_end_effector_mount_link",
        tip_prim="/World/Galbot_S1/Arms/right_link7/right_end_effector_mount_link/Gripper_Ge103In/pad_tcp",
        parent_frame="{arm}_end_effector_mount_link",
    )
    robot_cfg = SimpleNamespace(
        ee_command_frame="{arm}_fixed_contact_link",
        ee_tip={"left": pair_l, "right": pair_r},
    )
    ctx = SimpleNamespace(
        interface=iface,
        robot_cfg=robot_cfg,
        carry_task_cfg=None,
        objects={
            "box_black_01": {
                "object_prim_path": box_prim,
                "grasps": {"handle_01": "handle_01", "handle_02": "handle_02"},
            }
        },
        active_object="box_black_01",
        grasp_offset_cache={},
        ee_tip_pose_cache={},
        frame_id="base_link",
        use_stamped=True,
        base_link_entity_path="",
        base_world_pos=(0.0, 0.0, 0.0),
        base_world_quat=(0.0, 0.0, 0.0, 1.0),
        gripper_open=1.0,
        gripper_closed=0.0,
        gripper_for_return_home=1.0,
    )

    stages, meta = dual_arm_mod.skill_carry(
        ctx,  # type: ignore[arg-type]
        {
            "left_grasp_id": "handle_01",
            "right_grasp_id": "handle_02",
            "arm_merge_distance_y": 0.04,
            "ee_pregrasp_lift_offset": [0.0, 0.0, 0.05],
            "ee_retreat_offset": [0.0, 0.2, 0.05],
            "motion_frame_id": "base_link",
            "arm_movel_duration": 2.0,
        },
    )

    assert meta.frame_id == "base_link"
    assert set_params_calls == [("/arm_controller", {"movel_duration": 2.0})]
    expected_suffixes = [
        f"Carry-1-{CARRY_STAGE_SUFFIXES[1]}",
        f"Carry-2-{CARRY_STAGE_SUFFIXES[2]}",
        f"Carry-3-{CARRY_STAGE_SUFFIXES[3]}",
        f"Carry-4-{CARRY_STAGE_SUFFIXES[4]}",
        f"Carry-5-{CARRY_STAGE_SUFFIXES[6]}",
    ]
    assert [s.name for s in stages] == expected_suffixes

    fwd, close_in, pregrasp, grasp, retreat = stages
    assert fwd.left.gripper == 1.0 and fwd.right.gripper == 1.0
    assert close_in.left.gripper == 1.0 and close_in.right.gripper == 1.0
    assert pregrasp.left.gripper == 1.0 and pregrasp.right.gripper == 1.0
    assert grasp.left.gripper == 0.0 and grasp.right.gripper == 0.0 and grasp.wait_gripper_settle
    assert retreat.left.gripper == 0.0 and retreat.right.gripper == 0.0

    # Symmetric Y positions & Z progression (CloseIn -> PregraspLift +0.05 -> Grasp -> Retreat +0.05Z, -0.20X)
    assert fwd.left.pose.position.y == pytest.approx(close_in.left.pose.position.y + 0.04, abs=1e-5)
    assert fwd.right.pose.position.y == pytest.approx(close_in.right.pose.position.y - 0.04, abs=1e-5)
    assert close_in.left.pose.position.y == pytest.approx(-close_in.right.pose.position.y, abs=1e-5)
    assert close_in.left.pose.position.z == pytest.approx(close_in.right.pose.position.z, abs=1e-5)
    assert pregrasp.left.pose.position.z == pytest.approx(close_in.left.pose.position.z + 0.05, abs=1e-5)
    assert grasp.left.pose.position.z == pytest.approx(pregrasp.left.pose.position.z, abs=1e-5)
    assert retreat.left.pose.position.z == pytest.approx(pregrasp.left.pose.position.z + 0.05, abs=1e-5)
    assert retreat.left.pose.position.x == pytest.approx(pregrasp.left.pose.position.x - 0.20, abs=1e-5)
    assert all(s.frame_id == "base_link" for s in stages)


def test_carry_handles_config_merges_from_scene_preset() -> None:
    cfg = build_merged_queue_config(
        runtime_defaults={"base_link_entity_path": "/World/Galbot_S1/SteeringChassis/base_link"},
        skill_defaults={
            "dual_arm.carry": {
                "left_grasp_id": "handle_01",
                "right_grasp_id": "handle_02",
                "arm_merge_distance_y": 0.04,
                "ee_pregrasp_lift_offset": [0.0, 0.0, 0.05],
                "ee_retreat_offset": [0.0, 0.2, 0.05],
                "motion_frame_id": "base_link",
                "arm_movel_duration": 2.0,
            }
        },
        scene_preset={
            "active_object": "box_black_03",
            "skill_params": {
                "dual_arm.carry": {
                    "ee_retreat_offset": [0.0, 0.1, 0.05],
                }
            },
        },
    )
    assert cfg.carry is not None
    assert cfg.carry.left_grasp_id == "handle_01"
    assert cfg.carry.right_grasp_id == "handle_02"
    assert cfg.carry.arm_merge_distance_y == pytest.approx(0.04)
    assert tuple(cfg.carry.ee_pregrasp_lift_offset or ()) == (0.0, 0.0, 0.05)
    assert tuple(cfg.carry.ee_retreat_offset or ()) == (0.0, 0.1, 0.05)


def test_bimanual_align_levels_z_by_default_when_z_specified() -> None:
    iface = SimpleNamespace(
        left_arm_handler=SimpleNamespace(get_pose=lambda: _pose(0.46, 0.30, 1.08), get_frame_id=lambda: "base_link"),
        right_arm_handler=SimpleNamespace(get_pose=lambda: _pose(0.46, -0.30, 1.02), get_frame_id=lambda: "base_link"),
    )
    ctx = SimpleNamespace(
        interface=iface,
        objects=None,
        frame_id="base_link",
        use_stamped=True,
        carry_task_cfg=None,
        gripper_closed=0.0,
    )

    # Even when midpoint Z is already 1.05, explicit Z in align_position levels both hands to 1.05
    stages, meta = dual_arm_mod.skill_bimanual_align(
        ctx,  # type: ignore[arg-type]
        {"align_position": [0.46, 0.0, 1.05], "motion_frame_id": "base_link"},
    )
    assert meta.frame_id == "base_link"
    assert len(stages) == 1
    assert stages[0].left.pose.position.z == pytest.approx(1.05, abs=1e-6)
    assert stages[0].right.pose.position.z == pytest.approx(1.05, abs=1e-6)

    # Explicit level_z=False preserves the initial 0.06m Z offset
    stages_unleveled, _ = dual_arm_mod.skill_bimanual_align(
        ctx,  # type: ignore[arg-type]
        {"align_position": [0.46, 0.0, 1.15], "level_z": False, "motion_frame_id": "base_link"},
    )
    assert stages_unleveled[0].left.pose.position.z == pytest.approx(1.18, abs=1e-6)
    assert stages_unleveled[0].right.pose.position.z == pytest.approx(1.12, abs=1e-6)


def test_parallel_place_place_offset_and_post_release_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    box_prim = "/World/scene/port7/box_black_01/black_box"
    shelf_prim = "/World/scene/port3/shelf2/shelf2"
    bottom_prim = f"{box_prim}/bottom"
    level_prim = f"{shelf_prim}/place_level2"

    # Tilted target marker: +90deg yaw (so target +Y points along base +X... wait: Rx(+4deg) tilt after Rz(-90deg))
    # Use a simple Rx(+0.2 rad) tilt on target marker so target +Y and +Z are tilted in base frame.
    tilt = 0.2
    q_tilt = (math.sin(tilt / 2.0), 0.0, 0.0, math.cos(tilt / 2.0))

    monkeypatch.setattr(
        dual_arm_mod,
        "get_object_pose_from_service",
        lambda _bp, _bq, prim, include_orientation=True, **_kw: (
            _pose(0.45, 0.0, 1.00) if prim == box_prim else _pose(0.88, 0.0, 0.75)
        ),
    )
    monkeypatch.setattr(
        object_binding_mod,
        "resolve_object_local_offset_from_grasp_prim",
        lambda obj, grasp, *, cache=None: (0.0, 0.0, 0.0),
    )
    monkeypatch.setattr(
        dual_arm_mod,
        "resolve_object_local_orient_from_grasp_prim",
        lambda obj, grasp, *, cache=None: (
            q_tilt if grasp == level_prim else (0.0, 0.0, 0.0, 1.0)
        ),
    )

    iface = SimpleNamespace(
        left_arm_handler=SimpleNamespace(get_pose=lambda: _pose(0.45, 0.30, 1.14), get_frame_id=lambda: "base_link"),
        right_arm_handler=SimpleNamespace(get_pose=lambda: _pose(0.45, -0.30, 1.14), get_frame_id=lambda: "base_link"),
        arm_controller="/arm_controller",
        set_node_parameters=lambda **_kw: True,
    )
    ctx = SimpleNamespace(
        interface=iface,
        objects={
            "box_black_01": {"object_prim_path": box_prim, "grasps": {"bottom": "bottom"}},
            "shelf2": {"object_prim_path": shelf_prim, "grasps": {"place_level2": "place_level2"}},
        },
        active_object="box_black_01",
        grasp_offset_cache={},
        object_resolution=None,
        frame_id="base_link",
        use_stamped=True,
        base_world_pos=(0.0, 0.0, 0.0),
        base_world_quat=(0.0, 0.0, 0.0, 1.0),
        gripper_open=1.0,
        gripper_closed=0.0,
        gripper_for_return_home=0.0,
    )

    stages, _ = dual_arm_mod.skill_parallel_place(
        ctx,  # type: ignore[arg-type]
        {
            "motion_frame_id": "base_link",
            "align_orientation": "full",
            "place_offset": [0.0, 0.05, 0.0],
            "place_clearance": 0.020,
            "prepare_offset": [0.0, 0.20, 0.05],
            "post_release_offset": [0.0, 0.0, -0.014],
            "spread_offset": 0.06,
            "retreat_offset": [0.0, 0.36, 0.0],
            "left_place": {"held_grasp_id": "bottom", "object_key": "shelf2", "grasp_id": "place_level2"},
            "right_place": {"held_grasp_id": "bottom", "object_key": "shelf2", "grasp_id": "place_level2"},
        },
    )
    assert [s.name for s in stages] == [
        "ParallelPlace-1-Prepare",
        "ParallelPlace-2-Seat",
        "ParallelPlace-3-Release",
        "ParallelPlace-3b-PostRelease",
        "ParallelPlace-4-Spread",
        "ParallelPlace-5-Retreat",
    ]
    prep, seat, rel, post_rel, spread, retreat = stages
    assert seat.left.gripper == 0.0
    assert rel.left.gripper == 1.0 and rel.wait_gripper_settle
    assert post_rel.left.gripper == 1.0 and post_rel.skip_gripper_command

    # Seat incorporates place_offset=(0, 0.05, 0) + clearance=(0, 0, 0.020) rotated by q_tilt
    # Since r_he_rot rotates (0, +0.30, +0.14) by Rx(tilt), check EE delta relative to baseline (no place_offset/post_release)
    stages_base, _ = dual_arm_mod.skill_parallel_place(
        ctx,  # type: ignore[arg-type]
        {
            "motion_frame_id": "base_link",
            "align_orientation": "full",
            "place_clearance": 0.020,
            "prepare_offset": [0.0, 0.20, 0.05],
            "spread_offset": 0.06,
            "retreat_offset": [0.0, 0.36, 0.0],
            "left_place": {"held_grasp_id": "bottom", "object_key": "shelf2", "grasp_id": "place_level2"},
            "right_place": {"held_grasp_id": "bottom", "object_key": "shelf2", "grasp_id": "place_level2"},
        },
    )
    assert [s.name for s in stages_base] == [
        "ParallelPlace-1-Prepare",
        "ParallelPlace-2-Seat",
        "ParallelPlace-3-Release",
        "ParallelPlace-4-Spread",
        "ParallelPlace-5-Retreat",
    ]
    base_seat = stages_base[1]
    c, s = math.cos(tilt), math.sin(tilt)
    assert seat.left.pose.position.x == pytest.approx(base_seat.left.pose.position.x, abs=1e-6)
    assert seat.left.pose.position.y == pytest.approx(base_seat.left.pose.position.y + 0.05 * c, abs=1e-6)
    assert seat.left.pose.position.z == pytest.approx(base_seat.left.pose.position.z + 0.05 * s, abs=1e-6)

    # PostRelease moves from Seat by rotated (0, 0, -0.014) under Rx(tilt): (0, +0.014*sin(tilt), -0.014*cos(tilt))
    assert post_rel.left.pose.position.x == pytest.approx(seat.left.pose.position.x, abs=1e-6)
    assert post_rel.left.pose.position.y == pytest.approx(seat.left.pose.position.y + 0.014 * s, abs=1e-6)
    assert post_rel.left.pose.position.z == pytest.approx(seat.left.pose.position.z - 0.014 * c, abs=1e-6)

    # Spread chains from PostRelease (+0.06 X left, -0.06 X right), keeping PostRelease Y/Z
    assert spread.left.pose.position.x == pytest.approx(post_rel.left.pose.position.x + 0.06, abs=1e-6)
    assert spread.right.pose.position.x == pytest.approx(post_rel.right.pose.position.x - 0.06, abs=1e-6)
    assert spread.left.pose.position.y == pytest.approx(post_rel.left.pose.position.y, abs=1e-6)
    assert spread.left.pose.position.z == pytest.approx(post_rel.left.pose.position.z, abs=1e-6)

    # Retreat chains from Spread by rotated (0, 0.36, 0)
    assert retreat.left.pose.position.y == pytest.approx(spread.left.pose.position.y + 0.36 * c, abs=1e-6)
    assert retreat.left.pose.position.z == pytest.approx(spread.left.pose.position.z + 0.36 * s, abs=1e-6)
    assert prep.left.pose.position.x == pytest.approx(seat.left.pose.position.x, abs=1e-6)


def test_carry_handles_and_parallel_place_in_world_frame_plus_base_link_align(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    box_prim = "/World/scene/port7/box_black_01/black_box"
    shelf_prim = "/World/scene/port3/shelf2/shelf2"
    handle_01_prim = f"{box_prim}/handle_01"
    handle_02_prim = f"{box_prim}/handle_02"
    bottom_prim = f"{box_prim}/bottom"
    level_prim = f"{shelf_prim}/place_level2"
    s2 = math.sqrt(0.5)
    q_rz_90 = (0.0, 0.0, s2, s2)
    q_rz_neg90 = (0.0, 0.0, -s2, s2)

    monkeypatch.setattr(
        single_arm_mod,
        "get_object_pose_from_service",
        lambda _bp, _bq, prim, include_orientation=True, **_kw: _pose(1.95, 3.20, 0.917, q_rz_90),
    )
    monkeypatch.setattr(
        dual_arm_mod,
        "get_object_pose_from_service",
        lambda _bp, _bq, prim, include_orientation=True, **_kw: (
            _pose(1.50, 3.20, 0.90) if prim == box_prim else _pose(-0.88, 3.20, 0.745, q_rz_neg90)
        ),
    )

    def _fake_local_offset(obj: str, grasp: str, *, cache: Any = None) -> tuple[float, float, float]:
        if grasp == handle_01_prim:
            return (0.3034, 0.0032, -0.0070)
        if grasp == handle_02_prim:
            return (-0.3034, 0.0032, -0.0070)
        if grasp in (bottom_prim, level_prim):
            return (0.0, 0.0, 0.0)
        raise AssertionError(f"unexpected grasp {grasp!r}")

    monkeypatch.setattr(object_binding_mod, "resolve_object_local_offset_from_grasp_prim", _fake_local_offset)
    monkeypatch.setattr(
        single_arm_mod,
        "resolve_object_local_orient_from_grasp_prim",
        lambda obj, grasp, *, cache=None: (0.0, 0.0, 0.0, 1.0),
    )
    monkeypatch.setattr(
        dual_arm_mod,
        "resolve_object_local_orient_from_grasp_prim",
        lambda obj, grasp, *, cache=None: (0.0, 0.0, 0.0, 1.0),
    )
    monkeypatch.setattr(
        frames_mod,
        "resolve_prim_relative_pose",
        lambda parent, tip, *, cache=None, live=False: (
            (0.10995, (-1.0 if "/left_" in parent else 1.0) * 0.035, -0.078),
            q_rz_90,
        ),
    )

    def _fake_convert_ee(pose: Pose, src_frame: str, dst_frame: str, timeout: float = 2.0) -> Pose:
        sign = -1.0 if src_frame.startswith("left_") else 1.0
        return _pose(
            pose.position.x + 0.10995,
            pose.position.y + sign * 0.03185,
            pose.position.z - 0.1329,
            (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w),
        )

    tf_calls: list[tuple[str, str]] = []

    def _transform_pose(pose: Pose, src: str, dst: str, timeout: float = 2.0) -> Pose:
        tf_calls.append((src, dst))
        if src == "world" and dst == "base_link":
            # Robot base sitting at world (1.0, 3.2, 0.03) with identity yaw
            return _pose(
                pose.position.x - 1.0,
                pose.position.y - 3.2,
                pose.position.z - 0.03,
                (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w),
            )
        raise AssertionError(f"Unexpected TF {src!r} -> {dst!r}")

    # World-frame EE poses slightly skewed in X (L at 1.65, R at 1.75 => base_link X=0.65 vs 0.75) and Z
    lh = SimpleNamespace(
        get_pose=lambda: _pose(1.65, 3.50, 1.09),
        get_frame_id=lambda: "world",
    )
    rh = SimpleNamespace(
        get_pose=lambda: _pose(1.75, 2.90, 1.05),
        get_frame_id=lambda: "world",
    )
    iface = SimpleNamespace(
        left_arm_handler=lh,
        right_arm_handler=rh,
        arm_controller="/arm_controller",
        set_node_parameters=lambda **_kw: True,
        convert_ee_frame_pose=_fake_convert_ee,
        transform_pose=_transform_pose,
    )
    pair_l = SimpleNamespace(
        parent_prim="/World/Galbot_S1/Arms/left_link7/left_end_effector_mount_link",
        tip_prim="/World/Galbot_S1/Arms/left_link7/left_end_effector_mount_link/Gripper_Ge103In/pad_tcp",
        parent_frame="{arm}_end_effector_mount_link",
    )
    pair_r = SimpleNamespace(
        parent_prim="/World/Galbot_S1/Arms/right_link7/right_end_effector_mount_link",
        tip_prim="/World/Galbot_S1/Arms/right_link7/right_end_effector_mount_link/Gripper_Ge103In/pad_tcp",
        parent_frame="{arm}_end_effector_mount_link",
    )
    ctx = SimpleNamespace(
        interface=iface,
        robot_cfg=SimpleNamespace(
            ee_command_frame="{arm}_fixed_contact_link",
            ee_tip={"left": pair_l, "right": pair_r},
        ),
        carry_task_cfg=None,
        objects={
            "box_black_01": {
                "object_prim_path": box_prim,
                "grasps": {"handle_01": "handle_01", "handle_02": "handle_02", "bottom": "bottom"},
            },
            "shelf2": {
                "object_prim_path": shelf_prim,
                "grasps": {"place_level2": "place_level2"},
            },
        },
        active_object="box_black_01",
        grasp_offset_cache={},
        ee_tip_pose_cache={},
        object_resolution=None,
        frame_id="world",
        use_stamped=True,
        base_link_entity_path="",
        base_world_pos=(0.0, 0.0, 0.0),
        base_world_quat=(0.0, 0.0, 0.0, 1.0),
        gripper_open=1.0,
        gripper_closed=0.0,
        gripper_for_return_home=1.0,
    )

    # 1. dual_arm.carry in world frame: 5 stages, frame_id == "world", 0 transform_pose calls, retreat along world -X/+Z
    carry_stages, carry_meta = dual_arm_mod.skill_carry(
        ctx,  # type: ignore[arg-type]
        {
            "left_grasp_id": "handle_01",
            "right_grasp_id": "handle_02",
            "arm_merge_distance_y": 0.04,
            "ee_pregrasp_lift_offset": [0.0, 0.0, 0.05],
            "ee_retreat_offset": [0.0, 0.2, 0.05],
            "motion_frame_id": "world",
            "arm_movel_duration": 2.0,
        },
    )
    assert tf_calls == []
    assert carry_meta.frame_id == "world"
    assert len(carry_stages) == 5
    assert all(s.frame_id == "world" for s in carry_stages)
    _fwd, _close_in, pregrasp, _grasp, retreat = carry_stages
    assert retreat.left.pose.position.x == pytest.approx(pregrasp.left.pose.position.x - 0.20, abs=1e-5)
    assert retreat.left.pose.position.z == pytest.approx(pregrasp.left.pose.position.z + 0.05, abs=1e-5)

    # 2. dual_arm.parallel_place in world frame: 6 stages, frame_id == "world", still 0 transform_pose calls
    place_stages, place_meta = dual_arm_mod.skill_parallel_place(
        ctx,  # type: ignore[arg-type]
        {
            "motion_frame_id": "world",
            "align_orientation": "full",
            "place_offset": [0.0, 0.05, 0.0],
            "place_clearance": 0.020,
            "prepare_offset": [0.0, 0.20, 0.05],
            "post_release_offset": [0.0, 0.0, -0.014],
            "spread_offset": 0.06,
            "retreat_offset": [0.0, 0.36, 0.0],
            "left_place": {"held_grasp_id": "bottom", "object_key": "shelf2", "grasp_id": "place_level2"},
            "right_place": {"held_grasp_id": "bottom", "object_key": "shelf2", "grasp_id": "place_level2"},
        },
    )
    assert tf_calls == []
    assert place_meta.frame_id == "world"
    assert len(place_stages) == 6
    assert all(s.frame_id == "world" for s in place_stages)

    # 3. dual_arm.bimanual_align in base_link with square_yaw=True: TFs world -> base_link, centers & squares hands
    align_stages, align_meta = dual_arm_mod.skill_bimanual_align(
        ctx,  # type: ignore[arg-type]
        {
            "align_position": [0.62, 0.0, 1.05],
            "orientation_delta_rpy": [0.0, 0.12, 0.0],
            "square_yaw": True,
            "motion_frame_id": "base_link",
            "arm_movel_duration": 4.5,
        },
    )
    assert tf_calls == [("world", "base_link"), ("world", "base_link")]
    assert align_meta.frame_id == "base_link"
    assert len(align_stages) == 1
    st_align = align_stages[0]
    assert st_align.frame_id == "base_link"
    mid_x = 0.5 * (st_align.left.pose.position.x + st_align.right.pose.position.x)
    mid_y = 0.5 * (st_align.left.pose.position.y + st_align.right.pose.position.y)
    assert (round(mid_x, 5), round(mid_y, 5)) == (0.62, 0.0)
    assert st_align.left.pose.position.z == pytest.approx(1.05, abs=1e-6)
    assert st_align.right.pose.position.z == pytest.approx(1.05, abs=1e-6)
    assert st_align.left.pose.position.x == pytest.approx(st_align.right.pose.position.x, abs=1e-5)

