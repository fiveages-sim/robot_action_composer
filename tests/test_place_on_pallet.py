"""Unit tests for bimanual placement prepare_offset and pallet clearance."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from geometry_msgs.msg import Pose

from robot_action_composer.motion_generation.sequence.cartesian_stages import (
    ArmSide,
    ArmTarget,
    GripperMode,
    SendMode,
    StageTarget,
    _apply_hold_current_pose,
    build_bimanual_place_relative_sequence,
    build_single_arm_slide_in_sequence,
    execute_stage_sequence,
)
from robot_action_composer.task_runtime.skills.dual_arm import _pallet_hand_mid_target
from robot_action_composer.task_runtime.skills.single_arm import skill_slide_in_on_pallet


def _pose(x: float, y: float, z: float) -> Pose:
    p = Pose()
    p.position.x = x
    p.position.y = y
    p.position.z = z
    p.orientation.w = 1.0
    return p


def test_bimanual_place_prepare_offset_prepends_stage() -> None:
    body = _pose(0.1, 0.0, 0.6)
    stages = build_bimanual_place_relative_sequence(
        left_current=_pose(0.5, 0.25, 1.0),
        right_current=_pose(0.5, -0.25, 1.0),
        translation_xyz=(0.2, 0.0, -0.4),
        spread_half=0.08,
        post_release_lower_xyz=None,
        retreat_xyz=(-0.2, 0.0, 0.0),
        gripper_open=1.0,
        gripper_closed=0.0,
        prepare_offset_xyz=(0.0, 0.0, 0.12),
        stage_prefix="PlaceRel",
        output_frame_id="base_footprint",
        body_pose=body,
        body_frame_id="base_footprint",
    )

    assert [s.name for s in stages] == [
        "PlaceRel-0-Prepare",
        "PlaceRel-1-TranslateClosed",
        "PlaceRel-2-ReleaseOpen",
        "PlaceRel-3-SpreadOpen",
        "PlaceRel-4-RetreatOpen",
    ]
    assert stages[0].left.gripper == pytest.approx(0.0)
    assert stages[0].right.gripper == pytest.approx(0.0)
    assert stages[0].left.pose.position.x == pytest.approx(0.7)
    assert stages[0].left.pose.position.y == pytest.approx(0.25)
    assert stages[0].left.pose.position.z == pytest.approx(0.72)
    assert stages[1].left.pose.position.z == pytest.approx(0.60)
    assert stages[2].left.gripper == pytest.approx(1.0)
    assert stages[2].hold_current_pose is True
    assert stages[2].skip_arrival_check is True
    for stage in stages:
        assert stage.frame_id == "base_footprint"
        assert stage.body_pose is body
        assert stage.body_frame_id == "base_footprint"


def test_bimanual_place_without_prepare_offset_keeps_4_stages() -> None:
    stages = build_bimanual_place_relative_sequence(
        left_current=_pose(0.5, 0.25, 1.0),
        right_current=_pose(0.5, -0.25, 1.0),
        translation_xyz=(0.2, 0.0, -0.4),
        spread_half=0.08,
        post_release_lower_xyz=None,
        retreat_xyz=(-0.2, 0.0, 0.0),
        gripper_open=1.0,
        gripper_closed=0.0,
    )

    assert [s.name for s in stages] == [
        "PlaceRel-1-TranslateClosed",
        "PlaceRel-2-ReleaseOpen",
        "PlaceRel-3-SpreadOpen",
        "PlaceRel-4-RetreatOpen",
    ]


def test_pallet_hand_mid_target_applies_place_clearance(monkeypatch: pytest.MonkeyPatch) -> None:
    import robot_action_composer.task_runtime.skills.dual_arm as dual_arm_mod

    poses = {
        "/World/pallet/edge_mid_pos_x": _pose(1.6, 0.0, 0.15),
        "/World/pallet/edge_mid_neg_x": _pose(0.4, 0.0, 0.15),
        "/World/pallet/edge_mid_pos_y": _pose(1.0, 0.4, 0.15),
        "/World/pallet/edge_mid_neg_y": _pose(1.0, -0.4, 0.15),
        "/World/pallet/top": _pose(1.0, 0.0, 0.15),
        "/World/crate/bottom": _pose(0.7, -0.2, 0.8),
    }
    monkeypatch.setattr(
        dual_arm_mod,
        "_pose_in_motion_frame",
        lambda _ctx, *, prim_path, **_kw: poses[prim_path],
    )
    ctx = SimpleNamespace(
        objects={
            "pallet_01": {"object_prim_path": "/World/pallet"},
            "crate": {"object_prim_path": "/World/crate"},
        },
        active_object="crate",
    )
    params = {
        "object_key": "pallet_01",
        "crate_object_key": "crate",
        "layout": "2x2",
        "slot": [1, 0],
        "layer": 0,
        "place_clearance": 0.015,
    }
    mx, my, mz = _pallet_hand_mid_target(
        ctx, params, "base_footprint", _pose(0.7, 0.05, 1.0), _pose(0.7, -0.45, 1.0)
    )
    # slot [1,0] is at (1.3, -0.2); top_z + clearance = 0.165; delta = (+0.6, 0.0, -0.635)
    assert mx == pytest.approx(1.3)
    assert my == pytest.approx(-0.2)
    assert mz == pytest.approx(1.0 - 0.635)


def test_bimanual_place_release_unclamp_half_inserts_live_pose_stages() -> None:
    stages = build_bimanual_place_relative_sequence(
        left_current=_pose(0.5, 0.25, 1.0),
        right_current=_pose(0.5, -0.25, 1.0),
        translation_xyz=(0.2, 0.0, -0.4),
        spread_half=0.08,
        post_release_lower_xyz=None,
        retreat_xyz=(-0.2, 0.0, 0.0),
        gripper_open=1.0,
        gripper_closed=0.0,
        prepare_offset_xyz=(0.0, 0.0, 0.12),
        release_unclamp_half=0.006,
        stage_prefix="PlaceRel",
        output_frame_id="base_footprint",
    )

    assert [s.name for s in stages] == [
        "PlaceRel-0-Prepare",
        "PlaceRel-1-TranslateClosed",
        "PlaceRel-2-ReleaseOpen",
        "PlaceRel-2a-ReleaseUnclamp1",
        "PlaceRel-2b-ReleaseUnclamp2",
        "PlaceRel-2c-ReleaseUnclamp3",
        "PlaceRel-2c1-ReleaseUnclamp4",
        "PlaceRel-2c2-ReleaseUnclamp5",
        "PlaceRel-3-SpreadOpen",
        "PlaceRel-4-RetreatOpen",
    ]
    unclamp1, unclamp2, unclamp3, unclamp4, unclamp5 = stages[3:8]
    for stg in (unclamp1, unclamp2, unclamp3, unclamp4, unclamp5):
        assert stg.hold_current_pose is True
        assert stg.wait_gripper_settle is True
        assert stg.skip_arrival_check is True
        assert stg.frame_id == "base_footprint"
        assert stg.left.gripper == pytest.approx(1.0)
        assert stg.right.gripper == pytest.approx(1.0)
        assert stg.wait_gripper_open_min == pytest.approx(0.98)
        assert stg.skip_if_grippers_open_min == pytest.approx(0.98)
    assert stages[2].wait_gripper_open_min == pytest.approx(0.98)
    assert unclamp1.hold_current_pose_spread_half == pytest.approx(-0.002)
    assert unclamp2.hold_current_pose_spread_half == pytest.approx(0.002)
    assert unclamp3.hold_current_pose_spread_half == pytest.approx(0.002)
    assert unclamp4.hold_current_pose_spread_half == pytest.approx(-0.004)
    assert unclamp5.hold_current_pose_spread_half == pytest.approx(-0.004)


def test_apply_hold_current_pose_with_spread_half_offsets_xy_preserving_z_and_ori() -> None:
    l_live = _pose(0.7, 0.28, 0.42)
    l_live.orientation.z = 0.5
    l_live.orientation.w = 0.8660254
    r_live = _pose(0.7, -0.32, 0.43)
    r_live.orientation.z = -0.5
    r_live.orientation.w = 0.8660254

    class _FakeHandler:
        def __init__(self, pose: Pose, frame_id: str) -> None:
            self._pose = pose
            self._frame_id = frame_id

        def get_pose(self) -> Pose:
            return self._pose

        def get_frame_id(self) -> str:
            return self._frame_id

    fake_iface = SimpleNamespace(
        left_arm_handler=_FakeHandler(l_live, "base_footprint"),
        right_arm_handler=_FakeHandler(r_live, "base_footprint"),
    )
    stage = StageTarget(
        name="PlaceRel-2b-ReleaseUnclamp",
        left=ArmTarget(pose=_pose(0.0, 0.0, 0.0), gripper=1.0),
        right=ArmTarget(pose=_pose(0.0, 0.0, 0.0), gripper=1.0),
        hold_current_pose=True,
        hold_current_pose_spread_half=0.009,
    )

    _apply_hold_current_pose(fake_iface, stage)

    assert stage.frame_id == "base_footprint"
    assert stage.left.pose.position.x == pytest.approx(0.7)
    assert stage.left.pose.position.y == pytest.approx(0.28 + 0.009)
    assert stage.left.pose.position.z == pytest.approx(0.42)
    assert stage.left.pose.orientation.z == pytest.approx(0.5)
    assert stage.right.pose.position.x == pytest.approx(0.7)
    assert stage.right.pose.position.y == pytest.approx(-0.32 - 0.009)
    assert stage.right.pose.position.z == pytest.approx(0.43)
    assert stage.right.pose.orientation.z == pytest.approx(-0.5)


def test_bimanual_place_slide_in_left_and_right_sequences() -> None:
    stages_l = build_bimanual_place_relative_sequence(
        left_current=_pose(0.5, 0.31, 1.0),
        right_current=_pose(0.5, -0.31, 1.0),
        translation_xyz=(0.2, 0.0, -0.4),
        spread_half=0.10,
        post_release_lower_xyz=None,
        retreat_xyz=(-0.2, 0.0, 0.15),
        gripper_open=1.0,
        gripper_closed=0.0,
        prepare_offset_xyz=(0.0, 0.0, 0.12),
        release_unclamp_half=0.006,
        slide_in_arm="left",
        slide_in_offset=0.15,
        slide_in_margin=0.01,
        slide_in_inner_clear=0.055,
        slide_in_bumper_z_drop=0.05,
    )
    assert [s.name for s in stages_l] == [
        "PlaceRel-0-Prepare",
        "PlaceRel-1-TranslateClosed",
        "PlaceRel-2-ReleaseOpen",
        "PlaceRel-2a-ReleaseUnclamp1",
        "PlaceRel-2b-ReleaseUnclamp2",
        "PlaceRel-2c-ReleaseUnclamp3",
        "PlaceRel-2c1-ReleaseUnclamp4",
        "PlaceRel-2c2-ReleaseUnclamp5",
        "PlaceRel-3-SpreadClearOpen",
        "PlaceRel-4-InnerRetreatOuterBumperLower",
        "PlaceRel-4a-OuterBumperClose",
        "PlaceRel-5-BumperPushMid",
        "PlaceRel-6-BumperPushEnd",
        "PlaceRel-7-BumperClearOut",
        "PlaceRel-8-RetreatOuterOpen",
    ]
    # Outward drop (+Y for left) -> +0.15m in Y
    assert stages_l[0].left.pose.position.y == pytest.approx(0.31 + 0.15)
    assert stages_l[0].right.pose.position.y == pytest.approx(-0.31 + 0.15)
    assert stages_l[1].left.pose.position.y == pytest.approx(0.31 + 0.15)
    assert stages_l[1].left.pose.position.z == pytest.approx(0.60)
    # Dual release + unclamp stages
    assert stages_l[2].left.gripper == pytest.approx(1.0)
    assert stages_l[2].right.gripper == pytest.approx(1.0)
    assert stages_l[2].hold_current_pose is True
    assert stages_l[2].skip_arrival_check is True
    assert stages_l[2].wait_gripper_open_min == pytest.approx(0.98)
    assert stages_l[3].hold_current_pose_spread_half == pytest.approx(-0.002)
    assert stages_l[4].hold_current_pose_spread_half == pytest.approx(0.002)
    assert stages_l[5].hold_current_pose_spread_half == pytest.approx(0.002)
    assert stages_l[6].hold_current_pose_spread_half == pytest.approx(-0.004)
    assert stages_l[7].hold_current_pose_spread_half == pytest.approx(-0.004)
    for stg in stages_l[3:8]:
        assert stg.skip_if_grippers_open_min == pytest.approx(0.98)
        assert stg.wait_gripper_open_min == pytest.approx(0.98)
    # SpreadClearOpen exits both handles cleanly while open
    assert stages_l[8].left.gripper == pytest.approx(1.0)
    assert stages_l[8].left.pose.position.y == pytest.approx(0.31 + 0.15 + 0.10)
    assert stages_l[8].right.gripper == pytest.approx(1.0)
    assert stages_l[8].right.pose.position.y == pytest.approx(-0.31 + 0.15 - 0.055)
    # InnerRetreatOuterBumperLower drops outer 5cm while STILL open; OuterBumperClose then closes
    assert stages_l[9].left.gripper == pytest.approx(1.0)
    assert stages_l[9].left.pose.position.z == pytest.approx(0.60 - 0.05)
    assert stages_l[9].right.pose.position.x == pytest.approx(0.7 - 0.2)
    assert stages_l[9].right.pose.position.z == pytest.approx(0.60 + 0.15)
    assert stages_l[10].left.gripper == pytest.approx(0.0)
    assert stages_l[10].hold_current_pose is True
    assert stages_l[10].skip_arrival_check is True
    # BumperPushMid -> BumperPushEnd -> BumperClearOut -> RetreatOuterOpen
    assert stages_l[11].left.pose.position.y == pytest.approx(0.31 + 0.08)
    assert stages_l[11].left.pose.position.z == pytest.approx(0.55)
    assert stages_l[12].left.pose.position.y == pytest.approx(0.31 + 0.01)
    assert stages_l[12].left.gripper == pytest.approx(0.0)
    assert stages_l[13].left.pose.position.y == pytest.approx(0.31 + 0.01 + 0.13)
    assert stages_l[13].left.gripper == pytest.approx(0.0)
    assert stages_l[14].left.gripper == pytest.approx(1.0)
    assert stages_l[14].left.pose.position.x == pytest.approx(0.5)
    assert stages_l[14].left.pose.position.z == pytest.approx(0.75)

    # Mirror: slide_in_arm="right" pushes outward along -Y (without prepare_offset/unclamp)
    stages_r = build_bimanual_place_relative_sequence(
        left_current=_pose(0.5, 0.31, 1.0),
        right_current=_pose(0.5, -0.31, 1.0),
        translation_xyz=(0.2, 0.0, -0.4),
        spread_half=0.10,
        post_release_lower_xyz=None,
        retreat_xyz=(-0.2, 0.0, 0.15),
        gripper_open=1.0,
        gripper_closed=0.0,
        slide_in_arm="right",
        slide_in_offset=0.15,
        slide_in_margin=0.01,
        slide_in_inner_clear=0.055,
        slide_in_bumper_z_drop=0.05,
    )
    assert [s.name for s in stages_r] == [
        "PlaceRel-1-TranslateClosed",
        "PlaceRel-2-ReleaseOpen",
        "PlaceRel-3-SpreadClearOpen",
        "PlaceRel-4-InnerRetreatOuterBumperLower",
        "PlaceRel-4a-OuterBumperClose",
        "PlaceRel-5-BumperPushMid",
        "PlaceRel-6-BumperPushEnd",
        "PlaceRel-7-BumperClearOut",
        "PlaceRel-8-RetreatOuterOpen",
    ]
    assert stages_r[0].right.pose.position.y == pytest.approx(-0.31 - 0.15)
    assert stages_r[2].left.pose.position.y == pytest.approx(0.31 - 0.15 + 0.055)
    assert stages_r[3].right.pose.position.y == pytest.approx(-0.31 - 0.15 - 0.10)
    assert stages_r[3].right.pose.position.z == pytest.approx(0.55)
    assert stages_r[6].right.pose.position.y == pytest.approx(-0.31 - 0.01)
    assert stages_r[7].right.pose.position.y == pytest.approx(-0.31 - 0.01 - 0.13)
    assert stages_r[8].right.pose.position.z == pytest.approx(0.75)

    # Zero offset falls back to regular 4-stage path even if slide_in_arm is set
    stages_off = build_bimanual_place_relative_sequence(
        left_current=_pose(0.5, 0.31, 1.0),
        right_current=_pose(0.5, -0.31, 1.0),
        translation_xyz=(0.2, 0.0, -0.4),
        spread_half=0.10,
        post_release_lower_xyz=None,
        retreat_xyz=(-0.2, 0.0, 0.15),
        gripper_open=1.0,
        gripper_closed=0.0,
        slide_in_arm="left",
        slide_in_offset=0.0,
    )
    assert [s.name for s in stages_off] == [
        "PlaceRel-1-TranslateClosed",
        "PlaceRel-2-ReleaseOpen",
        "PlaceRel-3-SpreadOpen",
        "PlaceRel-4-RetreatOpen",
    ]


def test_bimanual_place_relative_slide_in_with_post_release_lower() -> None:
    stages = build_bimanual_place_relative_sequence(
        left_current=_pose(0.5, 0.31, 1.0),
        right_current=_pose(0.5, -0.31, 1.0),
        translation_xyz=(0.2, 0.0, -0.4),
        spread_half=0.095,
        post_release_lower_xyz=(0.0, 0.0, -0.025),
        retreat_xyz=(-0.2, 0.0, 0.15),
        gripper_open=1.0,
        gripper_closed=0.0,
        release_unclamp_half=0.0,
        slide_in_arm="left",
        slide_in_offset=0.14,
        slide_in_margin=0.025,
        slide_in_inner_clear=0.085,
        slide_in_bumper_z_drop=0.05,
    )
    by_name = {s.name: s for s in stages}
    assert [s.name for s in stages] == [
        "PlaceRel-1-TranslateClosed",
        "PlaceRel-2-ReleaseOpen",
        "PlaceRel-2d-LowerOpen",
        "PlaceRel-3-SpreadClearOpen",
        "PlaceRel-4-InnerRetreatOuterBumperLower",
        "PlaceRel-4a-OuterBumperClose",
        "PlaceRel-5-BumperPushMid",
        "PlaceRel-6-BumperPushEnd",
        "PlaceRel-7-BumperClearOut",
        "PlaceRel-8-RetreatOuterOpen",
    ]
    assert by_name["PlaceRel-1-TranslateClosed"].left.pose.position.z == pytest.approx(0.625)
    assert by_name["PlaceRel-2d-LowerOpen"].left.pose.position.z == pytest.approx(0.60)
    assert by_name["PlaceRel-2d-LowerOpen"].left.gripper == pytest.approx(1.0)
    assert by_name["PlaceRel-3-SpreadClearOpen"].left.pose.position.z == pytest.approx(0.60)
    for stage_name in (
        "PlaceRel-4-InnerRetreatOuterBumperLower",
        "PlaceRel-5-BumperPushMid",
        "PlaceRel-6-BumperPushEnd",
        "PlaceRel-7-BumperClearOut",
    ):
        assert by_name[stage_name].left.pose.position.z == pytest.approx(0.575)


def test_pallet_hand_mid_target_levels_tilted_crate_rigidly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import math
    from ros2_robot_interface.utils.quat_pose import euler_rpy_to_quat_xyzw, rotate_vector_by_quat
    import robot_action_composer.task_runtime.skills.dual_arm as dual_arm_mod

    roll = math.radians(2.0)
    pitch = math.radians(-7.0)
    bot_q = euler_rpy_to_quat_xyzw(roll, pitch, 0.0)
    bot_pose = _pose(0.68, 0.0, 0.64)
    bot_pose.orientation.x, bot_pose.orientation.y, bot_pose.orientation.z, bot_pose.orientation.w = bot_q

    poses = {
        "/World/pallet/edge_mid_pos_x": _pose(1.6, 0.0, 0.15),
        "/World/pallet/edge_mid_neg_x": _pose(0.4, 0.0, 0.15),
        "/World/pallet/edge_mid_pos_y": _pose(1.0, 0.4, 0.15),
        "/World/pallet/edge_mid_neg_y": _pose(1.0, -0.4, 0.15),
        "/World/pallet/top": _pose(1.0, 0.0, 0.15),
        "/World/crate/bottom": bot_pose,
    }
    monkeypatch.setattr(
        dual_arm_mod,
        "_pose_in_motion_frame",
        lambda _ctx, *, prim_path, **_kw: poses[prim_path],
    )
    ctx = SimpleNamespace(
        objects={
            "pallet_01": {"object_prim_path": "/World/pallet"},
            "crate": {"object_prim_path": "/World/crate"},
        },
        active_object="crate",
    )
    base_params = {
        "object_key": "pallet_01",
        "crate_object_key": "crate",
        "layout": "2x2",
        "slot": [1, 0],
        "layer": 0,
        "place_clearance": 0.022,
    }

    # With level_crate disabled, left/right remain untouched.
    left_no = _pose(0.70, 0.40, 0.91)
    right_no = _pose(0.70, -0.40, 0.91)
    mx_no, my_no, mz_no = _pallet_hand_mid_target(ctx, base_params, "base_footprint", left_no, right_no)
    assert left_no.orientation.w == pytest.approx(1.0)
    assert right_no.orientation.w == pytest.approx(1.0)
    assert mx_no == pytest.approx(0.70 + (1.3 - 0.68))
    assert my_no == pytest.approx(-0.20)

    # With level_crate enabled, hands pitch rigidly around the hand span axis (preserving Z).
    left = _pose(0.70, 0.40, 0.91)
    right = _pose(0.70, -0.40, 0.91)
    mx, my, mz = _pallet_hand_mid_target(
        ctx, {**base_params, "level_crate": True}, "base_footprint", left, right
    )
    assert left.position.z == pytest.approx(0.91)
    assert right.position.z == pytest.approx(0.91)
    assert (left.position.x + right.position.x) * 0.5 == pytest.approx(0.70)
    assert (left.position.y + right.position.y) * 0.5 == pytest.approx(0.0)
    assert (left.position.z + right.position.z) * 0.5 == pytest.approx(0.91)
    span = math.sqrt(
        (left.position.x - right.position.x) ** 2
        + (left.position.y - right.position.y) ** 2
        + (left.position.z - right.position.z) ** 2
    )
    assert span == pytest.approx(0.80)

    q_applied = (left.orientation.x, left.orientation.y, left.orientation.z, left.orientation.w)
    n_orig = rotate_vector_by_quat((0.0, 0.0, 1.0), bot_q)
    n_leveled = rotate_vector_by_quat(n_orig, q_applied)
    assert n_leveled[0] == pytest.approx(0.0, abs=1e-6)
    assert n_leveled[1] == pytest.approx(n_orig[1], abs=1e-6)
    assert n_leveled[2] > 0.999

    brx, bry, brz = rotate_vector_by_quat((0.68 - 0.70, 0.0, 0.64 - 0.91), q_applied)
    assert mx == pytest.approx(0.70 + (1.3 - (0.70 + brx)))
    assert my == pytest.approx(-0.20 - bry)
    assert mz == pytest.approx(0.91 + (0.172 - (0.91 + brz)))
    assert mx != pytest.approx(mx_no, abs=1e-3)
    assert mz != pytest.approx(mz_no, abs=1e-4)


def test_parallel_pick_stagger_gripper_close_splits_grasp_stage() -> None:
    from robot_action_composer.motion_generation.tasks.bimanual_parallel_pick import (
        BimanualParallelPickTaskConfig,
        ParallelPickArmConfig,
        build_bimanual_parallel_pick_record_sequence,
    )

    cfg = BimanualParallelPickTaskConfig(
        left_pick=ParallelPickArmConfig(
            prepare_offset=(0.10, 0.0, 0.08),
            pick_clearance=0.0,
            ee_lift_offset=None,
            ee_retreat_offset=None,
        ),
        right_pick=ParallelPickArmConfig(
            prepare_offset=(-0.10, 0.0, 0.08),
            pick_clearance=0.0,
            ee_lift_offset=None,
            ee_retreat_offset=None,
        ),
        ee_orientation_frame="object",
        object_orientation_mode="full",
        aligned_object_yaw=0.0,
    )
    l_pose = _pose(0.75, 0.30, 1.0)
    r_pose = _pose(0.75, -0.30, 1.0)

    stages_default = build_bimanual_parallel_pick_record_sequence(
        task_cfg=cfg,
        left_target_pose=l_pose,
        right_target_pose=r_pose,
        gripper_open=1.0,
        gripper_closed=0.0,
        stagger_gripper_close=False,
    )
    assert len(stages_default) == 3
    assert stages_default[2].left.gripper == pytest.approx(0.0)
    assert stages_default[2].right.gripper == pytest.approx(0.0)

    stages_stagger = build_bimanual_parallel_pick_record_sequence(
        task_cfg=cfg,
        left_target_pose=l_pose,
        right_target_pose=r_pose,
        gripper_open=1.0,
        gripper_closed=0.0,
        stagger_gripper_close=True,
    )
    assert len(stages_stagger) == 4
    # Approach & CloseIn remain simultaneous with open grippers.
    assert stages_stagger[0].left.gripper == pytest.approx(1.0)
    assert stages_stagger[0].right.gripper == pytest.approx(1.0)
    assert stages_stagger[1].left.gripper == pytest.approx(1.0)
    assert stages_stagger[1].right.gripper == pytest.approx(1.0)
    # GraspA: left closes while right stays open.
    assert stages_stagger[2].left.gripper == pytest.approx(0.0)
    assert stages_stagger[2].right.gripper == pytest.approx(1.0)
    assert stages_stagger[2].hold_current_pose is True
    assert stages_stagger[2].skip_arrival_check is True
    assert stages_stagger[2].wait_gripper_settle is True
    # GraspB: left stays closed, right closes.
    assert stages_stagger[3].left.gripper == pytest.approx(0.0)
    assert stages_stagger[3].right.gripper == pytest.approx(0.0)
    assert stages_stagger[3].hold_current_pose is True
    assert stages_stagger[3].skip_arrival_check is True
    assert stages_stagger[3].wait_gripper_settle is True


def test_spread_stages_set_hold_current_z_and_preserve_live_z() -> None:
    stages_plain = build_bimanual_place_relative_sequence(
        left_current=_pose(0.5, 0.25, 1.0),
        right_current=_pose(0.5, -0.25, 1.0),
        translation_xyz=(0.2, 0.0, -0.4),
        spread_half=0.095,
        post_release_lower_xyz=None,
        retreat_xyz=(-0.2, 0.0, 0.15),
        gripper_open=1.0,
        gripper_closed=0.0,
        stage_prefix="PlaceRel",
        output_frame_id="base_footprint",
    )
    spread_plain = next(s for s in stages_plain if s.name == "PlaceRel-3-SpreadOpen")
    assert spread_plain.hold_current_z is True
    assert spread_plain.hold_current_pose is False

    stages_slide = build_bimanual_place_relative_sequence(
        left_current=_pose(0.5, 0.25, 1.0),
        right_current=_pose(0.5, -0.25, 1.0),
        translation_xyz=(0.2, 0.0, -0.4),
        spread_half=0.095,
        post_release_lower_xyz=None,
        retreat_xyz=(-0.2, 0.0, 0.15),
        gripper_open=1.0,
        gripper_closed=0.0,
        stage_prefix="PlaceRel",
        output_frame_id="base_footprint",
        slide_in_arm="right",
        slide_in_offset=0.14,
    )
    spread_slide = next(s for s in stages_slide if s.name == "PlaceRel-3-SpreadClearOpen")
    assert spread_slide.hold_current_z is True
    assert spread_slide.hold_current_pose is False

    class _Handler:
        def __init__(self, z_val: float) -> None:
            self._z = z_val

        def get_pose(self) -> Pose:
            return _pose(0.99, 0.99, self._z)

    fake_iface = SimpleNamespace(
        left_arm_handler=_Handler(0.625),
        right_arm_handler=_Handler(0.627),
    )
    planned_lx = spread_slide.left.pose.position.x
    planned_ly = spread_slide.left.pose.position.y
    planned_rx = spread_slide.right.pose.position.x
    planned_ry = spread_slide.right.pose.position.y
    _apply_hold_current_pose(fake_iface, spread_slide)
    assert spread_slide.left.pose.position.x == pytest.approx(planned_lx)
    assert spread_slide.left.pose.position.y == pytest.approx(planned_ly)
    assert spread_slide.left.pose.position.z == pytest.approx(0.625)
    assert spread_slide.right.pose.position.x == pytest.approx(planned_rx)
    assert spread_slide.right.pose.position.y == pytest.approx(planned_ry)
    assert spread_slide.right.pose.position.z == pytest.approx(0.627)


def test_release_unhook_drop_z_emits_stage_and_shifts_live_z() -> None:
    for slide_arm in (None, "right"):
        stages = build_bimanual_place_relative_sequence(
            left_current=_pose(0.5, 0.25, 1.0),
            right_current=_pose(0.5, -0.25, 1.0),
            translation_xyz=(0.2, 0.0, -0.4),
            spread_half=0.095,
            post_release_lower_xyz=None,
            retreat_xyz=(-0.2, 0.0, 0.15),
            gripper_open=1.0,
            gripper_closed=0.0,
            release_unhook_drop_z=0.024,
            stage_prefix="PlaceRel",
            output_frame_id="base_footprint",
            slide_in_arm=slide_arm,
            slide_in_offset=0.14 if slide_arm else 0.0,
        )
        unhook = next(s for s in stages if s.name == "PlaceRel-2d-UnhookDropOpen")
        assert unhook.hold_current_pose is True
        assert unhook.hold_current_pose_dz == pytest.approx(-0.024)
        assert unhook.skip_arrival_check is False
        assert unhook.wait_gripper_settle is True
        assert unhook.wait_gripper_open_min == pytest.approx(0.98)
        assert unhook.skip_if_grippers_open_min == pytest.approx(0.98)
        if slide_arm:
            retreat_outer = next(s for s in stages if s.name == "PlaceRel-8-RetreatOuterOpen")
            assert retreat_outer.wait_gripper_settle is True

    class _Handler:
        def __init__(self, x: float, y: float, z: float) -> None:
            self._p = _pose(x, y, z)

        def get_pose(self) -> Pose:
            return self._p

        def get_frame_id(self) -> str:
            return "base_footprint"

    fake_iface = SimpleNamespace(
        left_arm_handler=_Handler(0.81, 0.40, 0.425),
        right_arm_handler=_Handler(0.80, -0.40, 0.427),
    )
    st = StageTarget(
        name="PlaceRel-2d-UnhookDropOpen",
        left=ArmTarget(pose=_pose(0.0, 0.0, 0.0), gripper=1.0),
        right=ArmTarget(pose=_pose(0.0, 0.0, 0.0), gripper=1.0),
        hold_current_pose=True,
        hold_current_pose_dz=-0.024,
        wait_gripper_settle=True,
        skip_arrival_check=False,
    )
    _apply_hold_current_pose(fake_iface, st)
    assert st.left.pose.position.x == pytest.approx(0.81)
    assert st.left.pose.position.y == pytest.approx(0.40)
    assert st.left.pose.position.z == pytest.approx(0.425 - 0.024)
    assert st.right.pose.position.x == pytest.approx(0.80)
    assert st.right.pose.position.y == pytest.approx(-0.40)
    assert st.right.pose.position.z == pytest.approx(0.427 - 0.024)


def test_execute_stage_sequence_skips_unclamp_when_grippers_already_open() -> None:
    from robot_action_composer.motion_generation.sequence.cartesian_stages import (
        GripperMode,
        SendMode,
        execute_stage_sequence,
    )

    class _ArmH:
        def __init__(self, pose: Pose) -> None:
            self.sent: list[Pose] = []
            self._p = pose

        def get_pose(self) -> Pose:
            return self._p

        def get_frame_id(self) -> str:
            return "base_footprint"

        def send_target(self, p: Pose) -> None:
            self.sent.append(p)

    class _GripH:
        def __init__(self) -> None:
            self.config = SimpleNamespace(gripper_min_position=0.0, gripper_max_position=0.04)
            self.position_history: list[float] = []
            self.commands: list[int] = []

        def send_target_command(self, v: int) -> None:
            self.commands.append(v)

    class _Iface:
        def __init__(self, left_pos: float, right_pos: float) -> None:
            self.left_arm_handler = _ArmH(_pose(0.8, 0.3, 0.42))
            self.right_arm_handler = _ArmH(_pose(0.8, -0.3, 0.42))
            self.left_gripper_handler = _GripH()
            self.right_gripper_handler = _GripH()
            self.latest_joint_state = {
                "names": ["left_gripper_joint", "right_gripper_joint"],
                "positions": [left_pos, right_pos],
            }

        def wait_until_arrive(self, **_kw: Any) -> dict[str, Any]:
            return {"arrived": True, "result": {}}

    stages = build_bimanual_place_relative_sequence(
        left_current=_pose(0.5, 0.3, 1.0),
        right_current=_pose(0.5, -0.3, 1.0),
        translation_xyz=(0.3, 0.0, -0.58),
        spread_half=0.09,
        post_release_lower_xyz=None,
        retreat_xyz=(-0.2, 0.0, 0.15),
        gripper_open=1.0,
        gripper_closed=0.0,
        release_unclamp_half=0.0045,
        stage_prefix="PlaceRel",
        output_frame_id="base_footprint",
    )

    # Case 1: Both grippers already at 1.00 (>= 0.98) -> all three unclamp stages skipped
    executed_open: list[str] = []
    iface_open = _Iface(0.04, 0.04)
    execute_stage_sequence(
        interface=iface_open,
        sequence=stages,
        send_mode=SendMode.UNSTAMPED,
        gripper_mode=GripperMode.TARGET_COMMAND,
        arrival_timeout=1.0,
        arrival_poll=0.05,
        time_now_fn=lambda: 0.0,
        sleep_fn=lambda _s: None,
        gripper_action_wait=0.2,
        on_stage_end=lambda n, _l, _r: executed_open.append(n),
    )
    assert "PlaceRel-2-ReleaseOpen" in executed_open
    assert "PlaceRel-2a-ReleaseUnclamp1" not in executed_open
    assert "PlaceRel-2b-ReleaseUnclamp2" not in executed_open
    assert "PlaceRel-2c-ReleaseUnclamp3" not in executed_open
    assert "PlaceRel-3-SpreadOpen" in executed_open

    # Case 2: Left gripper only at 0.50 (< 0.98) -> unclamp stages execute
    executed_partial: list[str] = []
    iface_partial = _Iface(0.02, 0.04)
    execute_stage_sequence(
        interface=iface_partial,
        sequence=stages,
        send_mode=SendMode.UNSTAMPED,
        gripper_mode=GripperMode.TARGET_COMMAND,
        arrival_timeout=1.0,
        arrival_poll=0.05,
        time_now_fn=lambda: 0.0,
        sleep_fn=lambda _s: None,
        gripper_action_wait=0.1,
        on_stage_end=lambda n, _l, _r: executed_partial.append(n),
    )
    assert "PlaceRel-2a-ReleaseUnclamp1" in executed_partial
    assert "PlaceRel-2b-ReleaseUnclamp2" in executed_partial
    assert "PlaceRel-2c-ReleaseUnclamp3" in executed_partial


def test_bimanual_place_slide_in_hold_outer_and_single_arm_slide_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import robot_action_composer.task_runtime.skills.dual_arm as dual_arm_mod
    import robot_action_composer.task_runtime.skills.single_arm as single_arm_mod

    # 1) Hold-outer left: keeps left gripper closed (skip_gripper_command=True) and clears/retreats right only.
    stages_l = build_bimanual_place_relative_sequence(
        left_current=_pose(0.5, 0.31, 1.0),
        right_current=_pose(0.5, -0.31, 1.0),
        translation_xyz=(0.2, 0.0, -0.4),
        spread_half=0.095,
        post_release_lower_xyz=None,
        retreat_xyz=(-0.2, 0.0, 0.15),
        gripper_open=1.0,
        gripper_closed=0.0,
        release_unclamp_half=0.006,
        slide_in_arm="left",
        slide_in_offset=0.22,
        slide_in_margin=0.008,
        slide_in_inner_clear=0.032,
        slide_in_hold_outer=True,
    )
    assert [s.name for s in stages_l] == [
        "PlaceRel-1-TranslateClosed",
        "PlaceRel-2-ReleaseOpen",
        "PlaceRel-2a-ReleaseUnclamp1",
        "PlaceRel-2b-ReleaseUnclamp2",
        "PlaceRel-2c-ReleaseUnclamp3",
        "PlaceRel-2c1-ReleaseUnclamp4",
        "PlaceRel-2c2-ReleaseUnclamp5",
        "PlaceRel-3-SpreadClearOpen",
        "PlaceRel-4-InnerRetreatOpen",
    ]
    by_name = {s.name: s for s in stages_l}
    for st_name in (
        "PlaceRel-2-ReleaseOpen",
        "PlaceRel-2a-ReleaseUnclamp1",
        "PlaceRel-2b-ReleaseUnclamp2",
        "PlaceRel-2c-ReleaseUnclamp3",
        "PlaceRel-2c1-ReleaseUnclamp4",
        "PlaceRel-2c2-ReleaseUnclamp5",
        "PlaceRel-3-SpreadClearOpen",
        "PlaceRel-4-InnerRetreatOpen",
    ):
        st = by_name[st_name]
        assert st.left.gripper == pytest.approx(0.0)
        assert st.left.skip_gripper_command is True
        assert st.right.gripper == pytest.approx(1.0)
        assert st.right.skip_gripper_command is False
    assert by_name["PlaceRel-3-SpreadClearOpen"].left.pose.position.y == pytest.approx(0.31 + 0.22)
    assert by_name["PlaceRel-3-SpreadClearOpen"].right.pose.position.y == pytest.approx(-0.31 + 0.22 - 0.032)
    assert by_name["PlaceRel-4-InnerRetreatOpen"].right.pose.position.x == pytest.approx(0.7 - 0.2)
    assert by_name["PlaceRel-4-InnerRetreatOpen"].right.pose.position.z == pytest.approx(0.60 + 0.15)
    assert by_name["PlaceRel-4-InnerRetreatOpen"].left.pose.position.x == pytest.approx(0.7)

    # Hold-current unclamp under hold_outer only shifts the opening right arm and leaves left unchanged.
    class _ArmH:
        def __init__(self, p: Pose) -> None:
            self._p = p

        def get_pose(self) -> Pose:
            return self._p

        def get_frame_id(self) -> str:
            return "base_footprint"

    class _GripH:
        def __init__(self) -> None:
            self.cmds: list[float] = []
            self.config = SimpleNamespace(gripper_min_position=0.0, gripper_max_position=0.04)
            self.target_percent_pub = object()

        def send_position_percent(self, val: float) -> None:
            self.cmds.append(float(val))

    iface_hold = SimpleNamespace(
        left_arm_handler=_ArmH(_pose(0.7, 0.53, 0.60)),
        right_arm_handler=_ArmH(_pose(0.7, -0.09, 0.60)),
        left_gripper_handler=_GripH(),
        right_gripper_handler=_GripH(),
        latest_joint_state={"names": ["left_gripper_joint", "right_gripper_joint"], "positions": [0.0, 0.02]},
    )
    unclamp1 = StageTarget(
        name=by_name["PlaceRel-2a-ReleaseUnclamp1"].name,
        left=ArmTarget(pose=_pose(0.0, 0.0, 0.0), gripper=0.0, skip_gripper_command=True),
        right=ArmTarget(pose=_pose(0.0, 0.0, 0.0), gripper=1.0),
        hold_current_pose=True,
        hold_current_pose_spread_half=-0.002,
    )
    _apply_hold_current_pose(iface_hold, unclamp1)
    assert unclamp1.left.pose.position.y == pytest.approx(0.53)
    assert unclamp1.right.pose.position.y == pytest.approx(-0.09 + 0.002)

    # Mirror hold-outer right: left releases/retreats, right stays held closed.
    stages_r = build_bimanual_place_relative_sequence(
        left_current=_pose(0.5, 0.31, 1.0),
        right_current=_pose(0.5, -0.31, 1.0),
        translation_xyz=(0.2, 0.0, -0.4),
        spread_half=0.095,
        post_release_lower_xyz=None,
        retreat_xyz=(-0.2, 0.0, 0.15),
        gripper_open=1.0,
        gripper_closed=0.0,
        slide_in_arm="right",
        slide_in_offset=0.22,
        slide_in_margin=0.008,
        slide_in_inner_clear=0.032,
        slide_in_hold_outer=True,
    )
    assert stages_r[-1].name == "PlaceRel-4-InnerRetreatOpen"
    assert stages_r[-1].right.skip_gripper_command is True
    assert stages_r[-1].right.gripper == pytest.approx(0.0)
    assert stages_r[-1].left.gripper == pytest.approx(1.0)
    assert stages_r[-1].left.pose.position.y == pytest.approx(0.31 - 0.22 + 0.032)

    # 2) Single-arm slide-in builder (LEFT & RIGHT) + execute_stage_sequence skips gripper cmd during PushSlow.
    slide_stages_l = build_single_arm_slide_in_sequence(
        arm_side=ArmSide.LEFT,
        current_pose=_pose(0.75, 0.33, 0.42),
        push_delta_xyz=(0.01, -0.21, 0.0),
        spread_half=0.095,
        retreat_xyz=(-0.20, 0.0, 0.15),
        gripper_open=1.0,
        gripper_closed=0.0,
        release_unclamp_half=0.0045,
        release_drop_z=0.006,
        push_movel_duration=2.0,
        release_movel_duration=0.4,
        output_frame_id="base_footprint",
    )
    assert [s.name for s in slide_stages_l] == [
        "SlideIn-1-PushSlow",
        "SlideIn-2-ReleaseOpen",
        "SlideIn-2a-ReleaseUnclamp1",
        "SlideIn-2b-ReleaseUnclamp2",
        "SlideIn-2c-ReleaseUnclamp3",
        "SlideIn-3-SpreadOpen",
        "SlideIn-4-RetreatOpen",
    ]
    assert slide_stages_l[0].skip_gripper_command is True
    assert slide_stages_l[0].right is None
    assert slide_stages_l[0].left.pose.position.x == pytest.approx(0.76)
    assert slide_stages_l[0].left.pose.position.y == pytest.approx(0.12)
    assert slide_stages_l[0].movel_duration == pytest.approx(2.0)
    assert slide_stages_l[1].hold_current_pose_spread_half == pytest.approx(0.0045)
    assert slide_stages_l[1].hold_current_pose_dz == pytest.approx(-0.006)
    assert slide_stages_l[1].movel_duration == pytest.approx(0.4)
    # 3-direction micro-unclamp: +spread, +spread & -5mm z, +8mm z
    assert slide_stages_l[2].hold_current_pose_spread_half == pytest.approx(0.0045)
    assert slide_stages_l[2].hold_current_pose_dz == pytest.approx(0.0)
    assert slide_stages_l[3].hold_current_pose_spread_half == pytest.approx(0.0045)
    assert slide_stages_l[3].hold_current_pose_dz == pytest.approx(-0.005)
    assert slide_stages_l[4].hold_current_pose_spread_half == pytest.approx(0.0)
    assert slide_stages_l[4].hold_current_pose_dz == pytest.approx(0.008)
    assert slide_stages_l[5].hold_current_z is True
    assert slide_stages_l[5].left.pose.position.y == pytest.approx(0.12 + 0.095)
    assert slide_stages_l[5].movel_duration == pytest.approx(0.4)
    assert slide_stages_l[6].left.pose.position.x == pytest.approx(0.56)
    assert slide_stages_l[6].left.pose.position.z == pytest.approx(0.57)
    assert slide_stages_l[6].movel_duration == pytest.approx(0.4)

    # Execute PushSlow + ReleaseOpen with left gripper initially 0.20 -> PushSlow skips gripper cmd & updates movel_duration!
    left_arm_calls: list[Pose] = []
    stage_movel_writes: list[float] = []
    iface_exec = SimpleNamespace(
        left_arm_handler=SimpleNamespace(
            get_pose=lambda: _pose(0.76, 0.12, 0.42),
            get_frame_id=lambda: "base_footprint",
            send_target_stamped=lambda _f, p: left_arm_calls.append(p),
        ),
        right_arm_handler=None,
        left_gripper_handler=_GripH(),
        right_gripper_handler=None,
        arm_controller="/ocs2_wbc_controller",
        set_node_parameters=lambda *, full_node_name, parameters: stage_movel_writes.append(float(parameters["movel_duration"])) or True,
        latest_joint_state={"names": ["left_gripper_joint"], "positions": [0.008]},
        wait_until_arrive=lambda **_kw: {"arrived": True, "result": {}},
    )
    execute_stage_sequence(
        interface=iface_exec,
        sequence=slide_stages_l[:2],
        send_mode=SendMode.STAMPED,
        gripper_mode=GripperMode.TARGET_COMMAND,
        arrival_timeout=1.0,
        arrival_poll=0.05,
        time_now_fn=lambda: 0.0,
        sleep_fn=lambda _s: None,
        gripper_action_wait=0.05,
    )
    assert len(left_arm_calls) == 2
    assert iface_exec.left_gripper_handler.cmds == [pytest.approx(1.0)]
    assert stage_movel_writes == pytest.approx([2.0, 0.4])

    slide_stages_r = build_single_arm_slide_in_sequence(
        arm_side=ArmSide.RIGHT,
        current_pose=_pose(0.75, -0.33, 0.42),
        push_delta_xyz=(0.0, 0.21, 0.0),
        spread_half=0.095,
        retreat_xyz=(-0.20, 0.0, 0.15),
        gripper_open=1.0,
        gripper_closed=0.0,
        release_unclamp_half=0.0,
        output_frame_id="base_footprint",
    )
    assert [s.name for s in slide_stages_r] == [
        "SlideIn-1-PushSlow",
        "SlideIn-2-ReleaseOpen",
        "SlideIn-3-SpreadOpen",
        "SlideIn-4-RetreatOpen",
    ]
    assert slide_stages_r[0].left is None
    assert slide_stages_r[1].hold_current_pose_spread_half == pytest.approx(0.0)
    assert slide_stages_r[1].hold_current_pose_dz == pytest.approx(0.0)
    assert slide_stages_r[2].right.pose.position.y == pytest.approx(-0.12 - 0.095)

    # 3) skill_slide_in_on_pallet computes horizontal delta from pallet slot + crate bottom & sets slow movel_duration
    poses_closed = {
        "/World/pallet_01/edge_mid_pos_x": _pose(1.6, 0.0, 0.15),
        "/World/pallet_01/edge_mid_neg_x": _pose(0.4, 0.0, 0.15),
        "/World/pallet_01/edge_mid_pos_y": _pose(1.0, 0.4, 0.15),
        "/World/pallet_01/edge_mid_neg_y": _pose(1.0, -0.4, 0.15),
        "/World/crate_y/bottom": _pose(0.69, 0.02, 0.15),  # slot [0, 0] is (0.70, -0.20)
    }
    monkeypatch.setattr(
        dual_arm_mod,
        "_pose_in_motion_frame",
        lambda _ctx, *, prim_path, **_kw: poses_closed[prim_path],
    )
    monkeypatch.setattr(single_arm_mod, "_refresh_live_base_pose_if_available", lambda _ctx: None)
    param_writes: list[dict[str, float]] = []
    ctx = SimpleNamespace(
        interface=SimpleNamespace(
            left_arm_handler=_ArmH(_pose(0.69, 0.32, 0.42)),
            right_arm_handler=_ArmH(_pose(0.69, -0.28, 0.42)),
            arm_controller="/ocs2_wbc_controller",
            set_node_parameters=lambda *, full_node_name, parameters: param_writes.append(dict(parameters)) or True,
        ),
        frame_id="base_footprint",
        use_stamped=True,
        gripper_open=1.0,
        gripper_closed=0.0,
        active_object="crate_y",
        objects={
            "pallet_01": {"object_prim_path": "/World/pallet_01"},
            "crate_y": {"object_prim_path": "/World/crate_y"},
        },
    )
    res_stages, res_meta = skill_slide_in_on_pallet(
        ctx,
        {
            "arm": "left",
            "object_key": "pallet_01",
            "crate_object_key": "crate_y",
            "layout": "2x2",
            "slot": [0, 0],
            "slide_in_margin": 0.008,
            "motion_frame_id": "base_footprint",
            "arm_movel_duration": 2.0,
            "release_movel_duration": 0.4,
        },
    )
    assert res_meta.frame_id == "base_footprint"
    assert param_writes[-1]["movel_duration"] == pytest.approx(2.0)
    assert res_stages[0].movel_duration == pytest.approx(2.0)
    assert res_stages[1].movel_duration == pytest.approx(0.4)
    # target_x = 0.70 (+0.01), target_y = -0.20 + 0.008 = -0.192 -> dy = -0.212
    assert res_stages[0].left.pose.position.x == pytest.approx(0.69 + 0.01)
    assert res_stages[0].left.pose.position.y == pytest.approx(0.32 - 0.212)
    assert res_stages[0].left.pose.position.z == pytest.approx(0.42)

    # Guard against bogus large slide delta
    poses_closed["/World/crate_y/bottom"] = _pose(0.69, 0.60, 0.15)
    with pytest.raises(RuntimeError, match="exceeds limit"):
        skill_slide_in_on_pallet(
            ctx,
            {
                "arm": "left",
                "object_key": "pallet_01",
                "crate_object_key": "crate_y",
                "layout": "2x2",
                "slot": [0, 0],
                "motion_frame_id": "base_footprint",
            },
        )


def test_apply_hold_current_pose_skips_shift_for_already_open_arm() -> None:
    from robot_action_composer.motion_generation.sequence.cartesian_stages import (
        ArmTarget,
        StageTarget,
        _apply_hold_current_pose,
    )

    class _ArmH:
        def __init__(self, p: Pose) -> None:
            self._p = p

        def get_pose(self) -> Pose:
            return self._p

        def get_frame_id(self) -> str:
            return "base_footprint"

    class _GripH:
        def __init__(self) -> None:
            self.config = SimpleNamespace(gripper_min_position=0.0, gripper_max_position=0.04)
            self.position_history: list[float] = []

    iface = SimpleNamespace(
        left_arm_handler=_ArmH(_pose(0.8, 0.30, 0.42)),
        right_arm_handler=_ArmH(_pose(0.8, -0.30, 0.42)),
        left_gripper_handler=_GripH(),
        right_gripper_handler=_GripH(),
        latest_joint_state={
            "names": ["left_gripper_joint", "right_gripper_joint"],
            "positions": [0.014, 0.04],  # left=0.35 (still clamped), right=1.00 (already open)
        },
    )
    stg = StageTarget(
        name="PlaceRel-2c1-ReleaseUnclamp4",
        left=ArmTarget(pose=_pose(0.8, 0.30, 0.42), gripper=1.0),
        right=ArmTarget(pose=_pose(0.8, -0.30, 0.42), gripper=1.0),
        hold_current_pose=True,
        hold_current_pose_spread_half=-0.003,
        skip_if_grippers_open_min=0.98,
    )
    _apply_hold_current_pose(iface, stg)
    assert stg.left is not None and stg.right is not None
    assert stg.left.pose.position.y == pytest.approx(0.30 - 0.003)
    assert stg.right.pose.position.y == pytest.approx(-0.30)
