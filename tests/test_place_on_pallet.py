"""Unit tests for bimanual placement prepare_offset and pallet clearance."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from geometry_msgs.msg import Pose

from robot_action_composer.motion_generation.sequence.cartesian_stages import (
    ArmTarget,
    StageTarget,
    _apply_hold_current_pose,
    build_bimanual_place_relative_sequence,
    build_bimanual_slide_in_sequence,
)
from robot_action_composer.task_runtime.skills.dual_arm import _pallet_hand_mid_target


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
        "PlaceRel-3-SpreadOpen",
        "PlaceRel-4-RetreatOpen",
    ]
    unclamp1 = stages[3]
    unclamp2 = stages[4]
    unclamp3 = stages[5]
    for stg in (unclamp1, unclamp2, unclamp3):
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


_SLIDE_KW = ("slide_in_margin", "slide_in_inner_clear", "slide_in_bumper_z_drop")


def _place_then_slide(**kw):
    """放置+松爪（builder）→ 以其最后一段的手位姿作为“实时位姿” → 推入（slide_in builder）。

    等价于旧的一体式序列；用来锁定拆分前后几何一致。
    """
    slide_kw = {k: kw.pop(k) for k in _SLIDE_KW if k in kw}
    placed = build_bimanual_place_relative_sequence(**kw)
    arm = kw.get("slide_in_arm")
    if not arm or abs(float(kw.get("slide_in_offset", 0.0))) < 1e-6:
        return placed
    last = placed[-1]
    slide = build_bimanual_slide_in_sequence(
        left_current=last.left.pose,
        right_current=last.right.pose,
        slide_in_arm=arm,
        slide_in_offset=kw["slide_in_offset"],
        spread_half=kw["spread_half"],
        retreat_xyz=kw["retreat_xyz"],
        gripper_open=kw["gripper_open"],
        gripper_closed=kw["gripper_closed"],
        **slide_kw,
    )
    return placed + slide


def test_bimanual_place_slide_in_left_and_right_sequences() -> None:
    stages_l = _place_then_slide(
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
        "PlaceRel-3-InnerClearOpen",
        "PlaceRel-4-InnerRetreatOpen",
        "PlaceRel-5-GraspPushMid",
        "PlaceRel-6-GraspPushEnd",
        "PlaceRel-6b-SeatLowerClosed",
        "PlaceRel-7-ReleaseOuterOpen",
        "PlaceRel-8-OuterClearOpen",
        "PlaceRel-9-RetreatOuterOpen",
    ]
    # Outward drop (+Y for left) -> +0.15m in Y
    assert stages_l[0].left.pose.position.y == pytest.approx(0.31 + 0.15)
    assert stages_l[0].right.pose.position.y == pytest.approx(-0.31 + 0.15)
    assert stages_l[1].left.pose.position.y == pytest.approx(0.31 + 0.15)
    assert stages_l[1].left.pose.position.z == pytest.approx(0.60)
    # Only the inner hand opens; the outer hand stays closed for the push.
    assert stages_l[2].left.gripper == pytest.approx(0.0)
    assert stages_l[2].right.gripper == pytest.approx(1.0)
    assert stages_l[2].hold_current_pose is True
    assert stages_l[2].skip_arrival_check is True
    assert stages_l[2].wait_gripper_open_min == pytest.approx(0.98)
    # Inner hand clears outward; outer hand stays at the place pose, still closed.
    assert stages_l[3].left.gripper == pytest.approx(0.0)
    assert stages_l[3].left.pose.position.y == pytest.approx(0.31 + 0.15)
    assert stages_l[3].right.gripper == pytest.approx(1.0)
    assert stages_l[3].right.pose.position.y == pytest.approx(-0.31 + 0.15 - 0.055)
    assert stages_l[4].right.pose.position.x == pytest.approx(0.7 - 0.2)
    assert stages_l[4].left.gripper == pytest.approx(0.0)
    # Grasp push: outer hand stays closed and moves inward by the full place offset.
    assert stages_l[5].left.gripper == pytest.approx(0.0)
    assert stages_l[5].left.pose.position.y == pytest.approx(0.31 + 0.15 - 0.5 * 0.15)
    assert stages_l[6].left.pose.position.y == pytest.approx(0.31 + 0.15 - 0.15)
    assert stages_l[6].left.gripper == pytest.approx(0.0)
    assert stages_l[6].left.pose.position.z == pytest.approx(0.60)
    assert stages_l[7].name == "PlaceRel-6b-SeatLowerClosed"
    assert stages_l[7].left.gripper == pytest.approx(0.0)
    assert stages_l[7].no_trajectory_merge is True
    assert stages_l[7].left.pose.position.z == pytest.approx(0.60 - 0.020)
    assert stages_l[8].left.gripper == pytest.approx(1.0)
    assert stages_l[8].hold_current_pose is False
    # Release leaves the groove while opening, instead of opening in place.
    assert stages_l[8].left.pose.position.y == pytest.approx(0.31 + 0.13)
    assert stages_l[9].left.pose.position.y == pytest.approx(0.31 + 0.13)
    assert stages_l[9].left.gripper == pytest.approx(1.0)
    assert stages_l[10].left.gripper == pytest.approx(1.0)
    assert stages_l[10].left.pose.position.x == pytest.approx(0.5)
    assert stages_l[10].left.pose.position.z == pytest.approx(0.75)

    # Mirror: slide_in_arm="right" pushes outward along -Y (without prepare_offset/unclamp)
    stages_r = _place_then_slide(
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
        "PlaceRel-3-InnerClearOpen",
        "PlaceRel-4-InnerRetreatOpen",
        "PlaceRel-5-GraspPushMid",
        "PlaceRel-6-GraspPushEnd",
        "PlaceRel-6b-SeatLowerClosed",
        "PlaceRel-7-ReleaseOuterOpen",
        "PlaceRel-8-OuterClearOpen",
        "PlaceRel-9-RetreatOuterOpen",
    ]
    assert stages_r[0].right.pose.position.y == pytest.approx(-0.31 - 0.15)
    assert stages_r[1].left.gripper == pytest.approx(1.0)
    assert stages_r[1].right.gripper == pytest.approx(0.0)
    assert stages_r[2].left.pose.position.y == pytest.approx(0.31 - 0.15 + 0.055)
    assert stages_r[2].right.gripper == pytest.approx(0.0)
    assert stages_r[5].right.pose.position.y == pytest.approx(-0.31)
    assert stages_r[5].right.gripper == pytest.approx(0.0)
    assert stages_r[8].right.pose.position.y == pytest.approx(-0.31 - 0.13)
    assert stages_r[9].right.pose.position.z == pytest.approx(0.75)

    # Zero offset falls back to regular 4-stage path even if slide_in_arm is set
    stages_off = _place_then_slide(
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
    stages = _place_then_slide(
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
        "PlaceRel-3-InnerClearOpen",
        "PlaceRel-4-InnerRetreatOpen",
        "PlaceRel-5-GraspPushMid",
        "PlaceRel-6-GraspPushEnd",
        "PlaceRel-6b-SeatLowerClosed",
        "PlaceRel-7-ReleaseOuterOpen",
        "PlaceRel-8-OuterClearOpen",
        "PlaceRel-9-RetreatOuterOpen",
    ]
    assert by_name["PlaceRel-1-TranslateClosed"].left.pose.position.z == pytest.approx(0.625)
    assert by_name["PlaceRel-2d-LowerOpen"].left.pose.position.z == pytest.approx(0.60)
    assert by_name["PlaceRel-2d-LowerOpen"].left.gripper == pytest.approx(0.0)
    assert by_name["PlaceRel-2d-LowerOpen"].right.gripper == pytest.approx(1.0)
    assert by_name["PlaceRel-3-InnerClearOpen"].left.pose.position.z == pytest.approx(0.60)
    for stage_name in (
        "PlaceRel-4-InnerRetreatOpen",
        "PlaceRel-5-GraspPushMid",
        "PlaceRel-6-GraspPushEnd",
        "PlaceRel-8-OuterClearOpen",
    ):
        assert by_name[stage_name].left.pose.position.z == pytest.approx(0.60)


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

    stages_slide = _place_then_slide(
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
    spread_slide = next(s for s in stages_slide if s.name == "PlaceRel-3-InnerClearOpen")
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
    stages = _place_then_slide(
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
    )
    unhook = next(s for s in stages if s.name == "PlaceRel-2d-UnhookDropOpen")
    assert unhook.hold_current_pose is True
    assert unhook.hold_current_pose_dz == pytest.approx(-0.024)
    assert unhook.skip_arrival_check is False
    slide_stages = _place_then_slide(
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
        slide_in_arm="right",
        slide_in_offset=0.14,
    )
    assert all(s.name != "PlaceRel-2d-UnhookDropOpen" for s in slide_stages)
    assert unhook.wait_gripper_settle is True
    retreat_outer = next(s for s in slide_stages if s.name == "PlaceRel-9-RetreatOuterOpen")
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
