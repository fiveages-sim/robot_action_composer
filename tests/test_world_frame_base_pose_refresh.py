"""Regression tests keeping ctx.base_world_pos identity when frame_id == 'world'."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from robot_action_composer.task_runtime.skills import navigation as nav_skill
from robot_action_composer.task_runtime.skills import single_arm as single_arm_skill


def _make_ctx(frame_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        frame_id=frame_id,
        base_link_entity_path="/World/FiveAges_W2/Linkhou_S2/base_footprint/base_link",
        base_world_pos=(0.0, 0.0, 0.0),
        base_world_quat=(0.0, 0.0, 0.0, 1.0),
        object_resolution=None,
    )


@pytest.mark.parametrize("frame_id", ["world", "WORLD", " world "])
def test_single_arm_refresh_preserves_identity_in_world_frame(
    monkeypatch: pytest.MonkeyPatch, frame_id: str
) -> None:
    called = False

    def _fail_if_called(path: str):
        nonlocal called
        called = True
        return ((-0.3143, -0.1779, 0.0), (0.0, 0.0, 0.0, 1.0))

    monkeypatch.setattr(single_arm_skill, "get_entity_pose_world_service", _fail_if_called)
    ctx = _make_ctx(frame_id)
    single_arm_skill._refresh_live_base_pose_if_available(ctx)  # type: ignore[arg-type]

    assert not called
    assert ctx.base_world_pos == (0.0, 0.0, 0.0)
    assert ctx.base_world_quat == (0.0, 0.0, 0.0, 1.0)


def test_single_arm_refresh_updates_in_base_link_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    expected_pos = (-0.3143, -0.1779, 0.0)
    expected_quat = (0.0, 0.0, 0.7071, 0.7071)
    monkeypatch.setattr(
        single_arm_skill,
        "get_entity_pose_world_service",
        lambda path: (expected_pos, expected_quat),
    )
    ctx = _make_ctx("base_link")
    single_arm_skill._refresh_live_base_pose_if_available(ctx)  # type: ignore[arg-type]

    assert ctx.base_world_pos == expected_pos
    assert ctx.base_world_quat == expected_quat


@pytest.mark.parametrize("frame_id", ["world", "WORLD", " world "])
def test_nav_refresh_preserves_identity_in_world_frame(
    monkeypatch: pytest.MonkeyPatch, frame_id: str
) -> None:
    called = False

    def _fail_if_called(path: str):
        nonlocal called
        called = True
        return ((-0.3143, -0.1779, 0.0), (0.0, 0.0, 0.0, 1.0))

    monkeypatch.setattr(nav_skill, "get_entity_pose_world_service", _fail_if_called)
    ctx = _make_ctx(frame_id)
    nav_skill._refresh_base_pose(ctx)  # type: ignore[arg-type]

    assert not called
    assert ctx.base_world_pos == (0.0, 0.0, 0.0)
    assert ctx.base_world_quat == (0.0, 0.0, 0.0, 1.0)


def test_nav_refresh_updates_in_base_link_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    expected_pos = (-0.3143, -0.1779, 0.0)
    expected_quat = (0.0, 0.0, 0.0, 1.0)
    monkeypatch.setattr(
        nav_skill,
        "get_entity_pose_world_service",
        lambda path: (expected_pos, expected_quat),
    )
    ctx = _make_ctx("base_link")
    nav_skill._refresh_base_pose(ctx)  # type: ignore[arg-type]

    assert ctx.base_world_pos == expected_pos
    assert ctx.base_world_quat == expected_quat


def test_skill_carry_refreshes_base_pose_in_base_link_and_keeps_identity_in_world(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from geometry_msgs.msg import Pose
    from robot_action_composer.motion_generation.tasks.bimanual_carry import BimanualCarryTaskConfig
    from robot_action_composer.task_runtime.skills import dual_arm as dual_arm_skill

    live_pos = (1.15, -0.37, 0.066)
    live_quat = (0.0, 0.0, 0.0, 1.0)
    monkeypatch.setattr(
        single_arm_skill,
        "get_entity_pose_world_service",
        lambda _path: (live_pos, live_quat),
    )

    seen_bases: list[tuple[tuple[float, float, float], tuple[float, float, float, float]]] = []

    def _fake_obj_pose(base_pos, base_quat, _prim, include_orientation=False):
        seen_bases.append((tuple(base_pos), tuple(base_quat)))
        p = Pose()
        p.position.x = 2.0 - base_pos[0]
        p.position.y = -0.37 - base_pos[1]
        p.position.z = 0.5
        p.orientation.w = 1.0
        return p

    monkeypatch.setattr(dual_arm_skill, "get_object_pose_from_service", _fake_obj_pose)
    monkeypatch.setattr(dual_arm_skill, "_carry_full_stages", lambda *_a, **_kw: [])

    carry_cfg = BimanualCarryTaskConfig(
        object_prim_path="/World/scene/scene/port7/box_black_01/black_box",
        object_dual_arm_half_span_y=0.312,
        left_base_orientation=(0.0, 0.0, 0.0, 1.0),
        right_base_orientation=(0.0, 0.0, 0.0, 1.0),
    )

    ctx_base = _make_ctx("base_link")
    ctx_base.use_stamped = True
    ctx_base.carry_task_cfg = carry_cfg
    dual_arm_skill.skill_carry(ctx_base, {})  # type: ignore[arg-type]
    assert ctx_base.base_world_pos == live_pos
    assert seen_bases[-1][0] == live_pos

    ctx_world = _make_ctx("world")
    ctx_world.use_stamped = True
    ctx_world.carry_task_cfg = carry_cfg
    dual_arm_skill.skill_carry(ctx_world, {})  # type: ignore[arg-type]
    assert ctx_world.base_world_pos == (0.0, 0.0, 0.0)
    assert seen_bases[-1][0] == (0.0, 0.0, 0.0)


def test_bimanual_align_omitted_motion_frame_defaults_from_world_to_ctx_base_frame() -> None:
    from geometry_msgs.msg import Pose
    from robot_action_composer.task_runtime.ee_motion_frame import motion_frame_id_from_params
    from robot_action_composer.task_runtime.skills import dual_arm as dual_arm_skill

    # Non-world pose_frame keeps itself when motion_frame_id is omitted;
    # explicit motion_frame_id="world" is still honored.
    assert (
        motion_frame_id_from_params({}, pose_frame="arm_base", default_motion_frame="base_link")
        == "arm_base"
    )
    assert (
        motion_frame_id_from_params(
            {"motion_frame_id": "world"}, pose_frame="world", default_motion_frame="base_link"
        )
        == "world"
    )

    def _make_pose(x: float, y: float, z: float) -> Pose:
        p = Pose()
        p.position.x = x
        p.position.y = y
        p.position.z = z
        p.orientation.w = 1.0
        return p

    # Simulated mobile-base WBC handlers publishing current pose in "world" at world=(2.4, 3.3, 1.0)
    # while in "base_link" the robot's hands are at x=0.45, y=±0.25, z=0.95.
    tf_calls: list[tuple[str, str]] = []

    def _transform_pose(pose: Pose, src: str, dst: str, timeout: float = 2.0) -> Pose:
        tf_calls.append((src, dst))
        if src == "world" and dst == "base_link":
            return _make_pose(pose.position.x - 2.0, pose.position.y - 3.3, pose.position.z - 0.05)
        raise AssertionError(f"Unexpected TF {src!r} -> {dst!r}")

    lh = SimpleNamespace(
        get_pose=lambda: _make_pose(2.45, 3.55, 1.0),
        get_frame_id=lambda: "world",
    )
    rh = SimpleNamespace(
        get_pose=lambda: _make_pose(2.45, 3.05, 1.0),
        get_frame_id=lambda: "world",
    )
    ctx = SimpleNamespace(
        frame_id="base_link",
        use_stamped=True,
        gripper_closed=0.0,
        carry_task_cfg=None,
        objects={},
        object_resolution=None,
        base_link_entity_path="/World/Galbot_S1/SteeringChassis/base_link",
        base_world_pos=(0.0, 0.0, 0.0),
        base_world_quat=(0.0, 0.0, 0.0, 1.0),
        interface=SimpleNamespace(
            left_arm_handler=lh,
            right_arm_handler=rh,
            transform_pose=_transform_pose,
        ),
    )

    stages, meta = dual_arm_skill.skill_bimanual_align(
        ctx,  # type: ignore[arg-type]
        {"align_position": [0.68, 0.0, 1.0]},
    )
    assert tf_calls == [("world", "base_link"), ("world", "base_link")]
    assert meta.frame_id == "base_link"
    assert len(stages) == 1
    assert stages[0].frame_id == "base_link"
    mid_x = 0.5 * (stages[0].left.pose.position.x + stages[0].right.pose.position.x)
    mid_y = 0.5 * (stages[0].left.pose.position.y + stages[0].right.pose.position.y)
    mid_z = 0.5 * (stages[0].left.pose.position.z + stages[0].right.pose.position.z)
    assert (round(mid_x, 4), round(mid_y, 4), round(mid_z, 4)) == (0.68, 0.0, 1.0)


def test_hold_current_z_transforms_pose_into_stage_frame() -> None:
    from geometry_msgs.msg import Pose
    from robot_action_composer.motion_generation.sequence.cartesian_stages import (
        ArmTarget,
        StageTarget,
        _apply_hold_current_pose,
    )

    def _make_pose(x: float, y: float, z: float) -> Pose:
        p = Pose()
        p.position.x = x
        p.position.y = y
        p.position.z = z
        p.orientation.w = 1.0
        return p

    tf_calls: list[tuple[str, str]] = []

    def _transform_pose(pose: Pose, src: str, dst: str, timeout: float = 1.0) -> Pose:
        tf_calls.append((src, dst))
        assert src == "world" and dst == "base_link"
        return _make_pose(pose.position.x - 1.0, pose.position.y, pose.position.z - 0.0292)

    iface = SimpleNamespace(
        left_arm_handler=SimpleNamespace(
            get_pose=lambda: _make_pose(1.5, 0.2, 0.90),
            get_frame_id=lambda: "world",
        ),
        right_arm_handler=None,
        transform_pose=_transform_pose,
    )
    stage = StageTarget(
        name="Test-HoldZ",
        left=ArmTarget(pose=_make_pose(0.6, 0.2, 1.20), gripper=1.0),
        frame_id="base_link",
        hold_current_z=True,
    )
    _apply_hold_current_pose(iface, stage)  # type: ignore[arg-type]
    assert tf_calls == [("world", "base_link")]
    assert abs(stage.left.pose.position.z - (0.90 - 0.0292)) < 1e-6
