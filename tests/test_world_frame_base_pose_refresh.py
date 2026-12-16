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
