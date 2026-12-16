"""Tests for general ``run_on`` block lifecycle conditions and ``SegmentContext``."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from robot_action_composer.task_runtime import runner as runner_mod
from robot_action_composer.task_runtime.context import QueueRuntimeContext, SegmentContext
from robot_action_composer.task_runtime.merge.block_params import merge_task_queue_skill_params
from robot_action_composer.task_runtime.types import (
    BlockSpec,
    ExecutionMeta,
    ParallelSpec,
    SendMode,
    block_spec_from_mapping,
)


def _make_ctx(
    *,
    segment: SegmentContext | None = None,
    not_first_scene_in_batch: bool = False,
    consecutive_same_task_in_chain: bool = False,
) -> QueueRuntimeContext:
    kwargs: dict[str, Any] = {
        "interface": SimpleNamespace(),
        "robot_cfg": SimpleNamespace(),
        "sim_time": SimpleNamespace(sleep=lambda _s: None),
        "task_cfg": SimpleNamespace(common=SimpleNamespace(arm="right")),
        "base_link_entity_path": "/World/robot/base_link",
        "gripper_open": 1.0,
        "gripper_closed": 0.0,
        "use_stamped": True,
        "frame_id": "base_link",
        "base_world_pos": (0.0, 0.0, 0.0),
        "base_world_quat": (0.0, 0.0, 0.0, 1.0),
        "not_first_scene_in_batch": not_first_scene_in_batch,
        "consecutive_same_task_in_chain": consecutive_same_task_in_chain,
    }
    if segment is not None:
        kwargs["segment"] = segment
    return QueueRuntimeContext(**kwargs)


def test_parse_run_on_variants_and_errors() -> None:
    b_default = block_spec_from_mapping({"skill": "joint.movej_to_config"})
    assert isinstance(b_default, BlockSpec)
    assert b_default.run_on == ("always",)
    assert b_default.effective_run_on == ("always",)

    b_str = block_spec_from_mapping({"skill": "joint.movej_to_config", "run_on": " LAST "})
    assert isinstance(b_str, BlockSpec)
    assert b_str.run_on == ("last",)
    assert b_str.effective_run_on == ("last",)

    b_list = block_spec_from_mapping(
        {"skill": "joint.movej_to_config", "run_on": ["first", "last", "FIRST"]}
    )
    assert isinstance(b_list, BlockSpec)
    assert b_list.run_on == ("first", "last")

    p_spec = block_spec_from_mapping(
        {
            "parallel": [{"skill": "joint.movej_to_config"}],
            "run_on": ["middle", "last_of_task"],
        }
    )
    assert isinstance(p_spec, ParallelSpec)
    assert p_spec.effective_run_on == ("middle", "last_of_task")

    b_legacy = block_spec_from_mapping(
        {"skill": "nav.navigate_to_object", "skip_when_not_first_scene": True}
    )
    assert isinstance(b_legacy, BlockSpec)
    assert b_legacy.skip_when_not_first_scene is True
    assert b_legacy.effective_run_on == ("first_of_task",)

    with pytest.raises(ValueError, match="Cannot specify both"):
        block_spec_from_mapping(
            {
                "skill": "joint.movej_to_config",
                "run_on": "first",
                "skip_when_not_first_scene": True,
            }
        )
    with pytest.raises(ValueError, match="cannot be empty"):
        block_spec_from_mapping({"skill": "joint.movej_to_config", "run_on": []})
    with pytest.raises(ValueError, match="Unknown"):
        block_spec_from_mapping({"skill": "joint.movej_to_config", "run_on": "never"})
    with pytest.raises(TypeError):
        block_spec_from_mapping({"skill": "joint.movej_to_config", "run_on": True})
    with pytest.raises(TypeError):
        block_spec_from_mapping({"skill": "joint.movej_to_config", "run_on": [123]})


def test_block_skip_reason_matrix_and_legacy_kwargs() -> None:
    single = _make_ctx(segment=SegmentContext())
    batch = [
        _make_ctx(
            segment=SegmentContext(
                index=i,
                total=3,
                same_task_as_prev=(i > 0),
                same_task_as_next=(i < 2),
                mode="batch",
            )
        )
        for i in range(3)
    ]
    homo_chain = [
        _make_ctx(
            segment=SegmentContext(
                index=i,
                total=3,
                same_task_as_prev=(i > 0),
                same_task_as_next=(i < 2),
                mode="chain",
            )
        )
        for i in range(3)
    ]
    # Heterogeneous chain: [TaskA, TaskB, TaskA]
    hetero_chain = [
        _make_ctx(segment=SegmentContext(index=0, total=3, same_task_as_prev=False, same_task_as_next=False, mode="chain")),
        _make_ctx(segment=SegmentContext(index=1, total=3, same_task_as_prev=False, same_task_as_next=False, mode="chain")),
        _make_ctx(segment=SegmentContext(index=2, total=3, same_task_as_prev=False, same_task_as_next=False, mode="chain")),
    ]

    expected_batch = {
        "always": [True, True, True],
        "first": [True, False, False],
        "last": [False, False, True],
        "not_first": [False, True, True],
        "not_last": [True, True, False],
        "middle": [False, True, False],
        "first_of_task": [True, False, False],
        "last_of_task": [False, False, True],
    }
    for tok, want_runs in expected_batch.items():
        spec = BlockSpec(skill="dummy", run_on=(tok,))
        assert [runner_mod._block_skip_reason(c, spec) is None for c in batch] == want_runs
        assert [runner_mod._block_skip_reason(c, spec) is None for c in homo_chain] == want_runs

    # Single run behaves as both first and last
    assert runner_mod._block_skip_reason(single, BlockSpec(skill="d", run_on=("first",))) is None
    assert runner_mod._block_skip_reason(single, BlockSpec(skill="d", run_on=("last",))) is None
    assert runner_mod._block_skip_reason(single, BlockSpec(skill="d", run_on=("middle",))) is not None
    assert runner_mod._block_skip_reason(single, BlockSpec(skill="d", run_on=("not_last",))) is not None

    # Heterogeneous chain: every segment is first_of_task & last_of_task
    for c in hetero_chain:
        assert runner_mod._block_skip_reason(c, BlockSpec(skill="d", run_on=("first_of_task",))) is None
        assert runner_mod._block_skip_reason(c, BlockSpec(skill="d", run_on=("last_of_task",))) is None
    assert [
        runner_mod._block_skip_reason(c, BlockSpec(skill="d", run_on=("first", "last"))) is None
        for c in hetero_chain
    ] == [True, False, True]

    # Legacy bool kwargs still skip first_of_task blocks
    legacy_batch_2 = _make_ctx(not_first_scene_in_batch=True)
    legacy_chain_2 = _make_ctx(consecutive_same_task_in_chain=True)
    legacy_block = BlockSpec(skill="nav.navigate_to_object", skip_when_not_first_scene=True)
    assert runner_mod._block_skip_reason(legacy_batch_2, legacy_block) is not None
    assert runner_mod._block_skip_reason(legacy_chain_2, legacy_block) is not None


def test_execute_parallel_simulates_two_round_smooth_handoff(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_skill(ctx: QueueRuntimeContext, params: dict[str, Any]):
        calls.append(str(params["tag"]))
        return [], ExecutionMeta(send_mode=SendMode.STAMPED, frame_id="base_link")

    monkeypatch.setattr(runner_mod, "get_skill", lambda _name: fake_skill)

    par_end = ParallelSpec(
        skills=(
            BlockSpec(
                skill="joint.movej_to_config",
                id="nav_gesture",
                run_on=("last",),
                params={"tag": "nav_gesture"},
            ),
            BlockSpec(
                skill="nav.navigate_relative",
                id="exit_port2_shelf1",
                params={"tag": "exit_port2_shelf1"},
            ),
        )
    )

    round1 = _make_ctx(
        segment=SegmentContext(
            index=0,
            total=2,
            same_task_as_prev=False,
            same_task_as_next=True,
            mode="chain",
        )
    )
    runner_mod._execute_parallel(round1, par_end, runner_prefix="TestQ", idx_label="block 6/6")
    assert calls == ["exit_port2_shelf1"]

    calls.clear()
    round2 = _make_ctx(
        segment=SegmentContext(
            index=1,
            total=2,
            same_task_as_prev=True,
            same_task_as_next=False,
            mode="chain",
        )
    )
    runner_mod._execute_parallel(round2, par_end, runner_prefix="TestQ", idx_label="block 6/6")
    assert set(calls) == {"nav_gesture", "exit_port2_shelf1"}

    # Whole-ParallelSpec skip when par_spec itself has run_on=("last",)
    calls.clear()
    par_last_only = ParallelSpec(
        skills=(BlockSpec(skill="joint.movej_to_config", params={"tag": "should_skip"}),),
        run_on=("last",),
    )
    runner_mod._execute_parallel(round1, par_last_only, runner_prefix="TestQ", idx_label="block 1/1")
    assert calls == []


def test_merge_task_queue_preserves_run_on() -> None:
    dict_blocks = [
        {
            "parallel": [
                {"skill": "joint.movej_to_config", "id": "nav_gesture", "run_on": "last"},
                {"skill": "nav.navigate_relative", "id": "exit_port2_shelf1"},
            ],
            "run_on": ["not_first"],
        }
    ]
    merged_dicts = merge_task_queue_skill_params(
        dict_blocks,
        skill_defaults={
            "nav_gesture": {"body_positions": [-1.3, -2.6, -1.3, 0.0]},
            "exit_port2_shelf1": {"relative_position": [-0.2, 0.0, 0.0]},
        },
        scene_skill_params={},
    )
    assert merged_dicts[0]["run_on"] == ["not_first"]
    assert merged_dicts[0]["parallel"][0]["run_on"] == "last"
    assert merged_dicts[0]["parallel"][0]["params"]["body_positions"] == [-1.3, -2.6, -1.3, 0.0]

    spec_blocks = [
        ParallelSpec(
            skills=(
                BlockSpec(skill="joint.movej_to_config", id="nav_gesture", run_on=("last",)),
            ),
            run_on=("not_first",),
        )
    ]
    merged_specs = merge_task_queue_skill_params(
        spec_blocks,
        skill_defaults={"nav_gesture": {"body_positions": [-1.3, -2.6, -1.3, 0.0]}},
        scene_skill_params={},
    )
    assert isinstance(merged_specs[0], ParallelSpec)
    assert merged_specs[0].run_on == ("not_first",)
    assert merged_specs[0].skills[0].run_on == ("last",)
    assert merged_specs[0].skills[0].params["body_positions"] == [-1.3, -2.6, -1.3, 0.0]
