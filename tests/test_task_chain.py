"""Unit tests for declarative chain task YAML loading, expansion, validation, and export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from robot_action_composer.task_chain import (
    build_chain_task_yaml_dict,
    compact_chain_segments_to_steps,
    is_chain_task,
    resolve_chain_segments,
    save_chain_task_yaml,
)
from robot_action_composer.task_config_io import discover_task_configs


def _write_yaml(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _atomic_task_yaml(
    task_key: str,
    *,
    label: str = "",
    scenes: tuple[str, ...] = ("default",),
    default_scene: str | None = None,
    env_scene: str | None = None,
) -> str:
    ds = default_scene or scenes[0]
    presets = "\n".join(f"  {sc}: {{}}" for sc in scenes)
    env_line = f"env_scene: {env_scene}\n" if env_scene else ""
    return (
        f"task_key: {task_key}\n"
        f"label: {label or task_key}\n"
        f"{env_line}"
        f"default_scene: {ds}\n"
        "runtime_defaults: {}\n"
        "skill_defaults: {}\n"
        "task_queue:\n"
        "  - skill: dual_arm.carry\n"
        "scene_presets:\n"
        f"{presets}\n"
    )


def test_discover_and_resolve_declarative_chain_presets_repeat_and_nested(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "task_configs"
    _write_yaml(
        cfg_dir / "pick.yaml",
        _atomic_task_yaml("pick_box", scenes=("box01", "box02", "box03"), env_scene="env/demo.usda"),
    )
    _write_yaml(
        cfg_dir / "place.yaml",
        _atomic_task_yaml("place_box", scenes=("shelf1", "shelf2"), default_scene="shelf2"),
    )
    _write_yaml(
        cfg_dir / "sub_chain.yaml",
        (
            "task_key: sub_chain\n"
            "label: Sub Chain\n"
            "chain:\n"
            "  steps:\n"
            "    - task_key: pick_box\n"
            "      scene: box01\n"
            "    - task_key: place_box\n"
        ),
    )
    _write_yaml(
        cfg_dir / "full_chain.yaml",
        (
            "task_key: full_chain\n"
            "label: Full Chain\n"
            "env_scene: env/demo.usda\n"
            "default_scene: full\n"
            "chain:\n"
            "  steps:\n"
            "    - task_key: pick_box\n"
            "      scenes: [box02, box03]\n"
            "    - task_key: sub_chain\n"
            "      repeat: 2\n"
            "    - task_key: place_box\n"
            "      scenes: __all__\n"
            "scene_presets:\n"
            "  full: {}\n"
            "  quick:\n"
            "    chain:\n"
            "      steps:\n"
            "        - task_key: pick_box\n"
            "          scene: __all__\n"
        ),
    )

    disc = discover_task_configs(cfg_dir, robot_dir_name="w2")
    assert "full_chain" in disc.tasks
    assert "sub_chain" in disc.tasks
    assert is_chain_task(disc.tasks["full_chain"])
    assert not is_chain_task(disc.tasks["pick_box"])
    assert disc.tasks["sub_chain"]["default_scene"] == "default"
    assert list(disc.tasks["sub_chain"]["scene_presets"].keys()) == ["default"]

    full_segs = resolve_chain_segments(disc.tasks["full_chain"], scene="full", tasks=disc.tasks)
    assert full_segs == [
        {"task_key": "pick_box", "scene": "box02"},
        {"task_key": "pick_box", "scene": "box03"},
        {"task_key": "pick_box", "scene": "box01"},
        {"task_key": "place_box", "scene": "shelf2"},
        {"task_key": "pick_box", "scene": "box01"},
        {"task_key": "place_box", "scene": "shelf2"},
        {"task_key": "place_box", "scene": "shelf1"},
        {"task_key": "place_box", "scene": "shelf2"},
    ]

    quick_segs = resolve_chain_segments(disc.tasks["full_chain"], scene="quick", tasks=disc.tasks)
    assert quick_segs == [
        {"task_key": "pick_box", "scene": "box01"},
        {"task_key": "pick_box", "scene": "box02"},
        {"task_key": "pick_box", "scene": "box03"},
    ]


@pytest.mark.parametrize(
    ("extra_yaml", "err_match"),
    [
        (
            "task_key: bad_missing_task\nchain:\n  steps:\n    - task_key: nope\n      scene: default\n",
            "unknown task_key 'nope'",
        ),
        (
            "task_key: bad_missing_scene\nchain:\n  steps:\n    - task_key: pick_box\n      scene: missing\n",
            "unknown scene 'missing'",
        ),
        (
            "task_key: bad_both_scene\nchain:\n  steps:\n    - task_key: pick_box\n      scene: box01\n      scenes: [box02]\n",
            "cannot specify both 'scene' and 'scenes'",
        ),
        (
            "task_key: bad_stream_ref\nchain:\n  steps:\n    - task_key: stream_task\n",
            "stream task 'stream_task' cannot be referenced",
        ),
        (
            "task_key: bad_with_queue\ntask_queue:\n  - skill: dual_arm.carry\nchain:\n  steps:\n    - task_key: pick_box\n",
            "cannot also define 'task_queue'",
        ),
        (
            "task_key: bad_with_stream\nstream:\n  items: {}\nchain:\n  steps:\n    - task_key: pick_box\n",
            "cannot also define 'stream'",
        ),
    ],
)
def test_chain_validation_errors(tmp_path: Path, extra_yaml: str, err_match: str) -> None:
    cfg_dir = tmp_path / "task_configs"
    _write_yaml(cfg_dir / "pick.yaml", _atomic_task_yaml("pick_box", scenes=("box01", "box02")))
    _write_yaml(
        cfg_dir / "stream.yaml",
        (
            "task_key: stream_task\n"
            "label: Stream\n"
            "task_queue:\n"
            "  - skill: nav.navigate_to_pallet\n"
            "stream:\n"
            "  items: {}\n"
            "scene_presets:\n"
            "  default: {}\n"
        ),
    )
    _write_yaml(cfg_dir / "bad.yaml", extra_yaml)

    with pytest.raises(ValueError, match=err_match):
        discover_task_configs(cfg_dir, robot_dir_name="w2")


def test_chain_cycle_detection(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "task_configs"
    _write_yaml(
        cfg_dir / "a.yaml",
        "task_key: chain_a\nchain:\n  steps:\n    - task_key: chain_b\n",
    )
    _write_yaml(
        cfg_dir / "b.yaml",
        "task_key: chain_b\nchain:\n  steps:\n    - task_key: chain_a\n",
    )

    with pytest.raises(ValueError, match="Cycle detected|cycle detected"):
        discover_task_configs(cfg_dir, robot_dir_name="w2")


def test_compact_and_save_chain_yaml_round_trip(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "task_configs"
    _write_yaml(
        cfg_dir / "a.yaml",
        _atomic_task_yaml("task_a", scenes=("s1", "s2"), env_scene="env/scene.usda"),
    )
    _write_yaml(
        cfg_dir / "b.yaml",
        _atomic_task_yaml("task_b", scenes=("b1", "b2", "b3")),
    )
    disc0 = discover_task_configs(cfg_dir, robot_dir_name="w2")

    segments = [
        {"task_key": "task_a", "scene": "s1"},
        {"task_key": "task_a", "scene": "s2"},
        {"task_key": "task_b", "scene": "b2"},
        {"task_key": "task_a", "scene": "s1"},
    ]
    steps = compact_chain_segments_to_steps(segments, tasks=disc0.tasks)
    assert steps == [
        {"task_key": "task_a", "scenes": "__all__"},
        {"task_key": "task_b", "scene": "b2"},
        {"task_key": "task_a", "scene": "s1"},
    ]

    data = build_chain_task_yaml_dict(
        task_key="saved_demo",
        label="Saved Demo",
        segments=segments,
        tasks=disc0.tasks,
        env_scene="env/scene.usda",
    )
    save_chain_task_yaml(cfg_dir / "saved_demo.yaml", data)

    disc1 = discover_task_configs(cfg_dir, robot_dir_name="w2")
    assert "saved_demo" in disc1.tasks
    assert is_chain_task(disc1.tasks["saved_demo"])
    assert disc1.tasks["saved_demo"]["env_scene"] == "env/scene.usda"
    resolved = resolve_chain_segments(disc1.tasks["saved_demo"], scene="default", tasks=disc1.tasks)
    assert resolved == segments
