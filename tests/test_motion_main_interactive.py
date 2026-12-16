"""Unit tests for interactive stream and --sim support in motion_main."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
import sys
from typing import Any

import pytest

from robot_action_composer.cli import motion_main
from robot_action_composer.cli.i18n import set_language
from robot_action_composer.task_runtime.stream.models import parse_stream_config


def _make_stream_task_entry() -> dict[str, Any]:
    return {
        "label": "流式托盘循环搬运",
        "use_stamped": True,
        "default_scene": "default",
        "runtime_defaults": {},
        "skill_defaults": {},
        "scene_presets": {
            "default": {
                "stream": {
                    "policy": {"max_jobs": None},
                    "world_flow": {"enabled": True},
                }
            },
            "fast_cycle": {
                "stream": {
                    "policy": {"max_jobs": None},
                    "sinks": [
                        {
                            "zone_id": "pallet_01",
                            "object_key": "pallet_01",
                            "max_layers": 2,
                            "recycle_at_count": 2,
                            "slot_order": [[1, 0]],
                        }
                    ],
                    "world_flow": {"enabled": True},
                }
            },
            "finite_layer": {
                "stream": {
                    "policy": {"max_jobs": 4},
                    "world_flow": {"enabled": False},
                }
            },
        },
        "task_queue": [{"skill": "navigation.navigate_to"}],
        "stream": {
            "items": {
                "prim_prefix": "/World/default/crates",
                "name_pattern": "^crate_",
                "item_height": 0.23,
            },
            "sources": [
                {
                    "zone_id": "pallet",
                    "object_key": "pallet",
                    "layout": "2x2",
                    "max_layers": 4,
                }
            ],
            "sinks": [
                {
                    "zone_id": "pallet_01",
                    "object_key": "pallet_01",
                    "layout": "2x2",
                    "max_layers": 2,
                    "recycle_at_count": 4,
                    "slot_order": [[1, 0], [0, 1]],
                }
            ],
            "policy": {"max_jobs": None},
            "world_flow": {"enabled": True},
        },
    }


def _make_regular_task_entry() -> dict[str, Any]:
    return {
        "label": "常规搬箱",
        "use_stamped": True,
        "default_scene": "default",
        "runtime_defaults": {},
        "skill_defaults": {},
        "scene_presets": {
            "default": {},
            "alt": {},
        },
        "task_queue": [{"skill": "dual_arm.bimanual_carry"}],
    }


def _make_registry(*, include_regular: bool = True, include_stream: bool = True) -> dict[str, dict[str, Any]]:
    tasks: dict[str, Any] = {}
    group_keys: list[str] = []
    if include_regular:
        tasks["carry_crate"] = _make_regular_task_entry()
        group_keys.append("carry_crate")
    if include_stream:
        tasks["stream_transfer"] = _make_stream_task_entry()
        group_keys.append("stream_transfer")
    return {
        "fiveages_w2": {
            "robot_cfg": {"robot": {"name": "fiveages_w2"}},
            "tasks": tasks,
            "task_groups": {"": group_keys},
            "task_group_dirs": {},
        }
    }


def _fake_inputs(monkeypatch: pytest.MonkeyPatch, answers: list[str]) -> list[str]:
    it = iter(answers)
    prompts_seen: list[str] = []

    def _mock_input(prompt: str = "") -> str:
        prompts_seen.append(prompt)
        try:
            return next(it)
        except StopIteration as exc:
            raise AssertionError(f"Unexpected extra input prompt: {prompt!r}; seen={prompts_seen}") from exc

    monkeypatch.setattr(builtins, "input", _mock_input)
    return prompts_seen


def test_parse_stream_config_max_jobs_override_zero_means_unlimited() -> None:
    task_entry = _make_stream_task_entry()
    cfg_default = parse_stream_config(task_entry, scene="finite_layer", max_jobs_override=None)
    assert cfg_default.policy.max_jobs == 4

    cfg_override_pos = parse_stream_config(task_entry, scene="finite_layer", max_jobs_override=2)
    assert cfg_override_pos.policy.max_jobs == 2

    cfg_override_inf = parse_stream_config(task_entry, scene="finite_layer", max_jobs_override=0)
    assert cfg_override_inf.policy.max_jobs is None


def test_parse_args_sim_default_is_none_and_explicit_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["motion-generation"])
    args_default = motion_main._parse_args()
    assert args_default.sim is None
    assert args_default.max_jobs is None

    monkeypatch.setattr(sys, "argv", ["motion-generation", "--sim", "motrix", "--max-jobs", "0"])
    args_cli = motion_main._parse_args()
    assert args_cli.sim == "motrix"
    assert args_cli.max_jobs == 0


def test_stream_preset_info_summaries() -> None:
    task_entry = _make_stream_task_entry()
    set_language("zh")
    assert motion_main._stream_preset_info(task_entry, "default") == (None, "无限循环 · 满4清盘")
    assert motion_main._stream_preset_info(task_entry, "fast_cycle") == (None, "无限循环 · 满2清盘")
    assert motion_main._stream_preset_info(task_entry, "finite_layer") == (4, "最多 4 箱 · 不回收")

    set_language("en")
    assert motion_main._stream_preset_info(task_entry, "default") == (None, "unlimited · auto-clear@4")
    assert motion_main._stream_preset_info(task_entry, "finite_layer") == (4, "max 4 jobs · no recycle")


def test_prompt_stream_max_jobs_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    set_language("zh")
    task_entry = _make_stream_task_entry()

    _fake_inputs(monkeypatch, [""])
    assert motion_main._prompt_stream_max_jobs(task_entry, "finite_layer") is None

    _fake_inputs(monkeypatch, ["0"])
    assert motion_main._prompt_stream_max_jobs(task_entry, "finite_layer") == 0

    _fake_inputs(monkeypatch, ["unlimited"])
    assert motion_main._prompt_stream_max_jobs(task_entry, "default") == 0

    _fake_inputs(monkeypatch, ["7"])
    assert motion_main._prompt_stream_max_jobs(task_entry, "default") == 7

    _fake_inputs(monkeypatch, ["abc"])
    assert motion_main._prompt_stream_max_jobs(task_entry, "default") is None


def test_motion_last_stream_max_jobs_sim_and_validation(tmp_path: Path) -> None:
    registry = _make_registry()
    set_language("zh")

    motion_main._save_motion_last(
        workspace_dir=tmp_path,
        robot_key="fiveages_w2",
        task_key="stream_transfer",
        scene="finite_layer",
        num_runs=1,
        reset_env=True,
        mode="single",
        max_jobs=0,
    )
    motion_main._save_motion_last(
        workspace_dir=tmp_path,
        robot_key="fiveages_w2",
        task_key="stream_transfer",
        scene="default",
        num_runs=1,
        reset_env=False,
        mode="single",
        max_jobs=3,
    )

    hist = motion_main._recent_robot_history(workspace_dir=tmp_path, registry=registry)
    assert len(hist) == 2
    assert hist[0]["max_jobs"] == 3
    assert "sim" not in hist[0]
    assert hist[1]["max_jobs"] == 0
    assert "sim" not in hist[1]

    brief = "\n".join(motion_main._format_motion_last_brief(hist[0], registry=registry))
    assert "[流式]" in brief
    assert "最大任务数: 3" in brief
    assert "仿真后端" not in brief
    assert "次数" not in brief

    brief_inf = "\n".join(motion_main._format_motion_last_brief(hist[1], registry=registry))
    assert "最大任务数: 无限循环" in brief_inf

    # Legacy .motion_last.json with duplicate configs differing only by "sim" collapses on load
    legacy_path = tmp_path / ".motion_last.json"
    legacy_path.write_text(
        json.dumps(
            {
                "last_robot_key": "fiveages_w2",
                "history_by_robot": {
                    "fiveages_w2": [
                        {
                            "robot_key": "fiveages_w2",
                            "mode": "single",
                            "task_key": "stream_transfer",
                            "scene": "fast_cycle",
                            "num_runs": 1,
                            "reset_env": True,
                            "sim": "motrix-headless",
                        },
                        {
                            "robot_key": "fiveages_w2",
                            "mode": "single",
                            "task_key": "stream_transfer",
                            "scene": "fast_cycle",
                            "num_runs": 1,
                            "reset_env": True,
                            "sim": "isaac",
                        },
                        {
                            "robot_key": "fiveages_w2",
                            "mode": "single",
                            "task_key": "carry_crate",
                            "scene": "default",
                            "num_runs": 1,
                            "reset_env": True,
                            "sim": "motrix",
                        },
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    collapsed = motion_main._recent_robot_history(workspace_dir=tmp_path, registry=registry)
    assert len(collapsed) == 2
    assert collapsed[0]["task_key"] == "stream_transfer"
    assert collapsed[0]["scene"] == "fast_cycle"
    assert "sim" not in collapsed[0]
    assert collapsed[1]["task_key"] == "carry_crate"
    assert "sim" not in collapsed[1]

    # Stream + __all__ and stream in chain are rejected cleanly
    assert not motion_main._motion_last_applies(
        {
            "robot_key": "fiveages_w2",
            "mode": "single",
            "task_key": "stream_transfer",
            "scene": "__all__",
            "num_runs": 1,
            "reset_env": True,
        },
        registry=registry,
    )
    assert not motion_main._motion_last_applies(
        {
            "robot_key": "fiveages_w2",
            "mode": "chain",
            "chain_segments": [{"task_key": "stream_transfer", "scene": "default"}],
            "num_runs": 1,
            "reset_env": True,
        },
        registry=registry,
    )

    # Legacy file without max_jobs/sim remains valid
    assert motion_main._motion_last_applies(
        {
            "robot_key": "fiveages_w2",
            "mode": "single",
            "task_key": "carry_crate",
            "scene": "default",
            "num_runs": 2,
            "reset_env": True,
        },
        registry=registry,
    )


def test_prompt_chain_segments_excludes_stream_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    set_language("zh")
    registry = _make_registry(include_regular=True, include_stream=True)
    robot_entry = registry["fiveages_w2"]

    # With regular + stream tasks, only regular task ("1") and scenes ("1") exist; answer N to more.
    _fake_inputs(monkeypatch, ["1", "1", "n"])
    segs = motion_main._prompt_chain_segments(robot_entry=robot_entry)
    assert segs == [{"task_key": "carry_crate", "scene": "default"}]

    # With only stream tasks, chain mode rejects cleanly
    stream_only = _make_registry(include_regular=False, include_stream=True)["fiveages_w2"]
    with pytest.raises(ValueError, match="流式"):
        motion_main._prompt_chain_segments(robot_entry=stream_only)


def _patch_common_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    registry: dict[str, dict[str, Any]],
    *,
    motrix_running: bool = False,
    isaac_running: bool = False,
    robot_desc_present: bool = False,
    detected_ros_backend: str = "motrix",
) -> dict[str, Any]:
    recorded: dict[str, Any] = {
        "stream_calls": [],
        "regular_calls": [],
        "backend_created": [],
        "managed_launched": [],
    }

    monkeypatch.setattr(motion_main, "load_motion_entries", lambda *_a, **_kw: registry)
    monkeypatch.setattr(motion_main, "_preflight_env_scene", lambda **_kw: tmp_path / "env" / "default.usda")

    from robot_action_composer import hardware_detection, sim_backend

    class _FakeMotrixBackend:
        name = "motrix"

        def __init__(self, socket_path: Path) -> None:
            self.socket_path = socket_path
            recorded["backend_created"].append(("motrix", str(socket_path)))

    class _FakeIsaacBackend:
        name = "isaac"

        def __init__(self) -> None:
            recorded["backend_created"].append(("isaac", None))

        def close(self) -> None:
            pass

    class _FakeManagedMotrix:
        def __init__(self, **kwargs: Any) -> None:
            self.log_path = tmp_path / "motrix.log"
            recorded["managed_launched"].append(("motrix", kwargs))

        def close(self) -> None:
            pass

    class _FakeManagedIsaac:
        def __init__(self, **kwargs: Any) -> None:
            self.log_path = tmp_path / "isaac.log"
            recorded["managed_launched"].append(("isaac", kwargs))

        def close(self, *, force: bool = False) -> None:
            del force

    monkeypatch.setattr(
        sim_backend,
        "probe_motrix_socket",
        (lambda _p: object()) if motrix_running else (lambda _p: None),
    )
    monkeypatch.setattr(
        sim_backend,
        "probe_isaac_sim",
        lambda *, timeout_sec=0.3: isaac_running,
    )
    monkeypatch.setattr(
        motion_main,
        "_probe_robot_description_present",
        lambda *, timeout_sec=0.25: robot_desc_present,
    )
    monkeypatch.setattr(sim_backend, "MotrixSocketBackend", _FakeMotrixBackend)
    monkeypatch.setattr(sim_backend, "IsaacSimBackend", _FakeIsaacBackend)
    monkeypatch.setattr(sim_backend, "ManagedMotrixProcess", _FakeManagedMotrix)
    monkeypatch.setattr(sim_backend, "ManagedIsaacProcess", _FakeManagedIsaac)
    monkeypatch.setattr(
        hardware_detection,
        "detect_sim_backend_from_ros",
        lambda: detected_ros_backend,
    )

    from robot_action_composer.task_runtime import stream as stream_pkg
    from robot_action_composer.task_runtime import runner as runner_pkg

    def _fake_run_stream_task(**kwargs: Any) -> None:
        recorded["stream_calls"].append(kwargs)

    def _fake_run_task_queue(**kwargs: Any) -> None:
        recorded["regular_calls"].append(kwargs)

    monkeypatch.setattr(stream_pkg, "run_stream_task", _fake_run_stream_task)
    monkeypatch.setattr(runner_pkg, "run_task_queue", _fake_run_task_queue)
    return recorded


def test_interactive_stream_task_and_sim_selection_and_history_replay(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    registry = _make_registry(include_regular=True, include_stream=True)
    # 1. No running sim & no --sim: prompts sim backend, does NOT save "sim" in history
    recorded = _patch_common_runtime(monkeypatch, tmp_path, registry, motrix_running=False)
    set_language("zh")

    # Configure flow (single-robot registry auto-selects fiveages_w2 without prompting):
    # 3 -> Streaming task (dedicated stream entry, since stream_transfer exists)
    # "1" -> Select stream_transfer
    # "2" -> Select preset fast_cycle
    # "5" -> Max jobs = 5
    # "" -> Reset env yes (default)
    # "2" -> Sim backend = motrix-headless (options: 1=motrix, 2=motrix-headless, 3=isaac, 4=isaac-headless)
    prompts = _fake_inputs(monkeypatch, ["3", "1", "2", "5", "", "2"])
    motion_main.run_motion_generation(workspace_dir=tmp_path)

    out = capsys.readouterr().out
    assert "选择机器人" not in out
    assert "3. 流式任务" in out
    assert "选择流式任务" in out
    assert "__all__" not in out
    assert "选择流式预设" in out
    assert "无限循环 · 满2清盘" in out
    assert "选择仿真后端" in out
    assert "自动检测" not in out
    assert "Auto-detect" not in out
    assert any("最大任务数" in p for p in prompts)
    assert not any("运行几次" in p for p in prompts)

    assert len(recorded["stream_calls"]) == 1
    assert recorded["stream_calls"][0]["scene"] == "fast_cycle"
    assert recorded["stream_calls"][0]["max_jobs_override"] == 5
    assert recorded["stream_calls"][0]["reset_env"] is True
    assert recorded["managed_launched"][-1][0] == "motrix"
    assert recorded["managed_launched"][-1][1]["headless"] is True
    assert recorded["backend_created"][-1][0] == "motrix"

    raw_last = json.loads((tmp_path / ".motion_last.json").read_text(encoding="utf-8"))
    saved = raw_last["history_by_robot"]["fiveages_w2"][0]
    assert saved["task_key"] == "stream_transfer"
    assert saved["scene"] == "fast_cycle"
    assert saved["max_jobs"] == 5
    assert "sim" not in saved

    # 2. Replay recent selection with no running sim & no --sim: restores max_jobs=5 and prompts sim again
    recorded["stream_calls"].clear()
    recorded["managed_launched"].clear()
    replay_prompts = _fake_inputs(monkeypatch, ["", "1"])
    motion_main.run_motion_generation(workspace_dir=tmp_path)
    assert len(replay_prompts) == 2
    assert recorded["stream_calls"][0]["scene"] == "fast_cycle"
    assert recorded["stream_calls"][0]["max_jobs_override"] == 5
    assert recorded["managed_launched"][-1][0] == "motrix"
    assert recorded["managed_launched"][-1][1]["headless"] is False

    # 3. CLI flags --max-jobs and --sim skip sim prompt and update history without storing "sim"
    recorded["stream_calls"].clear()
    cli_prompts = _fake_inputs(monkeypatch, ["1"])
    motion_main.run_motion_generation(workspace_dir=tmp_path, sim="motrix", max_jobs=0)
    assert len(cli_prompts) == 1
    assert recorded["stream_calls"][0]["max_jobs_override"] == 0
    raw_last2 = json.loads((tmp_path / ".motion_last.json").read_text(encoding="utf-8"))
    assert "sim" not in raw_last2["history_by_robot"]["fiveages_w2"][0]
    assert raw_last2["history_by_robot"]["fiveages_w2"][0]["max_jobs"] == 0


def test_running_simulator_skips_sim_prompt_and_history_dedupes_across_backends(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    registry = _make_registry(include_regular=True, include_stream=True)
    set_language("zh")

    # Case A: Running Isaac Sim detected -> interactive config & replay both skip sim prompt (sim="auto")
    recorded = _patch_common_runtime(
        monkeypatch,
        tmp_path,
        registry,
        motrix_running=False,
        isaac_running=True,
        detected_ros_backend="isaac",
    )
    prompts_new = _fake_inputs(monkeypatch, ["1", "1", "1", "", ""])
    motion_main.run_motion_generation(workspace_dir=tmp_path)
    out = capsys.readouterr().out
    assert "选择仿真后端" not in out
    assert "选择机器人" not in out
    assert len(prompts_new) == 5
    assert recorded["backend_created"][-1][0] == "isaac"
    assert recorded["managed_launched"] == []

    # Replay recent entry with running Motrix detected -> also skips sim prompt and uses Motrix
    recorded_motrix = _patch_common_runtime(
        monkeypatch,
        tmp_path,
        registry,
        motrix_running=True,
        isaac_running=False,
        detected_ros_backend="motrix",
    )
    prompts_replay = _fake_inputs(monkeypatch, [""])
    motion_main.run_motion_generation(workspace_dir=tmp_path)
    out2 = capsys.readouterr().out
    assert "选择仿真后端" not in out2
    assert len(prompts_replay) == 1
    assert recorded_motrix["backend_created"][-1][0] == "motrix"

    # Running ROS /robot_description publisher without Motrix socket or Isaac sim_control -> also skips prompt
    recorded_desc = _patch_common_runtime(
        monkeypatch,
        tmp_path,
        registry,
        motrix_running=False,
        isaac_running=False,
        robot_desc_present=True,
        detected_ros_backend="isaac",
    )
    prompts_desc = _fake_inputs(monkeypatch, [""])
    motion_main.run_motion_generation(workspace_dir=tmp_path)
    out3 = capsys.readouterr().out
    assert "选择仿真后端" not in out3
    assert len(prompts_desc) == 1
    assert recorded_desc["backend_created"][-1][0] == "isaac"

    # Case B: Re-running identical task via --sim motrix then --sim isaac keeps only 1 history entry
    _patch_common_runtime(monkeypatch, tmp_path, registry, motrix_running=False, isaac_running=False)
    motion_main.run_motion_generation(
        workspace_dir=tmp_path,
        robot_key="fiveages_w2",
        task_key="carry_crate",
        scene="default",
        sim="motrix-headless",
    )
    motion_main.run_motion_generation(
        workspace_dir=tmp_path,
        robot_key="fiveages_w2",
        task_key="carry_crate",
        scene="default",
        sim="isaac-headless",
    )
    hist = motion_main._recent_robot_history(workspace_dir=tmp_path, registry=registry)
    carry_entries = [e for e in hist if e.get("task_key") == "carry_crate"]
    assert len(carry_entries) == 1
    assert "sim" not in carry_entries[0]


def test_interactive_regular_task_preserves_all_scenes_and_num_runs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    registry = _make_registry(include_regular=True, include_stream=True)
    recorded = _patch_common_runtime(monkeypatch, tmp_path, registry)
    set_language("zh")

    # 1 -> Single task (single-robot registry auto-selects fiveages_w2)
    # "1" -> carry_crate (only atomic task)
    # "1" -> default scene
    # "2" -> 2 runs (auto sets reset_env=True without asking reset prompt)
    # "1" -> sim backend = motrix
    prompts = _fake_inputs(monkeypatch, ["1", "1", "1", "2", "1"])
    motion_main.run_motion_generation(workspace_dir=tmp_path)

    out = capsys.readouterr().out
    assert "__all__" in out
    assert any("运行几次" in p for p in prompts)
    assert len(recorded["regular_calls"]) == 2


def test_stream_guards_reject_all_scenes_and_real_replay(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    registry = _make_registry(include_regular=False, include_stream=True)
    _patch_common_runtime(monkeypatch, tmp_path, registry)

    with pytest.raises(ValueError, match="__all__"):
        motion_main.run_motion_generation(
            workspace_dir=tmp_path,
            robot_key="fiveages_w2",
            task_key="stream_transfer",
            scene="__all__",
            sim="motrix-headless",
        )

    from robot_action_composer import hardware_detection

    monkeypatch.setattr(hardware_detection, "detect_sim_backend_from_ros", lambda: "real")
    with pytest.raises(ValueError, match="streaming"):
        motion_main.run_motion_generation(
            workspace_dir=tmp_path,
            robot_key="fiveages_w2",
            task_key="stream_transfer",
            scene="default",
            sim="auto",
        )


def test_interactive_isaac_physx_and_newton_selection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    registry = _make_registry(include_regular=True, include_stream=False)
    set_language("zh")

    # _LAUNCHABLE_SIM_MODES:
    # 1=motrix, 2=motrix-headless, 3=isaac (PhysX), 4=isaac-headless (PhysX),
    # 5=isaac-newton (Newton), 6=isaac-newton-headless (Newton)
    expected_cases = [
        ("3", False, "physx"),
        ("4", True, "physx"),
        ("5", False, "newton"),
        ("6", True, "newton"),
    ]
    for idx, (choice_num, exp_headless, exp_physics) in enumerate(expected_cases):
        recorded = _patch_common_runtime(
            monkeypatch,
            tmp_path,
            registry,
            motrix_running=False,
            isaac_running=False,
        )
        if idx == 0:
            # First run: 1=Single task (robot auto-selected), "1"=carry_crate, "1"=default scene, "1"=1 run, ""=reset yes
            _fake_inputs(monkeypatch, ["1", "1", "1", "1", "", choice_num])
        else:
            # Subsequent runs: replay recent selection (Enter), then pick sim backend index
            _fake_inputs(monkeypatch, ["", choice_num])

        motion_main.run_motion_generation(workspace_dir=tmp_path)
        out = capsys.readouterr().out
        assert "PhysX" in out
        assert "Newton" in out
        assert len(recorded["managed_launched"]) == 1
        kind, kwargs = recorded["managed_launched"][0]
        assert kind == "isaac"
        assert kwargs["headless"] is exp_headless
        assert kwargs["physics"] == exp_physics
        assert recorded["backend_created"][-1][0] == "isaac"

    raw_last = json.loads((tmp_path / ".motion_last.json").read_text(encoding="utf-8"))
    saved = raw_last["history_by_robot"]["fiveages_w2"][0]
    assert "sim" not in saved


def test_cli_sim_isaac_newton_and_physics_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    registry = _make_registry(include_regular=True, include_stream=False)
    recorded = _patch_common_runtime(
        monkeypatch,
        tmp_path,
        registry,
        motrix_running=False,
        isaac_running=False,
    )

    motion_main.run_motion_generation(
        workspace_dir=tmp_path,
        robot_key="fiveages_w2",
        task_key="carry_crate",
        scene="default",
        sim="isaac-newton-headless",
    )
    assert recorded["managed_launched"][-1] == (
        "isaac",
        {
            "usd_path": tmp_path / "env" / "default.usda",
            "headless": True,
            "physics": "newton",
            "no_atm": True,
            "keep_alive": False,
        },
    )

    # Explicit --isaac-physics overrides the mode default
    recorded["managed_launched"].clear()
    motion_main.run_motion_generation(
        workspace_dir=tmp_path,
        robot_key="fiveages_w2",
        task_key="carry_crate",
        scene="default",
        sim="isaac-headless",
        isaac_physics="newton",
    )
    assert recorded["managed_launched"][-1][1]["physics"] == "newton"


def _make_multi_robot_scene_registry(tmp_path: Path) -> dict[str, dict[str, Any]]:
    tasks = {
        "carry_crate": _make_regular_task_entry(),
        "stream_transfer": _make_stream_task_entry(),
    }
    task_groups = {"": ["carry_crate", "stream_transfer"]}
    return {
        "fiveages_w2": {
            "label": "FiveAges W2",
            "robot_dir_relpath": "FiveAges_W2",
            "scene_project": str(tmp_path),
            "robot_cfg": {"robot": {"name": "fiveages_w2"}},
            "tasks": tasks,
            "task_groups": task_groups,
            "task_group_dirs": {},
        },
        "agibot_g2": {
            "label": "Agibot G2",
            "robot_dir_relpath": "Agibot_G2",
            "scene_project": str(tmp_path),
            "robot_cfg": {"robot": {"name": "agibot_g2"}},
            "tasks": tasks,
            "task_groups": task_groups,
            "task_group_dirs": {},
        },
    }


def test_multi_robot_scene_project_selects_robot_first_and_shows_per_robot_history(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    registry = _make_multi_robot_scene_registry(tmp_path)
    recorded = _patch_common_runtime(monkeypatch, tmp_path, registry, motrix_running=True)
    set_language("zh")

    # Save 4 distinct runs for fiveages_w2 -> keeps 3 most recent; then 2 runs for agibot_g2 -> last_robot_key="agibot_g2"
    for sc, mj in [("default", 1), ("fast_cycle", 2), ("finite_layer", 3), ("default", 4)]:
        motion_main._save_motion_last(
            workspace_dir=tmp_path,
            robot_key="fiveages_w2",
            task_key="stream_transfer",
            scene=sc,
            num_runs=1,
            reset_env=True,
            mode="single",
            max_jobs=mj,
        )
    for mj in (10, 11):
        motion_main._save_motion_last(
            workspace_dir=tmp_path,
            robot_key="agibot_g2",
            task_key="stream_transfer",
            scene="fast_cycle",
            num_runs=1,
            reset_env=True,
            mode="single",
            max_jobs=mj,
        )

    assert len(motion_main._recent_robot_history(workspace_dir=tmp_path, registry=registry, robot_key="fiveages_w2")) == 3
    assert [
        e["max_jobs"]
        for e in motion_main._recent_robot_history(workspace_dir=tmp_path, registry=registry, robot_key="fiveages_w2")
    ] == [4, 3, 2]
    assert [
        e["max_jobs"]
        for e in motion_main._recent_robot_history(workspace_dir=tmp_path, registry=registry, robot_key="agibot_g2")
    ] == [11, 10]

    # 1. Interactive start in multi-robot scene project prompts robot FIRST (default = agibot_g2);
    #    pick fiveages_w2 ("2"), see only fiveages_w2's 3 entries, replay entry "2" (finite_layer, max_jobs=3).
    prompts1 = _fake_inputs(monkeypatch, ["2", "2"])
    motion_main.run_motion_generation(workspace_dir=tmp_path)
    out1 = capsys.readouterr().out
    assert "选择机器人" in out1
    assert "如何运行？（机器人: fiveages_w2）" in out1
    assert "0. « 返回上一级" in out1
    # Verify displayed recent history belongs solely to fiveages_w2 (not agibot_g2's max_jobs=11/10)
    assert "最大任务数: 11" not in out1
    assert "最大任务数: 4" in out1
    assert "最大任务数: 3" in out1
    assert "最大任务数: 2" in out1
    assert len(prompts1) == 2
    assert recorded["stream_calls"][-1]["robot_key"] == "fiveages_w2"
    assert recorded["stream_calls"][-1]["scene"] == "finite_layer"
    assert recorded["stream_calls"][-1]["max_jobs_override"] == 3

    # 2. Switch robot with "0" from history menu, pick agibot_g2 ("1"), choose "3" (New - single task):
    #    should NOT prompt for robot a second time before asking task.
    recorded["stream_calls"].clear()
    recorded["regular_calls"].clear()
    # Prompts:
    # - pick robot: "2" (fiveages_w2)
    # - how_to_run: "0" (back to robot picker)
    # - pick robot: "1" (agibot_g2)
    # - how_to_run (agibot_g2 has 2 history items -> 1..2 recent, 3=New single): "3"
    # - select task: "1" (carry_crate — only atomic task)
    # - select scene: "1" (default)
    # - num runs: "1"
    # - reset env: "" (yes)
    prompts2 = _fake_inputs(monkeypatch, ["2", "0", "1", "3", "1", "1", "1", ""])
    motion_main.run_motion_generation(workspace_dir=tmp_path)
    out2 = capsys.readouterr().out
    assert out2.count("选择机器人") == 2  # initial + after "0" back; NOT repeated after choosing "New - single task"
    assert "如何运行？（机器人: agibot_g2）" in out2
    assert "最大任务数: 11" in out2
    assert len(prompts2) == 8
    assert len(recorded["regular_calls"]) == 1
    assert recorded["regular_calls"][0]["robot_cfg"] == registry["agibot_g2"]["robot_cfg"]


def test_cli_robot_only_preselects_robot_and_filters_history(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    registry = _make_multi_robot_scene_registry(tmp_path)
    recorded = _patch_common_runtime(monkeypatch, tmp_path, registry, motrix_running=True)
    set_language("zh")

    motion_main._save_motion_last(
        workspace_dir=tmp_path,
        robot_key="fiveages_w2",
        task_key="stream_transfer",
        scene="finite_layer",
        num_runs=1,
        reset_env=True,
        mode="single",
        max_jobs=6,
    )
    motion_main._save_motion_last(
        workspace_dir=tmp_path,
        robot_key="agibot_g2",
        task_key="stream_transfer",
        scene="default",
        num_runs=1,
        reset_env=True,
        mode="single",
        max_jobs=9,
    )

    # Even though last_robot_key == "agibot_g2", passing robot_key="fiveages_w2" skips robot picker
    # and displays fiveages_w2's history directly.
    prompts = _fake_inputs(monkeypatch, [""])
    motion_main.run_motion_generation(workspace_dir=tmp_path, robot_key="fiveages_w2")
    out = capsys.readouterr().out
    assert "选择机器人" not in out
    assert "如何运行？（机器人: fiveages_w2）" in out
    assert "最大任务数: 6" in out
    assert "最大任务数: 9" not in out
    assert len(prompts) == 1
    assert recorded["stream_calls"][-1]["robot_key"] == "fiveages_w2"
    assert recorded["stream_calls"][-1]["max_jobs_override"] == 6

    with pytest.raises(ValueError, match="Unknown robot key"):
        motion_main.run_motion_generation(workspace_dir=tmp_path, robot_key="nonexistent_robot")


def _patch_connected_chain_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    registry: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    recorded = _patch_common_runtime(monkeypatch, tmp_path, registry, motrix_running=True)
    recorded["chain_segment_calls"] = []
    recorded["runtime_build_calls"] = []

    from robot_action_composer import ros_interface_utils, isaac_sim
    from robot_action_composer.task_runtime import runner as runner_pkg

    class _FakeInterface:
        def connect(self) -> None:
            pass

        def disconnect(self) -> None:
            pass

    class _FakeSimTime:
        def shutdown(self) -> None:
            pass

    monkeypatch.setattr(
        ros_interface_utils,
        "build_ros2_interface_from_robot_cfg",
        lambda _cfg: _FakeInterface(),
    )
    monkeypatch.setattr(isaac_sim, "SimTimeHelper", _FakeSimTime)
    monkeypatch.setattr(motion_main, "_merged_queue_allowed_keys", lambda: frozenset())
    monkeypatch.setattr(
        motion_main,
        "_build_runtime_for_scene",
        lambda *, task_entry, scene, allowed: (
            recorded["runtime_build_calls"].append((task_entry.get("task_key"), scene))
            or ({"scene": scene}, list(task_entry.get("task_queue") or []))
        ),
    )

    from robot_action_composer.task_runtime.config import merged as merged_pkg

    monkeypatch.setattr(merged_pkg, "format_merged_queue_summary", lambda scene, _rt: f"[summary {scene}]")

    def _fake_run_chain_seg(**kwargs: Any) -> None:
        recorded["chain_segment_calls"].append(kwargs)

    monkeypatch.setattr(runner_pkg, "run_task_queue_on_connected_interface", _fake_run_chain_seg)
    return recorded


def _make_chain_test_registry(tmp_path: Path) -> dict[str, dict[str, Any]]:
    cfg_dir = tmp_path / "task_configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    return {
        "fiveages_w2": {
            "robot_cfg": {"robot": {"name": "fiveages_w2"}},
            "robot_dir": str(tmp_path),
            "scene_project": str(tmp_path),
            "tasks": {
                "task_a": {
                    "task_key": "task_a",
                    "label": "Task A",
                    "env_scene": "env/default.usda",
                    "default_scene": "s1",
                    "runtime_defaults": {},
                    "skill_defaults": {},
                    "scene_presets": {"s1": {}, "s2": {}},
                    "task_queue": [{"skill": "dual_arm.carry"}],
                    "_config_dir": str(cfg_dir),
                },
                "task_b": {
                    "task_key": "task_b",
                    "label": "Task B",
                    "env_scene": "env/default.usda",
                    "default_scene": "b1",
                    "runtime_defaults": {},
                    "skill_defaults": {},
                    "scene_presets": {"b1": {}},
                    "task_queue": [{"skill": "nav.navigate_to_object"}],
                    "_config_dir": str(cfg_dir),
                },
                "stream_transfer": _make_stream_task_entry(),
            },
            "task_groups": {"": ["stream_transfer", "task_a", "task_b"]},
            "task_group_dirs": {"": str(cfg_dir)},
        }
    }


def test_interactive_chain_save_before_run_writes_yaml_and_executes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    set_language("zh")
    registry = _make_chain_test_registry(tmp_path)
    recorded = _patch_connected_chain_runtime(monkeypatch, tmp_path, registry)

    # Flow (no history, motrix already running, single robot auto-selected,
    # no existing declarative chain -> option "2" skips submenu straight to _prompt_chain_segments):
    # - config mode: "2" (Multi-segment chain)
    # - segment 1: task "1" (task_a), scene "1" (s1), add another? "y"
    # - segment 2: task "2" (task_b), scene "1" (b1), add another? "n"
    # - save before run?: "1" (是 / yes)
    # - task_key: "poc_combo"
    # - label: "" (default)
    # - num runs: "1"
    # - reset first segment?: "" (yes)
    _fake_inputs(monkeypatch, ["2", "1", "1", "y", "2", "1", "n", "1", "poc_combo", "", "1", ""])
    motion_main.run_motion_generation(workspace_dir=tmp_path)
    out = capsys.readouterr().out

    saved_path = tmp_path / "task_configs" / "poc_combo.yaml"
    assert saved_path.is_file()
    import yaml

    saved_yaml = yaml.safe_load(saved_path.read_text(encoding="utf-8"))
    assert saved_yaml["task_key"] == "poc_combo"
    assert saved_yaml["env_scene"] == "env/default.usda"
    assert saved_yaml["chain"]["steps"] == [
        {"task_key": "task_a", "scene": "s1"},
        {"task_key": "task_b", "scene": "b1"},
    ]
    assert "poc_combo" in out
    assert [(c["task_key"], c["scene"], c["reset_env"]) for c in recorded["chain_segment_calls"]] == [
        ("task_a", "s1", True),
        ("task_b", "b1", False),
    ]

    raw_last = json.loads((tmp_path / ".motion_last.json").read_text(encoding="utf-8"))
    latest = raw_last["history_by_robot"]["fiveages_w2"][0]
    assert latest["mode"] == "single"
    assert latest["task_key"] == "poc_combo"
    assert latest["scene"] == "default"


def test_interactive_chain_decline_save_runs_without_creating_yaml(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    set_language("zh")
    registry = _make_chain_test_registry(tmp_path)
    recorded = _patch_connected_chain_runtime(monkeypatch, tmp_path, registry)

    # - config mode: "2" (single robot auto-selected, no declarative chain -> straight to _prompt_chain_segments)
    # - segment 1: task_a ("1"), s2 ("2"), more "n"
    # - save before run?: "" (default = No)
    # - num runs: "1"
    # - reset first segment?: "" (Yes)
    _fake_inputs(monkeypatch, ["2", "1", "2", "n", "", "1", ""])
    motion_main.run_motion_generation(workspace_dir=tmp_path)

    assert list((tmp_path / "task_configs").glob("*.yaml")) == []
    assert [(c["task_key"], c["scene"], c["reset_env"]) for c in recorded["chain_segment_calls"]] == [
        ("task_a", "s2", True),
    ]
    raw_last = json.loads((tmp_path / ".motion_last.json").read_text(encoding="utf-8"))
    latest = raw_last["history_by_robot"]["fiveages_w2"][0]
    assert latest["mode"] == "chain"


def test_cli_declarative_chain_task_executes_segments_and_excludes_from_prompt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    set_language("zh")
    registry = _make_chain_test_registry(tmp_path)
    registry["fiveages_w2"]["tasks"]["demo_chain"] = {
        "task_key": "demo_chain",
        "label": "Demo Chain",
        "env_scene": "env/default.usda",
        "default_scene": "full",
        "chain": {
            "steps": [
                {"task_key": "task_a", "scenes": "__all__"},
                {"task_key": "task_b", "scene": "b1"},
            ]
        },
        "scene_presets": {"full": {}},
    }
    registry["fiveages_w2"]["task_groups"][""].append("demo_chain")

    recorded = _patch_connected_chain_runtime(monkeypatch, tmp_path, registry)
    motion_main.run_motion_generation(
        workspace_dir=tmp_path,
        robot_key="fiveages_w2",
        task_key="demo_chain",
        scene="full",
        sim="motrix",
    )

    assert [
        (c["task_key"], c["scene"], c["reset_env"], c["consecutive_same_task_in_chain"])
        for c in recorded["chain_segment_calls"]
    ] == [
        ("task_a", "s1", True, False),
        ("task_a", "s2", False, True),
        ("task_b", "b1", False, False),
    ]

    # __all__ on declarative chain is rejected
    with pytest.raises(ValueError, match="does not support scene '__all__'"):
        motion_main.run_motion_generation(
            workspace_dir=tmp_path,
            robot_key="fiveages_w2",
            task_key="demo_chain",
            scene="__all__",
            sim="motrix",
        )

    # _prompt_chain_segments excludes declarative chain & stream tasks (only task_a=1, task_b=2 remain)
    _fake_inputs(monkeypatch, ["2", "1", "n"])
    picked = motion_main._prompt_chain_segments(robot_entry=registry["fiveages_w2"])
    assert picked == [{"task_key": "task_b", "scene": "b1"}]


def test_declarative_chain_ros2_stack_ensure_sees_nav_in_later_segment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    set_language("zh")
    registry = _make_chain_test_registry(tmp_path)
    registry["fiveages_w2"]["tasks"]["demo_chain"] = {
        "task_key": "demo_chain",
        "label": "Demo Chain",
        "env_scene": "env/default.usda",
        "default_scene": "full",
        "chain": {
            "steps": [
                {"task_key": "task_a", "scene": "s1"},
                {"task_key": "task_b", "scene": "b1"},
            ]
        },
        "scene_presets": {"full": {}},
    }
    recorded = _patch_connected_chain_runtime(monkeypatch, tmp_path, registry)
    # Trigger _maybe_ensure_ros2_stack via auto mode with no motrix socket and isaac ROS backend
    from robot_action_composer import sim_backend, hardware_detection
    from robot_action_composer.ros2_stack import ensure as ensure_mod

    monkeypatch.setattr(sim_backend, "probe_motrix_socket", lambda _p: None)
    monkeypatch.setattr(hardware_detection, "detect_sim_backend_from_ros", lambda: "isaac")
    captured_ensure: list[dict[str, Any]] = []
    monkeypatch.setattr(ensure_mod, "ensure_ros2_stack_for_motion", lambda **kw: captured_ensure.append(kw))
    monkeypatch.setattr(motion_main, "_load_ensure_ros2_stack_pref", lambda _w: True)

    motion_main.run_motion_generation(
        workspace_dir=tmp_path,
        robot_key="fiveages_w2",
        task_key="demo_chain",
        sim="auto",
        ensure_ros2_stack=True,
    )
    assert len(captured_ensure) == 1
    assert captured_ensure[0]["task_key"] == "task_a"
    from robot_action_composer.ros2_stack.config import task_queue_needs_navigation

    assert task_queue_needs_navigation(captured_ensure[0]["task_cfg"]["task_queue"]) is True
    assert len(recorded["chain_segment_calls"]) == 2


def test_interactive_task_selection_separates_orchestrated_from_atomic_tasks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    set_language("zh")
    registry = _make_chain_test_registry(tmp_path)
    registry["fiveages_w2"]["tasks"]["demo_chain"] = {
        "task_key": "demo_chain",
        "label": "组合流程",
        "env_scene": "env/default.usda",
        "default_scene": "full",
        "chain": {"steps": [{"task_key": "task_a", "scene": "s1"}]},
        "scene_presets": {"full": {}},
    }
    registry["fiveages_w2"]["task_groups"][""].append("demo_chain")

    recorded = _patch_connected_chain_runtime(monkeypatch, tmp_path, registry)

    # 1. Choosing "1. 单任务" lists ONLY atomic tasks (task_a, task_b), no chain/stream.
    #    Main menu separates "2. 多段链式任务" and "3. 流式任务".
    #    Single robot fiveages_w2 is auto-selected without a robot picker prompt.
    _fake_inputs(monkeypatch, ["1", "1", "1", "1", ""])
    motion_main.run_motion_generation(workspace_dir=tmp_path)
    out_atomic = capsys.readouterr().out
    assert "选择机器人" not in out_atomic
    assert "2. 多段链式任务" in out_atomic
    assert "3. 流式任务" in out_atomic
    assert "Task A [task_a]" in out_atomic
    assert "Task B [task_b]" in out_atomic
    assert "demo_chain" not in out_atomic
    assert "stream_transfer" not in out_atomic
    assert len(recorded["regular_calls"]) == 1

    # 2. Choosing "新建 — 多段链式任务" (entry #3 after 1 recent item) shows
    #    ONLY existing chain tasks (demo_chain, NOT stream_transfer) and custom chain,
    #    with blank lines separating sections and the prompt.
    recorded["regular_calls"].clear()
    recorded["chain_segment_calls"].clear()
    # Prompts (fiveages_w2 auto-selected):
    # - history menu: "3" -> 新建 — 多段链式任务 (1=recent, 2=new single, 3=new chain, 4=new stream)
    # - chain menu: "1" -> demo_chain
    # - chain preset: "1" -> full
    # - num runs: "1"
    # - reset env: "" (yes)
    _fake_inputs(monkeypatch, ["3", "1", "1", "1", ""])
    motion_main.run_motion_generation(workspace_dir=tmp_path)
    out_chain = capsys.readouterr().out

    existing_hdr = "── 已有链式方案 ──"
    custom_hdr = "── 自定义组装 ──"
    assert f"\n选择已有链式方案，或重新定义一套多段链式\n\n  {existing_hdr}\n" in out_chain
    assert f"\n\n  {custom_hdr}\n" in out_chain
    assert out_chain.index(existing_hdr) < out_chain.index("demo_chain") < out_chain.index(custom_hdr)
    assert "  1. 组合流程 [demo_chain]" in out_chain
    assert "  2. 重新定义一套多段链式（逐步拼接单段任务）\n\n" in out_chain
    assert "stream_transfer" not in out_chain.split("── 已有链式方案 ──", 1)[1]
    assert "[__custom_chain__]" not in out_chain
    assert [(c["task_key"], c["scene"]) for c in recorded["chain_segment_calls"]] == [("task_a", "s1")]

    # 3. Choosing "新建 — 流式任务" (entry #5 after 2 recent items: demo_chain, task_a) shows
    #    ONLY stream_transfer under "选择流式任务" (no demo_chain, no custom chain, no task_a/task_b).
    recorded["stream_calls"].clear()
    # Prompts:
    # - history menu: "5" -> 新建 — 流式任务 (1..2=recent, 3=new single, 4=new chain, 5=new stream)
    # - stream menu: "1" -> stream_transfer
    # - stream preset: "1" -> default
    # - max jobs: "" -> preset default
    # - reset env: "" -> yes
    _fake_inputs(monkeypatch, ["5", "1", "1", "", ""])
    motion_main.run_motion_generation(workspace_dir=tmp_path)
    out_stream = capsys.readouterr().out
    assert "选择流式任务" in out_stream
    stream_section = out_stream.split("选择流式任务", 1)[1]
    assert "stream_transfer" in stream_section
    assert "demo_chain" not in stream_section
    assert "Task A" not in stream_section
    assert "重新定义一套多段链式" not in stream_section
    assert len(recorded["stream_calls"]) == 1


def test_interactive_chain_skips_submenu_when_no_chain_tasks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    set_language("zh")
    registry = _make_chain_test_registry(tmp_path)
    registry["fiveages_w2"]["tasks"].pop("stream_transfer", None)
    registry["fiveages_w2"]["task_groups"][""] = ["task_a", "task_b"]
    recorded = _patch_connected_chain_runtime(monkeypatch, tmp_path, registry)

    # Without stream tasks, "流式任务" is omitted from menu;
    # without existing chain tasks, option "2" skips submenu and goes straight to _prompt_chain_segments.
    _fake_inputs(monkeypatch, ["2", "1", "2", "n", "", "1", ""])
    motion_main.run_motion_generation(workspace_dir=tmp_path)
    out = capsys.readouterr().out
    assert "流式任务" not in out
    assert "选择已有链式方案" not in out
    assert [(c["task_key"], c["scene"], c["reset_env"]) for c in recorded["chain_segment_calls"]] == [
        ("task_a", "s2", True),
    ]


def test_select_task_with_optional_group_sections_behavior(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from robot_action_composer.cli.interactive import select_task_with_optional_group

    set_language("zh")

    # 1. Single category (atomic-only) -> no section headers printed
    _fake_inputs(monkeypatch, ["2"])
    picked = select_task_with_optional_group(
        title_group="选择任务文件夹",
        title_task="选择任务",
        tasks={
            "t1": {"label": "任务1", "section": "单段原子任务"},
            "t2": {"label": "任务2", "section": "单段原子任务"},
        },
        task_groups={"": ["t1", "t2"]},
        default_task_key="t1",
    )
    assert picked == "t2"
    out_single = capsys.readouterr().out
    assert "──" not in out_single

    # 2. Multi-group with mixed orchestrated + atomic in folder "siemens"
    _fake_inputs(monkeypatch, ["2", "1"])
    picked_multi = select_task_with_optional_group(
        title_group="选择任务文件夹",
        title_task="选择任务",
        tasks={
            "combo": {"label": "组合流程 [链式方案]", "section": "高层编排任务（链式 / 流式）"},
            "a": {"label": "原子A", "section": "单段原子任务"},
            "b": {"label": "原子B", "section": "单段原子任务"},
        },
        task_groups={"other": ["b"], "siemens": ["a", "combo"]},
        default_task_key="a",
    )
    assert picked_multi == "combo"
    out_multi = capsys.readouterr().out
    assert "── 高层编排任务（链式 / 流式） ──" in out_multi
    assert "── 单段原子任务 ──" in out_multi
    assert out_multi.index("combo") < out_multi.index("a")


def test_single_robot_auto_selection_in_interactive_and_cli_modes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from robot_action_composer.cli.interactive import select_robot_from_registry

    set_language("zh")
    registry = _make_registry(include_regular=True, include_stream=False)

    # 1. select_robot_from_registry returns sole robot without calling input() or printing menu.
    def _fail_input(_prompt: str = "") -> str:
        raise AssertionError("input() should not be called when only one robot exists")

    monkeypatch.setattr("builtins.input", _fail_input)
    assert (
        select_robot_from_registry(
            title="选择机器人",
            registry=registry,
            default_key="nonexistent",
        )
        == "fiveages_w2"
    )
    assert capsys.readouterr().out == ""

    # 2. Interactive run_motion_generation auto-selects sole robot and displays it in menu header.
    recorded = _patch_common_runtime(monkeypatch, tmp_path, registry, motrix_running=True)
    _fake_inputs(monkeypatch, ["1", "1", "1", "1", ""])
    motion_main.run_motion_generation(workspace_dir=tmp_path)
    out = capsys.readouterr().out
    assert "选择机器人" not in out
    assert "配置运动生成（机器人: fiveages_w2）：" in out
    assert len(recorded["regular_calls"]) == 1

    # 3. Non-interactive CLI run with --task-key omitted --robot auto-selects sole robot.
    recorded["regular_calls"].clear()
    motion_main.run_motion_generation(
        workspace_dir=tmp_path,
        task_key="carry_crate",
        scene="default",
        sim="motrix",
    )
    assert len(recorded["regular_calls"]) == 1
    assert recorded["regular_calls"][0]["robot_cfg"] == registry["fiveages_w2"]["robot_cfg"]


def test_scene_project_robot_picker_is_flat_without_vendor_groups(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from robot_action_composer.cli.interactive import select_robot_from_registry

    set_language("zh")
    monkeypatch.setattr("builtins.input", lambda _prompt="": "")

    scene_registry = {
        "fiveages_w2": {
            "label": "FiveAges W2",
            "robot_dir_relpath": "FiveAges_W2",
            "scene_project": str(tmp_path),
        },
        "galbot_s1": {
            "label": "Galbot S1",
            "robot_dir_relpath": "Galbot/Galbot_S1",
            "scene_project": str(tmp_path),
        },
    }
    chosen = select_robot_from_registry(
        title="选择机器人",
        registry=scene_registry,
        default_key="fiveages_w2",
        show_label=True,
    )
    assert chosen == "fiveages_w2"
    scene_out = capsys.readouterr().out
    assert "[根目录]" not in scene_out
    assert "[Galbot]" not in scene_out
    assert "1. FiveAges W2 [fiveages_w2]（默认）" in scene_out
    assert "2. Galbot S1 [galbot_s1]" in scene_out

    legacy_registry = {
        k: {key: val for key, val in v.items() if key != "scene_project"}
        for k, v in scene_registry.items()
    }
    select_robot_from_registry(
        title="选择机器人",
        registry=legacy_registry,
        default_key="fiveages_w2",
        show_label=True,
    )
    legacy_out = capsys.readouterr().out
    assert "[根目录]" in legacy_out
    assert "[Galbot]" in legacy_out





