"""Unit tests for the interactive ``fasim-launch`` CLI."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
from typing import Any

import pytest

from robot_action_composer.cli import sim_launch_main
from robot_action_composer.cli.i18n import set_language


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


def test_split_passthrough() -> None:
    assert sim_launch_main._split_passthrough(["--sim", "motrix"]) == (["--sim", "motrix"], [])
    assert sim_launch_main._split_passthrough(
        ["--sim", "motrix", "--", "--render-quality", "performance", "--no-pip"]
    ) == (
        ["--sim", "motrix"],
        ["--render-quality", "performance", "--no-pip"],
    )
    assert sim_launch_main._split_passthrough(["--", "--show-ui", "--", "x"]) == (
        [],
        ["--show-ui", "--", "x"],
    )


def test_build_sim_launch_command_motrix_and_isaac(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    usd = tmp_path / "env" / "demo.usda"
    usd.parent.mkdir(parents=True)
    usd.write_text("#usda 1.0\n", encoding="utf-8")
    sock = tmp_path / "scene.sock"

    monkeypatch.setattr(sim_launch_main, "find_fasim_motrix_bin", lambda: Path("/opt/bin/fasim-motrix"))
    monkeypatch.setattr(sim_launch_main, "find_fasim_isaac_full_runner", lambda: Path("/opt/FaSim-Isaac/run.sh"))
    monkeypatch.delenv("FASIM_ISAAC_ASSET_REGION", raising=False)

    cmd_motrix = sim_launch_main.build_sim_launch_command(
        usd_path=usd,
        sim="motrix",
        socket_path=sock,
        ros2_control=True,
        robot_key="fiveages_w2",
        extra_args=["--render-quality", "performance"],
    )
    assert cmd_motrix == [
        "/opt/bin/fasim-motrix",
        "run",
        "--usd",
        str(usd.resolve()),
        "--ros2-control",
        "--scene-socket",
        str(sock),
        "--robot",
        "fiveages_w2",
        "--render-quality",
        "performance",
    ]

    cmd_motrix_no_ros = sim_launch_main.build_sim_launch_command(
        usd_path=usd,
        sim="motrix-headless",
        socket_path=sock,
        ros2_control=False,
        extra_args=["--no-pip"],
    )
    assert cmd_motrix_no_ros == [
        "/opt/bin/fasim-motrix",
        "run",
        "--usd",
        str(usd.resolve()),
        "--headless",
        "--no-pip",
    ]

    # Passthrough --no-scene-socket prevents adding --scene-socket
    cmd_motrix_nosock = sim_launch_main.build_sim_launch_command(
        usd_path=usd,
        sim="motrix",
        socket_path=sock,
        ros2_control=True,
        extra_args=["--no-scene-socket", "--robot=agibot_g2"],
    )
    assert "--scene-socket" not in cmd_motrix_nosock
    assert "--no-scene-socket" in cmd_motrix_nosock

    monkeypatch.setenv("FASIM_ISAAC_ASSET_REGION", "china")
    cmd_isaac = sim_launch_main.build_sim_launch_command(
        usd_path=usd,
        sim="isaac-newton-headless",
        socket_path=sock,
        extra_args=["--autoplay"],
    )
    assert cmd_isaac == [
        "/opt/FaSim-Isaac/run.sh",
        "-y",
        "--usd",
        str(usd.resolve()),
        "--headless",
        "--physics",
        "newton",
        "--asset-region",
        "china",
        "--autoplay",
    ]

    # Passthrough --physics=physx suppresses duplicate --physics
    cmd_isaac_override = sim_launch_main.build_sim_launch_command(
        usd_path=usd,
        sim="isaac-newton",
        socket_path=sock,
        extra_args=["--physics=physx", "--no-atm"],
    )
    assert cmd_isaac_override.count("--physics") == 0
    assert "--physics=physx" in cmd_isaac_override
    assert "--no-atm" in cmd_isaac_override


def test_sim_last_history_dedup_cap_and_prune(tmp_path: Path) -> None:
    scenes = []
    for idx in range(5):
        p = tmp_path / "env" / f"s{idx}.usda"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("#usda 1.0\n", encoding="utf-8")
        scenes.append(p)

    for idx in range(4):
        sim_launch_main._save_sim_history(
            tmp_path,
            usd_path=scenes[idx],
            sim="motrix",
            ros2_control=True,
            robot=None,
            extra_args=(),
        )
    hist = sim_launch_main._load_sim_history(tmp_path)
    assert len(hist) == 3
    assert [h["usd"] for h in hist] == ["env/s3.usda", "env/s2.usda", "env/s1.usda"]

    # Re-saving s2 moves it to front without duplicating
    sim_launch_main._save_sim_history(
        tmp_path,
        usd_path=scenes[2],
        sim="motrix",
        ros2_control=True,
        robot=None,
        extra_args=(),
    )
    hist2 = sim_launch_main._load_sim_history(tmp_path)
    assert [h["usd"] for h in hist2] == ["env/s2.usda", "env/s3.usda", "env/s1.usda"]

    # Deleting s3 prunes it automatically
    scenes[3].unlink()
    hist3 = sim_launch_main._load_sim_history(tmp_path)
    assert [h["usd"] for h in hist3] == ["env/s2.usda", "env/s1.usda"]


def test_run_sim_launch_interactive_and_history_replay(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    set_language("zh")
    s1 = tmp_path / "env" / "Anigon" / "default_v1.usda"
    s2 = tmp_path / "env" / "Anigon" / "default_v2.usda"
    s1.parent.mkdir(parents=True)
    s1.write_text("#usda 1.0\n", encoding="utf-8")
    s2.write_text("#usda 1.0\n", encoding="utf-8")

    launched: list[tuple[list[str], Path]] = []
    monkeypatch.setattr(sim_launch_main, "find_fasim_motrix_bin", lambda: Path("/opt/bin/fasim-motrix"))
    monkeypatch.setattr(sim_launch_main, "find_fasim_isaac_full_runner", lambda: Path("/opt/FaSim-Isaac/run.sh"))
    monkeypatch.setattr(sim_launch_main, "probe_motrix_socket", lambda _p: None)
    monkeypatch.setattr(
        sim_launch_main,
        "_run_foreground_process",
        lambda cmd, *, cwd: launched.append((cmd, cwd)) or 0,
    )

    # 1. Interactive fresh selection: scene "2" (default_v2), backend "5" (isaac-newton)
    _fake_inputs(monkeypatch, ["2", "5"])
    rc1 = sim_launch_main.run_sim_launch(
        workspace_dir=tmp_path,
        extra_args=["--autoplay"],
    )
    assert rc1 == 0
    assert launched[-1][0][0] == "/opt/FaSim-Isaac/run.sh"
    assert "-y" in launched[-1][0]
    assert launched[-1][0][-1] == "--autoplay"
    assert str(s2.resolve()) in launched[-1][0]
    assert "--physics" in launched[-1][0] and "newton" in launched[-1][0]
    assert launched[-1][1] == s2.parent.resolve()

    saved = json.loads((tmp_path / ".sim_last.json").read_text(encoding="utf-8"))
    assert saved["history"][0]["usd"] == "env/Anigon/default_v2.usda"
    assert saved["history"][0]["sim"] == "isaac-newton"
    assert saved["history"][0]["extra_args"] == ["--autoplay"]

    # 2. Re-run with no args -> shows history, Enter ("") replays entry 1 with saved extra_args
    _fake_inputs(monkeypatch, [""])
    rc2 = sim_launch_main.run_sim_launch(workspace_dir=tmp_path)
    out2 = capsys.readouterr().out
    assert rc2 == 0
    assert "启动方式：" in out2
    assert "env/Anigon/default_v2.usda" in out2
    assert launched[-1][0] == launched[-2][0]

    # 3. Re-run with new CLI extra_args overrides saved extra_args on replay
    _fake_inputs(monkeypatch, [""])
    rc3 = sim_launch_main.run_sim_launch(workspace_dir=tmp_path, extra_args=["--no-atm"])
    assert rc3 == 0
    assert "--no-atm" in launched[-1][0]
    assert "--autoplay" not in launched[-1][0]


def test_run_sim_launch_single_scene_partial_flags_and_missing_scenes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    set_language("zh")
    empty_ws = tmp_path / "empty_proj"
    empty_ws.mkdir()
    with pytest.raises(SystemExit, match="未在"):
        sim_launch_main.run_sim_launch(workspace_dir=empty_ws)

    ws = tmp_path / "single_proj"
    only_scene = ws / "env" / "default.usda"
    only_scene.parent.mkdir(parents=True)
    only_scene.write_text("#usda 1.0\n", encoding="utf-8")

    launched: list[list[str]] = []
    monkeypatch.setattr(sim_launch_main, "find_fasim_motrix_bin", lambda: Path("/opt/bin/fasim-motrix"))
    monkeypatch.setattr(sim_launch_main, "probe_motrix_socket", lambda _p: None)
    monkeypatch.setattr(
        sim_launch_main,
        "_run_foreground_process",
        lambda cmd, *, cwd: launched.append(cmd) or 0,
    )

    # Single scene + --sim motrix -> zero interactive prompts needed
    _fake_inputs(monkeypatch, [])
    rc = sim_launch_main.run_sim_launch(workspace_dir=ws, sim="motrix")
    out = capsys.readouterr().out
    assert rc == 0
    assert "自动选择唯一场景" in out
    assert str(only_scene.resolve()) in launched[-1]
    assert "--ros2-control" in launched[-1]
