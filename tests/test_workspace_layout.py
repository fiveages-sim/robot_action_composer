"""Workspace layout detection: legacy ``robots/`` vs FaSim USD project (``env/``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from robot_action_composer.discovery.workspace_layout import (
    WorkspaceLayoutError,
    expand_path,
    has_robot_profiles,
    load_workspace_layout,
)


def _write_robot_profile(root: Path, *, rel: str = "Vendor/Bot", key: str = "bot") -> Path:
    robot_dir = root / "robots" / rel
    (robot_dir / "task_configs").mkdir(parents=True)
    (robot_dir / "robot.yaml").write_text(
        f"key: {key}\nlabel: Bot\nbase_link_entity_path: /World/bot/base_link\n",
        encoding="utf-8",
    )
    (robot_dir / "task_configs" / "wave.yaml").write_text(
        "task_key: wave\nlabel: Wave\ntask_queue:\n  - skill: robot.snapshot_state\n",
        encoding="utf-8",
    )
    return robot_dir


def _write_usd_project(root: Path, *, robots_root: Path | None) -> Path:
    (root / "env" / "Anigon").mkdir(parents=True)
    (root / "env" / "Anigon" / "default_v2.usda").write_text("#usda 1.0\n", encoding="utf-8")
    (root / "task_configs").mkdir()
    lines = ["extends: bot", "label: Scene Bot"]
    if robots_root is not None:
        lines.insert(0, f"robots_root: {robots_root}")
    (root / "robot.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def test_legacy_layout_detected_by_real_robot_profile(tmp_path: Path) -> None:
    _write_robot_profile(tmp_path)
    layout = load_workspace_layout(tmp_path)
    assert layout.legacy is True
    assert layout.robots_root == (tmp_path / "robots").resolve()
    assert layout.scene_project is None


def test_usd_project_with_robots_usd_layers_is_not_legacy(tmp_path: Path) -> None:
    """FaSim projects ship ``robots/`` USD layers; that must not mask the project layout."""
    shared = tmp_path / "shared"
    _write_robot_profile(shared)
    project = tmp_path / "project"
    (project / "robots").mkdir(parents=True)
    (project / "robots" / "robot_v2.usda").write_text("#usda 1.0\n", encoding="utf-8")
    _write_usd_project(project, robots_root=shared / "robots")

    assert has_robot_profiles(project / "robots") is False
    layout = load_workspace_layout(project)
    assert layout.legacy is False
    assert layout.scene_project == project.resolve()
    assert layout.robots_root == (shared / "robots").resolve()
    assert layout.task_configs_root == (project / "task_configs").resolve()


def test_legacy_wins_when_both_layouts_present(tmp_path: Path) -> None:
    _write_robot_profile(tmp_path)
    (tmp_path / "env").mkdir()
    layout = load_workspace_layout(tmp_path)
    assert layout.legacy is True


def test_cli_robots_root_overrides_project_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shared_a = tmp_path / "a"
    shared_b = tmp_path / "b"
    _write_robot_profile(shared_a)
    _write_robot_profile(shared_b)
    project = _write_usd_project(tmp_path / "project", robots_root=shared_a / "robots")

    layout = load_workspace_layout(project, robots_root=shared_b / "robots")
    assert layout.robots_root == (shared_b / "robots").resolve()


def test_robots_root_from_env_var(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shared = tmp_path / "shared"
    _write_robot_profile(shared)
    project = _write_usd_project(tmp_path / "project", robots_root=None)
    monkeypatch.setenv("ROBOT_ACTION_COMPOSER_ROBOTS_ROOT", str(shared / "robots"))

    layout = load_workspace_layout(project)
    assert layout.robots_root == (shared / "robots").resolve()


def test_missing_robots_root_is_actionable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ROBOT_ACTION_COMPOSER_ROBOTS_ROOT", raising=False)
    monkeypatch.delenv("LEROBOT_ISAACSIM_ROBOTS", raising=False)
    project = _write_usd_project(tmp_path / "project", robots_root=None)

    with pytest.raises(WorkspaceLayoutError) as err:
        load_workspace_layout(project)
    assert "robots_root" in str(err.value)


def test_neither_layout_raises(tmp_path: Path) -> None:
    with pytest.raises(WorkspaceLayoutError):
        load_workspace_layout(tmp_path)


def test_expand_path_env_and_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAYOUT_TEST_ROOT", str(tmp_path / "base"))
    assert expand_path("${LAYOUT_TEST_ROOT}/robots") == (tmp_path / "base" / "robots").resolve()
    assert expand_path("${LAYOUT_TEST_MISSING:-fallback}", base=tmp_path) == (tmp_path / "fallback").resolve()

    monkeypatch.delenv("LAYOUT_TEST_MISSING", raising=False)
    with pytest.raises(WorkspaceLayoutError):
        expand_path("${LAYOUT_TEST_MISSING}/x")


def test_lerobot_root_falls_back_to_detected_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`${LEROBOT_ROOT}` must not require an export in an editable checkout."""
    from robot_action_composer.discovery import workspace_layout

    monkeypatch.delenv("LEROBOT_ROOT", raising=False)
    monkeypatch.setattr(workspace_layout, "detect_lerobot_root", lambda: tmp_path)

    assert workspace_layout.expand_path("${LEROBOT_ROOT}/examples/IsaacSim/robots") == (
        tmp_path / "examples" / "IsaacSim" / "robots"
    ).resolve()



def test_scene_project_discovery_merges_project_tasks(tmp_path: Path) -> None:
    from robot_action_composer.discovery.registry_loader import load_motion_entries

    shared = tmp_path / "shared"
    _write_robot_profile(shared)
    project = _write_usd_project(tmp_path / "project", robots_root=shared / "robots")
    (project / "task_configs" / "carry.yaml").write_text(
        "task_key: carry\nlabel: Carry\nenv_scene: env/Anigon/default_v2.usda\n"
        "task_queue:\n  - skill: robot.snapshot_state\n",
        encoding="utf-8",
    )

    registry = load_motion_entries(project)
    assert set(registry) == {"bot"}
    entry = registry["bot"]
    assert set(entry["tasks"]) == {"carry"}
    assert entry["scene_project"] == str(project.resolve())
    assert entry["robot_dir"] == str((shared / "robots" / "Vendor" / "Bot").resolve())
    assert entry["task_group_dirs"][""] == str((project / "task_configs").resolve())
    assert entry["tasks"]["carry"]["_config_dir"] == str((project / "task_configs").resolve())


def test_scene_project_discovers_multiple_robot_overlays(tmp_path: Path) -> None:
    from robot_action_composer.discovery.registry_loader import load_motion_entries

    shared = tmp_path / "shared"
    _write_robot_profile(shared, rel="Vendor/BotA", key="bot_a")
    _write_robot_profile(shared, rel="Vendor/BotB", key="bot_b")
    project = tmp_path / "project"
    (project / "env" / "BotA").mkdir(parents=True)
    (project / "env" / "BotB").mkdir(parents=True)
    (project / "env" / "BotA" / "default.usda").write_text("#usda 1.0\n", encoding="utf-8")
    (project / "env" / "BotB" / "default.usda").write_text("#usda 1.0\n", encoding="utf-8")
    (project / "task_configs").mkdir()
    (project / "task_configs" / "carry.yaml").write_text(
        "task_key: carry\nlabel: Carry\ntask_queue:\n  - skill: robot.snapshot_state\n",
        encoding="utf-8",
    )
    (project / "robot.yaml").write_text(
        f"robots_root: {shared / 'robots'}\nextends: bot_a\ndefault_env_scene: env/BotA/default.usda\n",
        encoding="utf-8",
    )
    (project / "env" / "BotB" / "robot.yaml").write_text(
        f"robots_root: {shared / 'robots'}\nextends: bot_b\ndefault_env_scene: env/BotB/default.usda\n",
        encoding="utf-8",
    )

    registry = load_motion_entries(project)
    assert set(registry) == {"bot_a", "bot_b"}
    assert registry["bot_a"]["default_env_scene"] == "env/BotA/default.usda"
    assert registry["bot_b"]["default_env_scene"] == "env/BotB/default.usda"
    assert registry["bot_b"]["project_robot_yaml"] == str((project / "env" / "BotB" / "robot.yaml").resolve())


def test_scene_project_routes_per_robot_task_configs_subdir(tmp_path: Path) -> None:
    from robot_action_composer.discovery.registry_loader import load_motion_entries

    shared = tmp_path / "shared"
    _write_robot_profile(shared, rel="Vendor/BotA", key="bot_a")
    _write_robot_profile(shared, rel="Vendor/BotB", key="bot_b")
    project = tmp_path / "project"
    (project / "env" / "BotA").mkdir(parents=True)
    (project / "env" / "BotB").mkdir(parents=True)
    (project / "env" / "BotA" / "default.usda").write_text("#usda 1.0\n", encoding="utf-8")
    (project / "env" / "BotB" / "S1.usda").write_text("#usda 1.0\n", encoding="utf-8")
    (project / "task_configs" / "bot_a").mkdir(parents=True)
    (project / "task_configs" / "bot_b").mkdir(parents=True)
    (project / "task_configs" / "bot_a" / "carry.yaml").write_text(
        "task_key: carry\nlabel: Carry A\nenv_scene: env/BotA/default.usda\n"
        "task_queue:\n  - skill: robot.snapshot_state\n",
        encoding="utf-8",
    )
    (project / "task_configs" / "bot_b" / "carry.yaml").write_text(
        "task_key: carry\nlabel: Carry B\nenv_scene: env/BotB/S1.usda\n"
        "task_queue:\n  - skill: robot.snapshot_state\n",
        encoding="utf-8",
    )
    (project / "env" / "BotA" / "robot.yaml").write_text(
        f"robots_root: {shared / 'robots'}\nextends: bot_a\ndefault_env_scene: env/BotA/default.usda\n",
        encoding="utf-8",
    )
    (project / "env" / "BotB" / "robot.yaml").write_text(
        f"robots_root: {shared / 'robots'}\nextends: bot_b\ndefault_env_scene: env/BotB/S1.usda\n",
        encoding="utf-8",
    )

    registry = load_motion_entries(project)
    assert set(registry) == {"bot_a", "bot_b"}
    assert set(registry["bot_a"]["tasks"]) == {"carry"}
    assert set(registry["bot_b"]["tasks"]) == {"carry"}
    assert registry["bot_a"]["tasks"]["carry"]["label"] == "Carry A"
    assert registry["bot_b"]["tasks"]["carry"]["label"] == "Carry B"
    assert registry["bot_a"]["tasks"]["carry"]["_shared_meta_dir"] == str((project / "task_configs").resolve())
    assert registry["bot_b"]["tasks"]["carry"]["_shared_meta_dir"] == str((project / "task_configs").resolve())


def test_scene_project_explicit_task_configs_dir(tmp_path: Path) -> None:
    from robot_action_composer.discovery.registry_loader import load_motion_entries

    shared = tmp_path / "shared"
    _write_robot_profile(shared, rel="Vendor/BotA", key="bot_a")
    _write_robot_profile(shared, rel="Vendor/BotB", key="bot_b")
    project = tmp_path / "project"
    (project / "env" / "BotA").mkdir(parents=True)
    (project / "env" / "BotB").mkdir(parents=True)
    (project / "task_configs" / "bot_a").mkdir(parents=True)
    (project / "task_configs" / "custom_b").mkdir(parents=True)
    (project / "task_configs" / "bot_a" / "pick.yaml").write_text(
        "task_key: pick_a\nlabel: Pick A\ntask_queue:\n  - skill: robot.snapshot_state\n",
        encoding="utf-8",
    )
    (project / "task_configs" / "custom_b" / "place.yaml").write_text(
        "task_key: place_b\nlabel: Place B\ntask_queue:\n  - skill: robot.snapshot_state\n",
        encoding="utf-8",
    )
    (project / "env" / "BotA" / "robot.yaml").write_text(
        f"robots_root: {shared / 'robots'}\nextends: bot_a\n",
        encoding="utf-8",
    )
    (project / "env" / "BotB" / "robot.yaml").write_text(
        f"robots_root: {shared / 'robots'}\nextends: bot_b\ntask_configs_dir: task_configs/custom_b\n",
        encoding="utf-8",
    )

    registry = load_motion_entries(project)
    assert set(registry["bot_a"]["tasks"]) == {"pick_a"}
    assert set(registry["bot_b"]["tasks"]) == {"place_b"}


def test_shared_meta_objects_inherited_by_per_robot_subdir(tmp_path: Path) -> None:
    from robot_action_composer.discovery.registry_loader import load_motion_entries
    from robot_action_composer.task_runtime.object_binding import build_objects_for_task_entry

    shared = tmp_path / "shared"
    _write_robot_profile(shared, rel="Vendor/BotA", key="bot_a")
    project = tmp_path / "project"
    (project / "env" / "BotA").mkdir(parents=True)
    (project / "task_configs" / ".meta" / "objects").mkdir(parents=True)
    (project / "task_configs" / "bot_a" / ".meta" / "objects").mkdir(parents=True)
    (project / "task_configs" / ".meta" / "objects" / "box.yaml").write_text(
        "object_prim_path: /World/shared/box\n",
        encoding="utf-8",
    )
    (project / "task_configs" / ".meta" / "objects" / "pallet.yaml").write_text(
        "object_prim_path: /World/shared/pallet\n",
        encoding="utf-8",
    )
    (project / "task_configs" / "bot_a" / ".meta" / "objects" / "box.yaml").write_text(
        "object_prim_path: /World/bot_a/box\n",
        encoding="utf-8",
    )
    (project / "task_configs" / "bot_a" / "carry.yaml").write_text(
        "task_key: carry\nlabel: Carry\ntask_queue:\n  - skill: robot.snapshot_state\n",
        encoding="utf-8",
    )
    (project / "env" / "BotA" / "robot.yaml").write_text(
        f"robots_root: {shared / 'robots'}\nextends: bot_a\n",
        encoding="utf-8",
    )

    registry = load_motion_entries(project)
    objs, _ = build_objects_for_task_entry(registry["bot_a"]["tasks"]["carry"], scene="default")
    assert objs["pallet"]["object_prim_path"] == "/World/shared/pallet"
    assert objs["box"]["object_prim_path"] == "/World/bot_a/box"


def test_env_subdir_robot_yaml_expands_project_relative_nav_map(tmp_path: Path) -> None:
    from robot_action_composer.ros2_stack.config import load_merged_ros2_stack

    shared = tmp_path / "shared"
    robot_dir = _write_robot_profile(shared, rel="Vendor/BotB", key="bot_b")
    project = tmp_path / "project"
    (project / "env" / "BotB").mkdir(parents=True)
    (project / "maps" / "demo").mkdir(parents=True)
    map_yaml = project / "maps" / "demo" / "map.yaml"
    map_yaml.write_text("image: map.pgm\n", encoding="utf-8")
    scene_robot_yaml = project / "env" / "BotB" / "robot.yaml"
    scene_robot_yaml.write_text(
        "\n".join(
            [
                f"robots_root: {shared / 'robots'}",
                "extends: bot_b",
                "ros2_stack:",
                "  navigation:",
                "    required: auto",
                "    profile: map_only",
                "    args:",
                "      map: maps/demo/map.yaml",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    _merged, resolved, warnings = load_merged_ros2_stack(
        robot_dir=robot_dir,
        robot_key="bot_b",
        scene_robot_yaml=scene_robot_yaml,
    )
    assert warnings == []
    assert resolved is not None and resolved.navigation is not None
    assert resolved.navigation.args["map"] == str(map_yaml.resolve())


def test_standalone_usd_project_has_zero_robots_root_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Standalone USD projects without ``extends`` must work with no robots_root or LEROBOT_ROOT."""
    from robot_action_composer.cli.ros2_stack_completion import complete_groups, complete_robots
    from robot_action_composer.discovery.registry_loader import load_motion_entries
    from robot_action_composer.ros2_stack.config import load_merged_ros2_stack

    for env_var in ("LEROBOT_ROOT", "ROBOT_ACTION_COMPOSER_ROBOTS_ROOT", "LEROBOT_ISAACSIM_ROBOTS"):
        monkeypatch.delenv(env_var, raising=False)

    project = tmp_path / "project"
    (project / "env" / "BotA").mkdir(parents=True)
    (project / "env" / "BotB").mkdir(parents=True)
    (project / "env" / "BotA" / "default.usda").write_text("#usda 1.0\n", encoding="utf-8")
    (project / "env" / "BotB" / "default.usda").write_text("#usda 1.0\n", encoding="utf-8")
    (project / "maps" / "demo").mkdir(parents=True)
    map_yaml = project / "maps" / "demo" / "map.yaml"
    map_yaml.write_text("image: map.pgm\n", encoding="utf-8")
    (project / "task_configs" / "bot_a" / "grp_a").mkdir(parents=True)
    (project / "task_configs" / "bot_b").mkdir(parents=True)
    (project / "task_configs" / "bot_a" / "grp_a" / "pick.yaml").write_text(
        "task_key: pick_a\nlabel: Pick A\ntask_queue:\n  - skill: robot.snapshot_state\n",
        encoding="utf-8",
    )
    (project / "task_configs" / "bot_b" / "carry.yaml").write_text(
        "task_key: carry_b\nlabel: Carry B\ntask_queue:\n  - skill: robot.snapshot_state\n",
        encoding="utf-8",
    )
    (project / "env" / "BotA" / "robot.yaml").write_text(
        "\n".join(
            [
                "key: bot_a",
                "label: Bot A",
                "default_env_scene: env/BotA/default.usda",
                "base_link_entity_path: /World/BotA/base_link",
                "ros2_stack:",
                "  defaults:",
                "    args:",
                "      robot: bot_a",
                "      hardware: isaac",
                "  navigation:",
                "    required: false",
                "    profile: map_only",
                "    args:",
                "      map: maps/demo/map.yaml",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (project / "env" / "BotB" / "robot.yaml").write_text(
        "\n".join(
            [
                "key: bot_b",
                "label: Bot B",
                "default_env_scene: env/BotB/default.usda",
                "base_link_entity_path: /World/BotB/base_link",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    layout = load_workspace_layout(project)
    assert layout.legacy is False
    assert layout.robots_root is None
    assert layout.scene_project == project.resolve()

    registry = load_motion_entries(project)
    assert set(registry) == {"bot_a", "bot_b"}
    assert registry["bot_a"]["robots_root"] == ""
    assert registry["bot_a"]["robot_dir"] == str((project / "env" / "BotA").resolve())
    assert set(registry["bot_a"]["tasks"]) == {"pick_a"}
    assert registry["bot_a"]["task_groups"] == {"grp_a": ["pick_a"]}
    assert set(registry["bot_b"]["tasks"]) == {"carry_b"}

    _merged, resolved, warnings = load_merged_ros2_stack(
        robot_dir=Path(registry["bot_a"]["robot_dir"]),
        robot_key="bot_a",
        scene_robot_yaml=Path(registry["bot_a"]["project_robot_yaml"]),
    )
    assert warnings == []
    assert resolved is not None and resolved.navigation is not None
    assert resolved.navigation.args["map"] == str(map_yaml.resolve())

    assert complete_robots(workspace=str(project)) == ["bot_a", "bot_b"]
    assert complete_groups(workspace=str(project), robot="bot_a") == ["grp_a"]
