"""Scene project navigation args: project-relative map paths expand, bare names do not."""

from __future__ import annotations

from pathlib import Path

from robot_action_composer.ros2_stack.config import load_merged_ros2_stack


def _robot_profile(root: Path, *, map_arg: str) -> Path:
    robot_dir = root / "robots" / "Vendor" / "Bot"
    robot_dir.mkdir(parents=True)
    (robot_dir / "robot.yaml").write_text(
        "\n".join(
            [
                "key: bot",
                "label: Bot",
                "ros2_stack:",
                "  defaults:",
                "    args:",
                "      robot: bot",
                "  navigation:",
                "    required: auto",
                "    profile: map_only",
                "    args:",
                f"      map: {map_arg}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return robot_dir


def _scene(project: Path, *, nav_yaml: str, map_file: bool) -> Path:
    (project / "env").mkdir(parents=True)
    (project / "env" / "scene.usda").write_text("#usda 1.0\n", encoding="utf-8")
    if map_file:
        (project / "maps" / "german_poc").mkdir(parents=True)
        (project / "maps" / "german_poc" / "map.yaml").write_text("image: scene.png\n", encoding="utf-8")
    scene_yaml = project / "robot.yaml"
    scene_yaml.write_text(nav_yaml, encoding="utf-8")
    return scene_yaml


def test_project_relative_map_expands_to_project_abs_path(tmp_path: Path) -> None:
    robot_dir = _robot_profile(tmp_path, map_arg="german_poc")
    project = tmp_path / "project"
    scene_yaml = _scene(
        project,
        nav_yaml="\n".join(
            [
                "extends: bot",
                "ros2_stack:",
                "  navigation:",
                "    required: false",
                "    args:",
                "      map: maps/german_poc/map.yaml",
            ]
        )
        + "\n",
        map_file=True,
    )

    merged, resolved, _ = load_merged_ros2_stack(
        robot_dir=robot_dir, robot_key="bot", scene_robot_yaml=scene_yaml
    )
    assert resolved is not None
    assert resolved.navigation is not None
    assert resolved.navigation.required is False
    expected = (project / "maps" / "german_poc" / "map.yaml").resolve()
    assert Path(merged["navigation"]["args"]["map"]) == expected


def test_bare_package_map_name_is_kept(tmp_path: Path) -> None:
    robot_dir = _robot_profile(tmp_path, map_arg="german_poc")
    project = tmp_path / "project"
    scene_yaml = _scene(
        project,
        nav_yaml="extends: bot\nros2_stack:\n  navigation:\n    required: false\n",
        map_file=False,
    )

    merged, _, _ = load_merged_ros2_stack(
        robot_dir=robot_dir, robot_key="bot", scene_robot_yaml=scene_yaml
    )
    assert merged["navigation"]["args"]["map"] == "german_poc"


def test_project_root_placeholder_expands(tmp_path: Path) -> None:
    robot_dir = _robot_profile(tmp_path, map_arg="german_poc")
    project = tmp_path / "project"
    scene_yaml = _scene(
        project,
        nav_yaml="\n".join(
            [
                "extends: bot",
                "ros2_stack:",
                "  navigation:",
                "    args:",
                "      map: ${PROJECT_ROOT}/maps/german_poc/map.yaml",
            ]
        )
        + "\n",
        map_file=True,
    )

    merged, _, _ = load_merged_ros2_stack(
        robot_dir=robot_dir, robot_key="bot", scene_robot_yaml=scene_yaml
    )
    assert Path(merged["navigation"]["args"]["map"]) == (
        project / "maps" / "german_poc" / "map.yaml"
    ).resolve()


def test_fine_align_waits_for_base_settle_before_refresh(monkeypatch) -> None:
    import math
    from types import SimpleNamespace
    import robot_action_composer.task_runtime.skills.navigation as nav_mod

    # Simulate: 2 control ticks reaching tolerance, then 3 coasting ticks before settling.
    trajectory = [
        ((0.0, 0.05, 0.0), (0.0, 0.0, 0.0, 1.0)),
        ((0.0, 0.01, 0.0), (0.0, 0.0, 0.0, 1.0)),
        # Loop exits on tick above (dist=0.01 <= 0.025). Initial prev read, then coasting ticks:
        ((0.0, 0.01, 0.0), (0.0, 0.0, 0.0, 1.0)),
        ((0.0, 0.014, 0.0), (0.0, 0.0, math.sin(0.004), math.cos(0.004))),
        ((0.0, 0.018, 0.0), (0.0, 0.0, math.sin(0.008), math.cos(0.008))),
        # Settled at 0.018, yaw=0.016 across 3+ consecutive reads:
        ((0.0, 0.018, 0.0), (0.0, 0.0, math.sin(0.008), math.cos(0.008))),
        ((0.0, 0.018, 0.0), (0.0, 0.0, math.sin(0.008), math.cos(0.008))),
        ((0.0, 0.018, 0.0), (0.0, 0.0, math.sin(0.008), math.cos(0.008))),
        ((0.0, 0.018, 0.0), (0.0, 0.0, math.sin(0.008), math.cos(0.008))),
    ]
    idx = {"i": 0}
    published: list[tuple[float, float, float]] = []

    def _fake_pose(_path: str):
        i = min(idx["i"], len(trajectory) - 1)
        idx["i"] += 1
        return trajectory[i]

    monkeypatch.setattr(nav_mod, "get_entity_pose_world_service", _fake_pose)

    clock = {"t": 0.0}

    class _FakePub:
        def publish(self, msg) -> None:
            published.append((msg.linear.x, msg.linear.y, msg.angular.z))

    class _FakeNode:
        def create_publisher(self, *_args):
            return _FakePub()

    ctx = SimpleNamespace(
        base_link_entity_path="/World/FiveAges_W2/Linkhou_S2/base_footprint",
        base_world_pos=None,
        base_world_quat=None,
        interface=SimpleNamespace(robot_node=_FakeNode()),
        sim_time=SimpleNamespace(
            now_seconds=lambda: clock["t"],
            sleep=lambda dt: clock.__setitem__("t", clock["t"] + dt),
        ),
    )

    nav_mod._fine_align_base_cmd_vel(
        ctx,
        target_x=0.0,
        target_y=0.0,
        target_yaw=0.0,
        pos_tol_m=0.025,
        yaw_tol_rad=0.035,
    )

    assert ctx.base_world_pos[1] == 0.018
    assert ctx.base_world_quat[2] == math.sin(0.008)
    # Settle gate: 2 consecutive reads with step_xy <= 2mm & step_yaw <= 3mrad (zero-twist
    # stops are published while coasting 0.010 -> 0.018 until the base settles).
    assert len(published) >= 5
    assert published[-1] == (0.0, 0.0, 0.0)
