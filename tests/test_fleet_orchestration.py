"""Unit tests for multi-robot fleet orchestration, namespace config, and direct nav."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from robot_action_composer.config.robot_yaml import motion_profile_from_robot_yaml
from robot_action_composer.task_config_io import discover_task_configs
from robot_action_composer.task_runtime.fleet.coordinator import (
    FleetAbortError,
    FleetCoordinator,
)
from robot_action_composer.task_runtime.types import (
    BlockSpec,
    block_requires_nav2,
    queue_requires_nav2,
)


def test_fleet_coordinator_signal_handoff_and_mutex():
    coord = FleetCoordinator()
    order: list[str] = []
    errors: list[BaseException] = []

    def producer() -> None:
        try:
            coord.acquire("table_1", owner="w2_1")
            coord.acquire("table_1", owner="w2_1")  # re-entrant
            order.append("w2_1_acquired")
            time.sleep(0.05)
            coord.signal("table_1_ready", {"crate": "crate_large_01"}, sender="w2_1")
            coord.release("table_1", owner="w2_1")
            coord.release("table_1", owner="w2_1")
            order.append("w2_1_released")
        except BaseException as exc:
            errors.append(exc)

    def consumer() -> None:
        try:
            msg = coord.wait_signal("table_1_ready", timeout=5.0, waiter="w2_2")
            assert msg == {"crate": "crate_large_01"}
            coord.acquire("table_1", owner="w2_2")
            order.append("w2_2_acquired")
            coord.release("table_1", owner="w2_2")
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=producer)
    t2 = threading.Thread(target=consumer)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert not errors
    assert order == ["w2_1_acquired", "w2_1_released", "w2_2_acquired"]


def test_fleet_coordinator_abort_wakes_waiters_and_releases_locks():
    coord = FleetCoordinator()
    caught: list[BaseException] = []

    def waiter() -> None:
        try:
            coord.wait_signal("never_arrives", timeout=30.0, waiter="w2_3")
        except BaseException as exc:
            caught.append(exc)

    coord.acquire("hopper", owner="w2_2")
    th = threading.Thread(target=waiter)
    th.start()
    time.sleep(0.05)
    coord.abort("boom", source="w2_2")
    released = coord.release_all_for("w2_2")
    th.join(timeout=2.0)
    assert not th.is_alive()
    assert released == ["hopper"]
    assert len(caught) == 1 and isinstance(caught[0], FleetAbortError)


def test_robot_yaml_auto_namespace_derives_topic_prefix(tmp_path: Path):
    ryaml = tmp_path / "robot.yaml"
    ryaml.write_text(
        """key: fiveages_w2
label: FiveAges W2
base_link_entity_path: /World/FiveAges_W2_1/Linkhou_S2/base_footprint
ros2_interface:
  preset: auto
  namespace: w2_1
  node_name: rac_w2_1
""",
        encoding="utf-8",
    )
    cfg, key, _label = motion_profile_from_robot_yaml(ryaml)
    assert key == "fiveages_w2"
    assert cfg.ros2_interface.namespace == "w2_1"
    assert cfg.ros2_interface.topic_prefix == "/w2_1"
    assert cfg.ros2_interface.node_name == "rac_w2_1"


def test_mode_direct_skips_nav2_requirement():
    blocks = [
        BlockSpec(
            skill="nav.navigate_to_object",
            params={"object_key": "table_1", "mode": "direct", "via_world_waypoints": [[0.0, 0.0]]},
        ),
        BlockSpec(
            skill="nav.navigate_to_pose",
            params={"x": 1.0, "y": 2.0, "yaw": 0.0, "mode": "direct"},
        ),
        BlockSpec(
            skill="nav.navigate_to_pallet",
            params={"object_key": "pallet", "approach_side": "-x", "approach_distance": 0.5, "layout": "2x2", "mode": "direct"},
        ),
        BlockSpec(
            skill="nav.navigate_relative",
            params={"relative_position": [-0.3, 0.0, 0.0], "mode": "direct"},
        ),
    ]
    for b in blocks:
        assert not block_requires_nav2(b)
    assert not queue_requires_nav2(blocks)


def test_discover_fleet_task_yaml(tmp_path: Path):
    (tmp_path / "job_a.yaml").write_text(
        """task_key: job_a
task_queue:
  - skill: fleet.signal
    params: {channel: ping}
scene_presets:
  default: {}
""",
        encoding="utf-8",
    )
    (tmp_path / "fleet_demo.yaml").write_text(
        """task_key: fleet_demo
label: Fleet Demo
fleet:
  robots:
    w2_1:
      namespace: w2_1
      jobs:
        - task_key: job_a
""",
        encoding="utf-8",
    )
    disc = discover_task_configs(tmp_path, robot_dir_name="fiveages_w2")
    assert "fleet_demo" in disc.tasks
    assert disc.tasks["fleet_demo"]["default_scene"] == "default"
