"""Multi-robot concurrent fleet orchestration (shared sim, per-robot ROS namespaces)."""

from __future__ import annotations

from robot_action_composer.task_runtime.fleet.coordinator import (
    FleetAbortError,
    FleetCoordinator,
)
from robot_action_composer.task_runtime.fleet.runner import (
    is_fleet_task,
    run_fleet_task,
    validate_fleet_task_structure,
)

__all__ = [
    "FleetAbortError",
    "FleetCoordinator",
    "is_fleet_task",
    "run_fleet_task",
    "validate_fleet_task_structure",
]
