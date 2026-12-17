"""Offline preflight for USD-project task queues (no simulator, no ROS graph).

Re-runs the production skills against the env USD and the planning URDF, executes
the generated stages on a virtual whole-body robot and reports reachability,
collisions, grasp/release physics and predicted judge verdicts per stage.
"""

from __future__ import annotations

from robot_action_composer.preflight.dry_run import DryRun, Issue, PreflightConfig, SegmentResult, StageRecord
from robot_action_composer.preflight.runner import PreflightReport, default_report_path, run_preflight

__all__ = [
    "DryRun",
    "Issue",
    "PreflightConfig",
    "PreflightReport",
    "SegmentResult",
    "StageRecord",
    "default_report_path",
    "run_preflight",
]
