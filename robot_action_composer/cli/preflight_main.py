"""``motion-preflight``: offline check of a task queue before running it in sim."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Dry-run a task queue offline (env USD + planning URDF + OCS2 task file): "
            "reachability, collisions, grasp/release and predicted judge verdicts per stage."
        )
    )
    p.add_argument("--workspace", default=None, help="fa-project-usd project dir (default: cwd)")
    p.add_argument("--robots-root", default=None)
    p.add_argument("--robot", default=None)
    p.add_argument("--task-key", required=True)
    p.add_argument("--scene", default=None, help="scene preset; '__all__' checks every preset independently")
    p.add_argument("--urdf", default=None, help="planning URDF (default: regenerate like ROS2ControlLaunch)")
    p.add_argument("--ocs2-info", default=None, help="OCS2 task .info (default: ROS2ControlLaunch infoFile)")
    p.add_argument("--json", default=None, help="report path (default: <project>/.diag/preflight/<task>__<scene>.json)")
    p.add_argument("--no-json", action="store_true", help="do not write the JSON report")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a preflight threshold (repeatable)")
    p.add_argument("--fast", action="store_true", help="keyframes only (no sweep samples)")
    p.add_argument("--no-visual", action="store_true", help="ignore visual-only geometry (monitors, frames)")
    p.add_argument("--emit-states", action="store_true", help="write predicted object poses at every segment start (for motion-generation --restore-state)")
    p.add_argument("--strict", action="store_true", help="exit 1 on WARN as well")
    p.add_argument("-v", "--verbose", action="store_true", help="full stage table and INFO issues")
    p.add_argument("--log", action="store_true", help="print captured skill logs")
    return p.parse_args(argv)


def _coerce(v: str):
    low = v.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(v) if v.strip().lstrip("-").isdigit() else float(v)
    except ValueError:
        return v


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    from robot_action_composer.preflight.runner import default_report_path, run_preflight, write_segment_states

    overrides: dict[str, object] = {}
    for item in args.set:
        if "=" not in item:
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        overrides[k.strip()] = _coerce(v)
    if args.fast:
        overrides["fast"] = True
    if args.no_visual:
        overrides["visual_obstacles"] = False
    workspace = Path(args.workspace).expanduser().resolve() if args.workspace else Path.cwd().resolve()
    report = run_preflight(
        workspace_dir=workspace,
        task_key=args.task_key,
        scene=args.scene,
        robot_key=args.robot,
        robots_root=args.robots_root,
        urdf=args.urdf,
        ocs2_info=args.ocs2_info,
        overrides=overrides,
    )
    print(report.format_text(verbose=args.verbose))
    if args.log:
        for seg in report.segments:
            print(f"\n----- log {seg.task}[{seg.scene}] -----\n{seg.log}")
    project_root = Path(report.env_scene).parent.parent
    if not args.no_json:
        path = Path(args.json) if args.json else default_report_path(project_root, report.task_key, report.scene)
        report.write_json(path)
        print(f"\n[preflight] report: {path}")
    if args.emit_states:
        for p in write_segment_states(report, project_root):
            print(f"[preflight] state: {p}")
    status = report.status
    if status == "FAIL":
        return 2
    if status == "WARN" and args.strict:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
