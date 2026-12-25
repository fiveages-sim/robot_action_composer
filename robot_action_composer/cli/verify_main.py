"""CLI ``motion-verify``: P2 closed-loop real-physics verification & robustness harness.

Runs ``N`` live/headless simulation trials via ``motion-generation`` with optional
``--restore-state`` (accepting both ``rac.world_state.v1`` files and prior live
``report.json`` files) and deterministic per-trial XY/yaw perturbations, then
aggregates judge pass rate, in-hand slip, wrist ``j6/j7`` margin, torso ``body_x``
lean/span, base drift, and failure codes into a structured JSON summary.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import datetime as _dt
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from robot_action_composer.task_runtime.world_state import load_world_state, save_world_state

VERIFY_SCHEMA_VERSION = "rac.verify.v1"


def build_trial_command(
    *,
    python_exe: str,
    workspace: Path,
    task_key: str,
    scene: str | None,
    robot: str | None,
    diag_dir: Path,
    restore_state: Path | None,
    perturb_xy: float,
    perturb_yaw: float,
    perturb_seed: int | None,
    no_reset: bool,
    sim: str,
    keep_sim: bool,
    no_ensure_ros2_stack: bool,
    verbose: bool,
    judge_mode: str | None = None,
) -> list[str]:
    cmd: list[str] = [
        python_exe,
        "-m",
        "robot_action_composer.cli.motion_main",
        "--workspace",
        str(workspace),
        "--task-key",
        str(task_key),
        "--runs",
        "1",
        "--diag-dir",
        str(diag_dir),
        "--sim",
        str(sim),
    ]
    if scene:
        cmd.extend(["--scene", str(scene)])
    if robot:
        cmd.extend(["--robot", str(robot)])
    if restore_state is not None:
        cmd.extend(["--restore-state", str(restore_state)])
    if perturb_xy > 0.0:
        cmd.extend(["--perturb-xy", f"{float(perturb_xy):.6g}"])
    if perturb_yaw > 0.0:
        cmd.extend(["--perturb-yaw", f"{float(perturb_yaw):.6g}"])
    if perturb_seed is not None:
        cmd.extend(["--perturb-seed", str(int(perturb_seed))])
    if no_reset:
        cmd.append("--no-reset")
    if keep_sim:
        cmd.append("--keep-sim")
    if no_ensure_ros2_stack:
        cmd.append("--no-ensure-ros2-stack")
    if verbose:
        cmd.append("-v")
    if judge_mode:
        cmd.extend(["--judge-mode", str(judge_mode)])
    return cmd


def _collect_trial_reports(diag_dir: Path) -> list[dict[str, Any]]:
    if not diag_dir.is_dir():
        return []
    found = sorted(diag_dir.rglob("report.json"))
    out: list[dict[str, Any]] = []
    for p in found:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, Mapping):
            item = dict(data)
            item["_report_path"] = str(p)
            out.append(item)
    return out


def summarize_trial(
    *,
    trial_index: int,
    seed: int | None,
    returncode: int,
    duration_s: float,
    reports: Sequence[Mapping[str, Any]],
    stderr_tail: str = "",
) -> dict[str, Any]:
    """Summarize one trial from its segment ``report.json`` list and process exit code."""
    max_slip_m: float | None = None
    max_slip_deg: float | None = None
    min_j67_deg: float | None = None
    min_body_x: float | None = None
    max_body_x: float | None = None
    max_body_x_span: float | None = None
    max_base_travel: float | None = None
    saturated: set[str] = set()
    back_lean_blocks: list[str] = []
    failures: list[dict[str, Any]] = []
    seg_summaries: list[dict[str, Any]] = []

    for rep in reports:
        tkey = str(rep.get("task_key") or "")
        scene = str(rep.get("scene") or "")
        status = str(rep.get("status") or ("PASS" if returncode == 0 else "FAIL")).upper()
        pcode = rep.get("primary_failure_code")
        exec_err = rep.get("execution_error")
        seg_summaries.append(
            {
                "task_key": tkey,
                "scene": scene,
                "status": status,
                "primary_failure_code": pcode,
                "report_path": rep.get("_report_path"),
            }
        )
        for chk in rep.get("checks") or ():
            if not isinstance(chk, Mapping):
                continue
            metrics = chk.get("metrics") or {}
            if isinstance(metrics, Mapping):
                sm = metrics.get("in_hand_slip_pos_m")
                if isinstance(sm, (int, float)) and math.isfinite(sm):
                    max_slip_m = float(sm) if max_slip_m is None else max(max_slip_m, float(sm))
                sd = metrics.get("in_hand_slip_ori_deg")
                if isinstance(sd, (int, float)) and math.isfinite(sd):
                    max_slip_deg = float(sd) if max_slip_deg is None else max(max_slip_deg, float(sd))
            if str(chk.get("status") or "").upper() == "FAIL":
                failures.append(
                    {
                        "task_key": tkey,
                        "scene": scene,
                        "phase": str(chk.get("phase") or ""),
                        "failure_code": str(chk.get("failure_code") or pcode or "CHECK_FAIL"),
                        "summary": str(chk.get("summary") or ""),
                    }
                )
        for bt in rep.get("block_telemetry") or ():
            if not isinstance(bt, Mapping):
                continue
            mj = bt.get("min_j67_margin_deg")
            if isinstance(mj, (int, float)) and math.isfinite(mj):
                min_j67_deg = float(mj) if min_j67_deg is None else min(min_j67_deg, float(mj))
            for jn in bt.get("saturated_joints") or ():
                saturated.add(str(jn))
            btravel = bt.get("base_travel_xy_m")
            if isinstance(btravel, (int, float)) and math.isfinite(btravel):
                # Exclude intentional navigation blocks from base drift metric.
                if not str(bt.get("skill") or "").startswith("nav."):
                    max_base_travel = (
                        float(btravel)
                        if max_base_travel is None
                        else max(max_base_travel, float(btravel))
                    )
            bxmin = bt.get("body_x_min_m")
            bxmax = bt.get("body_x_max_m")
            bxspan = bt.get("body_x_span_m")
            if isinstance(bxmin, (int, float)) and math.isfinite(bxmin):
                min_body_x = float(bxmin) if min_body_x is None else min(min_body_x, float(bxmin))
            if isinstance(bxmax, (int, float)) and math.isfinite(bxmax):
                max_body_x = float(bxmax) if max_body_x is None else max(max_body_x, float(bxmax))
            if isinstance(bxspan, (int, float)) and math.isfinite(bxspan):
                max_body_x_span = (
                    float(bxspan) if max_body_x_span is None else max(max_body_x_span, float(bxspan))
                )
            if bt.get("body_back_lean_ever") is True:
                back_lean_blocks.append(f"{tkey}[{scene}].{bt.get('block')}")
        if status != "PASS" and not any(
            f["task_key"] == tkey and f["scene"] == scene for f in failures
        ):
            failures.append(
                {
                    "task_key": tkey,
                    "scene": scene,
                    "phase": "",
                    "failure_code": str(pcode or "EXECUTION_ERROR"),
                    "summary": str(exec_err or ""),
                }
            )

    all_reports_pass = bool(reports) and all(s["status"] == "PASS" for s in seg_summaries)
    passed = (returncode == 0) and (all_reports_pass or (not reports and not failures))
    if not passed and not failures:
        failures.append(
            {
                "task_key": "",
                "scene": "",
                "phase": "process",
                "failure_code": f"EXIT_{returncode}",
                "summary": stderr_tail.strip().splitlines()[-1] if stderr_tail.strip() else f"exit code {returncode}",
            }
        )

    return {
        "trial": trial_index,
        "seed": seed,
        "status": "PASS" if passed else "FAIL",
        "returncode": returncode,
        "duration_s": round(duration_s, 2),
        "segments": seg_summaries,
        "failures": failures,
        "max_slip_pos_mm": round(max_slip_m * 1000.0, 2) if max_slip_m is not None else None,
        "max_slip_ori_deg": round(max_slip_deg, 2) if max_slip_deg is not None else None,
        "min_j67_margin_deg": round(min_j67_deg, 2) if min_j67_deg is not None else None,
        "min_body_x_m": round(min_body_x, 4) if min_body_x is not None else None,
        "max_body_x_m": round(max_body_x, 4) if max_body_x is not None else None,
        "max_body_x_span_m": round(max_body_x_span, 4) if max_body_x_span is not None else None,
        "body_back_lean_blocks": back_lean_blocks,
        "max_non_nav_base_travel_m": round(max_base_travel, 4) if max_base_travel is not None else None,
        "saturated_joints": sorted(saturated),
    }


def aggregate_verify_trials(
    trials: Sequence[Mapping[str, Any]],
    *,
    task_key: str,
    scene: str | None,
    min_pass_rate: float = 1.0,
    perturb_xy: float = 0.0,
    perturb_yaw: float = 0.0,
    restore_state: str | None = None,
) -> dict[str, Any]:
    n = len(trials)
    n_pass = sum(1 for t in trials if str(t.get("status")).upper() == "PASS")
    rate = (n_pass / n) if n > 0 else 0.0
    durations = [float(t["duration_s"]) for t in trials if isinstance(t.get("duration_s"), (int, float))]

    def _agg(key: str, fn: Any) -> float | None:
        vals = [float(t[key]) for t in trials if isinstance(t.get(key), (int, float))]
        return round(fn(vals), 4) if vals else None

    fail_counter: Counter[str] = Counter()
    sat_all: set[str] = set()
    back_lean_any: set[str] = set()
    for t in trials:
        for f in t.get("failures") or ():
            tag = f"{f.get('task_key')}[{f.get('scene')}].{f.get('phase')}:{f.get('failure_code')}"
            fail_counter[tag] += 1
        for jn in t.get("saturated_joints") or ():
            sat_all.add(str(jn))
        for bl in t.get("body_back_lean_blocks") or ():
            back_lean_any.add(str(bl))

    return {
        "schema_version": VERIFY_SCHEMA_VERSION,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "task_key": str(task_key),
        "scene": scene,
        "restore_state": restore_state,
        "perturb_xy_m": float(perturb_xy),
        "perturb_yaw_deg": float(perturb_yaw),
        "trials_run": n,
        "trials_passed": n_pass,
        "pass_rate": round(rate, 4),
        "min_pass_rate": float(min_pass_rate),
        "status": "PASS" if (n > 0 and rate >= float(min_pass_rate)) else "FAIL",
        "failure_counts": dict(fail_counter.most_common()),
        "metrics_summary": {
            "mean_duration_s": round(sum(durations) / len(durations), 2) if durations else None,
            "max_duration_s": round(max(durations), 2) if durations else None,
            "max_slip_pos_mm": _agg("max_slip_pos_mm", max),
            "max_slip_ori_deg": _agg("max_slip_ori_deg", max),
            "min_j67_margin_deg": _agg("min_j67_margin_deg", min),
            "min_body_x_m": _agg("min_body_x_m", min),
            "max_body_x_m": _agg("max_body_x_m", max),
            "max_body_x_span_m": _agg("max_body_x_span_m", max),
            "body_back_lean_blocks": sorted(back_lean_any),
            "max_non_nav_base_travel_m": _agg("max_non_nav_base_travel_m", max),
            "saturated_joints_seen": sorted(sat_all),
        },
        "trials": [dict(t) for t in trials],
    }


def _format_trial_line(t: Mapping[str, Any], total: int) -> str:
    idx = t.get("trial", 0)
    seed = t.get("seed")
    st = t.get("status", "FAIL")
    dt = t.get("duration_s", 0.0)
    parts = [f"[verify] Trial {idx}/{total} (seed={seed}): {st:4s} {dt:5.1f}s"]
    if t.get("max_slip_pos_mm") is not None:
        parts.append(f"slip={t['max_slip_pos_mm']:.1f}mm/{t.get('max_slip_ori_deg') or 0.0:.1f}d")
    if t.get("min_j67_margin_deg") is not None:
        parts.append(f"j67>={t['min_j67_margin_deg']:.1f}d")
    if t.get("min_body_x_m") is not None and t.get("max_body_x_m") is not None:
        parts.append(f"bx=[{t['min_body_x_m']:+.2f},{t['max_body_x_m']:+.2f}]")
    if t.get("max_non_nav_base_travel_m") is not None:
        parts.append(f"base_d={t['max_non_nav_base_travel_m']:.3f}m")
    if st != "PASS" and t.get("failures"):
        f0 = t["failures"][0]
        parts.append(f"| {f0.get('phase') or f0.get('task_key')} [{f0.get('failure_code')}] {f0.get('summary')}")
    return "  ".join(parts)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="motion-verify",
        description="P2 closed-loop real-physics verification & perturbation stress-test harness.",
    )
    p.add_argument("--workspace", type=str, default=".", help="Project workspace directory (default: .)")
    p.add_argument("--robot", type=str, default=None, help="Robot key (auto-selected if single robot)")
    p.add_argument("--task-key", type=str, required=True, help="Task or chain key to verify")
    p.add_argument("--scene", type=str, default=None, help="Optional scene preset (e.g. angle180)")
    p.add_argument("--trials", type=int, default=3, help="Number of simulation trials (default: 3)")
    p.add_argument(
        "--restore-state",
        type=str,
        default=None,
        help="World state JSON (rac.world_state.v1) OR live run report.json to restore before each trial",
    )
    p.add_argument(
        "--state-field",
        choices=("auto", "end", "start"),
        default="auto",
        help="When --restore-state is a report.json, pick world_state_end or world_state_start (default: auto->end)",
    )
    p.add_argument("--perturb-xy", type=float, default=0.0, help="Uniform random XY perturbation in meters (default: 0.0)")
    p.add_argument("--perturb-yaw", type=float, default=0.0, help="Uniform random yaw perturbation in degrees (default: 0.0)")
    p.add_argument("--seed", type=int, default=0, help="Base RNG seed; trial k uses seed+k (default: 0)")
    p.add_argument("--no-reset", action="store_true", default=False, help="Pass --no-reset to motion-generation")
    p.add_argument(
        "--sim",
        type=str,
        default="isaac",
        choices=("auto", "motrix", "motrix-headless", "isaac", "isaac-headless", "isaac-newton", "isaac-newton-headless"),
        help="Simulator mode passed to motion-generation (default: isaac)",
    )
    p.add_argument("--no-keep-sim", action="store_true", default=False, help="Allow motion-generation to shut down sim after trial")
    p.add_argument(
        "--no-ensure-ros2-stack",
        action="store_true",
        default=False,
        help="Skip ROS 2 stack auto-launch (attach to already-running stack)",
    )
    p.add_argument("--min-pass-rate", type=float, default=1.0, help="Minimum pass rate [0..1] for exit 0 (default: 1.0)")
    p.add_argument("--stop-on-fail", action="store_true", default=False, help="Stop immediately after first failing trial")
    p.add_argument("--timeout", type=float, default=180.0, help="Per-trial timeout in seconds (default: 180)")
    p.add_argument("--out", type=str, default=None, help="Output verification report JSON path")
    p.add_argument("--dry-run-cmd", action="store_true", default=False, help="Print trial commands without executing")
    p.add_argument("--json", action="store_true", default=False, help="Print JSON summary to stdout")
    p.add_argument("-v", "--verbose", action="store_true", default=False, help="Verbose motion-generation output")
    p.add_argument(
        "--judge-mode",
        choices=("async", "blocking", "off"),
        default=None,
        help="Judge mode passed to motion-generation (default: task YAML, async)",
    )
    p.add_argument(
        "--rejudge",
        default=None,
        help="Offline mode: re-judge a Pass-1 take dir (see motion-verify --rejudge DIR --help)",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if any(a == "--rejudge" or a.startswith("--rejudge=") for a in raw_argv):
        from robot_action_composer.cli.rejudge_main import main as rejudge_main

        return rejudge_main(raw_argv)
    args = _parse_args(argv)
    ws = Path(args.workspace).expanduser().resolve()
    n_trials = max(1, int(args.trials))
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    scene_tag = args.scene or "default"
    run_root = ws / ".diag" / "verify" / f"{ts}_{args.task_key}_{scene_tag}"
    out_path = Path(args.out).expanduser().resolve() if args.out else (run_root / "verify_report.json")

    restore_path: Path | None = None
    if args.restore_state:
        state_obj = load_world_state(args.restore_state, state_field=args.state_field)
        run_root.mkdir(parents=True, exist_ok=True)
        restore_path = save_world_state(run_root / "restored_state.json", state_obj)
        print(
            f"[verify] Loaded restore state ({state_obj.get('source', 'file')}, "
            f"{len(state_obj.get('bodies') or ())} bodies) -> {restore_path}"
        )

    trials: list[dict[str, Any]] = []
    for k in range(n_trials):
        trial_no = k + 1
        trial_seed = int(args.seed) + k
        trial_diag = run_root / f"trial_{trial_no:02d}"
        cmd = build_trial_command(
            python_exe=sys.executable,
            workspace=ws,
            task_key=args.task_key,
            scene=args.scene,
            robot=args.robot,
            diag_dir=trial_diag,
            restore_state=restore_path,
            perturb_xy=float(args.perturb_xy),
            perturb_yaw=float(args.perturb_yaw),
            perturb_seed=trial_seed,
            no_reset=bool(args.no_reset),
            sim=str(args.sim),
            keep_sim=not bool(args.no_keep_sim),
            no_ensure_ros2_stack=bool(args.no_ensure_ros2_stack),
            verbose=bool(args.verbose),
            judge_mode=args.judge_mode,
        )
        if args.dry_run_cmd:
            print(f"[verify:dry-run] trial {trial_no}/{n_trials}: {' '.join(cmd)}")
            continue

        trial_diag.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(ws),
                capture_output=True,
                text=True,
                timeout=float(args.timeout),
                check=False,
            )
            rc = int(proc.returncode)
            stdout_txt = proc.stdout or ""
            stderr_txt = proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            rc = 124
            stdout_txt = (exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
            stderr_txt = (exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")) + "\n[verify] trial timed out"
        dt_s = time.monotonic() - t0
        (trial_diag / "stdout.log").write_text(stdout_txt, encoding="utf-8")
        (trial_diag / "stderr.log").write_text(stderr_txt, encoding="utf-8")

        reports = _collect_trial_reports(trial_diag)
        summary = summarize_trial(
            trial_index=trial_no,
            seed=trial_seed,
            returncode=rc,
            duration_s=dt_s,
            reports=reports,
            stderr_tail="\n".join((stderr_txt or stdout_txt).splitlines()[-20:]),
        )
        trials.append(summary)
        print(_format_trial_line(summary, n_trials), flush=True)
        if args.stop_on_fail and summary["status"] != "PASS":
            break

    if args.dry_run_cmd:
        return 0

    agg = aggregate_verify_trials(
        trials,
        task_key=args.task_key,
        scene=args.scene,
        min_pass_rate=float(args.min_pass_rate),
        perturb_xy=float(args.perturb_xy),
        perturb_yaw=float(args.perturb_yaw),
        restore_state=str(args.restore_state) if args.restore_state else None,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8")

    ms = agg["metrics_summary"]
    print(
        f"\n[verify] {agg['task_key']}[{scene_tag}] -> {agg['status']} "
        f"({agg['trials_passed']}/{agg['trials_run']} PASS, rate={agg['pass_rate']*100:.0f}%)"
    )
    print(
        f"  metrics: mean_dt={ms['mean_duration_s']}s "
        f"max_slip={ms['max_slip_pos_mm']}mm/{ms['max_slip_ori_deg']}d "
        f"min_j67={ms['min_j67_margin_deg']}d "
        f"body_x=[{ms['min_body_x_m']},{ms['max_body_x_m']}] span={ms['max_body_x_span_m']}m "
        f"max_base_d={ms['max_non_nav_base_travel_m']}m"
    )
    if ms["body_back_lean_blocks"]:
        print(f"  back_lean: {', '.join(ms['body_back_lean_blocks'])}")
    if agg["failure_counts"]:
        print(f"  failures: {agg['failure_counts']}")
    print(f"  report: {out_path}")
    if args.json:
        print(json.dumps(agg, ensure_ascii=False))
    return 0 if agg["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
