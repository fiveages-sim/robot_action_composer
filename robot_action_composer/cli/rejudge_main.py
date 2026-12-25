"""``motion-verify --rejudge <take_dir>``: offline judge on a Pass-1 recording (no physics re-run)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import yaml

from robot_action_composer.task_runtime.judge import TaskJudgeRule, resolve_task_judge_spec
from robot_action_composer.task_runtime.judge_rejudge import discover_take_reports, rejudge_take


def _parse_overrides(items: Sequence[str] | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for raw in items or ():
        key, sep, val = str(raw).partition("=")
        rule, dot, param = key.partition(".")
        if not sep or not dot or not rule or not param:
            raise SystemExit(f"--set expects <rule>.<param>=<value>, got {raw!r}")
        out.setdefault(rule.strip(), {})[param.strip()] = yaml.safe_load(val)
    return out


def _load_task_rules(paths: Sequence[str] | None, scene: str) -> dict[tuple[str, str], TaskJudgeRule]:
    rules: dict[tuple[str, str], TaskJudgeRule] = {}
    for p in paths or ():
        entry = yaml.safe_load(Path(p).expanduser().read_text(encoding="utf-8")) or {}
        task_key = str(entry.get("task_key") or Path(p).stem)
        spec = resolve_task_judge_spec(entry, scene=scene)
        for r in spec.rules:
            rules[(task_key, r.name)] = r
    return rules


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="motion-verify --rejudge",
        description="Re-evaluate place/rotation judge rules offline from a Pass-1 take (stage_track.npz + cues.json).",
    )
    p.add_argument("--rejudge", dest="take_dir", required=True, help="Pass-1 take directory")
    p.add_argument("--reports", nargs="*", default=None, help="Online report.json files (default: auto-discover)")
    p.add_argument("--reports-dir", default=None, help="Directory to search for report.json (default: <project>/.diag/runs)")
    p.add_argument("--task-yaml", action="append", default=None, help="Use current rule params from task YAML (repeatable)")
    p.add_argument("--scene", default="default", help="Scene preset for --task-yaml rule resolution")
    p.add_argument("--set", dest="overrides", action="append", default=None, help="Override <rule>.<param>=<value>")
    p.add_argument("--sample-hz", type=float, default=None, help="Offline window sampling rate (default: rule settle_poll_s)")
    p.add_argument("--out", default=None, help="Output JSON (default: <take_dir>/rejudge_report.json)")
    p.add_argument("--json", action="store_true", default=False, help="Print JSON to stdout")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    take = Path(args.take_dir).expanduser().resolve()
    if args.reports:
        reports = []
        for rp in args.reports:
            data = json.loads(Path(rp).expanduser().read_text(encoding="utf-8"))
            data["_report_path"] = str(rp)
            reports.append(data)
    else:
        reports = discover_take_reports(take, args.reports_dir)
    if not reports:
        print(f"[rejudge] no report.json with judge_trace found for take {take} (async judge required)")
        return 2
    result = rejudge_take(
        take,
        reports,
        rule_overrides=_parse_overrides(args.overrides),
        task_rules=_load_task_rules(args.task_yaml, args.scene),
        sample_hz=args.sample_hz,
    )
    result["reports"] = [r.get("_report_path") for r in reports]
    out = Path(args.out).expanduser() if args.out else take / "rejudge_report.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in result["rules"]:
        off = r.get("offline_status") or "-"
        on = r.get("online_status") or "-"
        st = r.get("settle") or {}
        settle_s = f" settle={st.get('reason')}@{st.get('waited_s')}s" if st else ""
        mark = " *CHANGED*" if r.get("changed") else ""
        print(f"[rejudge] {r.get('task_key')}.{r['rule']:<24} online={on:<4} offline={off:<4}{settle_s}{mark}")
    print(
        f"[rejudge] status={result['status']} rejudged={result['rules_rejudged']}/{result['rules_total']} "
        f"changed={result['rules_changed']} -> {out}"
    )
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["status"] != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
