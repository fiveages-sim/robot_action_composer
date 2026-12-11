"""Structured, concise-by-default console logging for task_runtime execution."""

from __future__ import annotations

from collections.abc import Sequence
import os
import re

_VERBOSE_OVERRIDE: bool | None = None
_BLOCK_IDX_RE = re.compile(r"^\s*block\s+(\d+)/(\d+)(.*)$")


def set_verbose(enabled: bool | None) -> None:
    """Explicitly override runtime verbosity (``None`` defers to env vars)."""
    global _VERBOSE_OVERRIDE
    _VERBOSE_OVERRIDE = enabled


def is_verbose() -> bool:
    """Return True when verbose/debug runtime logs are enabled."""
    if _VERBOSE_OVERRIDE is not None:
        return bool(_VERBOSE_OVERRIDE)
    if os.environ.get("RAC_VERBOSE", "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    if os.environ.get("RAC_LOG_LEVEL", "").strip().lower() in ("debug", "verbose"):
        return True
    return False


def short_prim(path: str, *, segments: int = 2) -> str:
    """Compact ``/World/a/b/c`` down to its trailing ``segments`` components."""
    parts = [p for p in str(path or "").strip("/").split("/") if p]
    if not parts:
        return ""
    if segments <= 0 or len(parts) <= segments:
        return "/".join(parts)
    return "/".join(parts[-segments:])


def fmt_xyz(xyz: Sequence[float], *, precision: int = 3) -> str:
    """Format a 3D vector concisely as ``(x, y, z)``."""
    return f"({float(xyz[0]):.{precision}f}, {float(xyz[1]):.{precision}f}, {float(xyz[2]):.{precision}f})"


def compact_idx_label(idx_label: str) -> str:
    """Compact ``block 5/18`` -> `` 5/18`` while preserving parallel sub-indices."""
    raw = str(idx_label or "").strip()
    m = _BLOCK_IDX_RE.match(raw)
    if not m:
        return raw
    num_s, den_s, suffix = m.group(1), m.group(2), m.group(3)
    return f"{num_s.rjust(len(den_s))}/{den_s}{suffix}"


def log_block_header(
    runner_prefix: str,
    idx_label: str,
    *,
    block_id: str | None,
    skill: str,
    extra: str = "",
) -> None:
    """Print one scannable header line before executing a queue block."""
    compact = compact_idx_label(idx_label)
    bid = str(block_id or "").strip()
    title = f"{bid} ({skill})" if bid else str(skill)
    suffix = f" {extra}" if extra else ""
    print(f"[{runner_prefix} {compact}] {title}{suffix}")


def log_sub(msg: str) -> None:
    """Print an indented single-line skill summary nested under its block."""
    print(f"  {msg}")


def log_warn(msg: str) -> None:
    """Print an indented warning line nested under the current block."""
    print(f"  [WARN] {msg}")


def log_detail(msg: str) -> None:
    """Print low-level debug telemetry only when verbose mode is active."""
    if is_verbose():
        print(f"    [debug] {msg}")
