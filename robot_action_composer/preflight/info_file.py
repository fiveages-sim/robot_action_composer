"""Minimal reader for OCS2 boost ``.info`` task files.

Only the subset used by the preflight is supported: nested ``key { ... }`` blocks,
``key value`` leaves, ``(i,j) value`` matrix entries and ``[i] value`` list entries.
``;`` starts a comment outside quotes.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any


def _strip_comment(line: str) -> str:
    in_quote = False
    for idx, ch in enumerate(line):
        if ch == '"':
            in_quote = not in_quote
        elif ch == ";" and not in_quote:
            return line[:idx]
    return line


def _parse_value(raw: str) -> Any:
    val = raw.strip().rstrip(",").strip()
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return float(val)
    except ValueError:
        return val


def _tokenize_line(line: str) -> list[str]:
    """Split a comment-stripped line into tokens while keeping quoted strings and separating ``{``/``}``."""
    tokens: list[str] = []
    buf: list[str] = []
    in_quote = False
    for ch in line:
        if ch == '"':
            in_quote = not in_quote
            buf.append(ch)
        elif not in_quote and ch in ("{", "}"):
            if buf:
                tok = "".join(buf).strip()
                if tok:
                    tokens.append(tok)
                buf.clear()
            tokens.append(ch)
        elif not in_quote and ch.isspace():
            if buf:
                tok = "".join(buf).strip()
                if tok:
                    tokens.append(tok)
                buf.clear()
        else:
            buf.append(ch)
    if buf:
        tok = "".join(buf).strip()
        if tok:
            tokens.append(tok)
    return tokens


def parse_info_text(text: str) -> dict[str, Any]:
    """Parse boost INFO text into nested dicts (leaf values: float / bool / str)."""
    root: dict[str, Any] = {}
    stack: list[dict[str, Any]] = [root]
    pending: str | None = None
    for raw_line in text.splitlines():
        line = _strip_comment(raw_line).strip()
        if not line:
            continue
        toks = _tokenize_line(line)
        i = 0
        while i < len(toks):
            tok = toks[i]
            if tok == "{":
                node: dict[str, Any] = {}
                key = pending if pending is not None else f"_anon{len(stack[-1])}"
                stack[-1][key] = node
                stack.append(node)
                pending = None
                i += 1
            elif tok == "}":
                if len(stack) > 1:
                    stack.pop()
                pending = None
                i += 1
            elif i + 1 < len(toks) and toks[i + 1] == "{":
                pending = tok
                i += 1
            elif i + 1 < len(toks) and toks[i + 1] != "}":
                stack[-1][tok] = _parse_value(toks[i + 1])
                pending = None
                i += 2
            else:
                stack[-1][tok] = {}
                pending = tok
                i += 1
    return root


def load_info_file(path: str | Path) -> dict[str, Any]:
    return parse_info_text(Path(path).read_text(encoding="utf-8"))


def info_get(data: Mapping[str, Any], dotted: str, default: Any = None) -> Any:
    cur: Any = data
    for part in dotted.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return default
        cur = cur[part]
    return cur


def info_diag(block: Mapping[str, Any] | None) -> dict[int, float]:
    """``(i,i) v`` entries of a matrix block → ``{i: v}``."""
    out: dict[int, float] = {}
    if not isinstance(block, Mapping):
        return out
    for key, val in block.items():
        k = str(key).strip()
        if not (k.startswith("(") and k.endswith(")")):
            continue
        try:
            a, b = (int(x) for x in k[1:-1].split(","))
        except ValueError:
            continue
        if a == b and isinstance(val, (int, float)):
            out[a] = float(val)
    return out


def info_list(block: Mapping[str, Any] | None) -> list[Any]:
    """``[i] v`` entries → list ordered by i."""
    if not isinstance(block, Mapping):
        return []
    items: list[tuple[int, Any]] = []
    for key, val in block.items():
        k = str(key).strip()
        if k.startswith("[") and k.endswith("]"):
            try:
                items.append((int(k[1:-1]), val))
            except ValueError:
                continue
    return [v for _, v in sorted(items)]


__all__ = ["info_diag", "info_get", "info_list", "load_info_file", "parse_info_text"]
