"""Conservative autofixes. Only mechanical, semantics-preserving edits.

Anything that changes modeling decisions (split order, thresholds, group
splits) is NEVER auto-fixed: the Agent Skill or a human does that with
context. `--fix` handles the three edits that are always what the author
meant once the leak is pointed out.
"""
from __future__ import annotations

import io
import re
import tokenize
from pathlib import Path

FIXES = [
    # FC002 centered rolling -> trailing window
    (re.compile(r"(\.rolling\([^)]*?),\s*center\s*=\s*True"), r"\1", "FC002"),
    (re.compile(r"(\.rolling\([^)]*?)center\s*=\s*True\s*,\s*"), r"\1", "FC002"),
    # FC002 backward fill -> forward fill
    (re.compile(r"\.bfill\(\)"), ".ffill()", "FC002"),
    (re.compile(r"(fillna\([^)]*?method\s*=\s*)['\"](?:bfill|backfill)['\"]"),
     r"\1'ffill'", "FC002"),
    # FC020 merge_asof from the future -> backward (point-in-time correct)
    (re.compile(r"(merge_asof\([^)]*?direction\s*=\s*)['\"](?:forward|nearest)['\"]"),
     r"\1'backward'", "FC020"),
]


def _protected_spans(source: str) -> list[tuple[int, int]]:
    """Char spans of string literals and comments: never edit inside."""
    spans = []
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in tokens:
            if tok.type in (tokenize.STRING, tokenize.COMMENT):
                start = offsets[tok.start[0] - 1] + tok.start[1]
                end = offsets[tok.end[0] - 1] + tok.end[1]
                spans.append((start, end))
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return [(0, len(source))]
    return spans


def fix_source(source: str) -> tuple[str, list[str]]:
    applied: list[str] = []
    for pattern, replacement, rule in FIXES:
        protected = _protected_spans(source)
        pieces, last, count = [], 0, 0
        for match in pattern.finditer(source):
            if any(s <= match.start() < e for s, e in protected):
                continue
            pieces.append(source[last:match.start()])
            pieces.append(match.expand(replacement))
            last = match.end()
            count += 1
        if count:
            pieces.append(source[last:])
            candidate = "".join(pieces)
            try:
                compile(candidate, "<futurecut-fix>", "exec")
            except SyntaxError:
                continue
            source = candidate
            applied.extend([rule] * count)
    return source, applied


def fix_path(path: Path, dry_run: bool = False) -> list[tuple[str, list[str]]]:
    """Apply autofixes under path. Returns [(file, [rules fixed])]."""
    files = [path] if path.is_file() else sorted(path.rglob("*.py"))
    results = []
    for file in files:
        if any(part in {".git", ".venv", "__pycache__"} for part in file.parts):
            continue
        try:
            original = file.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        fixed, applied = fix_source(original)
        if applied:
            results.append((str(file), applied))
            if not dry_run:
                file.write_text(fixed, encoding="utf-8")
    return results
