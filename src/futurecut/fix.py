"""Conservative autofixes. Only mechanical, semantics-preserving edits.

Anything that changes modeling decisions (split order, thresholds, group
splits) is NEVER auto-fixed: the Agent Skill or a human does that with
context. `--fix` handles the three edits that are always what the author
meant once the leak is pointed out.
"""
from __future__ import annotations

import re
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


def fix_source(source: str) -> tuple[str, list[str]]:
    applied: list[str] = []
    for pattern, replacement, rule in FIXES:
        source, count = pattern.subn(replacement, source)
        applied.extend([rule] * count)
    return source, applied


def fix_path(path: Path, dry_run: bool = False) -> list[tuple[str, list[str]]]:
    """Apply autofixes under path. Returns [(file, [rules fixed])]."""
    files = [path] if path.is_file() else sorted(path.rglob("*.py"))
    results = []
    for file in files:
        if any(part in {".git", ".venv", "__pycache__"} for part in file.parts):
            continue
        original = file.read_text(encoding="utf-8", errors="replace")
        fixed, applied = fix_source(original)
        if applied:
            results.append((str(file), applied))
            if not dry_run:
                file.write_text(fixed, encoding="utf-8")
    return results
