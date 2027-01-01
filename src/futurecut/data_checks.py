"""Data-level split checks on CSV files. Standard library only."""
from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

from .findings import Finding


def _read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def _row_key(row: dict[str, str], columns: list[str]) -> tuple[str, ...]:
    return tuple((row.get(c) or "").strip() for c in columns)


def _correlation(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 8:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    if den == 0:
        return None
    return num / den


def check_split(
    train_path: Path,
    test_path: Path,
    target: str | None = None,
    group: str | None = None,
    time: str | None = None,
) -> list[Finding]:
    findings: list[Finding] = []
    train_cols, train = _read(train_path)
    test_cols, test = _read(test_path)
    columns = [c for c in train_cols if c in test_cols]
    label = f"{train_path} vs {test_path}"

    # DC001: identical rows on both sides.
    train_keys = Counter(_row_key(r, columns) for r in train)
    overlap = sum(min(train_keys[k], 1) for k in {_row_key(r, columns) for r in test} if k in train_keys)
    if overlap:
        findings.append(Finding(
            rule="DC001", severity="high", path=label, line=0,
            title="Identical rows appear in both train and test",
            evidence=f"{overlap} distinct test row(s) also exist in train "
                     f"({len(test)} test rows, {len(train)} train rows)",
            fix="Deduplicate before splitting, or split by the entity that "
                "generates duplicate rows.",
        ))

    # DC002: group / entity overlap.
    if group and group in columns:
        train_groups = {(r.get(group) or "").strip() for r in train}
        test_groups = {(r.get(group) or "").strip() for r in test}
        shared = (train_groups & test_groups) - {""}
        if shared:
            findings.append(Finding(
                rule="DC002", severity="high", path=label, line=0,
                title=f"Group overlap on '{group}'",
                evidence=f"{len(shared)} of {len(test_groups)} test groups also "
                         f"appear in train (e.g. {sorted(shared)[:3]})",
                fix="Use a group-disjoint split (GroupShuffleSplit / "
                    "StratifiedGroupKFold) so no entity is on both sides.",
            ))

    # DC003: a feature that (nearly) is the target.
    if target and target in columns:
        rows = train + test
        for col in columns:
            if col == target or col == group:
                continue
            values = [(r.get(col) or "").strip() for r in rows]
            distinct = set(values)
            numeric = True
            for v in distinct:
                try:
                    float(v)
                except ValueError:
                    numeric = False
                    break
            # Categorical mapping check only: unique numeric values trivially
            # "determine" the label, so they go through correlation instead.
            if not numeric and 1 < len(distinct) <= 20 and len(distinct) * 2 <= len(rows):
                mapping: dict[str, set[str]] = defaultdict(set)
                for r, v in zip(rows, values):
                    mapping[v].add((r.get(target) or "").strip())
                if all(len(v) == 1 for v in mapping.values()):
                    findings.append(Finding(
                        rule="DC003", severity="high", path=label, line=0,
                        title=f"Feature '{col}' perfectly determines the target",
                        evidence=f"each of the {len(distinct)} values of '{col}' maps "
                                 f"to exactly one '{target}' value",
                        fix="This column is almost certainly derived from the label "
                            "or recorded after the outcome. Remove it, or prove it "
                            "exists at prediction time.",
                    ))
                    continue
            try:
                xs = [float(v) for v in values]
                ys = [float((r.get(target) or "").strip()) for r in rows]
            except ValueError:
                continue
            r = _correlation(xs, ys)
            if r is not None and abs(r) >= 0.98:
                findings.append(Finding(
                    rule="DC003", severity="high", path=label, line=0,
                    title=f"Feature '{col}' is almost perfectly correlated with the target",
                    evidence=f"Pearson r = {r:.3f} over {len(rows)} rows",
                    fix="Check whether this column is computed from the label or "
                        "measured after the outcome. If so, remove it.",
                ))

    # DC004: test period starts before train period ends.
    if time and time in columns:
        train_times = sorted((r.get(time) or "").strip() for r in train if r.get(time))
        test_times = sorted((r.get(time) or "").strip() for r in test if r.get(time))
        if train_times and test_times and test_times[0] < train_times[-1]:
            findings.append(Finding(
                rule="DC004", severity="high", path=label, line=0,
                title="Test period overlaps the training period",
                evidence=f"train ends {train_times[-1]}, test starts {test_times[0]}",
                fix="Split chronologically: every test timestamp after every "
                    "train timestamp (with a gap if labels look ahead).",
            ))
    return findings
