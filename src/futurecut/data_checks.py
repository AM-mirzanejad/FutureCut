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

    feature_cols = [c for c in columns if c != target]

    # DC005: near-duplicate rows (all but one feature identical).
    if len(feature_cols) >= 4 and not overlap:
        near = 0
        for drop in feature_cols:
            cols = [c for c in feature_cols if c != drop]
            train_sub = {_row_key(r, cols) for r in train}
            near = max(near, sum(1 for r in test if _row_key(r, cols) in train_sub))
        if near:
            findings.append(Finding(
                rule="DC005", severity="medium", path=label, line=0,
                title="Near-duplicate rows across train/test",
                evidence=f"{near} test row(s) match a train row on all but one "
                         f"feature column",
                fix="Check duplicated entities or overlapping windows; split "
                    "by entity or time.",
            ))

    # DC006: identical features, conflicting labels.
    if target and target in columns:
        train_labels: dict[tuple[str, ...], set[str]] = defaultdict(set)
        for r in train:
            train_labels[_row_key(r, feature_cols)].add((r.get(target) or "").strip())
        conflicts = sum(
            1 for r in test
            if _row_key(r, feature_cols) in train_labels
            and (r.get(target) or "").strip() not in train_labels[_row_key(r, feature_cols)]
        )
        if conflicts:
            findings.append(Finding(
                rule="DC006", severity="medium", path=label, line=0,
                title="Identical features with conflicting labels across the split",
                evidence=f"{conflicts} test row(s) duplicate train features "
                         f"but carry a different '{target}'",
                fix="Resolve label conflicts and deduplicate before splitting.",
            ))

    # DC007: distribution shift per numeric column (PSI).
    for col in feature_cols:
        if col == group or col == time:
            continue
        try:
            train_vals = sorted(float(r[col]) for r in train if r.get(col))
            test_vals = [float(r[col]) for r in test if r.get(col)]
        except (ValueError, TypeError):
            continue
        if len(train_vals) < 50 or len(test_vals) < 20:
            continue
        cuts = [train_vals[int(len(train_vals) * q / 10)] for q in range(1, 10)]
        if len(set(cuts)) < 5:
            continue

        def bucket(v: float) -> int:
            return sum(1 for c in cuts if v > c)

        train_counts = Counter(bucket(v) for v in train_vals)
        test_counts = Counter(bucket(v) for v in test_vals)
        psi = 0.0
        for b in range(10):
            p = max(train_counts.get(b, 0) / len(train_vals), 1e-4)
            q = max(test_counts.get(b, 0) / len(test_vals), 1e-4)
            psi += (q - p) * math.log(q / p)
        if psi >= 0.25:
            findings.append(Finding(
                rule="DC007", severity="medium", path=label, line=0,
                title=f"Train/test distribution shift in '{col}'",
                evidence=f"PSI = {psi:.2f} (>= 0.25 is a large shift)",
                fix="Check whether the split is representative. For time "
                    "data this may be real drift: report it, do not hide it.",
            ))

    # DC008: constant or ID-like columns.
    rows_all = train + test
    if len(rows_all) >= 20:
        for col in feature_cols:
            if col in (group, time):
                continue
            values = {(r.get(col) or "").strip() for r in rows_all}
            if len(values) == 1:
                findings.append(Finding(
                    rule="DC008", severity="low", path=label, line=0,
                    title=f"Column '{col}' is constant",
                    evidence=f"single value across {len(rows_all)} rows",
                    fix="Drop constant columns from features.",
                ))
            elif len(values) == len(rows_all):
                findings.append(Finding(
                    rule="DC008", severity="low", path=label, line=0,
                    title=f"Column '{col}' is unique per row (ID-like)",
                    evidence=f"{len(values)} distinct values in {len(rows_all)} rows",
                    fix="Drop ID-like columns; they encode identity/order, "
                        "not generalizable signal.",
                ))

    # DC009: duplicated/correlated feature pairs.
    numeric_cols = []
    for col in feature_cols:
        try:
            numeric_cols.append((col, [float(r[col]) for r in rows_all]))
        except (ValueError, TypeError, KeyError):
            continue
    for i in range(len(numeric_cols)):
        for j in range(i + 1, len(numeric_cols)):
            r = _correlation(numeric_cols[i][1], numeric_cols[j][1])
            if r is not None and abs(r) >= 0.99:
                findings.append(Finding(
                    rule="DC009", severity="low", path=label, line=0,
                    title=f"Features '{numeric_cols[i][0]}' and "
                          f"'{numeric_cols[j][0]}' are near-duplicates",
                    evidence=f"Pearson r = {r:.3f}",
                    fix="Keep one; verify the survivor exists at prediction time.",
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
