from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .data_checks import check_split
from .findings import SEVERITY_ORDER, Finding
from .scanner import scan_path

ICON = {"high": "✗", "medium": "!", "low": "·"}


def render_text(findings: list[Finding]) -> str:
    if not findings:
        return (
            "FutureCut: no leakage patterns found.\n"
            "That is not proof the evaluation is honest — it means these "
            "specific patterns are absent."
        )
    lines: list[str] = []
    for f in findings:
        where = f"{f.path}:{f.line}" if f.line else f.path
        lines.append(f"{ICON[f.severity]} [{f.severity.upper()}] {f.rule}  {where}")
        lines.append(f"    {f.title}")
        if f.evidence:
            lines.append(f"    evidence: {f.evidence}")
        lines.append(f"    fix: {f.fix}")
    counts = {s: sum(1 for f in findings if f.severity == s) for s in SEVERITY_ORDER}
    lines.append(
        f"\n{counts['high']} high, {counts['medium']} medium, "
        f"{counts['low']} low ({len(findings)} total)"
    )
    return "\n".join(lines)


def render_markdown(findings: list[Finding]) -> str:
    if not findings:
        return "# FutureCut report\n\nNo leakage patterns found.\n"
    out = ["# FutureCut report", ""]
    for f in findings:
        where = f"{f.path}:{f.line}" if f.line else f.path
        out.append(f"## [{f.severity.upper()}] {f.rule} — {f.title}")
        out.append(f"- Where: `{where}`")
        out.append(f"- Evidence: {f.evidence}")
        out.append(f"- Fix: {f.fix}")
        out.append("")
    return "\n".join(out)


def _emit(findings: list[Finding], fmt: str, fail_on: str) -> int:
    findings.sort(key=lambda f: (-SEVERITY_ORDER[f.severity], f.path, f.line))
    if fmt == "json":
        print(json.dumps([f.to_dict() for f in findings], indent=2))
    elif fmt == "markdown":
        print(render_markdown(findings))
    else:
        print(render_text(findings))
    if fail_on == "never":
        return 0
    threshold = SEVERITY_ORDER[fail_on]
    return 1 if any(SEVERITY_ORDER[f.severity] >= threshold for f in findings) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="futurecut",
        description="Your features saw the future. Cut it out. "
                    "Causality-first leakage audit for signal & ML code.",
    )
    parser.add_argument("--version", action="version", version=f"futurecut {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="scan Python files / notebooks / a repo")
    p_scan.add_argument("paths", nargs="+", help="files or directories")
    p_scan.add_argument("--format", choices=("text", "json", "markdown"), default="text")
    p_scan.add_argument("--fail-on", choices=("high", "medium", "never"), default="high")

    p_data = sub.add_parser("data", help="check a train/test CSV split")
    p_data.add_argument("train")
    p_data.add_argument("test")
    p_data.add_argument("--target")
    p_data.add_argument("--group", help="entity column that must not overlap, e.g. patient_id")
    p_data.add_argument("--time", help="timestamp column; test must start after train ends")
    p_data.add_argument("--format", choices=("text", "json", "markdown"), default="text")
    p_data.add_argument("--fail-on", choices=("high", "medium", "never"), default="high")

    args = parser.parse_args(argv)
    if args.command == "scan":
        findings: list[Finding] = []
        for raw in args.paths:
            path = Path(raw)
            if not path.exists():
                print(f"futurecut: no such path: {raw}", file=sys.stderr)
                return 2
            findings.extend(scan_path(path))
        return _emit(findings, args.format, args.fail_on)
    findings = check_split(
        Path(args.train), Path(args.test),
        target=args.target, group=args.group, time=args.time,
    )
    return _emit(findings, args.format, args.fail_on)


if __name__ == "__main__":
    raise SystemExit(main())
