from __future__ import annotations

import argparse
import fnmatch
import hashlib
import html as html_mod
import json
import re
import sys
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from . import __version__
from .data_checks import check_split
from .findings import CONFIDENCE_ORDER, SEVERITY_ORDER, Finding
from .rules import RULES
from .fix import fix_path
from .remote import is_remote, scan_remote
from .scanner import scan_path

ICON = {"high": "✗", "medium": "!", "low": "·"}
FORMATS = ("text", "json", "markdown", "sarif", "github", "html", "junit")

DEMO_SOURCE = '''"""Planted leaks for `futurecut demo`."""
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


def extract(signal, fs=250):
    sos = butter(4, [0.5, 40], btype="bandpass", fs=fs, output="sos")
    cleaned = sosfiltfilt(sos, signal)              # non-causal filter
    window = cleaned[int(270 * fs):int(300 * fs)]   # window cut AFTER
    return window.mean()


def main(X, y, patient_id):
    X = StandardScaler().fit_transform(X)           # fitted before split
    X, y = SMOTE(random_state=42).fit_resample(X, y)
    return train_test_split(X, y, test_size=0.2)    # random split, grouped data
'''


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


def render_sarif(findings: list[Finding]) -> str:
    level = {"high": "error", "medium": "warning", "low": "note"}
    rules = []
    for rule_id in sorted({f.rule for f in findings}):
        meta = RULES.get(rule_id, {})
        rules.append({
            "id": rule_id,
            "name": meta.get("name", rule_id),
            "shortDescription": {"text": meta.get("summary", rule_id)},
            "help": {"text": meta.get("fix", "")},
            "defaultConfiguration": {"level": level.get(meta.get("severity", "medium"), "warning")},
        })
    results = []
    for f in findings:
        results.append({
            "ruleId": f.rule,
            "level": level[f.severity],
            "message": {"text": f"{f.title}. {f.evidence} Fix: {f.fix}"},
            "locations": [{
                "physicalLocation": {
                    "artifactLocation": {"uri": f.path},
                    "region": {"startLine": max(f.line, 1)},
                }
            }],
        })
    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": {"driver": {
                "name": "FutureCut",
                "version": __version__,
                "informationUri": "https://github.com/AM-mirzanejad/FutureCut",
                "rules": rules,
            }},
            "results": results,
        }],
    }
    return json.dumps(sarif, indent=2)


def _gh_escape(value: str, prop: bool = False) -> str:
    out = value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    out = out.replace("::", "%3A%3A")
    if prop:
        out = out.replace(":", "%3A").replace(",", "%2C")
    return out


def render_github(findings: list[Finding]) -> str:
    kind = {"high": "error", "medium": "warning", "low": "notice"}
    lines = []
    for f in findings:
        lines.append(
            f"::{kind[f.severity]} file={_gh_escape(f.path, prop=True)},"
            f"line={max(f.line, 1)},"
            f"title={_gh_escape(f'FutureCut {f.rule}', prop=True)}::"
            f"{_gh_escape(f.title)}. Fix: {_gh_escape(f.fix)}"
        )
    return "\n".join(lines) if lines else "FutureCut: no leakage patterns found."


def render_html(findings: list[Finding]) -> str:
    rows = "\n".join(
        "<tr>"
        f"<td>{html_mod.escape(f.severity.upper())}</td>"
        f"<td>{html_mod.escape(f.rule)}</td>"
        f"<td>{html_mod.escape(f.path)}:{f.line}</td>"
        f"<td><strong>{html_mod.escape(f.title)}</strong><br>"
        f"<code>{html_mod.escape(f.evidence)}</code><br>"
        f"Fix: {html_mod.escape(f.fix)}</td></tr>"
        for f in findings
    ) or '<tr><td colspan="4">No leakage patterns found. That is not proof the evaluation is honest.</td></tr>'
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>FutureCut report</title><style>"
        "body{font-family:system-ui,sans-serif;margin:2rem;background:#0d1117;color:#e6edf3}"
        "table{border-collapse:collapse;width:100%}td,th{border:1px solid #30363d;"
        "padding:.5rem;text-align:left;vertical-align:top}code{color:#f0883e}</style></head>"
        "<body><h1>✂️ FutureCut report</h1>"
        "<p>Your features saw the future. Cut it out.</p>"
        f"<table><tr><th>Severity</th><th>Rule</th><th>Where</th><th>Finding</th></tr>{rows}</table>"
        "</body></html>"
    )


def _xml_clean(value: str) -> str:
    return "".join(
        ch if (ch in "\t\n\r" or ord(ch) >= 0x20) else "\ufffd"
        for ch in value
    )


def render_junit(findings: list[Finding]) -> str:
    cases = []
    for f in findings:
        cases.append(
            f'<testcase classname="futurecut.{f.rule}" name="{xml_escape(_xml_clean(f.path))}:{f.line}">'
            f'<failure message="{xml_escape(_xml_clean(f.title))}">'
            f"{xml_escape(_xml_clean(f.evidence))} Fix: {xml_escape(_xml_clean(f.fix))}</failure></testcase>"
        )
    if not cases:
        cases.append('<testcase classname="futurecut" name="clean"/>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<testsuite name="futurecut" tests="{len(cases)}" failures="{len(findings)}">'
        + "".join(cases) + "</testsuite>"
    )


RENDERERS = {
    "text": render_text,
    "markdown": render_markdown,
    "sarif": render_sarif,
    "github": render_github,
    "html": render_html,
    "junit": render_junit,
}


def _load_config(start: Path) -> dict:
    """Read [tool.futurecut] from the nearest pyproject.toml (stdlib only)."""
    for parent in [start, *start.parents]:
        candidate = parent / "pyproject.toml"
        if candidate.is_file():
            try:
                import tomllib  # Python 3.11+

                data = tomllib.loads(candidate.read_text(encoding="utf-8"))
                return data.get("tool", {}).get("futurecut", {}) or {}
            except Exception:
                text = candidate.read_text(encoding="utf-8", errors="replace")
                section = re.search(r"\[tool\.futurecut\](.*?)(?:\n\[|\Z)", text, re.S)
                config: dict = {}
                if section:
                    for key in ("ignore", "exclude", "select"):
                        m = re.search(rf"{key}\s*=\s*\[(.*?)\]", section.group(1), re.S)
                        if m:
                            config[key] = re.findall(r'"([^"]+)"', m.group(1))
                    m = re.search(r'fail-on\s*=\s*"([^"]+)"', section.group(1))
                    if m:
                        config["fail-on"] = m.group(1)
                return config
    return {}


def _baseline_key(f: Finding) -> str:
    digest = hashlib.sha256(
        " ".join(f.evidence.split()).encode("utf-8", "replace")
    ).hexdigest()[:16]
    return f"{f.rule}|{f.path}|{digest}"


def _emit(findings: list[Finding], fmt: str, fail_on: str, output: str | None) -> int:
    findings.sort(key=lambda f: (-SEVERITY_ORDER[f.severity], f.path, f.line))
    if fmt == "json":
        text = json.dumps([f.to_dict() for f in findings], indent=2)
    else:
        text = RENDERERS[fmt](findings)
    if output:
        try:
            Path(output).write_text(text + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"futurecut: cannot write output: {exc}", file=sys.stderr)
            return 2
        print(f"FutureCut: wrote {len(findings)} finding(s) to {output}")
    else:
        print(text)
    if fail_on == "never":
        return 0
    if fail_on not in SEVERITY_ORDER:
        print(f"futurecut: invalid fail-on value: {fail_on}", file=sys.stderr)
        return 2
    threshold = SEVERITY_ORDER[fail_on]
    return 1 if any(SEVERITY_ORDER[f.severity] >= threshold for f in findings) else 0


def _filter(findings, select, ignore, exclude):
    if select:
        findings = [f for f in findings if f.rule in select]
    if ignore:
        findings = [f for f in findings if f.rule not in ignore]
    if exclude:
        findings = [
            f for f in findings
            if not any(fnmatch.fnmatch(f.path, pat) for pat in exclude)
        ]
    return findings


def _init(root: Path) -> int:
    """Write pyproject config snippet, CI workflow and pre-commit config."""
    created = []
    workflow = root / ".github" / "workflows" / "futurecut.yml"
    if not workflow.exists():
        workflow.parent.mkdir(parents=True, exist_ok=True)
        workflow.write_text(
            "name: FutureCut leakage audit\n"
            "on: [push, pull_request]\n"
            "permissions:\n  contents: read\n"
            "jobs:\n  futurecut:\n    runs-on: ubuntu-latest\n"
            "    steps:\n      - uses: actions/checkout@v4\n"
            f"      - uses: AM-mirzanejad/FutureCut@v{__version__}\n"
            "        with:\n          path: .\n          fail-on: high\n",
            encoding="utf-8")
        created.append(str(workflow))
    precommit = root / ".pre-commit-config.yaml"
    if not precommit.exists():
        precommit.write_text(
            "repos:\n  - repo: https://github.com/AM-mirzanejad/FutureCut\n"
            f"    rev: v{__version__}\n    hooks:\n      - id: futurecut\n",
            encoding="utf-8")
        created.append(str(precommit))
    print("FutureCut init:")
    for path in created:
        print(f"  created {path}")
    if not created:
        print("  everything already in place")
    print("  add to pyproject.toml if you want config:\n"
          "    [tool.futurecut]\n    fail-on = \"high\"")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="futurecut",
        description="Your features saw the future. Cut it out. "
                    "Causality-first leakage audit for signal & ML code.",
    )
    parser.add_argument("--version", action="version", version=f"futurecut {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--format", choices=FORMATS, default="text")
        p.add_argument("--fail-on", choices=("high", "medium", "never"), default=None)
        p.add_argument("--min-confidence", choices=("high", "medium", "low"),
                       default="low",
                       help="drop findings below this confidence")
        p.add_argument("--output", help="write the report to this file")
        p.add_argument("--select", help="comma-separated rule ids to run, e.g. FC001,FC006")
        p.add_argument("--ignore", help="comma-separated rule ids to skip")
        p.add_argument("--exclude", action="append", default=[],
                       help="glob of paths to exclude (repeatable)")

    p_scan = sub.add_parser("scan", help="scan Python files / notebooks / a repo")
    p_scan.add_argument("paths", nargs="+", help="files or directories")
    common(p_scan)
    p_scan.add_argument("--baseline", help="JSON baseline of known findings to suppress")
    p_scan.add_argument("--fix", action="store_true",
                        help="apply conservative autofixes (centered rolling, "
                             "backward fill, merge_asof direction)")
    p_scan.add_argument("--dry-run", action="store_true",
                        help="with --fix: show what would change, write nothing")
    p_scan.add_argument("--write-baseline", help="write current findings as a baseline JSON")

    p_data = sub.add_parser("data", help="check a train/test CSV split")
    p_data.add_argument("train")
    p_data.add_argument("test")
    p_data.add_argument("--target")
    p_data.add_argument("--group", help="entity column that must not overlap")
    p_data.add_argument("--time", help="timestamp column; test must start after train ends")
    common(p_data)

    sub.add_parser("rules", help="list all rules")
    p_explain = sub.add_parser("explain", help="explain one rule, e.g. FC001")
    p_explain.add_argument("rule")
    sub.add_parser("demo", help="scan a planted leaky pipeline (60-second tour)")
    sub.add_parser("mcp", help="run as an MCP server on stdio for AI agents")
    sub.add_parser("lsp", help="run as an LSP server on stdio for editors")
    p_init = sub.add_parser("init", help="scaffold FutureCut config + CI + pre-commit")
    p_init.add_argument("path", nargs="?", default=".")

    args = parser.parse_args(argv)

    if args.command == "lsp":
        from .lsp import serve as lsp_serve

        return lsp_serve()
    if args.command == "init":
        return _init(Path(args.path))
    if args.command == "mcp":
        from .mcp_server import serve

        return serve()
    if args.command == "rules":
        for rule_id, meta in RULES.items():
            print(f"{rule_id}  [{meta['severity']}]  {meta['name']}")
            print(f"    {meta['summary']}")
        return 0
    if args.command == "explain":
        meta = RULES.get(args.rule.upper())
        if not meta:
            print(f"futurecut: unknown rule {args.rule}", file=sys.stderr)
            return 2
        print(f"{args.rule.upper()} — {meta['name']} [{meta['severity']}]")
        print(f"\n{meta['summary']}\n\nFix: {meta['fix']}")
        print("\nSuppress a reviewed finding with: "
              f"# futurecut: ignore {args.rule.upper()}  (add your reason)")
        return 0
    if args.command == "demo":
        with tempfile.TemporaryDirectory() as tmp:
            demo = Path(tmp) / "leaky_demo.py"
            demo.write_text(DEMO_SOURCE, encoding="utf-8")
            findings = scan_path(demo)
            for f in findings:
                f.path = "leaky_demo.py"
            print("FutureCut demo — a pipeline that looks clean and is not:\n")
            return _emit(findings, "text", "never", None)

    config = _load_config(Path.cwd())
    select = set(args.select.split(",")) if args.select else set(config.get("select", []))
    ignore = set(args.ignore.split(",")) if args.ignore else set(config.get("ignore", []))
    exclude = list(args.exclude) + list(config.get("exclude", []))
    fail_on = args.fail_on or config.get("fail-on", "high")

    if args.command == "scan":
        if args.fix:
            for raw in args.paths:
                for file, applied in fix_path(Path(raw), dry_run=args.dry_run):
                    verb = "would fix" if args.dry_run else "fixed"
                    print(f"{verb} {', '.join(applied)} in {file}")
            if args.dry_run:
                return 0
        findings: list[Finding] = []
        for raw in args.paths:
            if is_remote(raw):
                findings.extend(scan_remote(raw))
                continue
            path = Path(raw)
            if not path.exists():
                print(f"futurecut: no such path: {raw}", file=sys.stderr)
                return 2
            findings.extend(scan_path(path))
        findings = _filter(findings, select, ignore, exclude)
        findings = [f for f in findings
                    if CONFIDENCE_ORDER[f.confidence]
                    >= CONFIDENCE_ORDER[args.min_confidence]]
        for f in findings:
            override = (config.get("severity") or {}).get(f.rule)
            if override in SEVERITY_ORDER:
                f.severity = override
        if args.write_baseline:
            Path(args.write_baseline).write_text(
                json.dumps([_baseline_key(f) for f in findings], indent=2),
                encoding="utf-8",
            )
            print(f"FutureCut: baseline with {len(findings)} finding(s) "
                  f"written to {args.write_baseline}")
            return 0
        if args.baseline:
            try:
                known = set(json.loads(
                    Path(args.baseline).read_text(encoding="utf-8")))
            except (OSError, ValueError) as exc:
                print(f"futurecut: cannot read baseline: {exc}",
                      file=sys.stderr)
                return 2
            findings = [f for f in findings if _baseline_key(f) not in known]
        return _emit(findings, args.format, fail_on, args.output)

    try:
        findings = check_split(
            Path(args.train), Path(args.test),
            target=args.target, group=args.group, time=args.time,
        )
    except (OSError, ValueError) as exc:
        print(f"futurecut: cannot check split: {exc}", file=sys.stderr)
        return 2
    findings = _filter(findings, select, ignore, exclude)
    return _emit(findings, args.format, fail_on, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
