"""Use FutureCut inside your own test suite.

    from futurecut.testing import assert_no_leakage

    def test_pipeline_is_honest():
        assert_no_leakage("src/training/")

Also registered as a pytest plugin: the `futurecut` fixture returns the
same assertion helper.
"""
from __future__ import annotations

from pathlib import Path

from .findings import SEVERITY_ORDER
from .scanner import scan_path


def assert_no_leakage(path: str | Path, fail_on: str = "high") -> None:
    findings = [
        f for f in scan_path(Path(path))
        if SEVERITY_ORDER[f.severity] >= SEVERITY_ORDER[fail_on]
    ]
    if findings:
        lines = [
            f"{f.rule} {f.path}:{f.line} — {f.title} (fix: {f.fix})"
            for f in findings
        ]
        raise AssertionError(
            "FutureCut found leakage patterns:\n" + "\n".join(lines)
        )


try:  # pytest is optional; FutureCut itself stays dependency-free.
    import pytest

    @pytest.fixture
    def futurecut():
        return assert_no_leakage
except ImportError:  # pragma: no cover
    pass
