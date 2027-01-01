"""Benchmark corpus: leaky cases must fire, clean cases must stay silent."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from futurecut.scanner import scan_path

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "leaky_pipeline.py": {"FC001", "FC003", "FC004", "FC006"},
    "leaky_finance.py": {"FC002", "FC010"},
    "leaky_tabular.py": {"FC013", "FC014"},
}


class BenchmarkTest(unittest.TestCase):
    def test_leaky_examples_fire(self):
        for name, expected in CASES.items():
            found = {f.rule for f in scan_path(ROOT / "examples" / name)}
            self.assertTrue(expected <= found, f"{name}: {expected} not in {found}")

    def test_clean_example_silent(self):
        self.assertEqual(scan_path(ROOT / "examples" / "clean_pipeline.py"), [])

    def test_own_source_is_clean(self):
        findings = scan_path(ROOT / "src")
        self.assertEqual(findings, [], f"FutureCut flags itself: {findings}")


if __name__ == "__main__":
    unittest.main()
