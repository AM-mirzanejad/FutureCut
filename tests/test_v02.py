"""v0.2 rules, formats and CLI surface."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from futurecut.cli import main, render_github, render_html, render_junit, render_sarif
from futurecut.findings import Finding
from futurecut.scanner import scan_source


def rules_of(source: str) -> set[str]:
    return {f.rule for f in scan_source("case.py", source)}


class NewRulesTest(unittest.TestCase):
    def test_bfill_is_future_leak(self):
        self.assertIn("FC002", rules_of("df = df.bfill()\n"))

    def test_whole_recording_normalization(self):
        src = (
            "signal = (signal - signal.mean()) / signal.std()\n"
            "window = signal[100:200]\n"
        )
        self.assertIn("FC012", rules_of(src))

    def test_augmentation_before_split(self):
        src = (
            "X_aug = augment_signals(X)\n"
            "X_train, X_test = train_test_split(X_aug, y)\n"
        )
        self.assertIn("FC013", rules_of(src))

    def test_target_encoding_groupby_transform(self):
        src = "df['enc'] = df.groupby('city')['label'].transform('mean')\n"
        self.assertIn("FC014", rules_of(src))

    def test_overlapping_windows_before_split(self):
        src = (
            "windows = create_windows(signal, size=256, step=32)\n"
            "train, test = train_test_split(windows, y)\n"
        )
        self.assertIn("FC015", rules_of(src))

    def test_resample_before_split(self):
        src = (
            "series = series.resample('1min').mean()\n"
            "train, test = train_test_split(series, y)\n"
        )
        self.assertIn("FC017", rules_of(src))

    def test_savgol_before_cut(self):
        src = (
            "smooth = savgol_filter(signal, 51, 3)\n"
            "window = smooth[100:200]\n"
        )
        self.assertIn("FC018", rules_of(src))

    def test_ica_before_split(self):
        src = (
            "components = FastICA(n_components=10).fit_transform(X)\n"
            "train, test = train_test_split(components, y)\n"
        )
        self.assertIn("FC019", rules_of(src))

    def test_merge_asof_forward(self):
        src = "merged = pd.merge_asof(events, features, on='ts', direction='forward')\n"
        self.assertIn("FC020", rules_of(src))

    def test_merge_asof_backward_is_clean(self):
        src = "merged = pd.merge_asof(events, features, on='ts', direction='backward')\n"
        self.assertNotIn("FC020", rules_of(src))

    def test_model_fit_on_test(self):
        self.assertIn("FC009", rules_of("model.fit(X_test, y_test)\n"))

    def test_clean_causal_pipeline_stays_clean(self):
        src = (
            "window = signal[:300]\n"
            "window = (window - window.mean()) / window.std()\n"
            "train, test = train_test_split(X, y, shuffle=False)\n"
        )
        self.assertEqual(rules_of(src), set())


class FormatsTest(unittest.TestCase):
    finding = Finding("FC001", "high", "a.py", 3, "Title", "evidence", "fix it")

    def test_sarif_is_valid_json_with_rule(self):
        data = json.loads(render_sarif([self.finding]))
        run = data["runs"][0]
        self.assertEqual(run["results"][0]["ruleId"], "FC001")
        self.assertEqual(run["tool"]["driver"]["rules"][0]["id"], "FC001")

    def test_github_annotation(self):
        self.assertIn("::error file=a.py,line=3", render_github([self.finding]))

    def test_html_and_junit_escape(self):
        f = Finding("FC002", "medium", "a.py", 1, "<b>x</b>", "e", "fix")
        self.assertNotIn("<b>x</b>", render_html([f]))
        self.assertIn("&lt;b&gt;", render_junit([f]))


class CliTest(unittest.TestCase):
    def run_cli(self, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(argv)
        return code, buf.getvalue()

    def test_rules_and_explain(self):
        code, out = self.run_cli(["rules"])
        self.assertEqual(code, 0)
        self.assertIn("FC001", out)
        code, out = self.run_cli(["explain", "FC012"])
        self.assertEqual(code, 0)
        self.assertIn("normalization", out.lower())

    def test_demo(self):
        code, out = self.run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertIn("FC001", out)

    def test_baseline_suppresses_known(self):
        with tempfile.TemporaryDirectory() as tmp:
            leaky = Path(tmp) / "leaky.py"
            leaky.write_text("df = df.bfill()\n")
            baseline = Path(tmp) / "baseline.json"
            code, _ = self.run_cli(["scan", str(leaky), "--write-baseline", str(baseline)])
            self.assertEqual(code, 0)
            code, out = self.run_cli(["scan", str(leaky), "--baseline", str(baseline)])
            self.assertEqual(code, 0)
            self.assertIn("no leakage", out)

    def test_ignore_and_select(self):
        with tempfile.TemporaryDirectory() as tmp:
            leaky = Path(tmp) / "leaky.py"
            leaky.write_text("df = df.bfill()\n")
            code, _ = self.run_cli(["scan", str(leaky), "--ignore", "FC002"])
            self.assertEqual(code, 0)
            code, _ = self.run_cli(["scan", str(leaky), "--select", "FC001"])
            self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
