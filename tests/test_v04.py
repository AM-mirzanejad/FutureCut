"""v0.4 rules + LSP + init."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from futurecut.cli import _init
from futurecut.lsp import handle
from futurecut.scanner import scan_source


def rules_of(source: str) -> set[str]:
    return {f.rule for f in scan_source("case.py", source)}


class V04RulesTest(unittest.TestCase):
    def test_expanding_includes_current(self):
        self.assertIn("FC021", rules_of("df['f'] = df['x'].expanding().mean()\n"))

    def test_expanding_shifted_is_clean(self):
        self.assertNotIn(
            "FC021", rules_of("df['f'] = df['x'].expanding().mean().shift(1)\n"))

    def test_preprocessing_before_cv(self):
        src = ("X = StandardScaler().fit_transform(X)\n"
               "cross_val_score(model, X, y, cv=5)\n")
        self.assertIn("FC022", rules_of(src))

    def test_train_score(self):
        self.assertIn("FC023", rules_of("print(model.score(X_train, y_train))\n"))

    def test_quantile_clip_before_split(self):
        src = ("df = df.clip(lower=df.quantile(0.01), upper=df.quantile(0.99))\n"
               "train, test = train_test_split(df, y)\n")
        self.assertIn("FC024", rules_of(src))

    def test_vectorizer_before_split(self):
        src = ("X = TfidfVectorizer().fit_transform(docs)\n"
               "train, test = train_test_split(X, y)\n")
        self.assertIn("FC025", rules_of(src))

    def test_duplication_oversampling(self):
        src = ("minority = df[df.y == 1]\n"
               "df = pd.concat([df, minority])\n"
               "train, test = train_test_split(df, y)\n")
        self.assertIn("FC026", rules_of(src))

    def test_validation_split(self):
        self.assertIn("FC027", rules_of("model.fit(X, y, validation_split=0.2)\n"))

    def test_feature_from_target(self):
        self.assertIn("FC028", rules_of("df['feat'] = df['label'] * 2\n"))

    def test_shuffled_kfold_with_subjects(self):
        src = "subject_id = df.subject_id\ncv = StratifiedKFold(5, shuffle=True)\n"
        self.assertIn("FC029", rules_of(src))

    def test_concat_train_test(self):
        self.assertIn("FC030", rules_of("both = pd.concat([train, test])\n"))

    def test_stacking_in_sample(self):
        self.assertIn("FC031", rules_of("meta.fit(base.predict(X_train), y_train)\n"))

    def test_post_outcome_feature(self):
        src = "features = ['age', 'discharge_code', 'length_of_stay']\n"
        self.assertIn("FC032", rules_of(src))

    def test_label_horizon_no_gap(self):
        src = "y = close.shift(-5)\ncv = TimeSeriesSplit(5)\n"
        self.assertIn("FC033", rules_of(src))

    def test_label_horizon_with_gap_is_clean(self):
        src = "y = close.shift(-5)\ncv = TimeSeriesSplit(5, gap=5)\n"
        self.assertNotIn("FC033", rules_of(src))


class LspTest(unittest.TestCase):
    def test_initialize(self):
        out = handle({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(out[0]["result"]["serverInfo"]["name"], "futurecut")

    def test_did_open_publishes_diagnostics(self):
        out = handle({
            "method": "textDocument/didOpen",
            "params": {"textDocument": {
                "uri": "file:///tmp/a.py", "text": "df = df.bfill()\n"}},
        })
        diagnostics = out[0]["params"]["diagnostics"]
        self.assertEqual(diagnostics[0]["code"], "FC002")


class InitTest(unittest.TestCase):
    def test_init_creates_files_idempotently(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(_init(Path(tmp)), 0)
            self.assertTrue((Path(tmp) / ".github/workflows/futurecut.yml").exists())
            self.assertTrue((Path(tmp) / ".pre-commit-config.yaml").exists())
            self.assertEqual(_init(Path(tmp)), 0)


if __name__ == "__main__":
    unittest.main()
