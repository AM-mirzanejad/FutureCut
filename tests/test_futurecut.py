import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from futurecut.data_checks import check_split
from futurecut.scanner import scan_notebook, scan_path, scan_source

ROOT = Path(__file__).resolve().parents[1]


def rules(source: str) -> set[str]:
    return {f.rule for f in scan_source("x.py", source)}


class CodeRules(unittest.TestCase):
    def test_zero_phase_before_slice(self):
        src = (
            "from scipy.signal import sosfiltfilt\n"
            "clean = sosfiltfilt(sos, signal)\n"
            "window = clean[270*fs:300*fs]\n"
        )
        self.assertIn("FC001", rules(src))

    def test_slice_before_zero_phase_is_clean(self):
        src = (
            "from scipy.signal import sosfiltfilt\n"
            "window = signal[270*fs:300*fs]\n"
            "clean = sosfiltfilt(sos, window)\n"
        )
        self.assertNotIn("FC001", rules(src))

    def test_future_shift_and_centered_rolling(self):
        self.assertIn("FC002", rules("df['x'] = df['y'].shift(-1)\n"))
        self.assertIn("FC002", rules("df['x'] = df['y'].rolling(5, center=True).mean()\n"))

    def test_preprocess_and_smote_before_split(self):
        src = (
            "from sklearn.preprocessing import StandardScaler\n"
            "from imblearn.over_sampling import SMOTE\n"
            "from sklearn.model_selection import train_test_split\n"
            "X = StandardScaler().fit_transform(X)\n"
            "X, y = SMOTE().fit_resample(X, y)\n"
            "X_train, X_test, y_train, y_test = train_test_split(X, y)\n"
        )
        self.assertTrue({"FC003", "FC004"} <= rules(src))

    def test_group_leakage_risk(self):
        src = (
            "from sklearn.model_selection import train_test_split\n"
            "cols = ['patient_id', 'age']\n"
            "a, b = train_test_split(df)\n"
        )
        self.assertIn("FC006", rules(src))

    def test_threshold_on_test(self):
        src = "fpr, tpr, thr = roc_curve(y_test, proba)\n"
        self.assertIn("FC007", rules(src))

    def test_eval_set_test(self):
        src = "model.fit(X_train, y_train, eval_set=[(X_test, y_test)])\n"
        self.assertIn("FC008", rules(src))

    def test_suppression_comment(self):
        src = "df['x'] = df['y'].shift(-1)  # futurecut: ignore FC002\n"
        self.assertNotIn("FC002", rules(src))

    def test_examples(self):
        leaky = {f.rule for f in scan_path(ROOT / "examples" / "leaky_pipeline.py")}
        self.assertTrue({"FC001", "FC003", "FC004", "FC006"} <= leaky)
        clean = [f for f in scan_path(ROOT / "examples" / "clean_pipeline.py")
                 if f.severity == "high"]
        self.assertEqual(clean, [])

    def test_notebook_execution_order(self):
        nb = {"cells": [
            {"cell_type": "code", "execution_count": 3, "source": ["x = 1"]},
            {"cell_type": "code", "execution_count": 1, "source": ["y = 2"]},
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nb.ipynb"
            path.write_text(json.dumps(nb))
            self.assertIn("FC011", {f.rule for f in scan_notebook(path)})


class DataRules(unittest.TestCase):
    def test_example_split(self):
        found = {f.rule for f in check_split(
            ROOT / "examples" / "train.csv", ROOT / "examples" / "test.csv",
            target="label", group="patient_id",
        )}
        self.assertTrue({"DC001", "DC002", "DC003"} <= found)


if __name__ == "__main__":
    unittest.main()
