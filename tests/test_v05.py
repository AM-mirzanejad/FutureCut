import tempfile
import unittest
from pathlib import Path

from futurecut.scanner import scan_path, scan_source


def rules(source):
    return {f.rule for f in scan_source("case.py", source)}


class TaintTracking(unittest.TestCase):
    def test_alias_chain_split(self):
        src = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
Xs = StandardScaler().fit_transform(X)
ready = Xs
X_train, X_test = train_test_split(ready, y)
"""
        self.assertIn("FC034", rules(src))

    def test_local_wrapper_before_split(self):
        src = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
def prep(df):
    return StandardScaler().fit_transform(df)
clean = prep(X)
X_train, X_test = train_test_split(clean, y)
"""
        found = rules(src)
        self.assertIn("FC035", found)
        self.assertIn("FC034", found)

    def test_clean_pipeline_stays_clean(self):
        src = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y)
scaler = StandardScaler().fit(X_train)
X_train = scaler.transform(X_train)
"""
        self.assertEqual(rules(src), set())

    def test_wrapper_after_split_is_clean(self):
        src = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
def prep(df):
    return StandardScaler().fit_transform(df)
X_train, X_test, y_train, y_test = train_test_split(X, y)
X_train = prep(X_train)
"""
        found = rules(src)
        self.assertNotIn("FC035", found)
        self.assertNotIn("FC034", found)

    def test_cross_file_wrapper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "prep.py").write_text(
                "from sklearn.preprocessing import StandardScaler\n"
                "def clean(df):\n"
                "    return StandardScaler().fit_transform(df)\n"
            )
            (root / "train.py").write_text(
                "from sklearn.model_selection import train_test_split\n"
                "from prep import clean\n"
                "data = clean(X)\n"
                "X_train, X_test = train_test_split(data, y)\n"
            )
            found = {f.rule for f in scan_path(root)}
            self.assertIn("FC036", found)


if __name__ == "__main__":
    unittest.main()
