import io
import json
import random
import tempfile
import unittest
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from futurecut import lsp, mcp_server
from futurecut.cli import render_github, render_junit
from futurecut.findings import Finding
from futurecut.fix import fix_source
from futurecut.remote import _scan_zip_bytes
from futurecut.scanner import scan_notebook, scan_source


def rules(source):
    return {f.rule for f in scan_source("case.py", source)}


class NewRules(unittest.TestCase):
    def test_manual_global_stats(self):
        src = """
df["m"] = df.groupby("user_id")["spend"].transform("mean")
X_train, X_test = train_test_split(df, y)
"""
        self.assertIn("FC037", rules(src))

    def test_selection_score(self):
        self.assertIn("FC038", rules("print(search.best_score_)\n"))

    def test_early_stopping_on_test(self):
        src = """
model.fit(X_train, y_train, validation_data=(X_test, y_test),
          callbacks=[EarlyStopping(monitor="val_loss")])
"""
        self.assertIn("FC039", rules(src))

    def test_unshifted_target_rolling(self):
        src = 'df["r"] = df.groupby("store")["sales"].rolling(7).mean()\n'
        self.assertIn("FC040", rules(src))

    def test_interpolate(self):
        self.assertIn("FC041", rules('df["t"] = df["t"].interpolate()\n'))

    def test_seed_cherry_picking(self):
        src = """
scores = [run(train_test_split(X, y, random_state=s)) for s in range(20)]
print(max(scores))
"""
        self.assertIn("FC042", rules(src))

    def test_calibration_prefit(self):
        src = 'cal = CalibratedClassifierCV(base, cv="prefit").fit(X_train, y_train)\n'
        self.assertIn("FC043", rules(src))

    def test_label_aware_imputation(self):
        src = 'df["i"] = df["i"].fillna(df.groupby("churned")["i"].transform("mean"))\n'
        self.assertIn("FC044", rules(src))


class TaintV2(unittest.TestCase):
    def test_container_propagator(self):
        src = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
Xs = StandardScaler().fit_transform(X)
bag = []
bag.append(Xs)
ready = bag[0]
X_train, X_test = train_test_split(ready, y)
"""
        self.assertIn("FC034", rules(src))

    def test_sanitizer_reassignment(self):
        src = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
Xs = StandardScaler().fit_transform(X)
ready = Xs
ready = load_raw()
X_train, X_test = train_test_split(ready, y)
"""
        self.assertNotIn("FC034", rules(src))

    def test_trace_present(self):
        src = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
Xs = StandardScaler().fit_transform(X)
ready = Xs
X_train, X_test = train_test_split(ready, y)
"""
        traces = [f.trace for f in scan_source("c.py", src) if f.rule == "FC034"]
        self.assertTrue(traces and "train_test_split" in traces[0])

    def test_confidence_axis(self):
        findings = scan_source("c.py", 'features = ["discharge_disposition"]\n')
        for f in findings:
            self.assertIn(f.confidence, ("low", "medium", "high"))


class Robustness(unittest.TestCase):
    def test_zip_absolute_member_skipped(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("/tmp/fc-abs-escape.py", "x = 1\n")
            z.writestr("../escape.py", "x = 1\n")
            z.writestr("ok.py", "x = 1\n")
        findings = _scan_zip_bytes(buf.getvalue(), "test.zip")
        self.assertFalse(Path("/tmp/fc-abs-escape.py").exists())
        self.assertIsInstance(findings, list)

    def test_zip_malformed(self):
        self.assertEqual(_scan_zip_bytes(b"not a zip", "x.zip"), [])

    def test_mcp_malformed(self):
        for req in ([], {"method": 3}, {"method": "tools/call", "params": []},
                    {"method": "tools/call",
                     "params": {"name": "scan_code", "arguments": {"code": 5}}},
                    {"method": "tools/call",
                     "params": {"name": "scan_path", "arguments": {}}}):
            mcp_server.handle(req)  # must not raise

    def test_lsp_malformed(self):
        for req in ([], {"method": "textDocument/didOpen", "params": []},
                    {"method": "textDocument/didOpen",
                     "params": {"textDocument": "x", "contentChanges": "y"}}):
            lsp.handle(req)
        self.assertIsNone(lsp._read_message(io.BytesIO(b"Content-Length: abc\r\n\r\n{}")))

    def test_notebook_malformed(self):
        with tempfile.TemporaryDirectory() as tmp:
            for payload in ('{"cells": {}}', '{"cells": ["x"]}',
                            '{"cells": [{"cell_type": "code", "source": [1, 2]}]}',
                            '[1, 2, 3]'):
                path = Path(tmp) / "nb.ipynb"
                path.write_text(payload)
                self.assertIsInstance(scan_notebook(path), list)

    def test_fix_never_edits_strings_or_comments(self):
        src = 'x = "df.bfill()"  # df.bfill()\ny = df.bfill()\n'
        fixed, applied = fix_source(src)
        self.assertIn('"df.bfill()"', fixed)
        self.assertIn("# df.bfill()", fixed)
        self.assertIn("y = df.ffill()", fixed)
        self.assertEqual(applied, ["FC002"])
        again, _ = fix_source(fixed)
        self.assertEqual(again, fixed)  # idempotent

    def test_renderers_escape(self):
        f = Finding(rule="FC001", severity="high", path="a,b\n::error::x.py",
                    line=1, title="t\n::error::inject", evidence="e\x01<>&",
                    fix="f")
        gh = render_github([f])
        self.assertEqual(gh.count("::error"), 1)
        ElementTree.fromstring(render_junit([f]))  # well-formed XML


class Fuzz(unittest.TestCase):
    def test_seeded_mutation_fuzzer_never_crashes(self):
        corpus = [
            "from sklearn.preprocessing import StandardScaler\n"
            "Xs = StandardScaler().fit_transform(X)\n"
            "X_train, X_test = train_test_split(Xs, y)\n",
            "df['r'] = df.groupby('user_id')['sales'].rolling(7).mean()\n",
            "model.fit(X, y, validation_data=(X_test, y_test))\n",
        ]
        rng = random.Random(20270101)
        for _ in range(2000):
            src = list(rng.choice(corpus))
            for _ in range(rng.randint(1, 6)):
                op = rng.random()
                if not src:
                    break
                i = rng.randrange(len(src))
                if op < 0.4:
                    src[i] = rng.choice("()[]{}.,=:'\"#\nabcxyz_012")
                elif op < 0.7:
                    del src[i]
                else:
                    src.insert(i, rng.choice("fit_transform split patient_id "))
            findings = scan_source("fuzz.py", "".join(src))
            for f in findings:
                self.assertTrue(f.rule.startswith(("FC", "DC")))
                self.assertIn(f.severity, ("low", "medium", "high"))

    def test_rename_metamorphic(self):
        src = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
Xs = StandardScaler().fit_transform(X)
ready = Xs
X_train, X_test = train_test_split(ready, y)
"""
        renamed = src.replace("ready", "prepared").replace("Xs", "scaled")
        self.assertEqual(rules(src), rules(renamed))


if __name__ == "__main__":
    unittest.main()
