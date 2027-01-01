"""v0.3 platform: autofix, MCP, testing helper, remote detection."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from futurecut.fix import fix_source
from futurecut.mcp_server import call_tool, handle
from futurecut.remote import is_remote
from futurecut.testing import assert_no_leakage


class FixTest(unittest.TestCase):
    def test_centered_rolling_fixed(self):
        fixed, applied = fix_source("df.rolling(7, center=True).mean()\n")
        self.assertNotIn("center", fixed)
        self.assertEqual(applied, ["FC002"])

    def test_bfill_fixed(self):
        fixed, _ = fix_source("df.bfill()\n")
        self.assertIn("ffill", fixed)

    def test_merge_asof_fixed(self):
        fixed, applied = fix_source(
            "pd.merge_asof(a, b, on='ts', direction='forward')\n")
        self.assertIn("backward", fixed)
        self.assertEqual(applied, ["FC020"])

    def test_clean_code_untouched(self):
        src = "df.rolling(7).mean()\ndf.ffill()\n"
        self.assertEqual(fix_source(src), (src, []))


class McpTest(unittest.TestCase):
    def test_initialize_and_tools(self):
        response = handle({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(response["result"]["serverInfo"]["name"], "futurecut")
        response = handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = {t["name"] for t in response["result"]["tools"]}
        self.assertEqual(names, {"scan_code", "scan_path", "explain_rule", "list_rules"})

    def test_scan_code_tool(self):
        out = json.loads(call_tool("scan_code", {"code": "df = df.bfill()\n"}))
        self.assertEqual(out[0]["rule"], "FC002")


class TestingHelperTest(unittest.TestCase):
    def test_assert_no_leakage_passes_on_clean(self):
        root = Path(__file__).resolve().parents[1]
        assert_no_leakage(root / "examples" / "clean_pipeline.py")

    def test_assert_no_leakage_raises_on_leaky(self):
        root = Path(__file__).resolve().parents[1]
        with self.assertRaises(AssertionError):
            assert_no_leakage(root / "examples" / "leaky_pipeline.py")


class RemoteTest(unittest.TestCase):
    def test_detection(self):
        self.assertTrue(is_remote("https://github.com/owner/repo"))
        self.assertTrue(is_remote("archive.zip"))
        self.assertFalse(is_remote("src/pipeline.py"))


if __name__ == "__main__":
    unittest.main()
