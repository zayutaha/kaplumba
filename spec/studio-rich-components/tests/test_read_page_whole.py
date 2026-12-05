"""spec/studio-prompt-rewrite T12: read_page whole=true reads up to FULL_PAGE_LIMIT in one call."""
import json, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "work"))
import studio_tools as t


class ReadPageWhole(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.orig = t._page
        t._page = lambda url: ("T", "§" * 50_000, url, "")
    def tearDown(self):
        t._page = self.orig

    def read(self, **args):
        return t.run({"name": "read_page", "arguments": json.dumps(args), "level": "off", "approved": True})["output"]

    def test_schema_offers_whole(self):
        rp = next(x["schema"] for x in t.TOOLS if x["schema"]["function"]["name"] == "read_page")["function"]
        self.assertEqual(rp["parameters"]["properties"]["whole"]["type"], "boolean")
        self.assertIn("whole: true", rp["description"])

    def test_default_is_one_part(self):
        out = self.read(url="https://a.example/p")
        self.assertIn("Characters 0–6,000 of 50,000", out)
        self.assertEqual(out.count("§"), 6_000)

    def test_whole_reads_everything_up_to_limit(self):
        out = self.read(url="https://a.example/p", whole=True)
        self.assertEqual(out.count("§"), 50_000)
        self.assertNotIn("Call read_page again", out)

    def test_whole_is_capped(self):
        t._page = lambda url: ("T", "§" * 90_000, url, "")
        out = self.read(url="https://a.example/p", whole="true")
        self.assertEqual(out.count("§"), t.FULL_PAGE_LIMIT)
        self.assertIn("start=60000", out)

    def test_whole_ignored_for_several_urls(self):
        out = self.read(urls=["https://a.example/1", "https://a.example/2"], whole=True)
        self.assertLessEqual(out.count("§"), 2 * t.MULTI_PAGE_LIMIT)


if __name__ == "__main__":
    unittest.main()
