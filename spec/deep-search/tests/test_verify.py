"""Tests for harness/verify.py on synthetic transcripts."""
import json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import verify  # noqa: E402

def tool(name, args, result="ok", sources="[{'url': 'x'}]"):
    return {"type": "tool", "name": name, "args": json.dumps(args), "status": "done", "result": result, "sources": sources}

def run(parts, effort="high"):
    return {"id": "t", "variant": "wide", "elapsed_seconds": 60,
            "request_logs": [{"url": "/v1/chat/completions", "request": {"reasoning_effort": effort}}],
            "messages": [{"role": "user", "parts": []}, {"role": "assistant", "parts": parts}]}

ANSWER = "The answer is 42, per [the source](https://ex.org/a_(b)) which states it clearly and in full."

class VerifyTest(unittest.TestCase):
    def check(self, r):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.json"); json.dump(r, open(p, "w")); return verify.check_run(p)

    def test_clean_run_gets_result(self):
        x = self.check(run([tool("find_urls", {"query": "a b"}), tool("read_page", {"url": "https://ex.org/a_(b)"}),
                            {"type": "text", "text": ANSWER}], effort="instant"))
        self.assertTrue(x["got_result"]); self.assertFalse(x["loop"]); self.assertEqual(x["effort"], ["instant"])

    def test_alternating_queries_is_loop(self):
        parts = [tool("find_urls", {"query": q}) for q in ["ISS three countries", "countries three ISS"] * 3]
        x = self.check(run(parts + [{"type": "text", "text": ANSWER}]))
        self.assertTrue(x["loop"]); self.assertEqual(x["dup_queries"], 5); self.assertFalse(x["got_result"])

    def test_citing_unread_page_flagged(self):
        x = self.check(run([tool("read_page", {"url": "https://ex.org/other"}), {"type": "text", "text": ANSWER}]))
        self.assertEqual(x["cited_unread"], ["ex.org/a_(b)"]); self.assertFalse(x["got_result"])

    def test_no_answer_after_tools_is_loop(self):
        x = self.check(run([tool("find_urls", {"query": "q"})]))
        self.assertFalse(x["answered"]); self.assertTrue(x["loop"])

    def test_same_page_reread_counts(self):
        parts = [tool("read_page", {"url": "https://ex.org/p"})] * 3 + [tool("read_page", {"url": "https://ex.org/p", "start": 6000})]
        x = self.check(run(parts + [{"type": "text", "text": ANSWER}]))
        self.assertEqual(x["dup_reads"], 2)

if __name__ == "__main__":
    unittest.main()
