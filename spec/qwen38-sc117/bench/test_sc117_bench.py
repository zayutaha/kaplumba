#!/usr/bin/env python3
"""Unit tests for sc117_bench.py (no server, no model)."""

import hashlib
import io
import json
import os
import signal
import sys
import unittest

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

import sc117_bench as bench  # noqa: E402


class FakeResponse:
    def __init__(self, sse_lines: list[str], status: int = 200):
        self.status = status
        payload = ("\n".join(sse_lines) + "\n").encode("utf-8")
        self.fp = io.BytesIO(payload)

    def read(self):
        return self.fp.read()


class FakeHTTPConnection:
    def __init__(self, responses: list[FakeResponse]):
        self._responses = list(responses)
        self.requests: list[tuple[str, str, dict]] = []
        self.closed = False

    def request(self, method, path, body, headers):
        self.requests.append((method, path, json.loads(body)))

    def getresponse(self):
        return self._responses.pop(0)

    def close(self):
        self.closed = True


class FakeClock:
    def __init__(self, times: list[float]):
        self._times = iter(times)
        self._last = times[-1]

    def __call__(self) -> float:
        try:
            self._last = next(self._times)
        except StopIteration:
            pass
        return self._last


class FakeProc:
    def __init__(self, pid: int = 42424, returncode=None):
        self.pid = pid
        self._returncode = returncode
        self.waited = False

    def poll(self):
        return self._returncode

    def wait(self, timeout=None):
        self.waited = True
        if self._returncode is None:
            self._returncode = 0
        return self._returncode


class TestGateLogic(unittest.TestCase):
    def _rec(self, arm="Q4", rnd=0, pid="story", tokens=600, rate=31.0):
        return {
            "arm": arm,
            "round": rnd,
            "prompt_id": pid,
            "completion_tokens": tokens,
            "decode_tok_s": rate,
        }

    def test_all_runs_above_30_pass(self):
        recs = [
            self._rec(rnd=0, rate=30.0),
            self._rec(rnd=1, rate=31.5),
            self._rec(rnd=2, rate=33.2),
        ]
        gate = bench.evaluate_gate(recs)
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["status"], "PASS")
        self.assertEqual(gate["failures"], [])

    def test_single_run_below_30_with_passing_median_fails(self):
        recs = [
            self._rec(rnd=0, rate=35.0),
            self._rec(rnd=1, rate=32.0),
            self._rec(rnd=2, rate=29.9),
        ]
        stats = bench.compute_stats([r["decode_tok_s"] for r in recs])
        self.assertGreaterEqual(stats["median"], 30.0)
        gate = bench.evaluate_gate(recs)
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["status"], "FAIL")
        self.assertEqual(len(gate["failures"]), 1)
        self.assertAlmostEqual(gate["failures"][0]["decode_tok_s"], 29.9)
        self.assertIn("BELOW_30.0", gate["failures"][0]["reasons"])

    def test_incomplete_completion_tokens_fails(self):
        recs = [
            self._rec(rnd=0, tokens=600, rate=34.0),
            self._rec(rnd=1, tokens=511, rate=35.0),
        ]
        gate = bench.evaluate_gate(recs)
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["status"], "FAIL")
        self.assertEqual(len(gate["failures"]), 1)
        self.assertIn("INCOMPLETE", gate["failures"][0]["reasons"])


class TestStatistics(unittest.TestCase):
    def test_median_min_max_spread(self):
        st = bench.compute_stats([30.5, 34.0, 31.5])
        self.assertAlmostEqual(st["median"], 31.5)
        self.assertAlmostEqual(st["min"], 30.5)
        self.assertAlmostEqual(st["max"], 34.0)
        self.assertAlmostEqual(st["spread"], 3.5)


class TestIdentityComparison(unittest.TestCase):
    def _md5(self, s: str) -> str:
        return hashlib.md5(s.encode("utf-8")).hexdigest()

    def test_equal_md5_matches(self):
        h = self._md5("exact same prose output")
        recs = [
            {"arm": "TARGET", "prompt_id": "story", "text_md5": h},
            {"arm": "Q4", "prompt_id": "story", "text_md5": h},
            {"arm": "Q8", "prompt_id": "story", "text_md5": h},
        ]
        res = bench.compare_identity(recs)
        self.assertEqual(res["status"], "MATCH")
        self.assertEqual(res["reference_arm"], "TARGET")
        self.assertEqual(res["prompts"]["story"]["status"], "MATCH")

    def test_mutated_text_diffs(self):
        h1 = self._md5("exact same prose output")
        h2 = self._md5("exact same prose outpuT")
        recs = [
            {"arm": "TARGET", "prompt_id": "story", "text_md5": h1},
            {"arm": "Q4", "prompt_id": "story", "text_md5": h2},
        ]
        res = bench.compare_identity(recs)
        self.assertEqual(res["status"], "DIFF")
        self.assertEqual(res["prompts"]["story"]["status"], "DIFF")


class TestDecodeRateArithmetic(unittest.TestCase):
    def test_compute_request_metrics(self):
        # t_req=10.0, first=12.0 (TTFT=2.0s), last=22.0 (decode_s=10.0s)
        # prompt_tokens=100 => pp/s=50.0; completion_tokens=513 => (513-1)/10.0 = 51.2 tok/s
        m = bench.compute_request_metrics(
            prompt_tokens=100,
            completion_tokens=513,
            t_req=10.0,
            t_first_chunk=12.0,
            t_last_chunk=22.0,
            text="hello world",
            finish_reason="stop",
        )
        self.assertAlmostEqual(m["ttft_s"], 2.0)
        self.assertAlmostEqual(m["pp_s"], 50.0)
        self.assertAlmostEqual(m["decode_tok_s"], 51.2)
        self.assertAlmostEqual(m["e2e_tok_s"], 513 / 12.0)
        self.assertTrue(m["complete"])
        self.assertEqual(m["status"], "OK")
        self.assertEqual(m["text_md5"], hashlib.md5(b"hello world").hexdigest())

    def test_short_output_is_incomplete(self):
        m = bench.compute_request_metrics(
            prompt_tokens=100, completion_tokens=511, t_req=0.0, t_first_chunk=1.0,
            t_last_chunk=5.0, text="x", finish_reason="stop",
        )
        self.assertFalse(m["complete"])
        self.assertEqual(m["status"], "INCOMPLETE")

    def test_stream_chat_from_chunk_timestamps(self):
        sse = [
            'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}',
            'data: {"choices":[{"delta":{"content":"Once "}}]}',
            'data: {"choices":[{"delta":{"content":"upon "}}]}',
            'data: {"choices":[{"delta":{"content":"a time"}}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
            'data: {"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":521}}',
            "data: [DONE]",
        ]
        conn = FakeHTTPConnection([FakeResponse(sse)])
        # t_req=100.0, chunk1=101.0 (TTFT=1.0), chunk2=106.0, chunk3=111.0 (decode_s=10.0)
        clock = FakeClock([100.0, 101.0, 106.0, 111.0])
        body = bench.build_chat_body("sc117-q4", "Tell a story")
        res = bench.stream_chat(19117, body, conn_factory=lambda *a, **kw: conn, clock=clock)
        self.assertTrue(conn.closed)
        self.assertEqual(res["text"], "Once upon a time")
        self.assertEqual(res["prompt_tokens"], 20)
        self.assertEqual(res["completion_tokens"], 521)
        self.assertAlmostEqual(res["ttft_s"], 1.0)
        self.assertAlmostEqual(res["pp_s"], 20.0)
        self.assertAlmostEqual(res["decode_tok_s"], 52.0)
        self.assertEqual(res["finish_reason"], "stop")
        self.assertTrue(res["complete"])


class TestFootprintParsing(unittest.TestCase):
    def test_parse_footprint_bytes_output(self):
        sample = """
        splash [12345]: 64-bit    Footprint: 10995116277 B
            phys_footprint: 10995116277 B
            phys_footprint_peak: 11811160064 B
        """
        parsed = bench.parse_footprint(sample)
        self.assertEqual(parsed["phys_footprint"], 10995116277)
        self.assertEqual(parsed["phys_footprint_peak"], 11811160064)


class TestDryRunAndServerHelpers(unittest.TestCase):
    def test_dry_run_command_contains_all_studio_flags(self):
        arm = bench.parse_arm_spec(
            "Q4=c4fb2c299e5014ddb6bcbc561f28940a3be44bc12e335beabb035e4f04867e9d"
            ":SPLASH_EXPERT_PACKED=1,SPLASH_VERIFY_SAMPLED_MAX_ROWS=8"
        )
        cmd, env = bench.build_server_command(arm, base_env={"PATH": "/usr/bin"})
        joined = " ".join(cmd)
        required_fragments = [
            "-m server.server",
            "c4fb2c299e5014ddb6bcbc561f28940a3be44bc12e335beabb035e4f04867e9d",
            "--model local/sc117-q4",
            "--port 19117",
            "--binary",
            "--max-memory 17G",
            "--max-context 65536",
            "--kv-format bf16",
            "--verify-rows auto",
            "--max-cache-disk 4G",
            "--expert-memory 8G",
            "--max-concurrent-requests 2",
            "--idle-release off",
        ]
        for frag in required_fragments:
            self.assertIn(frag, joined)
        self.assertEqual(env["SPLASH_EXPERT_PACKED"], "1")
        self.assertEqual(env["SPLASH_VERIFY_SAMPLED_MAX_ROWS"], "8")

    def test_cli_dry_run_exits_zero(self):
        rc = bench.main(
            [
                "run",
                "--arms",
                "Q4=c4fb2c299e5014ddb6bcbc561f28940a3be44bc12e335beabb035e4f04867e9d",
                "--rounds",
                "1",
                "--prompts",
                "timed",
                "--out",
                "/tmp/sc117-dry-test",
                "--dry-run",
            ]
        )
        self.assertEqual(rc, 0)

    def test_wait_for_ready_aborts_on_exit_75(self):
        proc = FakeProc(returncode=75)
        with self.assertRaises(bench.LockBusyError):
            bench.wait_for_ready(19117, proc, "", status_fn=lambda _p: {"ready": False})

    def test_stop_server_kills_only_own_process_group(self):
        proc = FakeProc(pid=98765, returncode=None)
        killed = []
        bench.stop_server(proc, killpg_fn=lambda pid, sig: killed.append((pid, sig)))
        self.assertEqual(killed, [(98765, signal.SIGTERM)])
        self.assertTrue(proc.waited)

    def test_prompts_json_structure(self):
        warmup, timed = bench.load_prompts(bench.DEFAULT_PROMPTS_PATH, "timed")
        _, heldout = bench.load_prompts(bench.DEFAULT_PROMPTS_PATH, "heldout")
        self.assertTrue(warmup["prompt"])
        self.assertEqual([p["category"] for p in timed], ["story", "explanatory_essay", "argument"])
        self.assertEqual(len(heldout), 3)
        for p in timed + heldout:
            self.assertIn("900 words", p["prompt"].lower())


if __name__ == "__main__":
    unittest.main()
