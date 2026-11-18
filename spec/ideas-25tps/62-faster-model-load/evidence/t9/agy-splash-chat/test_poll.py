#!/usr/bin/env python3
"""Test readiness polling interval and ENGINE_ENV updates for splash-chat."""

import http.server
import importlib.machinery
import importlib.util
import io
import json
import os
import sys
import threading
import time
import unittest
import warnings
from contextlib import redirect_stdout

warnings.simplefilter("ignore", ResourceWarning)

DIR = os.path.dirname(os.path.abspath(__file__))
ORIG_PATH = os.path.join(DIR, "splash-chat.orig")
COPY_PATH = os.path.join(DIR, "splash-chat")


def load_module(path, name):
    loader = importlib.machinery.SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    mod.LOG = os.devnull

    class DummyProc:
        returncode = None

        def poll(self):
            return None

    def fake_popen(*args, **kwargs):
        stdout = kwargs.get("stdout")
        if hasattr(stdout, "close"):
            try:
                stdout.close()
            except Exception:
                pass
        return DummyProc()

    mod.subprocess.Popen = fake_popen
    return mod


class FakeStatusHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/status":
            now = time.time()
            ready = (now - self.server.t_start) >= self.server.T
            body = json.dumps({"ready": ready}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args):
        pass


class TestSplashChat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orig = load_module(ORIG_PATH, "splash_orig")
        cls.copy = load_module(COPY_PATH, "splash_copy")
        cls.server = http.server.HTTPServer(("127.0.0.1", 0), FakeStatusHandler)
        cls.port = cls.server.server_address[1]
        cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.server_thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_engine_env(self):
        """Test ENGINE_ENV additions and parity with splash-chat.orig."""
        copy_env = self.copy.ENGINE_ENV
        orig_env = self.orig.ENGINE_ENV

        self.assertIn("SPLASH_WARMUP_ALLOC_ONLY", copy_env)
        self.assertEqual(copy_env["SPLASH_WARMUP_ALLOC_ONLY"], "1")

        self.assertIn("SPLASH_SKIP_COMPOSITE_WARMUP", copy_env)
        self.assertEqual(copy_env["SPLASH_SKIP_COMPOSITE_WARMUP"], "1")

        other_copy_entries = {
            k: v for k, v in copy_env.items()
            if k not in ("SPLASH_WARMUP_ALLOC_ONLY", "SPLASH_SKIP_COMPOSITE_WARMUP")
        }
        self.assertEqual(other_copy_entries, orig_env)
        self.assertEqual(len(copy_env), len(orig_env) + 2)
        print("\n[ENGINE_ENV Test] Verified SPLASH_WARMUP_ALLOC_ONLY=1 and SPLASH_SKIP_COMPOSITE_WARMUP=1")
        print(f"[ENGINE_ENV Test] All other {len(orig_env)} keys matched splash-chat.orig exactly")

    def _measure_detection_delay(self, mod, target_t):
        self.server.T = target_t
        self.server.t_start = time.time()
        buf = io.StringIO()
        with redirect_stdout(buf):
            mod.start_server(self.port, 4096)
        t_detected = time.time()
        output = buf.getvalue()
        elapsed = t_detected - self.server.t_start
        delay = elapsed - target_t
        dot_count = output.count(".")
        return elapsed, delay, dot_count, output

    def test_poll_delay_orig_1_3s(self):
        """Show original splash-chat.orig has delay > 0.5s for T=1.3s."""
        elapsed, delay, dots, out = self._measure_detection_delay(self.orig, 1.3)
        print(f"\n[Orig T=1.3s] elapsed={elapsed:.3f}s, target={1.3}s, delay={delay:.3f}s, dots={dots}")
        print(f"               output: {repr(out)}")
        self.assertGreater(delay, 0.5, f"Expected orig delay > 0.5s, got {delay:.3f}s")

    def test_poll_delay_copy_1_3s(self):
        """Verify copy detects ready in < 0.3s for T=1.3s."""
        elapsed, delay, dots, out = self._measure_detection_delay(self.copy, 1.3)
        print(f"\n[Copy T=1.3s] elapsed={elapsed:.3f}s, target={1.3}s, delay={delay:.3f}s, dots={dots}")
        print(f"               output: {repr(out)}")
        self.assertLess(delay, 0.3, f"Expected copy delay < 0.3s, got {delay:.3f}s")
        self.assertLessEqual(dots, 1, f"Expected <= 1 dot for 1.3s, got {dots}")

    def test_poll_delay_copy_3_7s(self):
        """Verify copy detects ready in < 0.3s for T=3.7s."""
        elapsed, delay, dots, out = self._measure_detection_delay(self.copy, 3.7)
        print(f"\n[Copy T=3.7s] elapsed={elapsed:.3f}s, target={3.7}s, delay={delay:.3f}s, dots={dots}")
        print(f"               output: {repr(out)}")
        self.assertLess(delay, 0.3, f"Expected copy delay < 0.3s, got {delay:.3f}s")
        self.assertLessEqual(dots, 2, f"Expected <= 2 dots for 3.7s (at most every 2s), got {dots}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
