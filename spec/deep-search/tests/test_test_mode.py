"""HTTP regression tests for the deep-search safe gateway mode.

Run: python3 -m unittest spec/deep-search/tests/test_test_mode.py
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEEP_SEARCH = Path(__file__).resolve().parents[1]
BASE_SERVER = Path(os.environ.get("DEEP_SEARCH_BASE_SERVER", Path.home() / ".kaplumba/bin/stack-s93/root/server"))
WORK_SERVER = DEEP_SEARCH / "work/server"


class FakeBackend(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *_):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.seen.append((self.command, self.path))
        data = b'{"ok":true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class TestModeRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = ThreadingHTTPServer(("127.0.0.1", 0), FakeBackend)
        threading.Thread(target=cls.backend.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.backend.shutdown()
        cls.backend.server_close()

    def setUp(self):
        FakeBackend.seen.clear()
        self.tmp = tempfile.TemporaryDirectory(prefix="deep-search-test-")
        package = Path(self.tmp.name) / "server"
        shutil.copytree(BASE_SERVER, package)
        shutil.copytree(WORK_SERVER, package, dirs_exist_ok=True)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"
        self.gateway = subprocess.Popen(
            [sys.executable, "-m", "server.studio_gateway", "--backend",
             f"http://127.0.0.1:{self.backend.server_address[1]}", "--backend-kind", "splash",
             "--port", str(port), "--test-mode"],
            cwd=self.tmp.name, env={**os.environ, "PYTHONPATH": self.tmp.name},
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if self.gateway.poll() is not None:
                raise RuntimeError(self.gateway.stderr.read().decode())
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=0.2):
                    break
            except (OSError, urllib.error.URLError):
                time.sleep(0.05)
        else:
            raise RuntimeError("test gateway did not start")

    def tearDown(self):
        self.gateway.terminate()
        try:
            self.gateway.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.gateway.kill()
            self.gateway.wait(timeout=5)
        if self.gateway.stderr:
            self.gateway.stderr.close()
        self.tmp.cleanup()

    def request(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(req, timeout=5) as response:
                return response.status
        except urllib.error.HTTPError as error:
            error.close()
            return error.code

    def test_cache_purge_is_forbidden_and_never_forwarded(self):
        self.assertEqual(self.request("POST", "/v1/cache/purge", {"model": "fake", "tokens": [1]}), 403)
        self.assertNotIn(("POST", "/v1/cache/purge"), FakeBackend.seen)

    def test_lease_routes_are_not_found(self):
        self.assertEqual(self.request("GET", "/studio/kv/lease?tab=tabAAAAAAAA"), 404)
        self.assertEqual(self.request("POST", "/studio/kv/keep", {"tab": "tabAAAAAAAA"}), 404)


if __name__ == "__main__":
    unittest.main()
