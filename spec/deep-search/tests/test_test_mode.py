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
        self.faults = Path(self.tmp.name) / "faults.json"
        self.faults.write_text(json.dumps({"S1": {"empty_searches": "all"}}))
        self.gateway = subprocess.Popen(
            [sys.executable, "-m", "server.studio_gateway", "--backend",
             f"http://127.0.0.1:{self.backend.server_address[1]}", "--backend-kind", "splash",
             "--port", str(port), "--test-mode", "--search-faults", str(self.faults)],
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

    def request(self, method, path, body=None, extra_headers=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={**({"Content-Type": "application/json"} if data else {}), **(extra_headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=5) as response:
                self.last_response = response.read().decode(errors="replace")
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

    def test_search_fault_requires_scenario_header(self):
        body={"name":"find_urls","arguments":{"query":"test query"}}
        plain=self.request("POST","/studio/tool",body,{"X-Splash-Studio":"1"})
        # The actual search may succeed or fail, but the fault marker must not appear.
        self.assertNotIn("test fault injection", self.last_response)

    def test_search_fault_applies_with_test_mode_and_scenario(self):
        body={"name":"find_urls","arguments":{"query":"test query"}}
        self.request("POST","/studio/tool",body,{"X-Splash-Studio":"1","X-Studio-Test-Scenario":"S1"})
        self.assertIn("test fault injection", self.last_response)

    def test_search_fault_is_disabled_without_test_mode(self):
        self.gateway.terminate(); self.gateway.wait(timeout=5)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0)); port=sock.getsockname()[1]
        self.base=f"http://127.0.0.1:{port}"
        self.gateway=subprocess.Popen(
            [sys.executable,"-m","server.studio_gateway","--backend",f"http://127.0.0.1:{self.backend.server_address[1]}",
             "--backend-kind","splash","--port",str(port),"--search-faults",str(self.faults)],
            cwd=self.tmp.name,env={**os.environ,"PYTHONPATH":self.tmp.name},stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            try:
                with urllib.request.urlopen(self.base+"/health",timeout=.2): break
            except (OSError,urllib.error.URLError): time.sleep(.05)
        else: raise RuntimeError("non-test gateway did not start")
        body={"name":"find_urls","arguments":{"query":"test query"}}
        self.request("POST","/studio/tool",body,{"X-Splash-Studio":"1","X-Studio-Test-Scenario":"S1"})
        self.assertNotIn("test fault injection",self.last_response)


if __name__ == "__main__":
    unittest.main()
