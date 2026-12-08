"""HTTP tests for the gateway's KV lease routes (spec/multi-tab-kv), in-process,
against a fake Splash backend that records purges. Timers are shortened.

Run: python3 -m unittest spec/multi-tab-kv/test_gateway_kv.py
"""
import base64
import json
import os
import socket
import sys
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(os.environ.get("KV_LEASES_ROOT", Path.home() / ".kaplumba/bin/stack-s93/root"))
sys.path.insert(0, str(ROOT))
from server import studio_gateway as gw  # noqa: E402
from server import studio_kv_leases as kv  # noqa: E402

kv.LOST_GRACE_SECONDS = 1.0
kv.DEBOUNCE_SECONDS = 0.3
kv.RETRY_SECONDS = 0.2
kv.TICK_SECONDS = 0.2
gw.KV_PING_SECONDS = 0.2
gw.KV_SILENT_SECONDS = 0.8


class FakeBackend(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    purges = []
    answers = []
    stream_seconds = 0.0

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data)))
        self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            return self._json(200, {"data": [{"id": "fake-model"}]})
        return self._json(200, {"ready": True})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/v1/cache/purge":
            FakeBackend.purges.append((time.monotonic(), body))
            code = FakeBackend.answers.pop(0) if FakeBackend.answers else 200
            return self._json(code, {"ok": code == 200})
        if self.path == "/v1/chat/completions":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream"); self.send_header("Connection", "close")
            self.end_headers()
            end = time.monotonic() + FakeBackend.stream_seconds
            while time.monotonic() < end:
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'); self.wfile.flush()
                time.sleep(0.05)
            self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
            self.close_connection = True
            return
        return self._json(404, {})


def segments(tokens):
    out, i = [], 0
    while i < len(tokens):
        assert tokens[i] == kv.SENTINEL
        w = tokens[i + 1:i + 5]
        j = i + 5
        while j < len(tokens) and tokens[j] != kv.SENTINEL:
            j += 1
        out.append((w[0] | w[1] << 32 | w[2] << 64 | w[3] << 96, tokens[i + 5:j]))
        i = j
    return out


class Lease:
    """A raw websocket client: answers pings unless silent."""

    def __init__(self, port, tab, answer=True):
        self.sock = socket.create_connection(("127.0.0.1", port))
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall((f"GET /studio/kv/lease?tab={tab} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                           f"Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                           "Sec-WebSocket-Version: 13\r\n\r\n").encode())
        head = b""
        while b"\r\n\r\n" not in head:
            head += self.sock.recv(1)
        self.status = int(head.split()[1])
        self.pings = 0
        self.answer = answer
        self.stop = threading.Event()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        try:
            while not self.stop.is_set():
                b = self.sock.recv(2)
                if len(b) < 2:
                    return
                if b[0] & 0x0F == 0x9:
                    self.pings += 1
                    if self.answer:   # masked pong, empty payload
                        self.sock.sendall(b"\x8a\x80" + os.urandom(4))
        except OSError:
            return

    def close(self):
        self.stop.set()
        self.sock.close()


class GatewayKvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = ThreadingHTTPServer(("127.0.0.1", 0), FakeBackend); cls.backend.daemon_threads = True
        threading.Thread(target=cls.backend.serve_forever, daemon=True).start()

    def setUp(self):
        FakeBackend.purges.clear(); FakeBackend.answers.clear(); FakeBackend.stream_seconds = 0.0
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), gw.Handler); self.srv.daemon_threads = True
        self.srv.open_access = False
        self.srv.backend = gw.Backend(f"http://127.0.0.1:{self.backend.server_address[1]}", "fake", "splash")
        self.srv.kv_book = kv.LeaseBook()

        def purge(tokens, be=self.srv.backend):
            code, _ = be.json("POST", "/v1/cache/purge", {"model": be.served_name(), "tokens": tokens, "cache_salt": "x"})
            return code

        self.srv.kv_purger = kv.Purger(self.srv.kv_book, purge)
        self.stop = threading.Event()
        threading.Thread(target=self.srv.kv_purger.run, args=(self.stop,), daemon=True).start()
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.port = self.srv.server_address[1]
        self.leases = []

    def tearDown(self):
        for lease in self.leases:
            lease.close()
        self.stop.set()
        with self.srv.kv_book.lock:
            self.srv.kv_book._bump()
        self.srv.shutdown(); self.srv.server_close()

    def post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def lease(self, tab, answer=True):
        lease = Lease(self.port, tab, answer)
        self.leases.append(lease)
        return lease

    def keep(self, tab, chat, tokens, salt="s", sent=True):
        return self.post("/studio/kv/keep", {"tab": tab, "chat": chat, "salt": salt, "tokens": tokens, "sent": sent})

    def wait_purges(self, n, timeout=5.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end and len(FakeBackend.purges) < n:
            time.sleep(0.02)
        self.assertGreaterEqual(len(FakeBackend.purges), n, f"expected {n} purges, got {len(FakeBackend.purges)}")
        return [t for _, t in segments(FakeBackend.purges[n - 1][1]["tokens"])]

    def test_media_flag_defers(self):
        self.lease("tabAAAAAAAA"); self.lease("tabBBBBBBBB")
        self.post("/studio/kv/keep", {"tab": "tabAAAAAAAA", "chat": "c1", "salt": "s", "tokens": [1], "sent": True, "media": True})
        self.keep("tabBBBBBBBB", "c2", [2])
        time.sleep(0.4)
        self.keep("tabBBBBBBBB", "c3", [3])
        time.sleep(1.0)
        self.assertEqual(FakeBackend.purges, [])
        self.assertGreater(self.srv.kv_purger.stats["deferred_media"], 0)

    def test_validation(self):
        self.assertEqual(self.post("/studio/kv/keep", {"tab": "bad", "chat": None, "tokens": [1]})[0], 400)
        self.assertEqual(self.keep("tabAAAAAAAA", "c", [kv.SENTINEL])[0], 400)
        self.assertEqual(self.keep("tabAAAAAAAA", "c", [])[0], 400)
        self.assertEqual(self.post("/studio/kv/keep", {"tab": "tabAAAAAAAA", "chat": 5, "tokens": [1]})[0], 400)
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/studio/kv/lease?tab=tabAAAAAAAA")
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(e.exception.code, 400)
        time.sleep(0.6)
        self.assertEqual(FakeBackend.purges, [])

    def test_two_tabs_kept_then_close_drops_one(self):
        a, b = self.lease("tabAAAAAAAA"), self.lease("tabBBBBBBBB")
        self.assertEqual((a.status, b.status), (101, 101))
        self.assertEqual(self.keep("tabAAAAAAAA", "c1", [1, 2, 3])[0], 200)
        self.assertEqual(self.keep("tabBBBBBBBB", "c2", [7, 8])[0], 200)
        self.assertEqual(self.keep("tabAAAAAAAA", "c1", [1, 2, 3, 4])[0], 200)  # growth: no purge
        time.sleep(0.6)
        self.assertEqual(FakeBackend.purges, [])
        self.assertGreater(a.pings, 0)
        n = 0
        b.close()
        time.sleep(0.5)
        self.assertEqual(len(FakeBackend.purges), n, "purged inside the disconnect grace")
        last = self.wait_purges(n + 1, timeout=4)
        self.assertEqual(last, [[1, 2, 3, 4]])
        self.assertEqual(segments(FakeBackend.purges[-1][1]["tokens"])[0][0], kv.salt_hash("s"))

    def test_silent_connection_counts_as_gone(self):
        self.lease("tabAAAAAAAA")
        self.lease("tabSSSSSSSS", answer=False)
        self.keep("tabAAAAAAAA", "c1", [1])
        self.keep("tabSSSSSSSS", "c2", [2])
        last = self.wait_purges(1, timeout=5)
        self.assertEqual(last, [[1]])

    def test_release_is_immediate_and_last_release_purges_nothing(self):
        self.lease("tabAAAAAAAA"); self.lease("tabBBBBBBBB")
        self.keep("tabAAAAAAAA", "c1", [1]); self.keep("tabBBBBBBBB", "c2", [2])
        time.sleep(0.4)
        self.assertEqual(self.post("/studio/kv/release", {"tab": "tabBBBBBBBB"})[0], 200)
        self.assertEqual(self.wait_purges(1, timeout=2), [[1]])
        self.post("/studio/kv/release", {"tab": "tabAAAAAAAA"})
        time.sleep(1.0)
        self.assertEqual(len(FakeBackend.purges), 1)

    def test_purge_waits_for_running_completion(self):
        self.lease("tabAAAAAAAA")
        FakeBackend.stream_seconds = 1.0
        done = threading.Event()

        def chat():
            self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "stream": True})
            done.set()

        self.keep("tabAAAAAAAA", "c1", [1])
        time.sleep(0.4)
        threading.Thread(target=chat, daemon=True).start()
        time.sleep(0.2)
        self.keep("tabAAAAAAAA", "c2", [2])  # new chat in the tab while a reply streams
        time.sleep(0.6)
        self.assertEqual(FakeBackend.purges, [], "purged while a completion was streaming")
        self.assertTrue(done.wait(5))
        ended = time.monotonic()
        self.wait_purges(1)
        self.assertGreaterEqual(FakeBackend.purges[0][0] - ended, kv.DEBOUNCE_SECONDS - 0.1)

    def test_busy_purge_is_retried(self):
        self.lease("tabAAAAAAAA")
        FakeBackend.answers = [409, 409]
        self.keep("tabAAAAAAAA", "c1", [1])
        time.sleep(0.4)
        self.keep("tabAAAAAAAA", None, [1])
        self.wait_purges(3, timeout=4)
        time.sleep(0.5)
        self.assertEqual(len(FakeBackend.purges), 3)

    def test_cap_two_across_three_tabs(self):
        for t in ("tabAAAAAAAA", "tabBBBBBBBB", "tabCCCCCCCC"):
            self.lease(t)
        self.keep("tabAAAAAAAA", "c1", [1]); time.sleep(0.01)
        self.keep("tabBBBBBBBB", "c2", [2]); time.sleep(0.01)
        self.keep("tabCCCCCCCC", "c3", [3])
        self.assertEqual(sorted(self.wait_purges(1)), [[2], [3]])


if __name__ == "__main__":
    unittest.main()
