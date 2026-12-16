import io
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from server import studio_tools
from server.studio_gateway import Handler
from server.studio_memory import MemoryStore


class GatewayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.server = SimpleNamespace(open_access=True, backend=None, server_address=("0.0.0.0", 18821),
                                      memory_store=MemoryStore(directory.name))

    def request(self, method, path, body=None, *, peer="127.0.0.1", **headers):
        headers = {"Host": "127.0.0.1:18821", **headers}
        if body is not None:
            body = json.dumps(body).encode()
            headers = {"Content-Type": "application/json", "Content-Length": len(body), **headers}
        raw = f"{method} {path} HTTP/1.1\r\n"
        raw += "".join(f"{name}: {value}\r\n" for name, value in headers.items())
        handler = Handler.__new__(Handler)
        handler.server = self.server
        handler.client_address = (peer, 9000)
        handler.rfile = io.BytesIO((raw + "\r\n").encode() + (body or b""))
        handler.wfile = io.BytesIO()
        handler.handle_one_request()
        header, data = handler.wfile.getvalue().split(b"\r\n\r\n", 1)
        self.assertIn(b"Cache-Control: no-store", header)
        self.assertNotIn(b"Access-Control-Allow-Origin", header)
        return int(header.split()[1]), json.loads(data)

    def test_projects_and_settings_crud(self):
        status, payload = self.request("POST", "/studio/projects", {"name": "Work"})
        self.assertEqual(status, 201)
        project = payload["project"]
        p = project["id"]
        self.assertEqual(self.request("GET", "/studio/projects"), (200, {"projects": [project]}))
        personal = self.request("POST", "/studio/memories", {"text": "personal"})[1]["memory"]
        scoped = self.request("POST", "/studio/memories", {"text": "scoped", "project_id": p})[1]["memory"]
        item = "/studio/memories/" + scoped["id"]
        scope = "/studio/memories?project_id=" + p
        self.assertEqual(self.request("GET", "/studio/memories"), (200, {"memories": [personal]}))
        self.assertEqual(self.request("GET", scope), (200, {"memories": [scoped]}))
        snapshot = self.request("GET", "/studio/memory-epoch?project_id=" + p)[1]
        self.assertIn("personal", snapshot["block"])
        self.assertIn("scoped", snapshot["block"])
        self.assertEqual(self.request("PATCH", item, {"text": "edited"})[1]["memory"]["text"], "edited")
        self.assertNotEqual(self.request("GET", "/studio/memory-epoch?project_id=" + p)[1]["digest"], snapshot["digest"])
        self.assertEqual(self.request("DELETE", "/studio/memories/" + personal["id"])[0], 200)
        self.assertEqual(self.request("DELETE", "/studio/projects/" + p)[0], 200)
        self.assertEqual(self.request("DELETE", item)[0], 404)
        self.assertEqual(self.request("GET", scope)[0], 404)
        self.assertEqual(self.request("GET", "/studio/memory-epoch?project_id=" + p)[1]["block"], "")

    def test_strict_loopback_and_origin_even_when_gateway_is_open(self):
        for headers in (
            {"peer": "192.168.0.50"},
            {"Host": "example.com:18821"},
            {"Host": "localhost:18822"},
            {"Origin": "https://127.0.0.1:18821"},
            {"Origin": "http://localhost:18821"},
            {"Host": "localhost.:18821", "Origin": "http://localhost:18821"},
            {"Origin": ""},
            {"Origin": "http://127.0.0.1:18822"},
            {"Origin": "null"},
            {"Sec-Fetch-Site": "cross-site"},
            {"Sec-Fetch-Site": "same-site"},
        ):
            with self.subTest(headers=headers):
                for method, path in (("GET", "/studio/memory-epoch"), ("POST", "/studio/projects"),
                                     ("PATCH", "/studio/memories/x"), ("DELETE", "/studio/projects/x")):
                    self.assertEqual(self.request(method, path, **headers)[0], 403)
        self.assertEqual(self.request("GET", "/studio/projects", Origin="http://127.0.0.1:18821")[0], 200)
        self.assertEqual(self.request("GET", "/studio/projects", Host="localhost:18821",
                                      Origin="http://localhost:18821")[0], 200)

    def test_api_validation(self):
        self.assertEqual(self.request("POST", "/studio/memories", ["not an object"])[0], 400)
        self.assertEqual(self.request("POST", "/studio/memories", {"text": "x"}, **{"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.request("POST", "/studio/memories", {"text": "x"}, **{"Content-Length": -1})[0], 400)
        self.assertEqual(self.request("POST", "/studio/memories", {"text": "x" * 33000})[0], 413)
        self.assertEqual(self.request("GET", "/studio/projects/")[0], 404)
        self.assertEqual(self.request("DELETE", "/studio/memories/%2F")[0], 404)
        self.assertEqual(self.request("PATCH", "/studio/projects")[0], 405)

    def memory_tool(self, arguments, *, project_id=None, **overrides):
        body = {
            "name": "memory", "arguments": arguments, "level": "off",
            "memory_chat": {"enabled": True, "private": False, "project_id": project_id},
            **overrides,
        }
        return self.request("POST", "/studio/tool", body, **{"X-Splash-Studio": "1"})

    def test_memory_tool_crud_updates_store_and_next_snapshot(self):
        store = self.server.memory_store
        project_id = store.create_project("Work")["id"]
        first = store.snapshot(project_id)
        for scope, target in (("personal", None), ("project", project_id)):
            with self.subTest(scope=scope):
                opts = {"project_id": project_id}
                status, saved = self.memory_tool({"action": "save", "scope": scope, "text": f"{scope} note"}, **opts)
                self.assertEqual(status, 200)
                self.assertTrue(saved["ok"], saved)
                row, = store.list_memories(target)
                after_save = store.snapshot(project_id)
                self.assertIn(row["id"], saved["output"])
                self.assertIn(row["id"], after_save["block"])
                self.assertIn(row["text"], after_save["block"])
                self.assertNotEqual(first["digest"], after_save["digest"])
                by_text = {"previous_text": row["text"]}
                by_id = {"memory_id": row["id"]}
                status, updated = self.memory_tool(json.dumps({
                    "action": "update", "scope": scope, "text": "edited",
                    **(by_text if target is None else by_id),
                }), **opts)
                self.assertEqual(status, 200)
                self.assertTrue(updated["ok"], updated)
                after_update = store.snapshot(project_id)
                self.assertIn("edited", after_update["block"])
                self.assertNotIn(row["text"], after_update["block"])
                self.assertNotEqual(after_save["digest"], after_update["digest"])
                status, deleted = self.memory_tool({
                    "action": "delete", "scope": scope,
                    **(by_id if target is None else {"previous_text": "edited"}),
                }, **opts)
                self.assertEqual(status, 200)
                self.assertTrue(deleted["ok"], deleted)
                self.assertEqual(store.list_memories(target), [])
                self.assertEqual(store.snapshot(project_id), first)

    def test_memory_tool_guards_and_approval(self):
        args = {"action": "save", "scope": "personal", "text": "note"}
        for context in (None, {}, {"enabled": False, "private": False}, {"enabled": True, "private": True},
                        {"enabled": True, "private": 0}, {"enabled": "true", "private": False}):
            with self.subTest(context=context):
                self.assertEqual(self.memory_tool(args, memory_chat=context, approved=True)[0], 403)
        self.assertEqual(self.memory_tool(args, memory_chat={"enabled": True, "private": False, "project_id": []})[0], 400)
        allowed = {"name": "memory", "arguments": args, "level": "off",
                   "memory_chat": {"enabled": True, "private": False}}
        for headers in ({"peer": "192.168.0.50"}, {"Origin": "http://localhost:18821"},
                        {"Sec-Fetch-Site": "cross-site"}):
            with self.subTest(headers=headers):
                tagged = {**headers, "X-Splash-Studio": "1"}
                self.assertEqual(self.request("POST", "/studio/tool", allowed, **tagged)[0], 403)
                catalog = self.request("GET", "/studio/tools", **headers)[1]
                self.assertFalse(catalog["memory_available"])
                self.assertNotIn("memory", {tool["name"] for tool in catalog["tools"]})
        catalog = self.request("GET", "/studio/tools")[1]
        self.assertTrue(catalog["memory_available"])
        self.assertIn("memory", {tool["name"] for tool in catalog["tools"]})
        self.assertFalse(studio_tools.info()["memory_available"])
        status, approval = self.memory_tool(args, level="ask")
        self.assertEqual(status, 200)
        self.assertTrue(approval["needs_approval"])
        with patch.object(studio_tools, "MODE", "none"):
            self.assertFalse(self.memory_tool(args, approved=True)[1]["ok"])
        self.assertFalse(studio_tools.run(allowed)["ok"])
        self.assertEqual(self.server.memory_store.list_memories(), [])
        self.assertTrue(self.memory_tool(args, level="ask", approved=True)[1]["ok"])

    def test_memory_tool_rejects_cross_scope_and_invalid_writes(self):
        store = self.server.memory_store
        a, b = (store.create_project(name)["id"] for name in ("A", "B"))
        foreign = store.create_memory("B note", b)
        personal = store.create_memory("Personal note")
        for args, project_id in (
            ({"action": "delete", "scope": "project", "memory_id": foreign["id"]}, a),
            ({"action": "delete", "scope": "personal", "memory_id": foreign["id"]}, b),
            ({"action": "update", "scope": "project", "memory_id": personal["id"], "text": "wrong"}, a),
            ({"action": "delete", "scope": "project", "previous_text": foreign["text"]}, a),
            ({"action": "save", "scope": "project", "text": "missing project"}, None),
            ({"action": "save", "scope": "project", "text": "deleted project"}, "missing"),
            ({"action": "save", "scope": "project", "project_id": b, "text": "injected project"}, a),
            ({"action": "delete", "scope": "personal"}, a),
            ({"action": "delete", "scope": "personal", "memory_id": []}, a),
            ({"action": "delete", "scope": "personal", "memory_id": personal["id"], "previous_text": personal["text"]}, a),
            ({"action": "update", "scope": "personal", "memory_id": personal["id"], "text": " "}, a),
        ):
            with self.subTest(args=args, project_id=project_id):
                status, result = self.memory_tool(args, project_id=project_id)
                self.assertEqual(status, 200)
                self.assertFalse(result["ok"], result)
        self.assertEqual(store.list_memories(b), [foreign])
        self.assertEqual(store.list_memories(a), [])
        duplicate = store.create_memory(personal["text"])
        result = self.memory_tool({"action": "delete", "scope": "personal", "previous_text": personal["text"]})[1]
        self.assertFalse(result["ok"])
        self.assertIn("Multiple memories", result["output"])
        self.assertEqual(store.list_memories(), [personal, duplicate])

    def test_memory_tool_handles_store_failure(self):
        store = self.server.memory_store
        row = store.create_memory("original")
        with patch.object(store, "_write", side_effect=OSError("private pathname")):
            status, result = self.memory_tool({
                "action": "update", "scope": "personal", "memory_id": row["id"], "text": "replacement"
            })
        self.assertEqual(status, 200)
        self.assertFalse(result["ok"])
        self.assertNotIn("private pathname", result["output"])
        self.assertEqual(store.list_memories(), [row])
