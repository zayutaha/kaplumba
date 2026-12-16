import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from server.studio_memory import MemoryStore


class StoreTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = MemoryStore(self.root)

    def test_persistence_and_edit(self):
        with patch.dict(os.environ, {"KAPLUMBA_STUDIO_MEMORY_DIR": str(self.root)}):
            project = self.store.create_project(" School ")
            memory = self.store.create_memory("Use metric units")
            self.store.update_memory(memory["id"], "Use SI units")
            reopened = MemoryStore()
            self.assertEqual(reopened.list_projects(), [project])
            self.assertEqual(reopened.list_memories(), [{**memory, "text": "Use SI units"}])
            self.assertEqual((self.root / "memories.json").stat().st_mode & 0o777, 0o600)

    def test_scope_resolution_digest_and_delete(self):
        a = self.store.create_project("A")["id"]
        b = self.store.create_project("B")["id"]
        personal = self.store.create_memory("Global fact")
        project = self.store.create_memory("A secret", a)
        self.store.create_memory("B secret", b)
        snapshot = self.store.snapshot(a)
        self.assertEqual(self.store.list_memories(), [personal])
        self.assertEqual(self.store.list_memories(a), [project])
        self.assertIn("Global fact", snapshot["block"])
        self.assertIn("A secret", snapshot["block"])
        self.assertNotIn("B secret", snapshot["block"])
        self.assertNotIn("A secret", self.store.resolve_prompt_block(b))
        self.assertNotIn("A secret", self.store.resolve_prompt_block())
        self.store.update_memory(personal["id"], "New fact")
        self.assertNotEqual(self.store.memory_digest(a), snapshot["digest"])
        self.assertIn("Global fact", snapshot["block"])
        self.store.delete_project(a)
        with self.assertRaises(KeyError):
            self.store.list_memories(a)
        self.assertEqual(self.store.snapshot(a), self.store.snapshot())
        self.assertNotIn(project, json.loads((self.root / "memories.json").read_text()))
        self.assertIn("B secret", self.store.resolve_prompt_block(b))
        self.store.delete_memory(personal["id"])
        self.assertEqual(self.store.resolve_prompt_block(), "")

    def test_concurrent_writes(self):
        def save(i):
            return MemoryStore(self.root).create_memory(f"fact {i}")["id"]

        with ThreadPoolExecutor(max_workers=8) as pool:
            ids = set(pool.map(save, range(40)))
        self.assertEqual(len(ids), 40)
        self.assertEqual({m["id"] for m in self.store.list_memories()}, ids)

    def test_reject_invalid_missing_and_full_scope_without_write(self):
        for value in (" ", None, "x" * 2049, "\x00", "\ud800"):
            with self.subTest(value=repr(value)[:60]), self.assertRaises(ValueError):
                self.store.create_memory(value)
        with self.assertRaises(KeyError):
            self.store.create_memory("fact", "unknown")
        for i in range(3):
            self.store.create_memory("x" * 2048)
        before = self.store.list_memories()
        with self.assertRaisesRegex(ValueError, "scope is full"):
            self.store.create_memory("x" * 2048)
        self.assertEqual(self.store.list_memories(), before)

    def test_failed_replacement_preserves_existing_file(self):
        memory = self.store.create_memory("old")
        with patch.object(Path, "replace", side_effect=OSError("fake failure")):
            with self.assertRaisesRegex(OSError, "fake failure"):
                self.store.update_memory(memory["id"], "new")
        self.assertEqual(self.store.list_memories(), [memory])
        self.assertEqual(list(self.root.glob(".memories-*")), [])

    def test_interrupted_cascade_keeps_project_rows_inaccessible(self):
        a = self.store.create_project("A")["id"]
        gone = self.store.create_memory("secret", a)
        write = self.store._write

        def fail_compaction(collection, rows):
            if collection == "memories":
                raise OSError("fake failure")
            write(collection, rows)

        with patch.object(self.store, "_write", side_effect=fail_compaction), self.assertLogs():
            self.store.delete_project(a)
        with self.assertRaises(KeyError):
            self.store.update_memory(gone["id"], "replacement")
        self.assertEqual(self.store.resolve_prompt_block(a), "")
        self.store.create_memory("survivor")
        self.assertNotIn(gone, json.loads((self.root / "memories.json").read_text()))
