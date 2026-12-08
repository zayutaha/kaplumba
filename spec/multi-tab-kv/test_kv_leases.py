"""Unit tests for server/studio_kv_leases.py (spec/multi-tab-kv).

Run: python3 -m unittest spec/multi-tab-kv/test_kv_leases.py
     (KV_LEASES_ROOT=<dir holding server/> overrides the default stack-s93 root.)
"""
import hashlib
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(os.environ.get("KV_LEASES_ROOT", Path.home() / ".kaplumba/bin/stack-s93/root"))
sys.path.insert(0, str(ROOT))
from server import studio_kv_leases as kv  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def chain(n, base):
    return [base + i for i in range(n)]


def segments(tokens):
    """Parse a segmented keep list back into [(salt_int, tokens)]."""
    out, i = [], 0
    while i < len(tokens):
        assert tokens[i] == kv.SENTINEL, tokens[i]
        w = tokens[i + 1:i + 5]
        salt = w[0] | w[1] << 32 | w[2] << 64 | w[3] << 96
        j = i + 5
        while j < len(tokens) and tokens[j] != kv.SENTINEL:
            j += 1
        out.append((salt, tokens[i + 5:j]))
        i = j
    return out


class BookTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.book = kv.LeaseBook(self.clock)

    def keep(self):
        return self.book.protected()[0]

    def open(self, tab, chat, tokens, salt="s", sent=False):
        self.book.connected(tab)
        self.book.report(tab, chat, salt, tokens, sent=sent)

    def test_salt_hash_matches_backend(self):
        digest = hashlib.blake2b(b"inkling-studio-system-prefix-v1:nomem", digest_size=16, person=b"splash-salt").digest()
        self.assertEqual(kv.salt_hash("inkling-studio-system-prefix-v1:nomem"), int.from_bytes(digest, "little"))
        backend = Path.home() / ".kaplumba/studio-runtime/server/request_fields.py"
        if backend.exists():
            sys.path.insert(0, str(backend.parent.parent))
            try:
                from server import request_fields  # type: ignore
                self.assertEqual(kv.salt_hash("abc"), request_fields.cache_salt({"cache_salt": "abc"}))
            except ImportError:
                pass
        self.assertEqual(kv.salt_hash(None), 0)

    def test_join_round_trips_salts_and_chains(self):
        joined = kv.join_chains([("a", [1, 2, 3]), (None, [7])])
        self.assertEqual(segments(joined), [(kv.salt_hash("a"), [1, 2, 3]), (0, [7])])

    def test_two_tabs_both_protected(self):
        self.open("A", "c1", chain(100, 0), sent=True)
        self.clock.t += 1
        self.open("B", "c2", chain(100, 1000), sent=True)
        self.assertEqual(sorted(len(t) for _, t in self.keep()), [100, 100])

    def test_cap_two_lru_by_activity(self):
        self.open("A", "c1", [1], sent=True)
        self.clock.t += 1
        self.open("B", "c2", [2], sent=True)
        self.clock.t += 1
        self.open("C", "c3", [3], sent=True)
        self.assertEqual(sorted(t for _, t in self.keep()), [[2], [3]])
        self.clock.t += 1
        self.book.report("A", "c1", "s", [1, 1], sent=True)  # A sends again: B is now least recent
        self.assertEqual(sorted(t for _, t in self.keep()), [[1, 1], [3]])

    def test_same_chat_in_two_tabs_counts_once(self):
        self.open("C", "c2", [9], sent=True)
        self.clock.t += 1
        self.open("A", "c1", [1], sent=True)
        self.clock.t += 1
        self.open("B", "c1", [1, 2], sent=False)
        # c1 is the most recent in both A and B; counted twice it would push c2 out.
        keep = sorted(t for _, t in self.keep())
        self.assertEqual(keep, [[1, 2], [9]])  # newest report's tokens, one slot

    def test_new_chat_in_tab_drops_old_chat(self):
        self.open("A", "c1", [1, 2, 3], sent=True)
        self.book.report("A", None, "s", [1])  # New chat: prefix only
        self.assertEqual(self.keep(), [("s", [1])])

    def test_idle_thirty_minutes_unprotects(self):
        self.open("A", "c1", [1], sent=True)
        self.clock.t += kv.IDLE_SECONDS - 1
        self.assertEqual(len(self.keep()), 1)
        self.clock.t += 2
        self.assertEqual(self.keep(), [])

    def test_non_sent_report_keeps_activity_time(self):
        self.open("A", "c1", [1], sent=True)
        self.clock.t += kv.IDLE_SECONDS - 10
        self.book.report("A", "c1", "s", [1, 2], sent=False)
        self.clock.t += 20
        self.assertEqual(self.keep(), [])

    def test_disconnect_grace_then_gone(self):
        self.open("A", "c1", [1], sent=True)
        self.book.disconnected("A")
        self.clock.t += kv.LOST_GRACE_SECONDS - 1
        self.assertEqual(len(self.keep()), 1)
        self.book.connected("A")  # reconnect inside the grace keeps it
        self.book.disconnected("A")
        self.clock.t += kv.LOST_GRACE_SECONDS + 1
        self.assertEqual(self.keep(), [])
        self.assertTrue(self.book.expire())
        self.assertFalse(self.book.tabs)

    def test_two_connections_one_tab(self):
        self.open("A", "c1", [1], sent=True)
        self.book.connected("A")
        self.book.disconnected("A")
        self.clock.t += kv.LOST_GRACE_SECONDS + 1
        self.assertEqual(len(self.keep()), 1)

    def test_unreported_live_tab_blocks_purging(self):
        self.open("A", "c1", [1], sent=True)
        self.book.connected("B")
        self.assertEqual(self.book.protected()[1], False)
        self.book.report("B", None, "s", [5])
        self.assertEqual(self.book.protected()[1], True)

    def test_release_is_immediate(self):
        self.open("A", "c1", [1], sent=True)
        self.book.release("A")
        self.assertEqual(self.book.protected(), ([], False))

    def test_report_without_connection_expires(self):
        self.book.report("Z", "c1", "s", [1], sent=True)
        self.assertEqual(len(self.keep()), 1)
        self.clock.t += kv.LOST_GRACE_SECONDS + 1
        self.assertEqual(self.keep(), [])

    def test_prefixes_capped_and_deduped(self):
        for i, tab in enumerate("ABCD"):
            self.open(tab, None, [i % 3], salt="p")
            self.clock.t += 1
        keep = self.keep()
        self.assertEqual(len(keep), kv.PREFIX_CAP)
        self.assertEqual(sorted(t for _, t in keep), [[0], [2]])

    def test_salts_distinguish_chats(self):
        self.open("A", "c1", [1], salt="x", sent=True)
        self.clock.t += 1
        self.open("B", "c1", [1], salt="y", sent=True)
        self.assertEqual(sorted(s for s, _ in self.keep()), ["x", "y"])

    def test_tab_table_bounded(self):
        for i in range(kv.MAX_TABS + 10):
            self.book.report(f"T{i}", None, "s", [i])
        self.assertLessEqual(len(self.book.tabs), kv.MAX_TABS)

    def test_valid_tokens(self):
        self.assertTrue(kv.valid_tokens([0, 1, kv.SENTINEL - 1]))
        self.assertFalse(kv.valid_tokens([kv.SENTINEL]))
        self.assertFalse(kv.valid_tokens([True]))
        self.assertFalse(kv.valid_tokens("12"))


class PurgerTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.book = kv.LeaseBook(self.clock)
        self.calls, self.answers = [], []
        self.purger = kv.Purger(self.book, self.fake, self.clock)

    def fake(self, tokens):
        self.calls.append(tokens)
        return self.answers.pop(0) if self.answers else 200

    def kept(self, i=-1):
        return sorted(t for _, t in segments(self.calls[i]))

    def test_no_tabs_no_purge(self):
        self.purger.step()
        self.assertEqual(self.calls, [])

    def test_connected_tab_without_report_never_purges_everything(self):
        self.book.connected("A")
        self.purger.step()
        self.assertEqual(self.calls, [])

    def test_growth_alone_never_purges(self):
        self.book.connected("A")
        self.book.report("A", "c1", "s", [1, 2], sent=True)
        self.purger.step()
        self.book.report("A", "c1", "s", [1, 2, 3], sent=True)
        self.purger.step()
        self.assertEqual(self.calls, [])

    def test_new_chat_in_tab_purges_old_chat(self):
        self.book.connected("A")
        self.book.report("A", "c1", "s", [1, 2], sent=True)
        self.purger.step()
        self.book.report("A", None, "s", [1])
        self.purger.step()
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(segments(self.calls[0]), [(kv.salt_hash("s"), [1])])
        self.purger.step()
        self.assertEqual(len(self.calls), 1, "purged again without a new drop")

    def test_busy_retries_until_done(self):
        self.book.connected("A")
        self.book.report("A", "c1", "s", [1])
        self.purger.step()
        self.book.report("A", "c2", "s", [2])
        self.answers = [409, 409, 200]
        waits = [self.purger.step() for _ in range(4)]
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(waits[:2], [kv.RETRY_SECONDS, kv.RETRY_SECONDS])
        self.assertEqual(self.purger.stats["purges"], 1)

    def test_waits_for_completions_and_debounce(self):
        self.book.connected("A")
        self.book.report("A", "c1", "s", [1])
        self.purger.step()
        self.book.report("A", "c2", "s", [2])
        self.purger.completion_started()
        self.purger.step()
        self.assertEqual(self.calls, [])
        self.purger.completion_finished()
        self.clock.t += kv.DEBOUNCE_SECONDS - 0.5
        self.purger.step()
        self.assertEqual(self.calls, [])
        self.clock.t += 1
        self.purger.step()
        self.assertEqual(len(self.calls), 1)

    def test_closing_tab_triggers_purge_without_it(self):
        self.book.connected("A"); self.book.report("A", "c1", "s", [1], sent=True)
        self.book.connected("B"); self.book.report("B", "c2", "s", [2], sent=True)
        self.purger.step()
        self.assertEqual(self.calls, [])
        self.book.disconnected("B")
        self.clock.t += kv.LOST_GRACE_SECONDS + 1
        self.purger.step()
        self.assertEqual(self.kept(), [[1]])

    def test_displaced_before_seen_still_purges(self):
        for i, tab in enumerate("ABC"):
            self.book.connected(tab)
            self.book.report(tab, f"c{i}", "s", [i], sent=True)
            self.clock.t += 1
        self.purger.step()  # first look after all three reports
        self.assertEqual(self.kept(), [[1], [2]])

    def test_cap_displacement_purges(self):
        for i, tab in enumerate("ABC"):
            self.book.connected(tab)
            self.book.report(tab, f"c{i}", "s", [i], sent=True)
            self.clock.t += 1
            self.purger.step()
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.kept(), [[1], [2]])

    def test_idle_expiry_purges(self):
        self.book.connected("A"); self.book.report("A", "c1", "s", [1], sent=True)
        self.book.connected("B"); self.book.report("B", None, "s", [9])
        self.purger.step()
        self.clock.t += kv.IDLE_SECONDS + 1
        self.purger.step()
        self.assertEqual(self.kept(), [[9]])

    def test_media_chat_defers_purge_until_unprotected(self):
        self.book.connected("A"); self.book.report("A", "c1", "s", [1], sent=True, media=True)
        self.book.connected("B"); self.book.report("B", "c2", "s", [2], sent=True)
        self.purger.step()
        self.book.report("B", "c3", "s", [3], sent=True)  # c2 dropped, but c1 (media) is protected
        self.purger.step()
        self.assertEqual(self.calls, [])
        self.assertGreater(self.purger.stats["deferred_media"], 0)
        self.book.report("A", "c4", "s", [4], sent=True)  # media chat no longer shown
        self.purger.step()
        self.assertEqual(self.kept(), [[3], [4]])

    def test_last_tab_gone_purges_nothing(self):
        self.book.connected("A"); self.book.report("A", "c1", "s", [1])
        self.purger.step()
        self.book.release("A")
        self.purger.step()
        self.assertEqual(self.calls, [])

    def test_hard_error_settles_the_change(self):
        self.book.connected("A"); self.book.report("A", "c1", "s", [1])
        self.purger.step()
        self.book.report("A", "c2", "s", [2])
        self.answers = [400]
        self.purger.step(); self.purger.step()
        self.assertEqual(len(self.calls), 1)
        self.book.report("A", "c3", "s", [3])
        self.purger.step()
        self.assertEqual(len(self.calls), 2)


if __name__ == "__main__":
    unittest.main()
