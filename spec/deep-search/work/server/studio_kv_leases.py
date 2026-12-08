"""Studio multi-tab KV leases (spec/multi-tab-kv).

Each open Studio tab holds a lease (one long-lived connection) and reports the
prompt tokens its current conversation needs kept. The gateway decides what
stays protected and purges everything else from the engine's cache:

- the CHAT_CAP chats with the most recent activity (a message sent, or the chat
  opened in a tab) within IDLE_SECONDS, deduplicated across tabs;
- the PREFIX_CAP most recent prefix-only chains (tabs showing an empty chat);
- a tab counts until LOST_GRACE_SECONDS after its last connection closed, or
  until it releases its lease.

A purge runs only when something loses protection (a tab closed or lost, a new or
switched chat, the cap displacing a chat, the idle limit), never because a chat
grew. It carries every protected chain, each under its own salt, as segments
SENTINEL, s0, s1, s2, s3, chain... (engine Cache::purge). The engine refuses a
purge while busy; the purger retries in the background and nobody waits on it.

A chat with images or PDFs ("media") cannot be described by tokens alone (the
engine keys those blocks by image identity too), so while such a chat is
protected the purge is deferred rather than erasing its KV.
Standard library only.
"""
import hashlib
import threading
import time

SENTINEL = 0xFFFFFFFF
CHAT_CAP = 2
PREFIX_CAP = 2
IDLE_SECONDS = 30 * 60
LOST_GRACE_SECONDS = 30.0
DEBOUNCE_SECONDS = 3.0
RETRY_SECONDS = 1.0
TICK_SECONDS = 5.0
MAX_TABS = 64
MAX_TOKENS = 1 << 20  # the engine's purge limit (ProtocolLimits::maxPromptTokens)


def salt_hash(salt):
    """The 128-bit salt the backend keys its cache with (request_fields.cache_salt)."""
    if salt is None:
        return 0
    digest = hashlib.blake2b(salt.encode("utf-8", "surrogatepass"), digest_size=16, person=b"splash-salt").digest()
    return int.from_bytes(digest, "little")


def salt_words(value):
    return [(value >> (32 * i)) & 0xFFFFFFFF for i in range(4)]


def join_chains(chains):
    """[(salt, tokens)] -> one segmented keep list, cut to the engine's limit."""
    out = []
    for salt, tokens in chains:
        room = MAX_TOKENS - len(out) - 5
        if room <= 0:
            break
        out.append(SENTINEL)
        out.extend(salt_words(salt_hash(salt)))
        out.extend(tokens[:room])
    return out


def valid_tokens(tokens):
    return (isinstance(tokens, list) and len(tokens) <= MAX_TOKENS and
            all(isinstance(t, int) and not isinstance(t, bool) and 0 <= t < SENTINEL for t in tokens))


class Entry:
    __slots__ = ("chat", "salt", "tokens", "active_at", "reported_at", "media")

    def __init__(self, chat, salt, tokens, active_at, reported_at, media=False):
        self.chat, self.salt, self.tokens = chat, salt, tokens
        self.active_at, self.reported_at, self.media = active_at, reported_at, media

    def key(self):
        return ("chat", self.salt, self.chat) if self.chat is not None else ("prefix", self.salt, tuple(self.tokens))


class LeaseBook:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.Lock()
        self.tabs = {}  # tab -> {"entry": Entry|None, "conns": int, "lost_at": float|None}
        self.changed = threading.Condition(self.lock)
        self.version = 0
        self.reported_keys = set()  # every chain reported since the purger last took them

    def _tab(self, tab, now):
        t = self.tabs.get(tab)
        if t is None:
            if len(self.tabs) >= MAX_TABS:
                # Forget the tab lost longest ago, else the one reported least recently.
                victim = min(self.tabs, key=lambda k: (self.tabs[k]["lost_at"] is None,
                                                       self.tabs[k]["lost_at"] or 0,
                                                       self.tabs[k]["entry"].reported_at if self.tabs[k]["entry"] else 0))
                del self.tabs[victim]
            # A tab known only from a report counts from now, as if its lease had just dropped,
            # until its connection arrives.
            t = self.tabs[tab] = {"entry": None, "conns": 0, "lost_at": now}
        return t

    def _bump(self):
        self.version += 1
        self.changed.notify_all()

    def connected(self, tab):
        with self.lock:
            t = self._tab(tab, self.clock())
            t["conns"] += 1
            t["lost_at"] = None
            self._bump()

    def disconnected(self, tab):
        with self.lock:
            t = self.tabs.get(tab)
            if t is None:
                return
            t["conns"] = max(0, t["conns"] - 1)
            if t["conns"] == 0:
                t["lost_at"] = self.clock()
            self._bump()

    def release(self, tab):
        with self.lock:
            if self.tabs.pop(tab, None) is not None:
                self._bump()

    def report(self, tab, chat, salt, tokens, sent=False, media=False):
        now = self.clock()
        with self.lock:
            t = self._tab(tab, now)
            old = t["entry"]
            same = old is not None and old.chat == chat and old.salt == salt
            # Activity: a message sent, or a chat newly shown in this tab.
            active_at = now if (sent or not same) else old.active_at
            t["entry"] = Entry(chat, salt, list(tokens), active_at, now, bool(media) and chat is not None)
            self.reported_keys.add(t["entry"].key())
            self._bump()

    def live(self, now):
        return {k: t for k, t in self.tabs.items()
                if t["lost_at"] is None or now - t["lost_at"] < LOST_GRACE_SECONDS}

    def protected(self, now=None):
        """([(salt, tokens)] the next purge keeps, may_purge): may_purge needs some tab
        known and every live tab to have said what it needs (a tab that has connected but
        not reported yet would otherwise lose everything, the shared prefix included)."""
        plan = self.plan(now)
        return plan["keep"], plan["may_purge"]

    def plan(self, now=None):
        """keep: [(salt, tokens)]; keys: their identities; media: a protected chat has
        media; may_purge: as protected()."""
        now = self.clock() if now is None else now
        with self.lock:
            live = self.live(now).values()
            entries = [t["entry"] for t in live if t["entry"] is not None]
            known = bool(self.tabs) and all(t["entry"] is not None for t in live)
        chats, prefixes = {}, {}
        for e in entries:
            if e.chat is None:
                key = (e.salt, tuple(e.tokens))
                if key not in prefixes or prefixes[key].reported_at < e.reported_at:
                    prefixes[key] = e
                continue
            if now - e.active_at > IDLE_SECONDS:
                continue
            key = (e.salt, e.chat)
            cur = chats.get(key)
            if cur is None:
                chats[key] = Entry(e.chat, e.salt, e.tokens, e.active_at, e.reported_at, e.media)
            else:
                if e.reported_at > cur.reported_at:
                    cur.tokens, cur.reported_at, cur.media = e.tokens, e.reported_at, e.media
                cur.active_at = max(cur.active_at, e.active_at)
        top_chats = sorted(chats.values(), key=lambda e: e.active_at, reverse=True)[:CHAT_CAP]
        top_prefixes = sorted(prefixes.values(), key=lambda e: e.reported_at, reverse=True)[:PREFIX_CAP]
        kept = top_chats + top_prefixes
        return {"keep": [(e.salt, e.tokens) for e in kept], "keys": {e.key() for e in kept},
                "media": any(e.media for e in top_chats), "may_purge": known}

    def take_reported(self):
        with self.lock:
            keys, self.reported_keys = self.reported_keys, set()
            return keys

    def expire(self, now=None):
        """Forget tabs past their grace period. True when any went."""
        now = self.clock() if now is None else now
        with self.lock:
            gone = [k for k, t in self.tabs.items()
                    if t["lost_at"] is not None and now - t["lost_at"] >= LOST_GRACE_SECONDS]
            for k in gone:
                del self.tabs[k]
            return bool(gone)


class Purger:
    """Purges when something protected since the last purge is protected no longer.
    purge(tokens) -> HTTP status: 200 done, 409/503 busy (retry), anything else gives
    up on that change."""

    def __init__(self, book, purge, clock=time.monotonic):
        self.book, self.purge, self.clock = book, purge, clock
        self.seen = set()          # keys protected at some point since the last purge
        self.completion_ended = -1e18
        self.in_flight = 0
        self.flight_lock = threading.Lock()
        self.stats = {"purges": 0, "busy": 0, "errors": 0, "deferred_media": 0}

    # Chat completions passing through the gateway.
    def completion_started(self):
        with self.flight_lock:
            self.in_flight += 1

    def completion_finished(self):
        with self.flight_lock:
            self.in_flight = max(0, self.in_flight - 1)
            self.completion_ended = self.clock()
        with self.book.lock:
            self.book._bump()

    def due(self, now):
        """The keep list when a purge should be attempted now, else None."""
        self.book.expire(now)
        plan = self.book.plan(now)
        # Everything reported since the last purge counts, protected or not, even a chat
        # displaced before this thread ever saw it protected.
        self.seen |= self.book.take_reported()
        if not plan["may_purge"]:
            return None
        dropped = self.seen - plan["keys"]
        self.seen |= plan["keys"]
        if not dropped:
            return None
        if plan["media"]:
            self.stats["deferred_media"] += 1
            return None
        with self.flight_lock:
            if self.in_flight or now - self.completion_ended < DEBOUNCE_SECONDS:
                return None
        return plan

    def step(self):
        """One attempt. Returns the seconds to wait before the next."""
        now = self.clock()
        plan = self.due(now)
        if plan is None:
            with self.flight_lock:
                wait = DEBOUNCE_SECONDS - (now - self.completion_ended)
            return max(0.2, min(TICK_SECONDS, wait if wait > 0 else TICK_SECONDS))
        try:
            status = self.purge(join_chains(plan["keep"]))
        except Exception:  # noqa: BLE001 - backend down: try again later
            status = 503
        if status in (409, 503):
            self.stats["busy"] += 1
            return RETRY_SECONDS
        # Done, or refused for good: either way this change is settled.
        self.seen = set(plan["keys"])
        self.stats["purges" if status == 200 else "errors"] += 1
        return 0.2

    def run(self, stop=None):
        while stop is None or not stop.is_set():
            wait = self.step()
            with self.book.lock:
                version = self.book.version
                self.book.changed.wait_for(lambda: self.book.version != version, timeout=wait)

    def start(self):
        thread = threading.Thread(target=self.run, name="studio-kv-purger", daemon=True)
        thread.start()
        return thread
