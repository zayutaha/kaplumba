#!/usr/bin/env python3
"""Offline analysis of a route trace (routes.jsonl) for spec 69.

Answers: is the ~39% decode hit rate at arena=2362 slots a *capacity* limit or a
*policy* limit?  Simulates LRU / Belady over the real expert-access stream and
reports reuse distances and frequency skew.

Usage: python3 bench/analyze_routes.py evidence/t3/oracle/routes.jsonl
"""
import collections
import heapq
import json
import sys

SHARED = 512  # shared expert, always resident, not an arena-slot consumer


def load(path, phase="decode"):
    events = []
    with open(path) as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("type") != "routes" or d.get("phase") != phase:
                continue
            sel = d.get("selected") or []
            block = d.get("block")
            # unique experts in first-seen order; drop shared sentinel.
            # Key by (block, expert): each of the 48 blocks has its own 512 experts.
            seen = set()
            acc = []
            for e in sel:
                if e == SHARED or e in seen:
                    continue
                seen.add(e)
                acc.append((block, e))
            events.append((block, d.get("number"), acc))
    return events


def metrics(events, label):
    freq = collections.Counter()
    for _, _, acc in events:
        freq.update(acc)
    n_events = len(events)
    n_acc = sum(len(a) for _, _, a in events)
    print(f"[{label}] events={n_events} accesses={n_acc} distinct={len(freq)} "
          f"avg/access-event={n_acc/max(1,n_events):.1f}")
    # frequency skew
    total = sum(freq.values())
    for k in (100, 250, 500, 1000, 2000, 4000):
        top = sum(c for _, c in freq.most_common(k))
        print(f"  top {k:>5d} experts cover {100*top/total:5.1f}% of accesses")
    # Reuse distance is intentionally skipped here: the stack-distance loop is
    # O(n) per removal over a 24k-entry stack (~10^10 ops) and is not needed to
    # decide capacity vs policy. LRU/Belady hit rates below answer that.


def simulate(events, capacity, policy):
    """Return hit rate. policy='lru' or 'belady' (optimal offline)."""
    # Flatten to an access stream, tagging each access with its event index.
    stream = []
    for i, (_, _, acc) in enumerate(events):
        for e in acc:
            stream.append((e, i))
    if policy == "lru":
        from collections import OrderedDict
        cache = OrderedDict()
        hits = 0
        for e, _ in stream:
            if e in cache:
                hits += 1
                cache.move_to_end(e)
            else:
                cache[e] = None
                if len(cache) > capacity:
                    cache.popitem(last=False)
        return hits / len(stream)
    # Belady: evict the item whose next use is farthest away.  Lazy-deletion
    # max-heap keeps this O(log n) instead of O(capacity) per miss.
    next_use = {}
    for idx in range(len(stream)-1, -1, -1):
        e = stream[idx][0]
        next_use.setdefault(e, []).append(idx)
    for e in next_use:
        next_use[e].reverse()
    pos = {e: 0 for e in next_use}
    INF = len(stream) + 1
    heap = []  # (-next_use, item); stale entries are discarded lazily
    cache = {}  # e -> current next-use index
    hits = 0
    for i, (e, _) in enumerate(stream):
        if e in cache:
            hits += 1
        elif len(cache) >= capacity:
            while heap:
                neg, victim = heapq.heappop(heap)
                if victim in cache and cache[victim] == -neg:
                    del cache[victim]
                    break
        lst = next_use[e]
        p = pos[e]
        nxt = lst[p+1] if p+1 < len(lst) else INF
        pos[e] = p + 1
        cache[e] = nxt
        heapq.heappush(heap, (-nxt, e))
    return hits / len(stream)


def main():
    path = sys.argv[1]
    events = load(path)
    metrics(events, "decode")
    for cap in (1945, 2362, 3000, 4000, 4464, 6000):
        lru = simulate(events, cap, "lru")
        bel = simulate(events, cap, "belady")
        print(f"capacity={cap:>5d}: LRU={100*lru:5.1f}%  Belady={100*bel:5.1f}%  "
              f"gap={100*(bel-lru):5.1f}pp")


if __name__ == "__main__":
    main()
