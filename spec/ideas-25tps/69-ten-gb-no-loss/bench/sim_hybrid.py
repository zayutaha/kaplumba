#!/usr/bin/env python3
"""Practical lookahead eviction: Belady when next use is known within H
events, LRU otherwise.  The engine's one-block lookahead supplies H=1..6.
Usage: python3 bench/sim_hybrid.py routes.jsonl [capacity] [events]
"""
import collections
import json
import sys

SHARED = 512


def load(path, limit):
    ev = []
    with open(path) as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("type") != "routes" or d.get("phase") != "decode":
                continue
            seen, acc = set(), []
            for e in d.get("selected") or []:
                if e == SHARED or e in seen:
                    continue
                seen.add(e)
                acc.append((d.get("block"), e))
            ev.append(acc)
            if len(ev) >= limit:
                break
    return ev


def hybrid(ev, cap, horizon):
    n = len(ev)
    nxt = {}
    for i in range(n - 1, -1, -1):
        for e in ev[i]:
            nxt.setdefault(e, []).append(i)
    for e in nxt:
        nxt[e].reverse()
    pos = {e: 0 for e in nxt}
    lru = collections.OrderedDict()   # key -> next_use (INF if unknown)
    hit = tot = 0
    INF = n + 1
    for i, acc in enumerate(ev):
        for e in acc:
            tot += 1
            if e in lru:
                hit += 1
                lru.move_to_end(e)
            else:
                if len(lru) >= cap:
                    # victim: unknown-use first (LRU among them), else farthest use
                    unknown = [k for k, v in lru.items() if v == INF]
                    if unknown:
                        victim = unknown[0]           # oldest unknown
                    else:
                        victim = max(lru, key=lru.get)  # farthest known
                    del lru[victim]
            lst = nxt[e]
            p = pos[e]
            j = p
            while j < len(lst) and lst[j] <= i:
                j += 1
            nt = lst[j] if j < len(lst) else INF
            if nt - i > horizon:
                nt = INF
            pos[e] = j
            lru[e] = nt
    return hit / tot


if __name__ == "__main__":
    ev = load(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 6000)
    cap = int(sys.argv[2]) if len(sys.argv) > 2 else 2362
    print(f"events={len(ev)} cap={cap}")
    for h in (0, 1, 2, 4, 8, 16, 24, 48, 10**9):
        print(f"hybrid H={h:<12} = {100*hybrid(ev, cap, h):.1f}%")
