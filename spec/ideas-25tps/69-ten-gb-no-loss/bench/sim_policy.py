#!/usr/bin/env python3
"""Online eviction policy sweep at the 10 GB arena (spec 69 R4).

Policies: LRU, decayed-frequency, LRFU, horizon-limited next-use.
Usage: python3 bench/sim_policy.py routes.jsonl [capacity]
"""
import collections
import json
import math
import sys

SHARED = 512


def load(path):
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
    return ev


def lru(ev, cap):
    c = collections.OrderedDict(); hit = tot = 0
    for acc in ev:
        for e in acc:
            tot += 1
            if e in c:
                hit += 1; c.move_to_end(e)
            else:
                c[e] = None
                if len(c) > cap: c.popitem(last=False)
    return hit / tot


def scored(ev, cap, half_life, use_lrfu):
    """Evict min score. score = decayed frequency (and recency stamp if lrfu)."""
    score = {}; last = {}; hit = tot = 0
    decay = 0.5 ** (1.0 / half_life) if half_life else 1.0
    for t, acc in enumerate(ev):
        for e in acc:
            tot += 1
            if e in score:
                hit += 1
                if use_lrfu: last[e] = t
            else:
                if len(score) >= cap:
                    victim = min(score, key=lambda x: score[x])
                    del score[victim]; last.pop(victim, None)
                score[e] = 0.0
            score = {k: v * decay for k, v in score.items()} if False else score
            score[e] = score[e] + 1.0  # counted at current epoch
        # global decay once per event
        for k in score: score[k] *= decay
        if use_lrfu:
            for k in list(last): score[k] += 0.5 ** ((t - last[k]) / max(1, half_life))
    return hit / tot


def horizon_belady(ev, cap, horizon):
    """Evict farthest next use, but only H events ahead; beyond H treat as infinity."""
    n = len(ev)
    nxt = {}
    for i in range(n-1, -1, -1):
        for e in ev[i]:
            nxt.setdefault(e, []).append(i)
    for e in nxt: nxt[e].reverse()
    pos = {e: 0 for e in nxt}
    INF = n + 1
    import heapq
    heap = []; cache = {}; hit = tot = 0
    for i, acc in enumerate(ev):
        for e in acc:
            tot += 1
            if e in cache:
                hit += 1
            elif len(cache) >= cap:
                while heap:
                    neg, v = heapq.heappop(heap)
                    if v in cache and cache[v] == -neg:
                        del cache[v]; break
            lst = nxt[e]; p = pos[e]
            j = p
            while j < len(lst) and lst[j] <= i: j += 1
            nt = lst[j] if j < len(lst) else INF
            if nt - i > horizon: nt = INF
            pos[e] = j
            cache[e] = nt
            heapq.heappush(heap, (-nt, e))
    return hit / tot


if __name__ == "__main__":
    ev = load(sys.argv[1]); cap = int(sys.argv[2]) if len(sys.argv) > 2 else 2362
    ev = ev[:6000]  # 125 decode cycles: enough for warmup + steady state, ~5x faster
    print(f"events={len(ev)} cap={cap}")
    print(f"LRU                 = {100*lru(ev,cap):.1f}%")
    for hl in (4, 12, 24, 48, 96, 192, 384):
        print(f"decayed-freq hl={hl:<4} = {100*scored(ev,cap,hl,False):.1f}%")
    for hl in (12, 48, 192):
        print(f"lrfu hl={hl:<4}        = {100*scored(ev,cap,hl,True):.1f}%")
    for h in (1, 2, 4, 8, 16, 48, 10**9):
        print(f"next-use H={h:<10} = {100*horizon_belady(ev,cap,h):.1f}%")
