#!/usr/bin/env python3
"""Shared pool vs per-block pools at the same total slot count (spec 69 R9).

Uses the real route trace; each decode event is one block's routed experts.
"""
import collections
import json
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
                acc.append(e)
            ev.append((d.get("block"), acc))
    return ev


def shared_lru(ev, cap):
    c = collections.OrderedDict()
    hit = tot = 0
    for b, acc in ev:
        for e in acc:
            tot += 1
            k = (b, e)  # same expert id in different blocks is a different weight
            if k in c:
                hit += 1
                c.move_to_end(k)
            else:
                c[k] = None
                if len(c) > cap:
                    c.popitem(last=False)
    return hit / tot


def perblock_lru(ev, per_block):
    pools = collections.defaultdict(collections.OrderedDict)
    hit = tot = 0
    for b, acc in ev:
        c = pools[b]
        for e in acc:
            tot += 1
            if e in c:
                hit += 1
                c.move_to_end(e)
            else:
                c[e] = None
                if len(c) > per_block:
                    c.popitem(last=False)
    return hit / tot


if __name__ == "__main__":
    ev = load(sys.argv[1])
    print(f"events={len(ev)} blocks={len(set(b for b,_ in ev))}")
    for total in (1945, 2362, 3000, 4464):
        print(f"total slots {total}: shared LRU={100*shared_lru(ev,total):.1f}%  "
              f"per-block({total//48}/blk) LRU={100*perblock_lru(ev,total//48):.1f}%")
    for per in (40, 49, 60, 87, 93):
        print(f"per-block {per} slots (total {per*48}): {100*perblock_lru(ev,per):.1f}%")
