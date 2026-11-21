#!/usr/bin/env python3
"""Structural scan of routes.jsonl (math mode, no model). Streams line by line."""
import json, collections, sys

PATH = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl"

types = collections.Counter()
phases = collections.Counter()
blocks = collections.Counter()
rows_v = collections.Counter()
verify_v = collections.Counter()
topk_v = collections.Counter()
experts_v = collections.Counter()
shared_v = collections.Counter()
tile_rows_v = collections.Counter()
cycles = collections.Counter()
lanes_per_rec = collections.Counter()
nsel = collections.Counter()
ninv = collections.Counter()
recs = 0
first_ts = None
last_ts = None
iphi = None
ilo = None

with open(PATH) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        o = json.loads(line)
        t = o.get("type")
        types[t] += 1
        if t != "routes":
            continue
        recs += 1
        phases[o.get("phase")] += 1
        blocks[o.get("block")] += 1
        rows_v[o.get("rows")] += 1
        verify_v[tuple(o.get("verify_rows", []))] += 1
        topk_v[o.get("top_k")] += 1
        experts_v[o.get("experts")] += 1
        shared_v[o.get("shared_slices")] += 1
        tile_rows_v[o.get("tile_rows")] += 1
        nsel[len(o.get("selected", []))] += 1
        ninv[len(o.get("inverse", []))] += 1
        rc = o.get("row_contexts", [])
        lanes_per_rec[len(set(r[1] for r in rc))] += 1
        cyc = rc[0][1] if rc else None
        cycles[cyc] += 1
        ts = o.get("timestamp_ns")
        if first_ts is None:
            first_ts = ts
        last_ts = ts

print("types:", dict(types))
print("routes records:", recs)
print("phases:", dict(phases))
print("blocks (count per block id):", dict(sorted(blocks.items())))
print("rows values:", dict(rows_v))
print("verify_rows values:", dict(verify_v))
print("top_k:", dict(topk_v), "experts:", dict(experts_v), "shared_slices:", dict(shared_v), "tile_rows:", dict(tile_rows_v))
print("len(selected):", dict(nsel), " len(inverse):", dict(ninv))
print("distinct cycles in row_contexts:", len(cycles), " min/max cycle:", (min(cycles) if cycles else None, max(cycles) if cycles else None))
print("cycles with N blocks (distribution):", dict(collections.Counter(cycles.values())))
print("distinct cycles per record (lanes):", dict(lanes_per_rec))
print("timestamp first/last ns:", first_ts, last_ts, " span s:", (last_ts-first_ts)/1e9 if first_ts else None)
