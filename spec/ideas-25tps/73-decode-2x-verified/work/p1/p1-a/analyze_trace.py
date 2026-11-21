#!/usr/bin/env python3
"""Stream trace.slots.jsonl; collect read_start/finish stats. No full load."""
import json, sys, collections

TR = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl"

starts = collections.defaultdict(collections.Counter)   # (block,proj) -> Counter(bytes)
reads_per_block = collections.Counter()
reads_per_block_decode = collections.Counter()
phase = None
cycles = collections.Counter()
kinds = collections.Counter()
n = 0

with open(TR) as f:
    for line in f:
        n += 1
        if '"read_start"' not in line and '"read_finish"' not in line and '"route_begin"' not in line and '"route_end"' not in line:
            continue
        e = json.loads(line)
        k = e.get("kind")
        kinds[k] += 1
        if k == "route_begin":
            phase = e.get("phase")
        elif k == "route_end":
            phase = None
        elif k == "read_start":
            b = e["block"]; p = e["projection"]; by = e["bytes"]
            starts[(b, p)][by] += 1
            reads_per_block[b] += 1
            if phase == "decode":
                reads_per_block_decode[b] += 1
                cycles[e.get("cycle")] += 1

print("lines", n)
print("kinds", dict(kinds))
print("--- distinct bytes per (block,proj) for blocks 0,1,2,47 ---")
for (b, p) in sorted(starts):
    if b in (0, 1, 2, 47):
        c = starts[(b, p)]
        print(f"  block {b:2d} proj {p}: {dict(c)}")
print("--- distinct bytes across ALL (block,proj) ---")
allbytes = collections.Counter()
for (b, p), c in starts.items():
    for by, cnt in c.items():
        allbytes[by] += cnt
for by, cnt in sorted(allbytes.items()):
    print(f"  bytes {by:8d} = {by/16384:.4f} pages16k = {by/65536:.4f} pages64k : {cnt}")
print("--- reads per block (all / decode) top 15 ---")
for b, cnt in reads_per_block.most_common(15):
    print(f"  block {b:2d}: all={cnt} decode={reads_per_block_decode[b]}")
print("--- decode read_start count total ---", sum(reads_per_block_decode.values()))
