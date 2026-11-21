#!/usr/bin/env python3
"""Stream trace.slots.jsonl; catalog event kinds, field schemas, counts, sample lines."""
import json, sys
from collections import Counter, defaultdict

PATH = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl"

kinds = Counter()
fields = defaultdict(Counter)
samples = defaultdict(list)
types = Counter()
n = 0
with open(PATH) as f:
    for line in f:
        n += 1
        try:
            o = json.loads(line)
        except Exception as e:
            print("BAD LINE", n, e); continue
        t = o.get("type")
        types[t] += 1
        k = o.get("kind", "<no kind>")
        kinds[k] += 1
        fields[k].update(o.keys())
        if len(samples[k]) < 3:
            # keep compact
            s = {kk: vv for kk, vv in o.items() if kk not in ("timestamp_ns", "sequence")}
            samples[k].append(s)

print("TOTAL LINES", n)
print("TYPES", dict(types))
print("\n=== KINDS (count) ===")
for k, c in kinds.most_common():
    print(f"{k:24s} {c}")
print("\n=== FIELDS per kind (field: count present) ===")
for k, c in kinds.most_common():
    print(f"\n--- {k} ({c}) ---")
    print("   ", dict(fields[k]))
    for s in samples[k][:2]:
        print("   SAMPLE", json.dumps(s))
