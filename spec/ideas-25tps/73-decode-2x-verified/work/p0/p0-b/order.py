#!/usr/bin/env python3
"""Inspect record ordering: number, block, cycle(from row_contexts), timestamp deltas."""
import json
PATH = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl"
rows = []
with open(PATH) as f:
    for line in f:
        o = json.loads(line)
        if o.get("type") != "routes":
            continue
        rc = o.get("row_contexts", [])
        cyc = rc[0][1] if rc else None
        rows.append((o["number"], o["block"], cyc, o["timestamp_ns"], o.get("verify_rows", [None])[0]))

# print first 60 and around boundaries
for i in list(range(0,60)) + list(range(90,102)) + list(range(186,198)):
    if i < len(rows):
        n,b,c,t,v = rows[i]
        dt = (t - rows[i-1][3])/1e6 if i>0 else 0
        print(f"i={i:5d} number={n:5d} block={b:2d} cycle={c:4d} vrows={v} ts={t} dt_ms={dt:8.3f}")
print("...")
# check monotonic timestamps
nonmono = sum(1 for i in range(1,len(rows)) if rows[i][3] < rows[i-1][3])
print("non-monotonic timestamp steps:", nonmono)
# number monotonic step
steps = collections = {}
diffs = {}
for i in range(1,len(rows)):
    d = rows[i][0]-rows[i-1][0]
    diffs[d]=diffs.get(d,0)+1
print("number diffs:", diffs)
# block transition pattern
bdiffs={}
for i in range(1,len(rows)):
    d=(rows[i][1]-rows[i-1][1])%48
    bdiffs[d]=bdiffs.get(d,0)+1
print("block diffs mod 48:", bdiffs)
