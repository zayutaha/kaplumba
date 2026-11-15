#!/usr/bin/env python3
"""usage: analyze.py <abab outdir> -> per arm per rep: tg/s, tau (= out tokens / (out - accepted) = tokens per cycle),
acceptance, demand read MB per output token, Metal current_bytes, expert slots."""
import json, glob, os, sys, statistics, re
root = sys.argv[1]
for arm in sorted(os.listdir(root)):
    rows = []
    for d in sorted(glob.glob(f"{root}/{arm}/c_*")):
        b = json.load(open(d + "/status-before.json")); a = json.load(open(d + "/status-after.json"))
        mb, ma = b["metrics"], a["metrics"]
        out = ma["decode_output_tokens"] - mb["decode_output_tokens"]
        acc = ma["accepted_draft_tokens"] - mb["accepted_draft_tokens"]
        drf = ma["drafted_tokens"] - mb["drafted_tokens"]
        dm = a["streamed_experts"]["decode"]["demand_read_bytes"] - b["streamed_experts"]["decode"]["demand_read_bytes"]
        tgs = out / (ma["decode_wall_ms"] - mb["decode_wall_ms"]) * 1000
        rows.append((tgs, out / (out - acc), acc / drf, dm / out / 1e6, a["memory_actual"]["current_bytes"]))
    if not rows: continue
    log = open(glob.glob(f"{root}/{arm}/c_1/server.log")[0], errors="replace").read()
    m = re.search(r"(\d+) slots for", log)
    print(arm, "slots", m.group(1) if m else "?")
    for r in rows: print("  tgs %.2f tau %.4f accept %.4f demandMB/tok %.1f metal_bytes %d" % r)
    med = lambda i: statistics.median(r[i] for r in rows)
    print("  MEDIAN tgs %.2f (min %.2f max %.2f) tau %.4f accept %.4f demandMB/tok %.1f" % (
        med(0), min(r[0] for r in rows), max(r[0] for r in rows), med(1), med(2), med(3)))
