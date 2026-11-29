#!/usr/bin/env python3
"""Aggregate evidence/t7: python3 bench/agg.py evidence/t7"""
import json, sys, glob, statistics as st, os
root = sys.argv[1]
def load(arm):
    out = []
    for f in sorted(glob.glob(f"{root}/{arm}_r*/*/result.json")):
        out.append(json.load(open(f)))
    return out
def med(v): return round(st.median(v), 2) if v else None
for arm in ("base", "em"):
    runs = load(arm); print(f"== {arm}: {len(runs)} runs")
    rows = {}
    for r in runs:
        for s in r["steps"]:
            rows.setdefault(s["name"], []).append(s)
    for n, ss in rows.items():
        t = [s["ttft"] for s in ss if s.get("ttft")]
        pt = [(s["usage"] or {}).get("prompt_tokens") for s in ss]
        line = f"{n:10s} n={len(ss)} ttft={[round(x,2) for x in t]} med={med(t)}"
        if n.startswith("paste"):
            pp = [(s['usage'] or {}).get('prompt_tokens', 0) / s['ttft'] for s in ss if s.get('ttft') and s.get('usage')]
            line += f" pp tok/s={[round(x,1) for x in pp]} med={med(pp)}"
        if n.startswith("tg_"):
            tg = [s.get("tgs") for s in ss if s.get("tgs")]
            line += f" tg/s={tg} med={med(tg)}"
        print(line)
    print("fp_peak GB", [round(r["fp_peak"]/1e9, 2) for r in runs], "fp_idle", [round(r["fp_idle"]/1e9, 2) for r in runs], "steady", [round(r["fp_steady"]/1e9, 2) for r in runs])
