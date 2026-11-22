#!/usr/bin/env python3
"""spec 76 T2 analysis for ONE arm dir (evidence/runs/ARM). Prints one JSON object.
usage: python3 -I analyze.py RUNDIR ARM
Reads: ARM_1/result.json (tg/s, Done lines), trace.decode.jsonl (per-cycle verified/retained/accepted,
sampled flag from temperature_bits), trace.slots.jsonl (route windows: distinct experts per block per decode cycle).
Physical MB/cycle is NOT computed here: run ssd_split.py separately (P0 convention, --fast-gbps 6).
"""
import collections, json, os, statistics as st, struct, sys

RUN, ARM = sys.argv[1], sys.argv[2]
dec_path = os.path.join(RUN, "trace.decode.jsonl")
slot_path = os.path.join(RUN, "trace.slots.jsonl")
out = {"arm": ARM}

res_path = os.path.join(RUN, ARM + "_1", "result.json")
if os.path.exists(res_path):
    r = json.load(open(res_path))
    tgs = [s["tgs"] for s in (r.get("steps") or []) if s.get("tgs")]
    out["tgs_per_turn"] = tgs
    out["tgs_median"] = round(st.median(tgs), 2) if tgs else None

def f32(bits):
    return struct.unpack("<f", struct.pack("<I", int(bits)))[0]

cyc = []
if os.path.exists(dec_path):
    for line in open(dec_path):
        if '"type":"cycle"' not in line:
            continue
        d = json.loads(line)
        if int(d["request"]) >= 2**32:   # warm-up probes carry negative (wrapped) request ids
            continue
        cyc.append(d)
out["cycles_all"] = len(cyc)
by_req = collections.Counter(d["request"] for d in cyc)
out["requests"] = {k: v for k, v in by_req.items()}
# sampled flag: temperature > 0
for d in cyc:
    d["sampled"] = f32(d["temperature_bits"]) > 0 if "temperature_bits" in d else None
samp = [d for d in cyc if d["sampled"]]
gre = [d for d in cyc if d["sampled"] is False]
out["cycles_sampled"] = len(samp); out["cycles_greedy"] = len(gre)

def summarize(cs, label):
    if not cs:
        return None
    ver = collections.Counter(d["verified"] for d in cs)
    s = {"n": len(cs), "verified_hist": dict(sorted(ver.items())),
         "tau_retained_mean": round(st.mean(d["retained"] for d in cs), 4),
         "accepted_mean": round(st.mean(d["accepted"] for d in cs), 4)}
    # survival from cycles that verified all 8 rows (uncensored up to proposal 7)
    full = [d for d in cs if d["verified"] == 8]
    if full:
        surv = {}
        for j in range(1, 8):
            surv[j] = round(sum(1 for d in full if d["accepted"] >= j) / len(full), 4)
        alpha = {}
        prev = 1.0
        for j in range(1, 8):
            alpha[j] = round(surv[j] / prev, 4) if prev > 0 else None
            prev = surv[j]
        s["uncensored_n"] = len(full)
        s["S_j_survival"] = surv
        s["alpha_j"] = alpha
    return s

out["sampled"] = summarize(samp, "sampled")
out["greedy"] = summarize(gre, "greedy")

# distinct experts per block per decode cycle: route windows (route_begin phase=decode)
if os.path.exists(slot_path):
    decode_routes = {}
    members = collections.defaultdict(set)
    rows_seen = 0
    trunc = False
    with open(slot_path) as fh:
        for line in fh:
            if '"kind":"route_begin"' in line:
                d = json.loads(line)
                if d.get("kind") == "route_begin" or "kind" in d:
                    if d.get("phase") == "decode" and d["request"] < 2**32:
                        decode_routes[d["route"]] = d["block"]
            elif '"kind":"route_hit"' in line or '"kind":"route_miss"' in line:
                d = json.loads(line)
                if d["route"] in decode_routes:
                    members[d["route"]].add(d["expert"])
            elif '"type":"end"' in line or "truncated" in line:
                trunc = True
    per_block = collections.defaultdict(list)
    for route, block in decode_routes.items():
        if members.get(route):
            per_block[block].append(len(members[route]))
    allv = [v for vs in per_block.values() for v in vs]
    out["decode_routes"] = len(decode_routes)
    out["distinct_experts_per_block_mean"] = round(st.mean(allv), 2) if allv else None
    out["distinct_experts_per_block_by_block"] = {b: round(st.mean(v), 1) for b, v in sorted(per_block.items())}
    out["slot_trace_marker_end_or_truncated"] = trunc
print(json.dumps(out, indent=1))
