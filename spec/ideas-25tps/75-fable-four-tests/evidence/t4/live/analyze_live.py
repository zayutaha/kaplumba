#!/usr/bin/env python3
"""spec 75 / T4 Part B analysis: arena occupancy from the slot trace vs mincore residency of experts.bin.

usage: analyze_live.py LIVE_DIR
Streams LIVE_DIR/trace/trace.slots.jsonl once (only slot_claim / pool_init lines are parsed), reads
LIVE_DIR/samples.jsonl and LIVE_DIR/resident/*.zlib (one byte per 16 KiB page, 0/1).
Writes LIVE_DIR/analysis.json and prints a short table.

What it can and cannot say (see t4.md): the expert -> file-range map (experts.idx) could not be verified
against the engine's read sizes, so |arena ∩ page cache| is reported as an upper bound
min(arena bytes in use, resident experts.bin bytes), not an exact intersection.
"""
import json, os, sys, zlib

NO_SLOT = 4294967295
# sampler clock is CLOCK_UPTIME_RAW; the engine trace clock is CLOCK_MONOTONIC.
# Measured offset (MONOTONIC - UPTIME_RAW) = 6184.83186325 s at analysis time (same boot; both clocks run at wall rate).
OFFSET_NS = 6184831863250
PAGE = 16384
LIVE = os.path.abspath(sys.argv[1])
TRACE = os.path.join(LIVE, "trace", "trace.slots.jsonl")


def main():
    samples = [json.loads(l) for l in open(os.path.join(LIVE, "samples.jsonl"))]
    starts = [s for s in samples if s["event"] == "start"]
    samp = [dict(s, uptime_ns=s["uptime_ns"] + OFFSET_NS) for s in samples if s["event"] == "sample"]
    pools = {}
    slot_bytes = {}
    occ = {}                 # (pool, slot) -> (block, expert)
    ev_first = ev_last = None
    snaps = []               # (sample i, n_occupied, n_distinct_experts, trace ts)
    si = 0
    n_claims = 0
    with open(TRACE, errors="replace") as fh:
        for line in fh:
            if '"slot_claim"' not in line and '"pool_init"' not in line:
                continue
            d = json.loads(line)
            ts = d["timestamp_ns"]
            if ev_first is None:
                ev_first = ts
            ev_last = ts
            # take snapshots for samples whose time has passed
            while si < len(samp) and samp[si]["uptime_ns"] <= ts:
                snaps.append((samp[si]["i"], len(occ), len(set(occ.values())), samp[si]["uptime_ns"]))
                si += 1
            if d["kind"] == "pool_init":
                pools[d["pool"]] = (d["slots"], d["arena_bytes"])
            elif d["kind"] == "slot_claim":
                n_claims += 1
                occ[(d["pool"], d["slot"])] = (d["block"], d["expert"])
    # samples after the last traced event are NOT used (trace hit its byte limit or the run ended)
    arena_total_bytes = sum(ab for (_, ab) in pools.values())
    arena_slots = sum(s for (s, _) in pools.values())

    # residency bitmaps
    rows = []
    res_by_i = {s["i"]: s for s in samp}
    for (i, nocc, ndist, t) in snaps:
        z = os.path.join(LIVE, "resident", "%05d.zlib" % i)
        if not os.path.exists(z):
            continue
        low = zlib.decompress(open(z, "rb").read())
        nres = low.count(1)
        rows.append(dict(i=i, t_rel_s=round((t - (ev_first or t)) / 1e9, 2),
                         resident_GB=round(nres * PAGE / 1e9, 3),
                         arena_slots_in_use=nocc, arena_distinct_experts=ndist,
                         arena_GB_in_use=round(nocc * arena_total_bytes / arena_slots / 1e9, 3)))
    # upper bound on |arena ∩ page cache|
    for r in rows:
        r["overlap_upper_bound_GB"] = round(min(r["arena_GB_in_use"], r["resident_GB"]), 3)
    out = dict(live=LIVE, n_claims=n_claims, arena_slots=arena_slots, arena_GB=round(arena_total_bytes / 1e9, 3),
               trace_first_ts=ev_first, trace_last_ts=ev_last,
               sampler_start_mono_ns=(starts[0]["uptime_ns"] + OFFSET_NS) if starts else None, clock_offset_ns=OFFSET_NS,
               rows=rows)
    json.dump(out, open(os.path.join(LIVE, "analysis.json"), "w"), indent=1)
    print("claims %d  arena slots %d  arena %.3f GB" % (n_claims, arena_slots, arena_total_bytes / 1e9))
    print("t_rel_s  resident_GB  arena_slots_used  arena_distinct  overlap_upper_bound_GB")
    for r in rows:
        print("%7.1f  %11.3f  %16d  %14d  %22.3f" % (r["t_rel_s"], r["resident_GB"], r["arena_slots_in_use"],
                                                  r["arena_distinct_experts"], r["overlap_upper_bound_GB"]))


if __name__ == "__main__":
    main()
