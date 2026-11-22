#!/usr/bin/env python3
"""spec 75 / T4 Part A: 2Q first-touch arena bypass on the calibrated csim model.

Usage: python3 t4_2q.py TRACE RESULT_JSON OUT_JSON
  TRACE       = spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl (read-only)
  RESULT_JSON = spec/ideas-25tps/73-decode-2x-verified/work/c1/c1-a/result.json (read-only; gives fitted C)

Uses csim.py (copied verbatim beside this file) for trace parsing, decode-cycle assignment, the OS page-cache
LRU model at C, and the physical-byte convention (demand-physical x miss ratio + speculative-physical, as in
csim.py Belady probe and r4-c2.md:41-45).

2Q policy (per decode-route demand expert key):
  arena hit                                  -> no read
  arena miss, key in scratch ring, age <= W  -> served from scratch (no SSD read), promoted into arena
  arena miss, otherwise                      -> SSD read (demand physical)
      if key was first-touched within W      -> admitted to arena (second touch)
      else (first touch)                     -> placed in scratch ring (FIFO, S slots), NOT admitted
  S = 0 degenerates to plain LRU admission (every miss admitted) = the baseline.
Scratch slots are taken from the arena pool with the most slots (pool 2, 394 -> 394-S), 320 per-pool floor kept.
"""
import collections, json, sys, os, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import csim  # noqa: E402

BUSY_GBPS = 4.25
IDLE_MS = 25.3
TAU = 2.43          # spec 75 ledger input
BASE_MB_SPEC = 745  # spec 75 ledger baseline (for reference only)


def ledger_toks(mb):
    return TAU * 1000.0 / (mb / BUSY_GBPS + IDLE_MS)


def replay_2q(routes, dsets, block_pool, pools, S, W, sabotage=None):
    """routes: [(seq, block, route, cyc)] in order. Returns dict with reads, hits, scratch_hits, per-route reads."""
    cap = {p: pools[p][0] for p in pools}
    if S > 0:
        big = max(cap, key=lambda p: cap[p])
        assert cap[big] - S >= 320, "320-slot floor violated"
        cap[big] -= S
    resident = {p: collections.OrderedDict() for p in cap}
    scratch = collections.OrderedDict()   # key -> ring insert index (FIFO)
    first_seen = {}                        # key -> route index of last first touch
    reads = hits = scratch_hits = promotes = 0
    reads_per_cycle = collections.Counter()
    for ridx, (_, b, route, cyc) in enumerate(routes):
        pool = block_pool.get(b, 0)
        res = resident[pool]
        dvec = sorted(dsets.get(route, ()))
        miss_keys = []
        for key in dvec:            # phase 1: hits touch, misses collected (same as csim.arena_replay)
            if key in res:
                res.move_to_end(key)
                hits += 1
            else:
                miss_keys.append(key)
        for key in miss_keys:       # phase 2: misses admitted / scratched, evicting LRU
            in_scr = key in scratch and (ridx - scratch[key]) <= W
            if S > 0 and in_scr and sabotage != "scratch_hit_is_read":
                del scratch[key]
                scratch_hits += 1
                admit = True
            else:
                reads += 1
                reads_per_cycle[cyc] += 1
                if S > 0 and key in first_seen and (ridx - first_seen[key]) <= W:
                    admit = True
                elif S > 0 and sabotage != "no_scratch_ring":
                    admit = False
                    scratch[key] = ridx
                    first_seen[key] = ridx
                    while len(scratch) > S:
                        scratch.popitem(last=False)
                else:
                    admit = True
            if admit:
                if in_scr or (S > 0 and key in first_seen):
                    promotes += 1
                if len(res) >= cap[pool]:
                    res.popitem(last=False)
                res[key] = True
    return dict(reads=reads, hits=hits, scratch_hits=scratch_hits, promotes=promotes,
                reads_per_cycle=reads_per_cycle, cap_pool2=cap.get(2))


def main():
    trace, res_json, out = sys.argv[1], sys.argv[2], sys.argv[3]
    t0 = time.time()
    C = json.load(open(res_json))["fitted_C_gb"] * 1e9
    data = csim.load(trace)
    spans, _ = csim.decode_spans(data["rb"])
    reads = data["reads"]
    cyc = csim.assign_cycles(reads, spans, seq_idx=0)
    ncyc = len(spans)
    base_fast = csim.pagecache_sim(reads, C)
    tot_dem = sum(r[3] for i, r in enumerate(reads) if cyc[i] >= 0 and not r[4] and not base_fast[i])
    spec_phys = sum(r[3] for i, r in enumerate(reads) if cyc[i] >= 0 and r[4] and not base_fast[i])
    dem_phys = tot_dem  # bytes over all decode cycles
    phys_base_csim = (tot_dem + spec_phys) / ncyc / 1e6

    routes = csim.ordered_decode_routes(data, spans)
    dsets = csim.demand_sets(data)
    block_pool = {}
    for pool, (_, _, blocks) in data["pools"].items():
        for b in blocks:
            block_pool[b] = pool
    pools = data["pools"]
    _, _, mtr, _ = csim.arena_replay(data, spans, policy="trace")
    _, _, ml, _ = csim.arena_replay(data, spans, policy="lru")
    dem_mb_cyc = dem_phys / ncyc / 1e6
    spec_mb_cyc = spec_phys / ncyc / 1e6

    def phys_for(reads_n, ref):
        return dem_mb_cyc * reads_n / ref + spec_mb_cyc

    rows = []

    def run(label, S, W, sabotage=None, note=""):
        r = replay_2q(routes, dsets, block_pool, pools, S, W, sabotage)
        mb = phys_for(r["reads"], ml)
        rows.append(dict(label=label, S=S, W=W, sabotage=sabotage, reads=r["reads"],
                         scratch_hits=r["scratch_hits"], promotes=r["promotes"],
                         arena_hits=r["hits"], MB_per_cycle=round(mb, 2),
                         save_MB=None, tok_s=round(ledger_toks(mb), 3), note=note))
        return r

    base = run("LRU baseline (S=0)", 0, 0)
    base_mb = rows[-1]["MB_per_cycle"]
    for r in rows:
        r["save_MB"] = round(base_mb - r["MB_per_cycle"], 2)
    # sweep: S x W (W in route indices; 48 routes = 1 decode cycle)
    for S in (16, 32, 64):
        for Wc in (1, 2, 4, 8, 16, 1000):
            W = Wc * 48
            run("2Q S=%d W=%dcyc" % (S, Wc), S, W)
    # sabotages on the best realistic-looking point (S=64, W=inf)
    run("SAB promote-on-first-touch S=0", 0, 0, note="must equal baseline")
    run("SAB ring hits charged as SSD reads (S=64 W=inf)", 64, 10**9, "scratch_hit_is_read")
    run("SAB no scratch ring, first touch admitted (S=64)", 64, 10**9, "no_scratch_ring")
    for r in rows:
        r["save_MB"] = round(base_mb - r["MB_per_cycle"], 2)

    summary = dict(trace=trace, ncycles=ncyc, fitted_C_gb=C / 1e9,
                   csim_phys_MB_per_cycle_check=round(phys_base_csim, 2),
                   csim_trace_misses=mtr, csim_lru_misses=ml,
                   dem_MB_per_cycle_base=round(dem_mb_cyc, 2), spec_MB_per_cycle=round(spec_mb_cyc, 2),
                   baseline_MB_per_cycle_model=base_mb,
                   tau=TAU, idle_ms=IDLE_MS, busy_gbps=BUSY_GBPS,
                   rows=rows, elapsed_s=round(time.time() - t0, 1))
    json.dump(summary, open(out, "w"), indent=1, default=lambda o: dict(o))
    print("csim check: phys base %.2f MB/cyc (csim 739.5) | trace misses %d, LRU replay %d" % (
        phys_base_csim, mtr, ml))
    print("dem %.2f MB/cyc, spec %.2f MB/cyc, baseline model %.2f MB/cyc, %.3f tok/s" % (
        dem_mb_cyc, spec_mb_cyc, base_mb, ledger_toks(base_mb)))
    for r in rows:
        print("%-52s reads %7d scr %6d prom %6d MB %8.2f save %+8.2f tok/s %6.3f" % (
            r["label"], r["reads"], r["scratch_hits"], r["promotes"], r["MB_per_cycle"],
            r["save_MB"], r["tok_s"]))


if __name__ == "__main__":
    main()
