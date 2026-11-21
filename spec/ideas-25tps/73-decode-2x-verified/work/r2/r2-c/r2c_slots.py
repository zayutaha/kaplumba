#!/usr/bin/env python3
"""spec 73 / R2c — simulate arena +N slots on the calibrated csim (BOUND ONLY).

Reads the 629 MB route trace once (same reconstruction as c1-a/csim.py), reuses
the coordinator-calibrated page cache C=2.5 GB and tau=2.4295, and measures how
arena miss count responds to +N slots (N in {50,125,250,500}).

Physical MB/cycle is estimated exactly as c1-a's Belady probe does:
    phys_mb = (dem_phys * (arena_miss(N)/trace_miss) + spec_phys) / 1e6
so N=0 with ratio=1 reproduces the page-cache baseline 739.5 MB/cycle.
Both LRU (illustrative) and Belady (oracle bound) victim rules are reported.

No model load, no build, no engine run. Python stdlib only.
"""
import json, sys, collections, random, copy, os

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import csim

TRACE = (sys.argv[1] if len(sys.argv) > 1 else
         "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/"
         "evidence/p0/trace.slots.jsonl")
C1_RESULT = ("/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/"
             "work/c1/c1-a/result.json")
OUT = os.path.join(HERE, "r2c_result.json")


def add_slots(data, N, mode="prop"):
    """Return (new_data, extra_by_pool) with N slots added (or removed)."""
    pools = data["pools"]
    slots = {p: pools[p][0] for p in pools}
    total = sum(slots.values())
    order = sorted(pools)
    if mode == "prop":
        extra = {p: round(N * slots[p] / total) for p in order}
    elif mode == "equal":
        q, r = divmod(N, len(order))
        extra = {p: q + (1 if i < r else 0) for i, p in enumerate(order)}
    elif mode == "cold":
        cold = min(order, key=lambda p: len(pools[p][2]))
        extra = {p: 0 for p in order}
        extra[cold] = N
    elif mode == "inverse":
        extra = {p: -round(N * slots[p] / total) for p in order}
    else:
        raise ValueError(mode)
    new = dict(data)
    new["pools"] = {p: (slots[p] + extra[p], pools[p][1], pools[p][2]) for p in order}
    return new, extra


def shuffle_demand(data, seed=99):
    """Sabotage: give each demand decision a FRESH random expert id within its
    block, destroying identity -> reuse while keeping per-route demand counts.
    A slot-size increase can no longer help; if it still does, the script is
    measuring something other than reuse."""
    rng = random.Random(seed)
    by_block = collections.defaultdict(set)
    for (_, b, e, _, _) in data["rmiss"]:
        by_block[b].add(e)
    for (_, b, e, _, _) in data["rhit"]:
        by_block[b].add(e)
    d = dict(data)
    d["rmiss"] = [(s, b, rng.choice(tuple(by_block[b])), r, sl)
                  for (s, b, e, r, sl) in data["rmiss"]]
    d["rhit"] = [(s, b, rng.choice(tuple(by_block[b])), r, sl)
                 for (s, b, e, r, sl) in data["rhit"]]
    return d


def phys_from_miss(miss, trace_miss, dem_phys, spec_phys):
    return (dem_phys * (miss / trace_miss) + spec_phys) / 1e6


def main():
    res0 = json.load(open(C1_RESULT))
    trace_miss = res0["arena"]["trace_misses"]
    tau = res0["tau_calibrated"]
    C = float(res0["fitted_C_gb"]) * 1e9

    print("loading trace ...", flush=True)
    data = csim.load(TRACE)
    spans, _ = csim.decode_spans(data["rb"])
    reads = data["reads"]
    cyc = csim.assign_cycles(reads, spans, seq_idx=0)
    ncyc = len(spans)
    fast = csim.pagecache_sim(reads, C)
    dem_phys = sum(reads[i][3] for i in range(len(reads))
                   if cyc[i] >= 0 and not reads[i][4] and not fast[i]) / max(1, ncyc)
    spec_phys = sum(reads[i][3] for i in range(len(reads))
                    if cyc[i] >= 0 and reads[i][4] and not fast[i]) / max(1, ncyc)
    base_phys = (dem_phys + spec_phys) / 1e6
    print("ncycles %d nreads %d C=%.2f GB tau=%.4f trace_miss=%d" %
          (ncyc, len(reads), C / 1e9, tau, trace_miss), flush=True)
    print("dem_phys %.2f MB/cyc  spec_phys %.2f MB/cyc  base %.2f MB/cyc (c1 base 739.53)" %
          (dem_phys / 1e6, spec_phys / 1e6, base_phys), flush=True)

    rows = []
    def probe(tag, N, mode, dset, policy):
        d, extra = add_slots(dset, N, mode)
        _, h, m, _ = csim.arena_replay(d, spans, policy=policy)
        phys = phys_from_miss(m, trace_miss, dem_phys, spec_phys)
        led = csim.ledger(phys, tau)
        r = dict(tag=tag, N=N, mode=mode, policy=policy, extra=extra,
                 misses=m, hits=h, miss_ratio=m / trace_miss,
                 phys_mb=phys, busy_ms=led["busy_ms"],
                 cycle_ms=led["cycle_ms"], tok_s=led["tok_s"],
                 speedup=led["speedup"])
        rows.append(r)
        print("%-26s N=%+5d %-7s misses=%7d ratio=%.4f phys=%7.2f busy=%6.1f tok/s=%.2f" %
              (tag, N, policy, m, m / trace_miss, phys, led["busy_ms"], led["tok_s"]), flush=True)
        return r

    # baseline (N=0, ratio=1 by construction) for each policy
    for pol in ("lru", "belady"):
        probe("BASE", 0, "prop", data, pol)

    # the four funded slot counts, two distributions, two victim rules
    for N in (50, 125, 250, 500):
        for mode in ("prop", "equal"):
            for pol in ("lru", "belady"):
                probe("slots", N, mode, data, pol)

    # ---- sabotage rows ----
    # S1 inverse: REMOVE slots; if the lever is real the direction must flip.
    for N in (250,):
        for pol in ("lru", "belady"):
            probe("SAB inverse", N, "inverse", data, pol)
    # S2: dump +500 slots into the coldest pool only; gain must vanish.
    for pol in ("lru", "belady"):
        probe("SAB cold-pool", 500, "cold", data, pol)
    # S3: destroy reuse identity; +500 slots must no longer help.
    dshuf = shuffle_demand(data)
    for pol in ("lru", "belady"):
        probe("SAB shuffle N0", 0, "prop", dshuf, pol)
        probe("SAB shuffle N500", 500, "prop", dshuf, pol)

    # per-pool demand (distinct experts demanded over the decode stream), to
    # show where extra slots can and cannot help
    dsets = csim.demand_sets(data)
    block_pool = {}
    for p, (_, _, blocks) in data["pools"].items():
        for b in blocks:
            block_pool[b] = p
    pool_keys = collections.defaultdict(set)
    for keys in dsets.values():
        for (b, e) in keys:
            pool_keys[block_pool.get(b)].add((b, e))
    pool_demand = {str(p): len(pool_keys[p]) for p in data["pools"]}
    print("PER-POOL distinct demand:", pool_demand, flush=True)

    out = dict(trace=TRACE, ncycles=ncyc, nreads=len(reads), C_gb=C / 1e9,
               tau=tau, trace_miss=trace_miss,
               dem_phys_mb=dem_phys / 1e6, spec_phys_mb=spec_phys / 1e6,
               base_phys_mb=base_phys, pools0={str(p): data["pools"][p][0]
                                               for p in data["pools"]},
               pool_demand_keys=pool_demand, rows=rows)
    open(OUT, "w").write(json.dumps(out, indent=1))
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
