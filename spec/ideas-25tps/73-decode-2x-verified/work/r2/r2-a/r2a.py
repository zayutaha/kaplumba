#!/usr/bin/env python3
"""
spec 73 / R2a: slot rebalancing across the 7 format pools.

One streaming pass over evidence/p0/trace.slots.jsonl (via csim.load), then:
  * per-pool demand / trace-miss / reuse-distance measurement;
  * LRU stack-distance miss-vs-capacity curves (Fenwick, distinct keys);
  * optimal slot split under FIXED TOTAL ARENA BYTES (slot sizes differ/pool);
  * Belady miss counts at each allocation (csim.arena_replay);
  * inverse-split sabotage;
  * physical MB/cycle + DERIVED tok/s via the calibrated P0 ledger.

No model load / build / engine run. Python only. Run:
  python3 work/r2/r2-a/r2a.py evidence/p0/trace.slots.jsonl --out work/r2/r2-a/result.json
"""
import sys, json, collections, math, bisect, statistics as st
import csim

NO_SLOT = 4294967295
BYTES_PER_MB = 1e6
BUSY_GBPS = 4.25          # FACTS P0 physical rate while busy
IDLE_MS = 25.3            # FACTS P0 idle ms/cycle
TAU = 2.4295              # csim-calibrated committed tokens/cycle


class Fenwick:
    __slots__ = ("n", "b")
    def __init__(self, n):
        self.n = n
        self.b = [0] * (n + 1)
    def add(self, i, v):
        b = self.b
        while i <= self.n:
            b[i] += v
            i += i & -i
    def sum(self, i):
        b = self.b; s = 0
        while i > 0:
            s += b[i]
            i -= i & -i
        return s


def lru_distance_hist(accesses):
    """distinct-key LRU stack-distance histogram for an ordered access list.

    dist = # distinct keys accessed since the previous access to the same key.
    Under LRU capacity C: hit iff dist < C.
    """
    n = len(accesses)
    bit = Fenwick(n)
    last = {}
    hist = collections.Counter()
    for pos in range(1, n + 1):
        k = accesses[pos - 1]
        if k in last:
            d = bit.sum(pos - 1) - bit.sum(last[k])   # markers strictly between
            hist[d] += 1
            bit.add(last[k], -1)
        bit.add(pos, 1)
        last[k] = pos
    return hist


def make_curves(data, spans, routes, dsets, block_pool):
    """Per-pool ordered access stream + LRU distance histogram + demand stats.
    Hits/misses are restricted to DECODE routes so they match the access stream
    (324,258 = csim's decode-only trace_hits+trace_misses)."""
    stream = collections.defaultdict(list)   # pool -> [(block,expert)] in seq order
    decode_routes = set(r[2] for r in routes)
    for (seq, b, route, cyc) in routes:
        p = block_pool.get(b)
        if p is None:
            continue
        for (bb, e) in sorted(dsets.get(route, ())):
            stream[p].append((bb, e))

    pools = sorted(data["pools"].keys())
    curves = {}
    # trace hits/misses per pool, DECODE routes only
    hit_by_pool = collections.Counter(); miss_by_pool = collections.Counter()
    for (_, b, e, route, _) in data["rhit"]:
        if route in decode_routes:
            hit_by_pool[block_pool.get(b)] += 1
    for (_, b, e, route, _) in data["rmiss"]:
        if route in decode_routes:
            miss_by_pool[block_pool.get(b)] += 1

    for p in pools:
        acc = stream[p]
        hist = lru_distance_hist(acc)
        n = len(acc)
        # misses(p) at capacity c = # accesses with dist >= c  (hit iff dist < c)
        dvals = sorted(hist.items())
        cum_exceed = {}   # c -> misses among observed dists
        tail = n
        # we build on demand in miss_at()
        def miss_at(c, dvals=dvals, n=n):
            return sum(cnt for d, cnt in dvals if d >= c)
        # cache a lookup table for c in 1..max_slots_needed
        table = {}
        running = n
        # iterate dists descending; for c from 0 upward
        maxd = max((d for d, _ in dvals), default=0)
        for c in range(0, maxd + 2):
            table[c] = running
            running -= hist.get(c, 0)
        curves[p] = dict(pool=p, accesses=n, hist=hist, table=table,
                         distinct=len(set(acc)),
                         trace_hits=hit_by_pool[p], trace_misses=miss_by_pool[p],
                         blocks=data["pools"][p][2])
    return curves


def misses_curve(curves, p, c):
    t = curves[p]["table"]
    if c <= 0:
        return curves[p]["accesses"]
    if c < len(t):
        return t[c]
    return 0


def arena_misses(data, spans, caps, policy):
    """Copy data with overridden per-pool slot caps, then csim replay."""
    d2 = dict(data)
    d2["pools"] = {p: (caps[p], data["pools"][p][1], data["pools"][p][2])
                   for p in data["pools"]}
    mpr, h, m, _ = csim.arena_replay(d2, spans, policy=policy)
    return h, m


def optimize(curves, slot_bytes, total_bytes, maximize=False, min_slots=1):
    """Choose integer n_p to minimize (or maximize) total LRU misses under
    sum(n_p * slot_bytes_p) <= total_bytes.

    For each lambda, each pool picks the GLOBAL argmin of
    misses(k) + lam*k*slot_bytes (argmax for the inverse). A sequential
    marginal-greedy is WRONG here: the miss curve is flat for k below the
    smallest reuse distance, so the first marginal gains are zero and the
    greedy never starts (this bug was found and fixed during R2a)."""
    pools = sorted(curves.keys())
    maxn = {p: min(curves[p]["distinct"] + 5, 2500) for p in pools}
    MISS = {p: [misses_curve(curves, p, k) for k in range(maxn[p] + 1)] for p in pools}
    def cost(n): return sum(n[p] * slot_bytes[p] for p in pools)
    def totmiss(n): return sum(MISS[p][n[p]] for p in pools)

    def alloc(lam):
        n = {}
        for p in pools:
            vals = [MISS[p][k] + (lam * slot_bytes[p] * k) * (-1 if maximize else 1)
                    for k in range(min_slots, maxn[p] + 1)]
            j = (max if maximize else min)(range(len(vals)), key=lambda i: vals[i])
            n[p] = min_slots + j
        return n

    lams = ([-10 ** (-8 + 11 * i / 3000) for i in range(3001)] if maximize else
            [10 ** (-8 + 11 * i / 3000) for i in range(3001)])
    best = None
    for lam in lams:
        n = alloc(lam); c = cost(n)
        if c <= total_bytes + 1e-6:
            slack = total_bytes - c
            if best is None or slack < best[0]:
                best = (slack, dict(n))
    n = best[1]

    sign = -1 if maximize else 1
    improved = True
    while improved:
        improved = False; obj = totmiss(n)
        for a in pools:
            for r in pools:
                if a == r or n[r] <= min_slots or n[a] >= maxn[a]:
                    continue
                if cost(n) + slot_bytes[a] - slot_bytes[r] > total_bytes + 1e-6:
                    continue
                trial = dict(n); trial[a] += 1; trial[r] -= 1
                if sign * (totmiss(trial) - obj) < -1e-9:
                    n = trial; improved = True; break
            if improved: break
    improved = True
    while improved:
        improved = False
        order = sorted(pools, key=lambda q: (MISS[q][n[q]] - MISS[q][n[q]+1]) * (1 if maximize else -1))
        for p in order:
            if n[p] < maxn[p] and cost(n) + slot_bytes[p] <= total_bytes + 1e-6:
                n[p] += 1; improved = True; break
    return n


def phys_from_misses(m_model, m_model_base, dem_phys, spec_phys, anchor_mode="relative"):
    """Physical MB/cycle. 'relative' anchors baseline->calibrated phys exactly.
    'trace' anchors to trace miss count (csim convention) using m_model_base=m_trace."""
    ratio = m_model / m_model_base
    return dem_phys * ratio + spec_phys


def main():
    path = sys.argv[1]
    outpath = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    import os, pickle
    STATE = "work/r2/r2-a/state.pkl"
    if os.path.exists(STATE):
        print("loading cached state ...", flush=True)
        S = pickle.load(open(STATE, "rb"))
        data, spans, routes = S["data"], S["spans"], S["routes"]
        block_pool, pools = S["block_pool"], S["pools"]
        slot_bytes, total_bytes, base_slots = S["slot_bytes"], S["total_bytes"], S["base_slots"]
        curves = S["curves"]
    else:
        print("loading trace ...", flush=True)
        data = csim.load(path)
        spans, passes = csim.decode_spans(data["rb"])
        routes = csim.ordered_decode_routes(data, spans)
        dsets = csim.demand_sets(data)
        block_pool = {}
        for p, (slots, ab, blocks) in data["pools"].items():
            for b in blocks:
                block_pool[b] = p
        pools = sorted(data["pools"].keys())
        slot_bytes = {p: data["pools"][p][1] / data["pools"][p][0] for p in pools}
        total_bytes = sum(data["pools"][p][1] for p in pools)
        base_slots = {p: data["pools"][p][0] for p in pools}
        curves = make_curves(data, spans, routes, dsets, block_pool)
        with open(STATE, "wb") as fh:
            pickle.dump(dict(curves=curves, data=data, spans=spans, routes=routes,
                             block_pool=block_pool, pools=pools, slot_bytes=slot_bytes,
                             total_bytes=total_bytes, base_slots=base_slots), fh)
    print("routes", len(routes), "pools", pools, "total_bytes", total_bytes, flush=True)

    # ---- per-pool measurement table ----
    perpool = {}
    for p in pools:
        c = curves[p]
        nsl = base_slots[p]
        acc = c["accesses"]
        miss_lru_base = misses_curve(curves, p, nsl)
        d = sorted(c["hist"].items())
        # reuse-distance quantiles over REPEAT accesses only (dist defined there)
        rep = []
        for dd, cnt in d:
            rep += [dd] * cnt
        perpool[p] = dict(
            slots=nsl, slot_bytes=slot_bytes[p], arena_bytes=data["pools"][p][1],
            blocks=len(c["blocks"]), accesses=acc,
            access_share=acc / sum(curves[q]["accesses"] for q in pools),
            distinct_experts=c["distinct"],
            trace_hits=c["trace_hits"], trace_misses=c["trace_misses"],
            trace_hit_rate=c["trace_hits"] / max(1, c["trace_hits"] + c["trace_misses"]),
            lru_misses_at_base=miss_lru_base,
            lru_hit_rate_at_base=1 - miss_lru_base / max(1, acc),
            reuse_median=st.median(rep) if rep else None,
            reuse_mean=st.mean(rep) if rep else None,
            reuse_p90=rep[int(0.9 * len(rep))] if rep else None,
            reuse_max=max(rep) if rep else None,
        )
        print("POOL %d slots %3d blocks %2d access %7d (%.3f) distinct %5d "
              "trace hit%% %.3f reuse med/p90 %s/%s lru_miss@base %d" % (
                  p, nsl, c["blocks"] and len(c["blocks"]), acc, perpool[p]["access_share"],
                  c["distinct"], perpool[p]["trace_hit_rate"],
                  perpool[p]["reuse_median"], perpool[p]["reuse_p90"], miss_lru_base),
              flush=True)

    # ---- validate LRU stack-distance curve against csim arena replay ----
    ml_base_lru = sum(misses_curve(curves, p, base_slots[p]) for p in pools)
    h_lru, m_lru = arena_misses(data, spans, base_slots, "lru")
    h_bel, m_bel = arena_misses(data, spans, base_slots, "belady")
    m_trace = sum(curves[p]["trace_misses"] for p in pools)
    print("VALIDATE lru-curve misses %d vs csim.lru %d (diff %+.2f%%); "
          "csim.belady %d ; trace %d" % (
              ml_base_lru, m_lru, 100 * (ml_base_lru / m_lru - 1), m_bel, m_trace), flush=True)

    # ---- physical byte anchors from csim (calibrated) ----
    dem_phys = 348.95   # csim result.json probes.dem_phys_mb
    spec_phys = 390.57  # csim result.json probes.spec_phys_mb
    phys_base = dem_phys + spec_phys   # 739.52

    def ledger_row(name, m, cap_note):
        phys = phys_from_misses(m, ml_base_lru, dem_phys, spec_phys)
        busy = phys / BUSY_GBPS
        cyc = busy + IDLE_MS
        tok = TAU * 1000.0 / cyc
        return dict(lever=name, lru_misses=m, alloc_note=cap_note,
                    phys_mb=phys, delta_pct=100 * (phys / phys_base - 1),
                    busy_ms=busy, cycle_ms=cyc, tok_s=tok,
                    speedup=tok / 12.19)

    # ---- optimize slot split (LRU model), fixed bytes ----
    # Engine floor: minimumStreamedSlots = kCycleRows(32)*top_k(10) = 320 slots
    # per pool (ExpertStore.cpp:610-619, Model.hpp:589, targetVerifyRows Model.hpp:605).
    # SPLASH_EXPERT_SLOTS_BY_LAYOUT rejects < minSlots, so the IMPLEMENTABLE lever
    # has min_slots=320.  The unconstrained min_slots=1 is a theoretical bound only.
    MIN_SLOTS = 320
    best_n = optimize(curves, slot_bytes, total_bytes, maximize=False, min_slots=MIN_SLOTS)
    m_best_lru = sum(misses_curve(curves, p, best_n[p]) for p in pools)
    # inverse sabotage: maximize misses under same bytes and same floor
    inv_n = optimize(curves, slot_bytes, total_bytes, maximize=True, min_slots=MIN_SLOTS)
    m_inv_lru = sum(misses_curve(curves, p, inv_n[p]) for p in pools)
    # unconstrained theoretical bound (NOT implementable via env var)
    ub_n = optimize(curves, slot_bytes, total_bytes, maximize=False, min_slots=1)
    m_ub_lru = sum(misses_curve(curves, p, ub_n[p]) for p in pools)
    h_ub_bel, m_ub_bel = arena_misses(data, spans, ub_n, "belady")

    # ---- Belady miss counts at each allocation ----
    h_best_bel, m_best_bel = arena_misses(data, spans, best_n, "belady")
    h_inv_bel, m_inv_bel = arena_misses(data, spans, inv_n, "belady")
    # Belady physical via same relative anchor (baseline LRU miss count)
    def bel_phys(mb):
        return phys_from_misses(mb, ml_base_lru, dem_phys, spec_phys)

    rows = []
    rows.append(ledger_row("baseline LRU (2362 slots)", ml_base_lru,
                           "n=%s" % [base_slots[p] for p in pools]))
    rows.append(ledger_row("BEST implementable (min320) LRU", m_best_lru,
                           "n=%s" % [best_n[p] for p in pools]))
    rows.append(ledger_row("INVERSE sabotage (min320) LRU", m_inv_lru,
                           "n=%s" % [inv_n[p] for p in pools]))
    rows.append(ledger_row("UNCONSTRAINED bound LRU (infeasible)", m_ub_lru,
                           "n=%s" % [ub_n[p] for p in pools]))
    bel_rows = []
    for name, mb, nn in [
        ("baseline Belady", m_bel, base_slots),
        ("BEST implementable (min320) Belady", m_best_bel, best_n),
        ("INVERSE sabotage (min320) Belady", m_inv_bel, inv_n),
        ("UNCONSTRAINED bound Belady (infeasible)", m_ub_bel, ub_n),
    ]:
        phys = bel_phys(mb)
        busy = phys / BUSY_GBPS; cyc = busy + IDLE_MS; tok = TAU * 1000 / cyc
        bel_rows.append(dict(lever=name, belady_misses=mb, alloc_note=[nn[p] for p in pools],
                             phys_mb=phys, delta_pct=100 * (phys / phys_base - 1),
                             busy_ms=busy, cycle_ms=cyc, tok_s=tok, speedup=tok / 12.19))

    out = dict(
        trace=path, ncycles=len(spans), nroutes=len(routes),
        pools=pools, slot_bytes=slot_bytes, total_bytes=total_bytes,
        base_slots=base_slots,
        perpool=perpool,
        validation=dict(lru_curve_misses=ml_base_lru, csim_lru_misses=m_lru,
                        csim_belady_misses=m_bel, trace_misses=m_trace,
                        pct_diff_lru=100 * (ml_base_lru / m_lru - 1)),
        anchors=dict(dem_phys_mb=dem_phys, spec_phys_mb=spec_phys,
                     phys_base=phys_base, tau=TAU, busy_gbps=BUSY_GBPS, idle_ms=IDLE_MS,
                     note="phys baseline anchored to csim calibrated 739.5 by using "
                          "relative miss ratio m/m_LRU_base"),
        best_split=best_n, inverse_split=inv_n,
        unconstrained_split=ub_n, min_slots_engine=MIN_SLOTS,
        lru_rows=rows, belady_rows=bel_rows,
        best_split_bytes=sum(best_n[p] * slot_bytes[p] for p in pools),
        inverse_split_bytes=sum(inv_n[p] * slot_bytes[p] for p in pools),
        unconstrained_bytes=sum(ub_n[p] * slot_bytes[p] for p in pools),
    )
    txt = json.dumps(out, indent=1)
    if outpath:
        open(outpath, "w").write(txt)
    print("\n=== LRU-model ledger (relative anchor, baseline=739.5) ===")
    for r in rows:
        print("%-28s n=%-28s miss %7d phys %7.1f  %+6.1f%%  %5.1fms %5.2f tok/s (x%.2f)" % (
            r["lever"], r["alloc_note"], r["lru_misses"], r["phys_mb"],
            r["delta_pct"], r["cycle_ms"], r["tok_s"], r["speedup"]))
    print("\n=== Belady ledger (relative anchor) ===")
    for r in bel_rows:
        print("%-28s n=%-28s miss %7d phys %7.1f  %+6.1f%%  %5.1fms %5.2f tok/s (x%.2f)" % (
            r["lever"], str(r["alloc_note"]), r["belady_misses"], r["phys_mb"],
            r["delta_pct"], r["cycle_ms"], r["tok_s"], r["speedup"]))
    print("\nbest bytes", out["best_split_bytes"], "inv bytes", out["inverse_split_bytes"],
          "target", total_bytes)


if __name__ == "__main__":
    main()
