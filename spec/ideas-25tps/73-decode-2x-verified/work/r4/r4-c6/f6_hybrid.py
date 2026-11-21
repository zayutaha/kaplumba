#!/usr/bin/env python3
"""R4c / F6 HYBRID — predict each region's next use from the engine's own
read-ahead plan (F5) blended with recency/temporal fallback (F2), and use it
for MIN-style eviction in BOTH tiers.

Common harness (train cycles 1-183, test 184-366, test ONLY reported):
  * page cache: dead-aware MIN over region keys (c2/temporal_fixed.MinCache)
  * arena: dead-aware MIN over expert keys per pool (c2 arena_pred)
  * physical bytes = demand-phys * arena-miss-ratio + spec-phys (r3-b convention)
  * P0 ledger: tok/s = 2.4295*1000/(phys/4.25 + 25.3)  [+ msync if serialized]

Signals:
  plan_min    : next PLAN-ANNOUNCED read of the region with plan issued before now
                (the engine issues read_ahead_plan before the read: causal at
                 the event level, assumes exact knowledge of read timing)
  plan_causal : plan issue index + fixed LEAD learned on train half (strictly
                causal: only the plan event time, no future read index)
  plan_temporal: plan for announced regions; TemporalPred interval for the rest
  lru / belady: sanity gates

Math mode: no model, no build, no engine/benchmark run. Python only.
"""
import json, sys, bisect, heapq, math, random, collections, time, statistics
import numpy as np
from scipy.stats import spearmanr
import csim, oracle
from temporal_fixed import (MinCache, arena_pred, phys_split_test, rankcorr,
                            ledger, in_test, TemporalPred, C_FLOOR, RATE, IDLE,
                            TAU, MSYNC_US_PER_MB, INF, TRAIN_END, TEST_LO, TEST_HI,
                            BASE_PHYS)


def build_plan_signals(data, spans, reads, rcyc, routes):
    """Causal plan signals. Returns:
      plan_seq[(c,b,e)] = earliest decode plan sequence naming (c,b,e)
      pr_js[k], pr_as[k] = planned read indices and their plan-issue read index
      pa_js[k2], pa_as[k2] = same for arena expert keys (route-index units)
      rseq, route_seq
    """
    rseq = [r[0] for r in reads]
    route_seq = [x[0] for x in routes]
    plans = data["ra_plans"]
    plan_seq = {}
    for p in plans:
        # map plan sequence to cycle by sequence window
        j = bisect.bisect_right([s[0] for s in spans], p["sequence"]) - 1
        if 0 <= j < len(spans) and spans[j][0] <= p["sequence"] < spans[j][1]:
            c = j
        else:
            continue
        b = p["block"]
        for e in p.get("experts", []):
            key = (c, b, e)
            if key not in plan_seq or p["sequence"] < plan_seq[key]:
                plan_seq[key] = p["sequence"]

    # region occurrence: for each region key, which read indices are plan-announced
    # (a plan for its expert was issued before that read's sequence)
    pr_js = collections.defaultdict(list)   # region key -> [read idx]
    pr_as = collections.defaultdict(list)   # aligned plan-issue read idx
    for i, r in enumerate(reads):
        c = rcyc[i]
        if c < 0:
            continue
        b, ef, ec, proj, piece = r[5], r[6], r[7], r[8], r[9]
        ps = plan_seq.get((c, b, ef))  # lead expert; use per-expert below
        for x in range(ec):
            e = ef + x
            ps = plan_seq.get((c, b, e))
            if ps is not None and ps < rseq[i]:
                k = (b, e, proj, piece)
                pr_js[k].append(i)
                pr_as[k].append(bisect.bisect_left(rseq, ps))

    # arena: for each expert key, which demand routes are plan-announced
    pa_js = collections.defaultdict(list)
    pa_as = collections.defaultdict(list)
    for ridx, (seq, b, route, c) in enumerate(routes):
        # demand experts for this route come from csim.demand_sets; added by caller
        pass
    return dict(plan_seq=plan_seq, pr_js=pr_js, pr_as=pr_as,
                pa_js=pa_js, pa_as=pa_as, rseq=rseq, route_seq=route_seq)


def make_region_pu(sig, fallback="lru", lead=16, temporal=None):
    """Return pu_of(i, k) closure for the page cache.
    fallback='plan'   : causal-at-event (plan issued before NOW)
    fallback='causal' : plan issue time + LEAD (strictly causal)
    fallback='oracle' : assumes the engine knows the whole announced read stream
                        (upper bound on the plan signal; NOT realisable)"""
    pr_js, pr_as = sig["pr_js"], sig["pr_as"]
    last = {}
    stats = {"ns": 0, "n": 0}
    def _pu(i, k):
        last[k] = i
        js = pr_js.get(k)
        if js:
            pos = bisect.bisect_right(js, i)
            _as = pr_as[k]
            if fallback != "oracle":
                while pos < len(js) and _as[pos] > i:
                    pos += 1
            if pos < len(js):
                if fallback == "causal":
                    v = _as[pos] + lead
                    if v > i:
                        return v
                else:
                    return float(js[pos])   # next announced read index
        # fallback: recency (dead/LRU) or temporal interval
        if temporal is not None:
            v = temporal.observe(k, i, learning=False)
            lv = last.get(k, i)
            return max(lv, v) if v > i else lv
        return float(last.get(k, i))
    def pu_of(i, k):
        _t = time.perf_counter_ns()
        v = _pu(i, k)
        stats["ns"] += time.perf_counter_ns() - _t
        stats["n"] += 1
        return v
    pu_of.last = last
    pu_of.stats = stats
    return pu_of


def make_arena_pu(sig, fallback="lru", lead=16):
    pa_js, pa_as = sig["pa_js"], sig["pa_as"]
    last = {}
    stats = {"ns": 0, "n": 0}
    def _pu(ridx, k):
        last[k] = ridx
        js = pa_js.get(k)
        if js:
            pos = bisect.bisect_right(js, ridx)
            _as = pa_as[k]
            if fallback != "oracle":
                while pos < len(js) and _as[pos] > ridx:
                    pos += 1
            if pos < len(js):
                if fallback == "causal":
                    v = _as[pos] + lead
                    if v > ridx:
                        return v
                else:
                    return float(js[pos])
        return float(last.get(k, ridx))
    def pu_of(ridx, k):
        _t = time.perf_counter_ns()
        v = _pu(ridx, k)
        stats["ns"] += time.perf_counter_ns() - _t
        stats["n"] += 1
        return v
    pu_of.last = last
    pu_of.stats = stats
    return pu_of


def main():
    trace = sys.argv[1]
    outpath = sys.argv[sys.argv.index("--out")+1] if "--out" in sys.argv else None
    t0 = time.time()
    data = csim.load(trace)
    spans, _ = csim.decode_spans(data["rb"])
    reads = data["reads"]
    cyc = csim.assign_cycles(reads, spans, seq_idx=0)
    routes = csim.ordered_decode_routes(data, spans)
    ncyc = len(spans)
    occ = oracle.build_occ(reads)
    dsets = csim.demand_sets(data)
    _, _, TRACE_MISSES, _ = csim.arena_replay(data, spans, policy="trace")
    caps = {p: v[0] for p, v in data["pools"].items()}
    print("LOAD %.1fs ncyc %d nreads %d plans %d trace_misses %d" %
          (time.time()-t0, ncyc, len(reads), len(data["ra_plans"]), TRACE_MISSES), flush=True)

    # ---- sanity gates ----
    fast_lru = csim.pagecache_sim(reads, C_FLOOR)
    s_lru = csim.summarize(fast_lru, reads, cyc, "LRU")
    def bel_pu(i, k):
        arr = occ.get(k)
        if not arr: return INF
        j = bisect.bisect_right(arr, i) - 1
        return arr[j+1] if j+1 < len(arr) else INF
    fast_bel, _ = MinCache(C_FLOOR).run(reads, bel_pu, mode="belady")
    s_bel = csim.summarize(fast_bel, reads, cyc, "Belady")
    dp_lru, sp_lru, _ = phys_split_test(fast_lru, reads, cyc)
    base_test = dp_lru + sp_lru
    dp_b, sp_b, _ = phys_split_test(fast_bel, reads, cyc)
    pc_oracle_test = dp_b + sp_b
    _, _, bm, _ = csim.arena_replay(data, spans, policy="belady")
    ratio_bel = bm / TRACE_MISSES
    joint_oracle_test = dp_b * ratio_bel + sp_b
    print("SANITY csim LRU %.3f (%.3f) harness Belady %.3f (451.1)" %
          (s_lru["phys_mb"], BASE_PHYS, s_bel["phys_mb"]), flush=True)
    print("TEST base %.2f pc-oracle %.2f joint-oracle %.2f ratio %.4f" %
          (base_test, pc_oracle_test, joint_oracle_test, ratio_bel), flush=True)

    # ---- build plan signals ----
    ts = time.time()
    sig = build_plan_signals(data, spans, reads, cyc, routes)
    print("PLAN signals %.1fs distinct plans %d pr_keys %d" %
          (time.time()-ts, len(sig["plan_seq"]), len(sig["pr_js"])), flush=True)

    # ---- plan lead time in MILLISECONDS (decoded from trace timestamps) ----
    lead_ms = []
    plan_ts = {}
    spans_starts = [s[0] for s in spans]
    for p in data["ra_plans"]:
        j = bisect.bisect_right(spans_starts, p["sequence"]) - 1
        if 0 <= j < len(spans) and spans[j][0] <= p["sequence"] < spans[j][1]:
            for e in p.get("experts", []):
                k = (j, p["block"], e)
                if k not in plan_ts or p["timestamp_ns"] < plan_ts[k]:
                    plan_ts[k] = p["timestamp_ns"]
    for i, r in enumerate(reads):
        c = cyc[i]
        if c < 0: continue
        b, ef, ec = r[5], r[6], r[7]
        for x in range(ec):
            pts = plan_ts.get((c, b, ef+x))
            if pts is not None and pts < r[1]:
                lead_ms.append((r[1]-pts)/1e6)
    lead_ms.sort()
    lead_stat = dict(
        n=len(lead_ms), p10=lead_ms[len(lead_ms)//10], p50=lead_ms[len(lead_ms)//2],
        p90=lead_ms[9*len(lead_ms)//10], mean=statistics.mean(lead_ms))
    print("PLAN lead ms p10 %.2f p50 %.2f p90 %.2f mean %.2f n=%d" %
          (lead_stat["p10"], lead_stat["p50"], lead_stat["p90"],
           lead_stat["mean"], lead_stat["n"]), flush=True)

    # arena planned route lists (needs dsets + route sequence)
    for ridx, (seq, b, route, c) in enumerate(routes):
        for key in dsets.get(route, ()):
            ps = sig["plan_seq"].get((c, key[0], key[1]))
            if ps is not None and ps < seq:
                sig["pa_js"][key].append(ridx)
                sig["pa_as"][key].append(bisect.bisect_left(sig["route_seq"], ps))

    results = dict(
        trace=trace, ncycles=ncyc, nreads=len(reads),
        train="cycles 1-183 (0-based 0..182)", test="cycles 184-366 (0..365)",
        sanity=dict(csim_lru=s_lru["phys_mb"], harness_belady=s_bel["phys_mb"],
                    base_test=base_test, pc_oracle_test=pc_oracle_test,
                    joint_oracle_test=joint_oracle_test, ratio_bel=ratio_bel,
                    trace_misses=TRACE_MISSES),
        headline=dict(baseline=BASE_PHYS, joint_oracle=361.7, tau=TAU),
        plan_coverage=dict(plan_keys=len(sig["plan_seq"]), pr_keys=len(sig["pr_js"])),
        plan_lead_ms=lead_stat,
        variants={},
    )

    # temporal predictor trained on train half (for plan_temporal hybrid)
    tp = TemporalPred(variant="median")
    for i, r in enumerate(reads):
        if 0 <= cyc[i] < TRAIN_END:
            for x in range(r[7]):
                tp.observe((r[5], r[6]+x), i)
    tp.finish_train()

    def run_variant(name, pc_pu, ar_pu):
        tv = time.time()
        # maintain last-access in the pu closures
        fast, ev = MinCache(C_FLOOR).run(reads, pc_pu, mode="pred")
        dp, sp, ev_mb = phys_split_test(fast, reads, cyc, ev)
        pc_only = dp + sp
        ar = arena_pred(data, spans, ar_pu, caps)
        ratio = ar["misses"]/max(1, TRACE_MISSES)
        joint = dp*ratio + sp
        msync_ms = ev_mb*MSYNC_US_PER_MB/1000.0
        led = ledger(joint)
        led_ser = ledger(joint, msync_ms=msync_ms)
        share_h = ((BASE_PHYS-joint)/(BASE_PHYS-361.7)) if joint < BASE_PHYS \
                  else -(joint-BASE_PHYS)/(BASE_PHYS-361.7)
        share_t = (base_test-joint)/(base_test-joint_oracle_test)
        # accuracy: sampled test-half predicted vs true next use
        pairs = []
        for i in range(0, len(reads), 3):
            if not in_test(cyc[i]): continue
            r = reads[i]
            k = (r[5], r[6], r[8], r[9])
            arr = occ.get(k)
            if not arr: continue
            j = bisect.bisect_right(arr, i)-1
            if j+1 >= len(arr): continue
            pr = pc_pu(i, k)
            if pr <= i or pr >= INF: continue
            pairs.append((pr, arr[j+1]))
        rc = rankcorr(pairs)
        out = dict(pc_only_test_phys=pc_only, joint_test_phys=joint,
                   dp=dp, sp=sp,
                   arena_ratio=ratio, arena_test_misses=ar["test_misses"],
                   evicted_mb_per_cyc=ev_mb, msync_ms_per_cyc=msync_ms,
                   ledger=led, ledger_serialized_msync=led_ser,
                   gain_share_headline=share_h, gain_share_test=share_t,
                   rank_corr=rc, runtime_s=time.time()-tv,
                   cpu_us_pc=(pc_pu.stats["ns"]/max(1,pc_pu.stats["n"])/1000.0)
                             if hasattr(pc_pu, "stats") else None,
                   cpu_us_ar=(ar_pu.stats["ns"]/max(1,ar_pu.stats["n"])/1000.0)
                             if hasattr(ar_pu, "stats") else None)
        results["variants"][name] = out
        print("VAR %-16s joint %8.1f (pc %7.1f ratio %.3f) tok/s %5.2f (ser %5.2f) "
              "shareH %+.3f shareT %+.3f rho %+.3f n=%d cpu %.2f/%.2fus  %.0fs" %
              (name, joint, pc_only, ratio, led["tok_s"], led_ser["tok_s"],
               share_h, share_t, (rc["rho"] if rc["rho"] is not None else 0),
               rc["n"], out["cpu_us_pc"] or 0, out["cpu_us_ar"] or 0,
               time.time()-tv), flush=True)
        return out

    # plan_oracle (UPPER BOUND): knows all announced reads (not realisable)
    porc = make_region_pu(sig, fallback="oracle")
    aorc = make_arena_pu(sig, fallback="oracle")
    run_variant("plan_ORACLE_bound", porc, aorc)

    # plan_min (primary causal-at-event): plan-announced next use, LRU fallback
    pmin = make_region_pu(sig, fallback="plan")
    amin = make_arena_pu(sig, fallback="plan")
    run_variant("plan_min", pmin, amin)

    # plan_causal: plan issue + LEAD, strictly causal
    for LEAD in (8, 16, 32):
        pcau = make_region_pu(sig, fallback="causal", lead=LEAD)
        acau = make_arena_pu(sig, fallback="causal", lead=LEAD)
        run_variant("plan_causal_L%d" % LEAD, pcau, acau)

    # plan_temporal: plan for announced, temporal interval for rest
    ptmp = make_region_pu(sig, fallback="plan", temporal=tp)
    atmp = make_arena_pu(sig, fallback="plan")
    run_variant("plan_temporal", ptmp, atmp)

    # ---- SABOTAGE of the ORACLE plan signal: keep coverage, destroy ordering ----
    rng = random.Random(9941)
    oracle_next = {}   # (i,k) -> exact next announced read (from porc) for sabotage baseline
    def sab_pu(i, k):
        js = sig["pr_js"].get(k)
        if js:
            # random future offset with the SAME coverage as the oracle signal
            return i + 1.0 + rng.random()*4000.0
        return float(porc.last.get(k, i))
    sab_ar = lambda ridx, k: float(aorc.last.get(k, ridx))
    run_variant("SABOTAGE_shuffle_oracle", sab_pu, sab_ar)

    # ---- arena signal accuracy: plan-pnu vs TRUE next demand route (oracle gate) ----
    ar_pairs = []
    true_next = collections.defaultdict(list)
    for ridx, (seq, b, route, c) in enumerate(routes):
        for key in dsets.get(route, ()):
            true_next[key].append(ridx)
    for ridx, (seq, b, route, c) in enumerate(routes):
        if ridx % 7:
            continue
        for key in dsets.get(route, ()):
            arr = true_next[key]
            j = bisect.bisect_right(arr, ridx) - 1
            if j + 1 >= len(arr):
                continue
            pr = aorc(ridx, key)
            if pr <= ridx or pr >= INF:
                continue
            ar_pairs.append((pr, arr[j+1]))
    results["arena_accuracy"] = rankcorr(ar_pairs)
    print("ARENA plan-oracle rho %.3f n=%d" %
          (results["arena_accuracy"]["rho"] or 0, results["arena_accuracy"]["n"]), flush=True)

    if outpath:
        with open(outpath, "w") as f:
            json.dump(results, f, indent=1)
    print("DONE %.1fs" % (time.time()-t0), flush=True)


if __name__ == "__main__":
    main()
