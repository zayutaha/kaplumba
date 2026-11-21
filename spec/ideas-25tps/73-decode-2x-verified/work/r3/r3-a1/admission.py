#!/usr/bin/env python3
"""
spec 73 / R3a (r3-a1): realisable page-cache ADMISSION policies.

Question: OS page-cache REPLACEMENT is OS LRU (not steerable without root, see
R3c); REPLACEMENT is on the dead list. But the engine can choose PER READ
between a cached fd and an F_NOCACHE fd (admission control). Today every expert
read is cacheable (SPLASH_EXPERT_READ_CACHE=1, ExpertStore.cpp:392-395).
macOS honours F_NOCACHE for reads < ~2 MB; all expert pieces are 448-896 KiB.

We simulate admit(read) in {cached, F_NOCACHE} with the OS cache kept as LRU
over admitted region keys (block,expert,projection,piece) at capacity C.
F_NOCACHE reads are always physical and do NOT insert / touch LRU state
(same accounting convention as the calibrated csim.pagecache_sim).

Deliverables:
  1. reproduce baseline 739.5 phys MB/cycle at C=2.5 GB (csim calibrated);
  2. ORACLE admission bound (perfect lookahead: admit iff a region's next use
     arrives before that region would be evicted by baseline LRU);
  3. >=5 REALISABLE predictors (past info only) at C=2.5/3.5/4.78 GB;
  4. mandatory SABOTAGE: inverted admission (must be worse than baseline);
  5. CPU cost per read for each predictor.

Reuses csim.py + oracle.py copied unmodified. No model, no build, no engine run.
"""
import json, sys, time, bisect, collections
import csim
from oracle import belady_fast, build_occ, region_keys, INF

BYTES_PER_MB = 1e6
CAPS_GB = [2.5, 3.5, 4.78]
C_CAL = 2.5e9  # csim calibrated effective capacity (result.json fitted_C_gb)


# ---------------------------------------------------------------------------
# Generic admission-driven LRU page cache (OS replacement stays LRU).
# ---------------------------------------------------------------------------
def pagecache_admit(reads, C, admit):
    """admit[i] True -> cached read; False -> F_NOCACHE (physical, no touch)."""
    cache = collections.OrderedDict()   # region key -> size bytes
    used = 0
    fast = [False] * len(reads)
    for i, r in enumerate(reads):
        if not admit[i]:
            continue
        (seq, t0, t1, nbytes, spec, block, ef, ec, proj, piece, pool) = r
        keys = [(block, ef + x, proj, piece) for x in range(ec)]
        ok = all(k in cache for k in keys)
        fast[i] = ok
        for k in keys:
            if k in cache:
                cache.move_to_end(k)
            else:
                sz = max(1, nbytes // ec)
                cache[k] = sz
                used += sz
        while used > C and cache:
            _, v = cache.popitem(last=False)
            used -= v
    return fast


# ---------------------------------------------------------------------------
# ORACLE admission: baseline-LRU eviction times + exact next use from occ.
# ---------------------------------------------------------------------------
def baseline_evictions(reads, C):
    """Return dict (region_key, insert_idx) -> eviction_idx under all-admit LRU.

    A 'touch' is treated as a new generation (recency refreshed at read i).
    Regions still resident at end get no entry (=> eviction time INF).
    """
    cache = collections.OrderedDict()   # key -> [size, gen_insert_idx]
    used = 0
    evict = {}
    for i, r in enumerate(reads):
        keys, sz = region_keys(r)
        for k in keys:
            if k in cache:
                cache.move_to_end(k)
                cache[k][1] = i
            else:
                cache[k] = [sz, i]
                used += sz
        while used > C and cache:
            kk, (sz, ins) = cache.popitem(last=False)
            used -= sz
            evict[(kk, ins)] = i
    return evict


def oracle_admit(reads, C, occ, evict, iters=1):
    """ORACLE-REUSE admission with HIT-PRESERVATION (single stable pass).

    Key invariant: a read whose regions are all resident is a FREE hit;
    F_NOCACHE-ing it would needlessly turn a free read physical. So the
    admission decision only ever applies to MISSES:
      * if read i is a hit against the current (policy-managed) LRU cache -> admit;
      * if it is a miss -> admit iff some region's next use arrives before that
        region's generation would be evicted (perfect lookahead; eviction time
        taken from a fixed baseline all-admit LRU pass, computed once by
        baseline_evictions).
    The cache is simulated forward under the policy's own decisions with this
    FIXED reference, so the result is stable and reproducible (naive fixed-point
    iteration of eviction times oscillates: 657.8 / 730.4 / 639.3 MB at C=2.5).
    Returns admit bool list. `evict` is the all-admit reference.
    """
    n = len(reads)
    admit = [True] * n
    for it in range(iters):
        cache = collections.OrderedDict()
        used = 0
        new_admit = [False] * n
        # eviction time reference for this round
        evref = evict if it == 0 else evict_local
        evict_local = {}
        for i, r in enumerate(reads):
            keys, sz = region_keys(r)
            is_hit = all(k in cache for k in keys)
            if is_hit:
                new_admit[i] = True
            else:
                use = False
                for k in keys:
                    arr = occ.get(k)
                    nu = INF
                    if arr:
                        j = bisect.bisect_right(arr, i) - 1
                        if j + 1 < len(arr):
                            nu = arr[j + 1]
                    ev = evref.get((k, i), INF)
                    if nu < ev:
                        use = True
                        break
                new_admit[i] = use
            if new_admit[i]:
                for k in keys:
                    if k in cache:
                        cache.move_to_end(k)
                        cache[k][1] = i
                        evict_local[(k, i)] = -1  # placeholder, set on eviction
                    else:
                        cache[k] = [sz, i]
                        used += sz
                while used > C and cache:
                    kk, (sz2, ins) = cache.popitem(last=False)
                    used -= sz2
                    evict_local[(kk, ins)] = i
        admit = new_admit
    return admit


# ---------------------------------------------------------------------------
# REALISABLE predictors -- decision at read i uses only PAST information.
# Each returns (admit_bool_list, decision_callable) where the callable is the
# pure per-read update+decision logic (timed separately for CPU cost).
# ---------------------------------------------------------------------------
def p_spec(reads):
    """R1: admit demand reads only; F_NOCACHE every speculative prefetch."""
    admit = [not r[4] for r in reads]
    return admit


def p_freq(reads, T=1):
    """R2: admit iff region seen >= T times before (one counter per region key).
    T=1 -> 'admit on 2nd use' (classic one-time bypass)."""
    cnt = {}
    admit = [False] * len(reads)
    for i, r in enumerate(reads):
        keys, _ = region_keys(r)
        k = keys[0]
        c = cnt.get(k, 0)
        admit[i] = (c >= T)
        cnt[k] = c + 1
    return admit


def p_recency(reads, W=5000):
    """R3: admit iff region was last seen within the previous W reads."""
    last = {}
    admit = [False] * len(reads)
    for i, r in enumerate(reads):
        keys, _ = region_keys(r)
        k = keys[0]
        lk = last.get(k)
        admit[i] = (lk is not None and (i - lk) <= W)
        last[k] = i
    return admit


def p_arena(reads, arena_at_read):
    """R4: admit iff (block,expert) is currently arena-resident. Directly
    encodes the c1-a trap: arena-resident re-reads are the page cache's best
    hits, so KEEP them cached and F_NOCACHE the rest."""
    return [arena_at_read.get(i, False) for i in range(len(reads))]


def p_arena_or_freq(reads, arena_at_read):
    """R5: admit iff arena-resident OR region seen before (freq>=1)."""
    cnt = {}
    admit = [False] * len(reads)
    for i, r in enumerate(reads):
        keys, _ = region_keys(r)
        k = keys[0]
        admit[i] = arena_at_read.get(i, False) or (cnt.get(k, 0) >= 1)
        cnt[k] = cnt.get(k, 0) + 1
    return admit


def p_score(reads, W=50000):
    """R6: small online score = seen-before AND recently-seen (freq>=1 and
    last-use within W). Past info only; two dict lookups per read."""
    cnt = {}
    last = {}
    admit = [False] * len(reads)
    for i, r in enumerate(reads):
        keys, _ = region_keys(r)
        k = keys[0]
        lk = last.get(k)
        admit[i] = (cnt.get(k, 0) >= 1) and (lk is not None and (i - lk) <= W)
        cnt[k] = cnt.get(k, 0) + 1
        last[k] = i
    return admit


def p_demand_or_arena(reads, arena_at_read):
    """R7: admit iff demand read OR arena-resident (keep all demand + hot)."""
    return [(not r[4]) or arena_at_read.get(i, False)
            for i, r in enumerate(reads)]


# ---------------------------------------------------------------------------
# Arena-residency reconstruction (from c1-a P-excl: claim adds, evict removes).
# ---------------------------------------------------------------------------
def arena_residency(data, reads):
    NO_SLOT = 4294967295
    changes = []
    for c in data["claims"]:
        changes.append((c["sequence"], (c["block"], c["expert"]), 1))
        if c["evicted_expert"] != NO_SLOT:
            changes.append((c["sequence"], (c["evicted_block"], c["evicted_expert"]), -1))
    changes.sort()
    arena_now = set(); ci = 0
    arena_at = {}
    for i in sorted(range(len(reads)), key=lambda i: reads[i][0]):
        s = reads[i][0]
        while ci < len(changes) and changes[ci][0] <= s:
            _, key, delta = changes[ci]
            if delta > 0: arena_now.add(key)
            else: arena_now.discard(key)
            ci += 1
        arena_at[i] = (reads[i][5], reads[i][6]) in arena_now
    return arena_at


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def phys_mb(fast, reads, cyc):
    s = csim.summarize(fast, reads, cyc, "x")
    return s["phys_mb"], s["fast_share"]


def tok_s(phys, tau=2.4295, rate=4.25, idle=25.3):
    return tau * 1000.0 / (phys / rate + idle)


def main():
    trace = sys.argv[1]
    outpath = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None

    t0 = time.time()
    data = csim.load(trace)
    spans, _ = csim.decode_spans(data["rb"])
    reads = data["reads"]
    cyc = csim.assign_cycles(reads, spans, seq_idx=0)
    occ = build_occ(reads)
    arena_at = arena_residency(data, reads)
    print("loaded %d reads / %d cycles in %.1fs" % (len(reads), len(spans), time.time() - t0))

    # ---- reproduce baseline at calibrated C=2.5 ----
    fast_base = csim.pagecache_sim(reads, C_CAL)
    base_phys, base_fast = phys_mb(fast_base, reads, cyc)
    print("BASELINE C=2.5 phys_mb %.3f fast %.4f (target 739.528)" % (base_phys, base_fast))

    # ---- full Belady reference at C=2.5 (recompute from oracle.py) ----
    fast_bel = belady_fast(reads, C_CAL, occ)
    bel_phys, bel_fast = phys_mb(fast_bel, reads, cyc)
    print("BELADY  C=2.5 phys_mb %.3f fast %.4f (expect ~451.116)" % (bel_phys, bel_fast))

    results = dict(trace=trace, nreads=len(reads), ncycles=len(spans),
                   C_cal_gb=C_CAL / 1e9,
                   baseline_phys_mb=base_phys, baseline_fast_share=base_fast,
                   belady_phys_mb=bel_phys, belady_fast_share=bel_fast,
                   tau=2.4295, rate=4.25, idle_ms=25.3,
                   caps_gb=CAPS_GB, capacities={})

    # ---- predictors dict ----
    def predictors():
        return {
            "R1_spec_froncache": p_spec(reads),
            "R2_freq_ge1": p_freq(reads, 1),
            "R2b_freq_ge2": p_freq(reads, 2),
            "R3_recency_5k": p_recency(reads, 5000),
            "R4_arena_only": p_arena(reads, arena_at),
            "R5_arena_or_freq": p_arena_or_freq(reads, arena_at),
            "R6_score_freq_recency": p_score(reads, 50000),
            "R7_demand_or_arena": p_demand_or_arena(reads, arena_at),
        }

    preds = predictors()

    for gb in CAPS_GB:
        C = gb * 1e9
        rec = {}
        # LRU baseline (all reads cached) AT THIS CAPACITY -- fair reference
        alladmit = [True] * len(reads)
        fastl = pagecache_admit(reads, C, alladmit)
        lru_p, lru_f = phys_mb(fastl, reads, cyc)
        rec["LRU_baseline"] = dict(phys_mb=lru_p, fast_share=lru_f, tok_s=tok_s(lru_p))
        print("C=%.2f LRU_baseline phys %.1f" % (gb, lru_p))

        ev = baseline_evictions(reads, C)
        adm = oracle_admit(reads, C, occ, ev)
        fast = pagecache_admit(reads, C, adm)
        p, f = phys_mb(fast, reads, cyc)
        oracle_gain = lru_p - p
        rec["ORACLE_reuse"] = dict(phys_mb=p, fast_share=f, tok_s=tok_s(p),
                                   admit_share=sum(adm) / len(adm),
                                   phys_vs_lru_pct=100 * (p / lru_p - 1))
        print("C=%.2f ORACLE_reuse phys %.1f (admit %.3f) gain %.1f MB (%.1f%%)" %
              (gb, p, sum(adm) / len(adm), oracle_gain, 100 * (p / lru_p - 1)))

        # inverted oracle admission = mandatory sabotage
        inv = [not a for a in adm]
        fasti = pagecache_admit(reads, C, inv)
        pi, fi = phys_mb(fasti, reads, cyc)
        rec["SAB_inverted"] = dict(phys_mb=pi, fast_share=fi, tok_s=tok_s(pi),
                                   admit_share=sum(inv) / len(inv),
                                   phys_vs_lru_pct=100 * (pi / lru_p - 1),
                                   oracle_gain_share_pct=100 * (lru_p - pi) / oracle_gain)
        print("C=%.2f SAB_inverted phys %.1f (admit %.3f) vsLRU %.1f%%" %
              (gb, pi, sum(inv) / len(inv), 100 * (pi / lru_p - 1)))

        for name, ad in preds.items():
            fa = pagecache_admit(reads, C, ad)
            pp, ff = phys_mb(fa, reads, cyc)
            rec[name] = dict(phys_mb=pp, fast_share=ff, tok_s=tok_s(pp),
                             admit_share=sum(ad) / len(ad),
                             phys_vs_lru_pct=100 * (pp / lru_p - 1),
                             oracle_gain_share_pct=100 * (lru_p - pp) / oracle_gain)
            print("C=%.2f %-24s phys %.1f (admit %.3f) tok %.2f vsLRU %.1f%% gain_share %.1f%%" %
                  (gb, name, pp, sum(ad) / len(ad), tok_s(pp),
                   100 * (pp / lru_p - 1), 100 * (lru_p - pp) / oracle_gain))
        results["capacities"]["C=%.2f" % gb] = rec

    # ---- CPU cost: time the pure decision loops for one representative set ----
    # (Python wall time; C++ with unordered_map is ~50-100x faster -> report both)
    def timeit(fn, reps=3):
        best = 1e9
        for _ in range(reps):
            a = time.time(); fn(); best = min(best, time.time() - a)
        return best

    cpu = {}
    cpu["R2_freq_ge1"] = timeit(lambda: p_freq(reads, 1))
    cpu["R3_recency_5k"] = timeit(lambda: p_recency(reads, 5000))
    cpu["R6_score_freq_recency"] = timeit(lambda: p_score(reads, 50000))
    n = len(reads)
    for k, v in cpu.items():
        results.setdefault("cpu_per_read_us", {})[k] = dict(
            python_total_s=v, python_us_per_read=1e6 * v / n,
            cpp_estimate_us_per_read=1e6 * v / n / 75.0,
            note="Python pure-Python decision loop; C++ unordered_map ~75x faster (DERIVED guess)")
    print("CPU per read Python us:", {k: round(v * 1e6 / n, 3) for k, v in cpu.items()})

    results["wall_s"] = time.time() - t0
    if outpath:
        open(outpath, "w").write(json.dumps(results, indent=1))
    print("total wall %.1fs" % results["wall_s"])


if __name__ == "__main__":
    main()
