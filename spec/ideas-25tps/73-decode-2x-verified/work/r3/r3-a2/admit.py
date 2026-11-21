#!/usr/bin/env python3
"""spec 73 / R3a (r3-a2): realisable page-cache ADMISSION policies.

OS page cache is fixed LRU over region keys (block,expert,projection,piece).
Per read we choose admit in {cached, F_NOCACHE}. F_NOCACHE bytes are physical and
do NOT insert/touch the LRU (matches csim.pagecache_sim nocache_sets semantics).

All numbers measured from evidence/p0/trace.slots.jsonl or DERIVED. No model,
no build, no engine run. Loads the trace ONCE, reuses in memory.

usage: python3 admit.py TRACE --out RESULT.json
"""
import json, sys, bisect, collections, time, statistics as st
import csim, oracle

INF = 10 ** 18
BYTES_PER_MB = 1e6
BUSY_GBPS = 4.25
IDLE_MS = 25.3
TAU = 2.429548495247779       # from csim result.json tau_calibrated
BASE_TOKS = 12.19
C_MAIN = 2.5e9


def keys_of(r):
    (seq, t0, t1, nb, spec, block, ef, ec, proj, piece, pool) = r
    return [(block, ef + x, proj, piece) for x in range(ec)], max(1, nb // ec)


def phys_mb(fast, reads, cyc):
    """Physical bytes PER CYCLE (matches csim.summarize /phys_mb)."""
    phys = 0
    for i, r in enumerate(reads):
        if cyc[i] < 0:
            continue
        if not fast[i]:
            phys += r[3]
    return phys / _NCYC / BYTES_PER_MB


def ledger(p, rate=BUSY_GBPS, idle=IDLE_MS, tau=TAU):
    busy = p / rate
    cyc = busy + idle
    return dict(phys_mb=p, busy_ms=busy, cycle_ms=cyc, tok_s=tau * 1000.0 / cyc)


# ---------------------------------------------------------------------------
# Admission simulator. admit_fn(i,r,hit,cache,ctx) -> bool (True=cached).
# ---------------------------------------------------------------------------
def sim_admit(reads, C, admit_fn, ctx=None):
    cache = collections.OrderedDict()
    used = 0
    fast = [False] * len(reads)
    for i, r in enumerate(reads):
        keys, sz = keys_of(r)
        hit = all(k in cache for k in keys)
        if not admit_fn(i, r, hit, cache, ctx):
            fast[i] = False
            continue
        fast[i] = hit
        for k in keys:
            if k in cache:
                cache.move_to_end(k)
            else:
                cache[k] = sz
                used += sz
        while used > C and cache:
            _, v = cache.popitem(last=False)
            used -= v
    return fast


def admit_all(i, r, hit, cache, ctx):
    return True


# ---------------------------------------------------------------------------
# Oracle admission (perfect future knowledge, LRU replacement fixed).
# Rule: admit iff read is a current hit, OR some region's NEXT USE comes before
# that region would be evicted under a shadow "admit-all" LRU (exact simulated
# eviction index). O1 = shadow reference. O2 = feedback fixed point (tighter).
# ---------------------------------------------------------------------------
def build_nextuse(reads, occ):
    """nu[i] = min next-use read-index over keys of read i, INF if none."""
    nu = [INF] * len(reads)
    for i, r in enumerate(reads):
        keys, _ = keys_of(r)
        best = INF
        for k in keys:
            arr = occ.get(k)
            if arr:
                j = bisect.bisect_right(arr, i) - 1
                if j + 1 < len(arr) and arr[j + 1] < best:
                    best = arr[j + 1]
        nu[i] = best
    return nu


def shadow_evict(reads, C):
    """For each (key, insertion-read-index) record the read index at which an
    admit-all LRU evicts it. Returns dict and per-read min-eviction index."""
    cache = collections.OrderedDict()   # key -> (size, ins_i)
    used = 0
    evict_of = {}
    for i, r in enumerate(reads):
        keys, sz = keys_of(r)
        for k in keys:
            if k in cache:
                cache.move_to_end(k)
            else:
                cache[k] = (sz, i)
                used += sz
        while used > C and cache:
            k, (v, ins) = cache.popitem(last=False)
            used -= v
            evict_of[(k, ins)] = i
    return evict_of


def real_evict(reads, C, decision):
    """Eviction index under a given admission decision list (LRU replacement)."""
    cache = collections.OrderedDict()
    used = 0
    evict_of = {}
    for i, r in enumerate(reads):
        if not decision[i]:
            continue
        keys, sz = keys_of(r)
        for k in keys:
            if k in cache:
                cache.move_to_end(k)
            else:
                cache[k] = (sz, i)
                used += sz
        while used > C and cache:
            k, (v, ins) = cache.popitem(last=False)
            used -= v
            evict_of[(k, ins)] = i
    return evict_of


def decide_from_evict(reads, nu, evict_of, use_real_hit=False, hit_list=None):
    dec = [False] * len(reads)
    for i, r in enumerate(reads):
        keys, _ = keys_of(r)
        if use_real_hit and hit_list is not None and hit_list[i]:
            dec[i] = True
            continue
        useful = False
        for k in keys:
            ev = evict_of.get((k, i), INF)
            if nu[i] < ev:
                useful = True
                break
        dec[i] = useful
    return dec


def sim_with_hits(reads, C, decision):
    """Like sim_admit but also returns the per-read hit flags (for oracle)."""
    cache = collections.OrderedDict(); used = 0
    fast = [False] * len(reads); hits = [False] * len(reads)
    for i, r in enumerate(reads):
        keys, sz = keys_of(r)
        hit = all(k in cache for k in keys)
        hits[i] = hit
        if not decision[i]:
            continue
        fast[i] = hit
        for k in keys:
            if k in cache: cache.move_to_end(k)
            else: cache[k] = sz; used += sz
        while used > C and cache:
            _, v = cache.popitem(last=False); used -= v
    return fast, hits


def oracle_admission(reads, C, nu, occ):
    """Perfect-knowledge admission under fixed OS LRU. Rule: admit a read iff it
    is a current cache hit, or some region's next use precedes the read index at
    which that region would be evicted (shadow 'admit-all', then iterated to a
    feedback fixed point using the eviction under the current decision).
    Keeps the LOWEST-physical decision found across the oscillating iteration
    (an oracle is an upper bound on gain, so the best valid decision is used)."""
    ev_shadow = shadow_evict(reads, C)
    d1 = decide_from_evict(reads, nu, ev_shadow)
    f1 = sim_admit(reads, C, lambda i, r, hit, cache, ctx: d1[i])
    p1 = phys_mb(f1, reads, _CYC)

    best_d, best_p, best_f = d1, p1, f1
    d = [True] * len(reads)          # start from admit-all, protect hits
    for it in range(8):
        _, hits = sim_with_hits(reads, C, d)
        ev = real_evict(reads, C, d)
        d2 = decide_from_evict(reads, nu, ev, use_real_hit=True, hit_list=hits)
        f2, _ = sim_with_hits(reads, C, d2)
        p2 = phys_mb(f2, reads, _CYC)
        if p2 < best_p:
            best_d, best_p, best_f = d2, p2, f2
        if d2 == d:
            break
        d = d2
    return dict(shadow=dict(phys_mb=p1, fast=f1, decision=d1),
                feedback=dict(phys_mb=best_p, fast=best_f, decision=best_d),
                fnocache_share=1 - sum(best_d) / len(best_d))


# ---------------------------------------------------------------------------
# Past-only features (computed online, one streaming pass). ctx holds them.
# ---------------------------------------------------------------------------
def build_features(reads, data, spans):
    """Return ctx dict of per-read past-only features + arena residency."""
    n = len(reads)
    feat = dict(spec=[False] * n, expert=[0] * n, block=[0] * n,
                pool=[0] * n, count=[0] * n, ewma=[0.0] * n,
                gap=[INF] * n, arena=[False] * n, bcount=[0] * n,
                prev_hit=[False] * n, was_hit=[False] * n)
    cnt = collections.defaultdict(int)
    ew = collections.defaultdict(float)
    last = collections.defaultdict(int)
    bcnt = collections.defaultdict(int)
    for i, r in enumerate(reads):
        (seq, t0, t1, nb, spec, block, ef, ec, proj, piece, pool) = r
        key = (block, ef)
        feat['spec'][i] = spec
        feat['expert'][i] = ef
        feat['block'][i] = block
        feat['pool'][i] = pool
        feat['count'][i] = cnt[key]
        feat['ewma'][i] = ew[key]
        feat['gap'][i] = i - last[key] if key in last else INF
        cnt[key] += 1
        ew[key] = 0.7 * ew[key] + 0.3          # decayed access frequency
        last[key] = i
        bcnt[block] += 1
        feat['bcount'][i] = bcnt[block]
    # arena residency at read time (same reconstruction as csim P-excl)
    changes = []
    for c in data["claims"]:
        changes.append((c["sequence"], (c["block"], c["expert"]), 1))
        if c["evicted_expert"] != csim.NO_SLOT:
            changes.append((c["sequence"], (c["evicted_block"], c["evicted_expert"]), -1))
    changes.sort()
    arena_now = set(); ci = 0
    for i in sorted(range(n), key=lambda j: reads[j][0]):
        s = reads[i][0]
        while ci < len(changes) and changes[ci][0] <= s:
            _, k, delta = changes[ci]
            if delta > 0:
                arena_now.add(k)
            else:
                arena_now.discard(k)
            ci += 1
        feat['arena'][i] = ((reads[i][5], reads[i][6]) in arena_now)
    return feat


# ---------------------------------------------------------------------------
# Realisable predictors. Signature: fn(i,r,hit,cache,ctx)->bool. ctx=features.
# ---------------------------------------------------------------------------
def make_predictors(feat):
    F = feat
    preds = {}

    def p_demand(i, r, hit, cache, ctx):
        return not F['spec'][i]
    preds['P1_demand_only'] = p_demand

    def p_arena_hot(i, r, hit, cache, ctx):
        return F['arena'][i]
    preds['P2_arena_resident'] = p_arena_hot

    def p_arena_excl(i, r, hit, cache, ctx):
        return not F['arena'][i]
    preds['P3_not_arena (P-excl)'] = p_arena_excl

    def p_freq(i, r, hit, cache, ctx):
        return F['ewma'][i] >= 0.45
    preds['P4_ewma_freq'] = p_freq

    def p_count2(i, r, hit, cache, ctx):
        return F['count'][i] >= 1
    preds['P5_seen_before'] = p_count2

    def p_reuse(i, r, hit, cache, ctx):
        return F['gap'][i] <= 4000
    preds['P6_reuse_gap'] = p_reuse

    def p_hit_or_freq(i, r, hit, cache, ctx):
        return hit or F['ewma'][i] >= 0.45
    preds['P7_hit_or_freq'] = p_hit_or_freq

    def p_score(i, r, hit, cache, ctx):
        s = (0.0 if F['spec'][i] else 0.5) + 0.6 * F['ewma'][i] \
            + (0.2 if F['arena'][i] else 0.0) \
            + (0.2 if F['gap'][i] <= 4000 else 0.0)
        return s >= 0.75
    preds['P8_score'] = p_score

    def p_hit_or_demand(i, r, hit, cache, ctx):
        return hit or (not F['spec'][i])
    preds['P9_hit_or_demand'] = p_hit_or_demand

    return preds


def cpu_cost(fn, reads, feat, C):
    """Wall time per read for the decision function only (µs/read)."""
    cache_probe = collections.OrderedDict()
    # warm up
    for i in range(min(2000, len(reads))):
        fn(i, reads[i], False, cache_probe, feat)
    t0 = time.perf_counter()
    for i in range(len(reads)):
        fn(i, reads[i], False, cache_probe, feat)
    dt = time.perf_counter() - t0
    return dt / len(reads) * 1e6


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
_CYC = None
_NCYC = None


def main():
    global _CYC, _NCYC
    trace = sys.argv[1]
    outpath = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    t_start = time.time()

    data = csim.load(trace)
    spans, _ = csim.decode_spans(data["rb"])
    reads = data["reads"]
    cyc = csim.assign_cycles(reads, spans, seq_idx=0)
    _CYC = cyc
    ncyc = len(spans)
    _NCYC = ncyc
    print("loaded", len(reads), "reads,", ncyc, "cycles, wall %.1fs" % (time.time() - t_start), flush=True)

    # sanity 1: admit-all LRU must reproduce csim baseline 739.5
    f_all = sim_admit(reads, C_MAIN, admit_all)
    p_all = phys_mb(f_all, reads, cyc)
    print("SANITY admit-all LRU@2.5: phys_mb %.2f (csim 739.53)" % p_all, flush=True)

    # sanity 2: Belady replacement at C=2.5 must reproduce oracle 451.1
    occ = oracle.build_occ(reads)
    f_bel = oracle.belady_fast(reads, C_MAIN, occ)
    p_bel = phys_mb(f_bel, reads, cyc)
    print("SANITY Belady@2.5: phys_mb %.2f (r2d 451.1)" % p_bel, flush=True)

    nu = build_nextuse(reads, occ)
    oracle_res = oracle_admission(reads, C_MAIN, nu, occ)
    p_orc = oracle_res['feedback']['phys_mb']
    p_orc_sh = oracle_res['shadow']['phys_mb']
    print("ORACLE admission phys_mb: shadow %.2f feedback %.2f (Belady %.2f)" %
          (p_orc_sh, p_orc, p_bel), flush=True)

    feat = build_features(reads, data, spans)
    preds = make_predictors(feat)

    results = dict(trace=trace, nreads=len(reads), ncycles=ncyc,
                   C_main_gb=C_MAIN / 1e9,
                   sanity=dict(admit_all_phys=p_all, belady_phys=p_bel),
                   baseline_phys=p_all,
                   oracle=dict(shadow_phys=p_orc_sh, feedback_phys=p_orc,
                               oracle_gain_phys=p_all - p_orc,
                               fnocache_share=oracle_res['fnocache_share']),
                   policies={}, sensitivity={})
    out = results

    def gain_share(p):
        return (p_all - p) / (p_all - p_orc) if p_orc < p_all else float('nan')

    for name, fn in preds.items():
        f = sim_admit(reads, C_MAIN, fn, feat)
        p = phys_mb(f, reads, cyc)
        us = cpu_cost(fn, reads, feat, C_MAIN)
        led = ledger(p)
        out['policies'][name] = dict(phys_mb=p, gain_share=gain_share(p),
                                     cpu_us_per_read=us, tok_s=led['tok_s'],
                                     delta_pct=100 * (p / p_all - 1))
        print("POLICY %-22s phys %7.1f  gain %6.1f%%  us/read %.3f  tok/s %.2f" %
              (name, p, 100 * gain_share(p), us, led['tok_s']), flush=True)

    # sabotage 1: inverted oracle admission (admit exactly where oracle F_NOCACHEs)
    od = oracle_res['feedback']['decision']
    def sab_invert(i, r, hit, cache, ctx):
        return not od[i]
    f_sab = sim_admit(reads, C_MAIN, sab_invert, feat)
    p_sab = phys_mb(f_sab, reads, cyc)
    out['sabotage'] = dict(inverted_oracle=dict(phys_mb=p_sab, tok_s=ledger(p_sab)['tok_s'],
                                                delta_pct=100 * (p_sab / p_all - 1)))
    print("SAB inverted oracle phys %.1f (%.1f%%) tok/s %.2f" %
          (p_sab, 100 * (p_sab / p_all - 1), ledger(p_sab)['tok_s']), flush=True)

    # sabotage 2: admit cold experts only (F_NOCACHE all reuse) — worst realisable
    def sab_cold(i, r, hit, cache, ctx):
        return F['count'][i] == 0
    F = feat
    f_sab2 = sim_admit(reads, C_MAIN, sab_cold, feat)
    p_sab2 = phys_mb(f_sab2, reads, cyc)
    out['sabotage']['cold_only'] = dict(phys_mb=p_sab2, tok_s=ledger(p_sab2)['tok_s'],
                                        delta_pct=100 * (p_sab2 / p_all - 1))
    print("SAB cold-only phys %.1f (%.1f%%) tok/s %.2f" %
          (p_sab2, 100 * (p_sab2 / p_all - 1), ledger(p_sab2)['tok_s']), flush=True)

    # sensitivity: C = 3.5 / 4.78 GB for baseline, oracle, best realisable
    best_name = max(out['policies'], key=lambda k: out['policies'][k]['gain_share'])
    best_fn = preds[best_name]
    for Cgb in (3.5, 4.78):
        C = Cgb * 1e9
        fb = sim_admit(reads, C, admit_all)
        pb = phys_mb(fb, reads, cyc)
        orc2 = oracle_admission(reads, C, nu, occ)
        po = orc2['feedback']['phys_mb']
        fh = sim_admit(reads, C, best_fn, feat)
        ph = phys_mb(fh, reads, cyc)
        out['sensitivity'][str(Cgb)] = dict(baseline_phys=pb, oracle_phys=po,
                                            best_policy=best_name, best_phys=ph,
                                            baseline_tok=ledger(pb)['tok_s'],
                                            best_tok=ledger(ph)['tok_s'],
                                            oracle_tok=ledger(po)['tok_s'])
        print("SENS C=%.2f baseline %.1f oracle %.1f best(%s) %.1f" %
              (Cgb, pb, po, best_name, ph), flush=True)

    out['best_policy'] = best_name
    out['wall_s'] = time.time() - t_start
    if outpath:
        open(outpath, 'w').write(json.dumps(out, indent=1))
    print("DONE wall %.1fs" % out['wall_s'], flush=True)


if __name__ == "__main__":
    main()
