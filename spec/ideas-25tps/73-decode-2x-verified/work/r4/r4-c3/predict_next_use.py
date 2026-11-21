#!/usr/bin/env python3
"""
spec 73 / R4c - family F3 (SEQUENCE): "perfect guessing" via per-block
expert-set n-gram / Markov next-use prediction, used for MIN-style victim
selection in BOTH tiers (arena 2362 slots per-pool 320 floor; page cache
2.5 GB with msync eviction).  Train on decode cycles 1-183, test on 184-366
(report test only).  Math mode: no model, no build, no engine run.

Reuses UNMODIFIED copies of csim.py, oracle.py, joint_oracle.py (from r3-b).
Physical-byte accounting = joint_oracle.py two-tier formula:
    phys = (page-cache physical DEMAND bytes) * (arena miss ratio)
         + (page-cache physical SPECULATIVE bytes).
P0 ledger: tok/s = 2.4295*1000/(phys_MB/4.25 + 25.3)  (reproduces 739.5 -> 12.19).

Usage:
  python3 predict_next_use.py TRACE --out RESULT.json --n 2
"""
import sys, json, random, collections, heapq, time
import numpy as np
import csim, oracle, joint_oracle

INF = 10 ** 15
BUSY_GBPS = 4.25
IDLE_MS = 25.3
TAU = 2.4295
BASE_PHYS = 739.5284130273224   # c1-a / R2d / R3b sanity
JOINT_PHYS = 361.7              # R3b joint oracle@2.5 (recomputed here too)
C_FLOOR = 2.5e9
MSYNC_US_PER_MB = 30.0          # R3c measured
NTRAIN = 183                    # cycles 1..183 (indices 0..182)
NTEST_START = 183               # cycles 184..366 (indices 183..365)
THETA = 0.15                    # p_soon threshold for "used next cycle"
TOPSUCCESSORS = 8               # per (block,expert) co-activation successors kept


def ledger(phys_mb, add_ms=0.0):
    busy = phys_mb / BUSY_GBPS
    cyc = busy + IDLE_MS + add_ms
    return dict(phys_mb=phys_mb, busy_ms=busy, idle_ms=IDLE_MS,
                extra_ms=add_ms, cycle_ms=cyc, tok_s=TAU * 1000.0 / cyc)


def ranks(a):
    """Spearman average ranks for 1-D numpy array (handles ties)."""
    order = np.argsort(a, kind='mergesort')
    vals = np.asarray(a)[order]
    r = np.empty(len(a), dtype=float)
    i = 0
    while i < len(a):
        j = i
        while j < len(a) and vals[j] == vals[i]:
            j += 1
        r[order[i:j]] = 0.5 * (i + 1 + j)   # average rank 1-based
        i = j
    return r


def spearman(x, y):
    rx, ry = ranks(np.asarray(x)), ranks(np.asarray(y))
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float('nan')
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    t_start = time.time()
    trace = sys.argv[1]
    outpath = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else None
    ngram = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 2

    data = csim.load(trace)
    spans, _ = csim.decode_spans(data['rb'])
    reads = data['reads']
    cyc = csim.assign_cycles(reads, spans)
    ncyc = len(spans)
    dsets = csim.demand_sets(data)
    routes = csim.ordered_decode_routes(data, spans)   # (seq, block, route, cyc)
    blocks = sorted({b for (_, b, _, _) in routes})
    bset = set(blocks)

    # ---- (cycle,block) -> demand expert set ----
    S = collections.defaultdict(set)
    for seq, b, route, c in routes:
        for (bb, e) in dsets.get(route, ()):
            S[(c, b)].add(e)

    # ---- position maps (route order within a cycle = increasing block) ----
    first_route_of_cycle = {}
    for ri, (seq, b, route, c) in enumerate(routes):
        if c not in first_route_of_cycle:
            first_route_of_cycle[c] = ri
    bpos = {}
    for ri, (seq, b, route, c) in enumerate(routes):
        if c == 0:
            bpos[b] = ri - first_route_of_cycle[0]
    first_read_of_cycle = {}
    for i in range(len(reads)):
        c = cyc[i]
        if c >= 0 and c not in first_read_of_cycle:
            first_read_of_cycle[c] = i

    # =====================================================================
    # 1. TRAIN the F3 sequence model on cycles 1..183 (indices 0..182).
    #    Per-block Markov over consecutive demand sets:
    #      co[b][e][f] = # cycles where e in S[b][t] and f in S[b][t+1]
    #      gap_hist[(b,e)][g] = reuse-gap histogram
    # =====================================================================
    co = collections.defaultdict(
        lambda: collections.defaultdict(lambda: collections.defaultdict(int)))
    cnt = collections.defaultdict(int)
    gap_hist = collections.defaultdict(lambda: collections.defaultdict(int))
    used_cycles = collections.defaultdict(list)
    for (c, b), ex in S.items():
        for e in ex:
            used_cycles[(b, e)].append(c)
    for c in range(0, NTRAIN - 1):
        for b in blocks:
            cur, nxt = S.get((c, b), set()), S.get((c + 1, b), set())
            for e in cur:
                cnt[(b, e)] += 1
                for f in nxt:
                    co[b][e][f] += 1
    for (b, e), cs in used_cycles.items():
        ct = [c for c in cs if c < NTRAIN]
        for i in range(len(ct) - 1):
            g = min(17, ct[i + 1] - ct[i])
            gap_hist[(b, e)][g] += 1

    # top-K co-activation successors with weight = P(f follows e)
    topsucc = {}
    for b in blocks:
        for e in range(512):
            dd = co[b].get(e)
            if not dd or cnt[(b, e)] == 0:
                continue
            items = sorted(dd.items(), key=lambda kv: -kv[1])[:TOPSUCCESSORS]
            topsucc[(b, e)] = [(f, w / cnt[(b, e)]) for f, w in items]
    # global mean gap fallback
    allgaps = [g for dd in gap_hist.values() for g, v in dd.items() for _ in range(v)]
    global_mean_gap = sum(allgaps) / max(1, len(allgaps))

    # =====================================================================
    # 2. CAUSAL prediction of next-use cycle for every (cycle,block,expert).
    #    predcycle[(c,b,e)] uses only sets from cycles < c  ->  implementable
    #    online in the engine.  signal = set-n-gram co-activation score.
    # =====================================================================
    COVER = 8   # cycles of set history used as prediction candidates (coverage)
    predcycle = {}
    pred_pgap = {}
    train_pairs = []   # (pred_gap, true_gap) for accuracy on test
    for c in range(1, ncyc + 1):
        for b in blocks:
            sets_prev = [S.get((cc, b), set()) for cc in range(max(0, c - ngram), c)]
            sets_cov = [S.get((cc, b), set()) for cc in range(max(0, c - COVER), c)]
            cand = set()
            for ss in sets_cov:
                cand |= ss
            for e in cand:
                # set-n-gram co-activation signal averaged over last n tokens
                sig = 0.0
                for ss in sets_prev:
                    if not ss:
                        continue
                    s = 0.0
                    for f in ss:
                        for ff, w in topsucc.get((b, f), ()):
                            if ff == e:
                                s += w
                    sig += min(1.0, s)
                sig /= max(1, ngram)
                recent = 1.0 if e in sets_prev[-1] else 0.0
                gh = gap_hist.get((b, e), {})
                g1 = gh.get(1, 0)
                gsum = sum(gh.values())
                # calibrated expected next-use gap (p1 of reuse-next + tail mean)
                p1 = (g1 + 0.5) / (gsum + 1.0) if gsum else 0.35
                g2 = [(g, v) for g, v in gh.items() if g >= 2]
                g2sum = sum(v for _, v in g2)
                g_other = (sum(g * v for g, v in g2) / g2sum) if g2sum else global_mean_gap
                p1_eff = min(1.0, p1 + 0.35 * sig + 0.15 * recent * p1)
                expected = p1_eff * 1.0 + (1.0 - p1_eff) * g_other
                pgap = max(1, min(64, int(round(expected))))
                predcycle[(c, b, e)] = c + pgap
                pred_pgap[(c, b, e)] = pgap

    # accuracy: predicted vs TRUE next-use gap, on test cycles only
    for c in range(NTEST_START, ncyc):
        for b in blocks:
            for e in S.get((c, b), ()):
                fut = [cc for cc in used_cycles[(b, e)] if cc > c]
                if not fut:
                    continue
                true_gap = fut[0] - c
                pgap = pred_pgap.get((c, b, e))
                if pgap is not None:
                    train_pairs.append((pgap, true_gap))
    pg = np.asarray([p for p, _ in train_pairs], dtype=float)
    tg = np.asarray([t for _, t in train_pairs], dtype=float)
    acc = dict(n=len(train_pairs),
               spearman=spearman(pg, tg) if len(pg) > 2 else None,
               pearson=float(np.corrcoef(pg, tg)[0, 1]) if len(pg) > 2 and np.std(pg) > 0 and np.std(tg) > 0 else None,
               mae_gap=float(np.mean(np.abs(pg - tg))) if len(pg) else None,
               mean_pred_gap=float(np.mean(pg)) if len(pg) else None,
               mean_true_gap=float(np.mean(tg)) if len(pg) else None)

    # =====================================================================
    # 3. Physical byte split helpers (report full AND test-only).
    # =====================================================================
    def split(fast, only_test):
        dp = sp = 0.0
        # build per-cycle byte sums once for speed
        dp_c = collections.defaultdict(float)
        sp_c = collections.defaultdict(float)
        for i in range(len(reads)):
            c = cyc[i]
            if c < 0 or fast[i]:
                continue
            if reads[i][4]:
                sp_c[c] += reads[i][3]
            else:
                dp_c[c] += reads[i][3]
        cs = range(NTEST_START, ncyc) if only_test else range(ncyc)
        for c in cs:
            dp += dp_c[c]; sp += sp_c[c]
        return dp / max(1, len(cs)) / 1e6, sp / max(1, len(cs)) / 1e6

    # sanity baselines (full trace): LRU@2.5 -> 739.5 ; Belady joint -> 361.7
    fast_lru = csim.pagecache_sim(reads, C_FLOOR)
    dp_lru_f, sp_lru_f = split(fast_lru, False)
    # arena ratios
    _, _, mtr, _ = csim.arena_replay(data, spans, policy='trace')
    mb_bel, hb = joint_oracle.arena_replay_policy(data, spans, policy='belady')
    ratio_bel = mb_bel / mtr
    occ = oracle.build_occ(reads)

    def joint_from(fast, ratio, only_test):
        dp, sp = split(fast, only_test)
        return dp, sp, dp * ratio + sp

    # Belady page cache (for joint-oracle sanity, full + test)
    fast_bel = oracle.belady_fast(reads, C_FLOOR, occ)
    dpb_f, spb_f, joint_bel_f = joint_from(fast_bel, ratio_bel, False)
    dpb_t, spb_t, joint_bel_t = joint_from(fast_bel, ratio_bel, True)

    # =====================================================================
    # 4. PREDICTIVE ARENA replay (MIN on predicted next-use ROUTE index).
    # =====================================================================
    def arena_predictive(predfun, only_test):
        """predfun(key, current_route_index, current_cycle) -> predicted next
        route index.  MIN victim = argmax of that value over pool candidates."""
        block_pool = {}
        for pool, (slots, ab, blocks_p) in data['pools'].items():
            for b in blocks_p:
                block_pool[b] = pool
        cap = {p: data['pools'][p][0] for p in data['pools']}
        resident = {p: collections.OrderedDict() for p in cap}
        touch = [0]
        misses_test = 0
        misses_c = collections.Counter()
        for ridx, (seq, b, route, c) in enumerate(routes):
            pool = block_pool.get(b, 0)
            res = resident[pool]
            miss_keys = []
            for key in sorted(dsets.get(route, ())):
                if key in res:
                    touch[0] += 1; res[key] = touch[0]; res.move_to_end(key)
                else:
                    miss_keys.append(key)
            ctest = c >= NTEST_START
            if ctest:
                misses_test += len(miss_keys)
                misses_c[c] += len(miss_keys)
            for key in miss_keys:
                if len(res) >= cap[pool]:
                    cand = list(res.keys())
                    victim = max(cand, key=lambda k: predfun(k, ridx, c))
                    del res[victim]
                touch[0] += 1; res[key] = touch[0]
        return misses_test, misses_c

    # ---- HARNESS VALIDATION: perfect (oracle, exact next ROUTE index)
    #      predictions must reproduce the Belady arena miss ratio 0.5970. ----
    upcoming = collections.defaultdict(list)
    for idx, (seq, b, route, c) in enumerate(routes):
        for key in dsets.get(route, ()):
            upcoming[key].append(idx)

    def exact_predfun(k, ridx, c):
        for idx in upcoming.get(k, ()):
            if idx > ridx:
                return idx
        return INF

    m_perf, mc_perf = arena_predictive(exact_predfun, True)
    mpr_trace, _, _, _ = csim.arena_replay(data, spans, policy='trace')
    mtr_test = sum(mpr_trace[rr[2]] for rr in routes if rr[3] >= NTEST_START)
    ratio_perf_arena = m_perf / mtr_test
    print("HARNESS-CHECK arena PERFECT(next-route) misses %d / trace %d = %.4f (Belady %.4f)" %
          (m_perf, mtr_test, ratio_perf_arena, ratio_bel))

    # true next CYCLE (for page-cache cycle-granularity validation)
    true_next_cycle = {}
    for (b, e), cs in used_cycles.items():
        cs_s = sorted(cs)
        for i, c in enumerate(cs_s):
            if i + 1 < len(cs_s):
                true_next_cycle[(c, b, e)] = cs_s[i + 1]

    # F3 arena prediction: predicted cycle -> first route of that cycle + block pos
    def f3_predfun(k, ridx, c):
        bb, ee = k
        pc = predcycle.get((c, bb, ee), c + 64)
        fr = first_route_of_cycle.get(min(pc, ncyc - 1), len(routes))
        return fr + bpos.get(bb, 0)

    m_pred, mc_pred = arena_predictive(f3_predfun, True)
    ratio_pred_arena = m_pred / mtr_test

    # =====================================================================
    # 5. PREDICTIVE PAGE CACHE (MIN on predicted next-use READ index),
    #    at C=2.5 GB.  Rebuild a heap at each cycle boundary.
    # =====================================================================
    def predval(k, c, pc):
        bb, ee = k[0], k[1]
        pcyc = pc.get((c, bb, ee))
        if pcyc is None or pcyc >= ncyc:
            return INF
        fr = first_read_of_cycle.get(pcyc)
        return fr if fr is not None else INF

    def page_predictive(pc, C=C_FLOOR):
        cache = collections.OrderedDict()
        used = 0.0
        fast = [False] * len(reads)
        heap = []
        ver = [0]
        prev_c = -2
        evicted_bytes = 0.0
        evict_c = collections.Counter()
        for i in range(len(reads)):
            r = reads[i]
            c = cyc[i]
            if c != prev_c:
                heap = []
                for k in cache:
                    ver[0] += 1
                    heap.append((-predval(k, max(c, 0), pc), ver[0], k))
                prev_c = c
            keys, sz = oracle.region_keys(r)
            fast[i] = all(k in cache for k in keys)
            for k in keys:
                if k in cache:
                    cache.move_to_end(k)
                else:
                    cache[k] = sz; used += sz
                    ver[0] += 1
                    heapq.heappush(heap, (-predval(k, max(c, 0), pc), ver[0], k))
            while used > C and cache:
                negpv, vv, kk = heapq.heappop(heap)
                if kk not in cache:
                    continue
                if -negpv != predval(kk, max(c, 0), pc):
                    continue
                used -= cache[kk]
                evicted_bytes += cache[kk]
                if c >= 0:
                    evict_c[c] += cache[kk]
                del cache[kk]
        return fast, evicted_bytes, evict_c

    # ---- HARNESS VALIDATION: perfect (oracle) next-use CYCLE predictions
    #      must approach the Belady joint 361.7 (cycle-granularity MIN). ----
    fast_perf_pc, _, _ = page_predictive(true_next_cycle)
    dp_perfpc, sp_perfpc, joint_perfpc = joint_from(fast_perf_pc, ratio_bel, False)
    print("HARNESS-CHECK page perfect-pred joint %.1f vs Belady %.1f (cycle-granularity MIN)" %
          (joint_perfpc, joint_bel_f))

    t_pc = time.time()
    fast_pred, ev_bytes, ev_c = page_predictive(predcycle)
    t_pc = time.time() - t_pc
    dp_p, sp_p, joint_pred_f = joint_from(fast_pred, ratio_pred_arena, False)
    dp_pt, sp_pt, joint_pred_t = joint_from(fast_pred, ratio_pred_arena, True)

    # msync cost on test cycles (30 us/MB of evicted bytes, host thread)
    ev_test = sum(ev_c[c] for c in range(NTEST_START, ncyc)) / 1e6 / max(1, ncyc - NTEST_START)
    msync_ms = ev_test * MSYNC_US_PER_MB / 1000.0

    # =====================================================================
    # 6. SABOTAGE: shuffled predictions (destroy prediction<->expert mapping)
    # =====================================================================
    rng = random.Random(20261121)
    keys_all = list(predcycle.keys())
    vals = [predcycle[k] for k in keys_all]
    rng.shuffle(vals)
    predcycle_shuf = dict(zip(keys_all, vals))

    def f3_predfun_shuf(k, ridx, c):
        bb, ee = k
        pc = predcycle_shuf.get((c, bb, ee), c + 64)
        fr = first_route_of_cycle.get(min(pc, ncyc - 1), len(routes))
        return fr + bpos.get(bb, 0)

    m_shuf, mc_shuf = arena_predictive(f3_predfun_shuf, True)
    ratio_shuf = m_shuf / mtr_test
    fast_shuf, _, ev_c_shuf = page_predictive(predcycle_shuf)
    dp_sh, sp_sh, joint_shuf_t = joint_from(fast_shuf, ratio_shuf, True)
    ev_shuf = sum(ev_c_shuf[c] for c in range(NTEST_START, ncyc)) / 1e6 / max(1, ncyc - NTEST_START)
    msync_shuf = ev_shuf * MSYNC_US_PER_MB / 1000.0

    # =====================================================================
    # 7. REPORT (test-only headline; full-trace sanity)
    # =====================================================================
    def share(phys):
        return 100.0 * (BASE_PHYS - phys) / (BASE_PHYS - JOINT_PHYS)

    out = dict(
        trace=trace, ncycles=ncyc, nreads=len(reads), ngram=ngram,
        theta=THETA, topsuccessors=TOPSUCCESSORS,
        sanity=dict(
            lru_full_phys=dp_lru_f + sp_lru_f, base_target=BASE_PHYS,
            pass_lru=abs(dp_lru_f + sp_lru_f - BASE_PHYS) < 1.0,
            joint_belady_full_phys=joint_bel_f, joint_target=JOINT_PHYS,
            belady_bel_misses=mb_bel, trace_misses=mtr, arena_ratio_bel=ratio_bel),
        accuracy=acc,
        predictor=dict(
            co_entries=sum(len(v) for v in co.values()),
            topsucc_entries=len(topsucc),
            predcycle_entries=len(predcycle),
            ram_MB_est=len(topsucc) * 9 * 8 / 1e6 + len(predcycle) * 12 / 1e6,
            page_sim_seconds=t_pc,
            cpu_note="Python measured; C++ estimate via ~75x factor (GUESS, as r3-a1)"),
        test=dict(
            joint_oracle_phys=joint_bel_t, joint_oracle_tok=ledger(joint_bel_t)['tok_s'],
            f3_arena_misses=m_pred, mtr_test=mtr_test, arena_ratio_pred=ratio_pred_arena,
            f3_dem_phys=dp_pt, f3_spec_phys=sp_pt, f3_joint_phys=joint_pred_t,
            f3_tok=ledger(joint_pred_t)['tok_s'],
            f3_gain_share_pct=share(joint_pred_t),
            f3_evicted_MB_per_cycle=ev_test, msync_extra_ms=msync_ms,
            f3_net_tok=ledger(joint_pred_t, msync_ms)['tok_s'],
        ),
        full=dict(lru_phys=dp_lru_f + sp_lru_f, belady_phys=joint_bel_f,
                  f3_phys=joint_pred_f, f3_tok=ledger(joint_pred_f)['tok_s'],
                  f3_gain_share_pct=share(joint_pred_f)),
        sabotage=dict(
            arena_misses=m_shuf, arena_ratio=ratio_shuf,
            dem_phys=dp_sh, spec_phys=sp_sh, joint_phys=joint_shuf_t,
            tok=ledger(joint_shuf_t)['tok_s'], net_tok=ledger(joint_shuf_t, msync_shuf)['tok_s'],
            gain_share_pct=share(joint_shuf_t), msync_extra_ms=msync_shuf,
            note="shuffled predictions must be WORSE than real F3 (higher phys MB; lower net tok/s)"),
        ledger=dict(baseline=ledger(BASE_PHYS), joint=ledger(JOINT_PHYS),
                    f3=ledger(joint_pred_t), f3_net=ledger(joint_pred_t, msync_ms),
                    sabotage=ledger(joint_shuf_t), sabotage_net=ledger(joint_shuf_t, msync_shuf)),
    )
    if outpath:
        open(outpath, 'w').write(json.dumps(out, indent=1))

    print("ncyc %d nreads %d ngram %d theta %.2f topsucc %d" % (ncyc, len(reads), ngram, THETA, TOPSUCCESSORS))
    print("SANITY LRU full phys %.1f (target %.1f pass %s) | Belady joint full %.1f (target %.1f)" % (
        dp_lru_f + sp_lru_f, BASE_PHYS, out['sanity']['pass_lru'], joint_bel_f, JOINT_PHYS))
    print("arena: trace misses %d  belady misses %d  ratio %.4f" % (mtr, mb_bel, ratio_bel))
    print("ACC test pairs %d  spearman %.4f pearson %.4f MAE_gap %.2f  pred_gap %.2f true_gap %.2f" % (
        acc['n'], acc['spearman'] or float('nan'), acc['pearson'] or float('nan'),
        acc['mae_gap'] or float('nan'), acc['mean_pred_gap'] or float('nan'),
        acc['mean_true_gap'] or float('nan')))
    print("TEST joint-oracle phys %.1f -> %.2f tok/s" % (joint_bel_t, ledger(joint_bel_t)['tok_s']))
    print("TEST F3: arena m %d/%d ratio %.4f  dem %.1f spec %.1f -> phys %.1f -> %.2f tok/s  share %.1f%%" % (
        m_pred, mtr_test, ratio_pred_arena, dp_pt, sp_pt, joint_pred_t,
        ledger(joint_pred_t)['tok_s'], share(joint_pred_t)))
    print("TEST F3 msync evict %.1f MB/cyc -> +%.2f ms -> NET %.2f tok/s" % (
        ev_test, msync_ms, ledger(joint_pred_t, msync_ms)['tok_s']))
    print("TEST FULL-TRACE F3 phys %.1f -> %.2f tok/s share %.1f%%" % (
        joint_pred_f, ledger(joint_pred_f)['tok_s'], share(joint_pred_f)))
    print("SAB shuffle: arena m %d ratio %.4f phys %.1f -> %.2f tok/s (net %.2f w/ +%.2f ms) share %.1f%%" % (
        m_shuf, ratio_shuf, joint_shuf_t, ledger(joint_shuf_t)['tok_s'],
        ledger(joint_shuf_t, msync_shuf)['tok_s'], msync_shuf, share(joint_shuf_t)))
    print("RAM est %.2f MB  page_sim %.1fs  total %.1fs" % (
        out['predictor']['ram_MB_est'], t_pc, time.time() - t_start))


if __name__ == '__main__':
    main()
