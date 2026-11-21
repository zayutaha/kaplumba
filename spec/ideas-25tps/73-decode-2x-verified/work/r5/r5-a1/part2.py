#!/usr/bin/env python3
"""R5 Part 2: noisy short-range knowledge sweep + sabotage points.

For best small H, replace the true future set with a noisy one:
  keep each true use with probability r (recall), then add false (block,expert)
  uses drawn from that block's empirical popularity until precision = p.
3 seeds per (p,r); report median and spread.  No model, no build.
"""
import json, sys, time, random, heapq, collections, statistics as st
import csim, oracle, r5

TRACE = sys.argv[1] if len(sys.argv) > 1 else '/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl'
H = int(sys.argv[2]) if len(sys.argv) > 2 else 1
SEEDS = [11, 22, 33]
PVALS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
RVALS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
POINTS = {
    'prev-cycle demand':      (0.41, 0.41),
    'lookahead same cycle':   (0.76, 0.31),
    'plan -> next cycle':     (0.25, 0.10),
    'shadow agreement low':   (0.79, 0.79),
    'shadow agreement high':  (0.88, 0.88),
}


# ---- fast horizon arena (heap, at-insert nu; verified vs scan) -------------
def arena_fast(A, H, known=None):
    routes = A['routes']; dsets = A['dsets']; cap = A['cap']
    bp = A['block_pool']; upcoming = A['upcoming']; rc = A['route_cyc']
    res = {p: {} for p in cap}
    dh = {p: [] for p in cap}; lh = {p: [] for p in cap}
    ver = [0]; touch = [0]; hits = misses = 0
    prev_c = [None]
    for ridx, (_, b, route, c) in enumerate(routes):
        if c != prev_c[0]:
            # Refresh every cached region's priority at the cycle boundary:
            # the horizon window slides, so a region that was "dead" in the
            # old cycle may be "live" now.  This is the MIN-harness fix.
            prev_c[0] = c
            for pool in cap:
                dh[pool] = []; lh[pool] = []
                for k, e in res[pool].items():
                    nu = kn(k, ridx, c, known, A, H)
                    e[0] = nu
                    heapq.heappush(dh[pool] if nu is None else lh[pool],
                                   (e[2], e[1], k) if nu is None else (-nu, e[1], k))
        pool = bp.get(b, 0); R = res[pool]
        miss = []
        for k in sorted(dsets.get(route, ())):
            if k in R:
                nu = kn(k, ridx, c, known, A, H)
                touch[0] += 1; ver[0] += 1
                e = R[k]; e[0] = nu; e[1] = ver[0]; e[2] = touch[0]
                heapq.heappush(dh[pool] if nu is None else lh[pool],
                               (touch[0], ver[0], k) if nu is None else (-nu, ver[0], k))
                hits += 1
            else:
                miss.append(k); misses += 1
        for k in miss:
            nu = kn(k, ridx, c, known, A, H)
            if len(R) >= cap[pool]:
                v = None
                while dh[pool]:
                    lt, vv, kk = heapq.heappop(dh[pool]); cur = R.get(kk)
                    if cur is not None and cur[1] == vv and cur[0] is None:
                        v = kk; break
                if v is None:
                    while lh[pool]:
                        nnu, vv, kk = heapq.heappop(lh[pool]); cur = R.get(kk)
                        if cur is not None and cur[1] == vv and cur[0] == -nnu:
                            v = kk; break
                if v is None: v = next(iter(R))
                del R[v]
            touch[0] += 1; ver[0] += 1
            R[k] = [nu, ver[0], touch[0]]
            heapq.heappush(dh[pool] if nu is None else lh[pool],
                           (touch[0], ver[0], k) if nu is None else (-nu, ver[0], k))
    return misses, hits


def kn(k, idx, c, known, A, H):
    import bisect
    if H == 0:
        return None
    if known is not None:
        v = known.get(c, {}).get(k)
        if v is None: return None
        if isinstance(v, list):
            p = bisect.bisect_right(v, idx)
            return v[p] if p < len(v) else None
        return v
    arr = A['upcoming'].get(k)
    if not arr: return None
    p = bisect.bisect_right(arr, idx)
    if p >= len(arr): return None
    j = arr[p]
    if H == 'within': return j if A['route_cyc'][j] == c else None
    if H >= 1000000: return j
    cj = A['route_cyc'][j]
    return j if (cj >= c and cj <= c + H) else None


# ---- noisy known sets -----------------------------------------------------
def build_structs(reads, cyc, A):
    pc_by_cyc = collections.defaultdict(list)
    for i, r in enumerate(reads):
        if cyc[i] >= 0: pc_by_cyc[cyc[i]].append(i)
    ar_by_cyc = collections.defaultdict(list)
    for ridx, (_, b, route, c) in enumerate(A['routes']):
        ar_by_cyc[c].append(ridx)
    # expanded (index, key) uses per cycle, precomputed once
    pc_uses = collections.defaultdict(list)
    for c, idxs in pc_by_cyc.items():
        for i in idxs:
            keys, _ = oracle.region_keys(reads[i])
            for k in keys: pc_uses[c].append((i, k))
    ar_uses = collections.defaultdict(list)
    for c, ridxs in ar_by_cyc.items():
        for ridx in ridxs:
            _, b, route, _ = A['routes'][ridx]
            for k in A['dsets'].get(route, ()):
                ar_uses[c].append((ridx, k))
    # popularity of region keys per block (from reads)
    pop_region = collections.defaultdict(collections.Counter)
    pop_expert = collections.defaultdict(collections.Counter)
    for i, r in enumerate(reads):
        b = r[5]; ec = r[7]
        for x in range(ec):
            pop_region[b][(b, r[6] + x, r[8], r[9])] += 1
            pop_expert[b][r[6] + x] += 1
    for _, b, route, c in A['routes']:
        for (bb, e) in A['dsets'].get(route, ()):
            pop_expert[bb][e] += 1
    return pc_by_cyc, ar_by_cyc, pc_uses, ar_uses, pop_region, pop_expert


def noisy_known(S, c, H, p, r, seed, ncycles):
    pc_by_cyc, ar_by_cyc, pc_uses, ar_uses, pop_region, pop_expert = S
    rng = random.Random(seed + 1000 * c)
    lo, hi = c, min(c + H, ncycles - 1)
    pc_true = []
    ar_true = []
    for cc in range(lo, hi + 1):
        pc_true.extend(pc_uses.get(cc, ()))
        ar_true.extend(ar_uses.get(cc, ()))

    def mkcache(pop):
        out = {}
        for b, cnt in pop.items():
            ks = list(cnt.keys()); ws = list(cnt.values())
            out[b] = (ks, ws, sum(ws))
        return out
    cache_region = mkcache(pop_region)
    cache_expert = mkcache(pop_expert)

    def make(true, pop, is_expert):
        pop_cache = cache_expert if is_expert else cache_region
        blocks = list(pop_cache.keys())
        block_w = [pop_cache[b][2] for b in blocks]
        tp = [(idx, k) for idx, k in true if rng.random() < r]
        fp_n = 0 if p >= 1.0 else int(round(len(tp) * (1.0 - p) / p))
        out = collections.defaultdict(list)
        for idx, k in tp:
            out[k].append(idx)
        idxs = [x[0] for x in true] or [0]
        if fp_n:
            sblocks = rng.choices(blocks, weights=block_w, k=fp_n)
            bc = collections.Counter(sblocks)
            for b, n in bc.items():
                ks, ws, _ = pop_cache[b]
                fkeys = rng.choices(ks, weights=ws, k=n)
                fidx = rng.choices(idxs, k=n)
                for k, ix in zip(fkeys, fidx):
                    out[k].append(ix)
        return {k: sorted(v) for k, v in out.items()}

    return make(pc_true, pop_region, False), make(ar_true, pop_expert, True)


def main():
    t0 = time.time()
    data = csim.load(TRACE)
    spans, _ = csim.decode_spans(data['rb'])
    reads = data['reads']; cyc = csim.assign_cycles(reads, spans, seq_idx=0)
    spec = [r[4] for r in reads]
    occ = r5.build_pc_occ(reads, cyc)
    A = r5.build_arena_occ(data, spans)
    global R, AR
    R, AR = reads, A['routes']
    S = build_structs(reads, cyc, A)
    ncycles = len(spans)
    tmf = 158178
    print('LOAD %.1fs H=%d' % (time.time() - t0, H), flush=True)

    # verify fast arena against scan at a few H
    for hh in (0, 1, 2, 1000000):
        mf, hf = arena_fast(A, hh)
        ms, hs, _ = r5.horizon_arena(A, hh)
        print('ARENA VERIFY H=%s fast %d scan %d %s' % (hh, mf, ms, 'OK' if mf == ms else 'MISMATCH'), flush=True)
        if mf != ms: return

    # baseline (exact) for this H
    fast_exact = r5.horizon_pagecache(reads, r5.C_PC, cyc, occ, H)
    dp, sp = r5.phys_split(fast_exact, reads, cyc, spec)
    mf, hf = arena_fast(A, H)
    ratio = mf / tmf
    exact_joint = dp * ratio + sp
    print('EXACT H=%d pc %.2f joint %.2f tok %.3f ratio %.4f' %
          (H, dp + sp, exact_joint, r5.tok(exact_joint), ratio), flush=True)

    results = {}
    combos = [(p, rv) for p in PVALS for rv in RVALS]
    def run_one(p, rv, seed, want_full=False):
        knpc = {}; knar = {}
        for c in range(-1, ncycles):
            a, b = noisy_known(S, c, H, p, rv, seed, ncycles)
            if a: knpc[c] = a
            if b: knar[c] = b
        fast = r5.horizon_pagecache(reads, r5.C_PC, cyc, occ, H, known=knpc)
        dp, sp = r5.phys_split(fast, reads, cyc, spec)
        mf, hf = arena_fast(A, H, known=knar)
        j = dp * (mf / tmf) + sp
        return dp + sp, j, mf, (dp, sp)

    grid = {}
    for p, rv in combos:
        vals = []
        for seed in SEEDS:
            pc, j, mf, _ = run_one(p, rv, seed)
            vals.append((pc, j, mf))
        grid[(p, rv)] = dict(pc_med=st.median(x[0] for x in vals),
                             j_med=st.median(x[1] for x in vals),
                             j_min=min(x[1] for x in vals), j_max=max(x[1] for x in vals),
                             pc_min=min(x[0] for x in vals), pc_max=max(x[0] for x in vals),
                             tok=st.median(r5.tok(x[1]) for x in vals),
                             n=len(vals))
        if rv in (0.3, 0.5, 0.8, 1.0):
            g = grid[(p, rv)]
            print('GRID p=%.2f r=%.2f joint %7.1f [%7.1f,%7.1f] tok %.2f  (%.0fs)' %
                  (p, rv, g['j_med'], g['j_min'], g['j_max'], g['tok'], time.time() - t0),
                  flush=True)
    results['grid'] = {'%s_%s' % (p, rv): v for (p, rv), v in grid.items()}

    points = {}
    for name, (p, rv) in POINTS.items():
        vals = []
        for seed in SEEDS:
            pc, j, mf, _ = run_one(p, rv, seed)
            vals.append((pc, j))
        points[name] = dict(p=p, r=rv,
                            pc_med=st.median(x[0] for x in vals),
                            j_med=st.median(x[1] for x in vals),
                            j_min=min(x[1] for x in vals), j_max=max(x[1] for x in vals),
                            tok=st.median(r5.tok(x[1]) for x in vals),
                            tokens=[r5.tok(x[1]) for x in vals])
        q = points[name]
        print('POINT %-22s p=%.2f r=%.2f joint %7.1f [%7.1f,%7.1f] tok %.3f' %
              (name, p, rv, q['j_med'], q['j_min'], q['j_max'], q['tok']), flush=True)
    results['points'] = points
    results['H'] = H
    results['exact'] = dict(pc=dp + sp, joint=exact_joint, tok=r5.tok(exact_joint), ratio=ratio)
    results['thresholds_mb'] = {t: r5.mb_for_tok(t) for t in (16, 19, 22)}
    json.dump(results, open('part2_H%d.json' % H, 'w'), indent=1)
    print('SAVED part2_H%d.json elapsed %.1fs' % (H, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
