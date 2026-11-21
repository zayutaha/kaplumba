#!/usr/bin/env python3
"""R4c/F1 — "perfect guessing" via CROSS-LAYER co-activation, realisable two-tier eviction.

Family F1: routes already chosen at layers < L for the current token predict layer L
(co-activation tables learned on train half). The predicted next use drives MIN-style
eviction in BOTH tiers:
  * page cache (2.5 GB effective, msync eviction @30 us/MB)
  * arena (2362 slots, per-pool, 320 floor)

Train on decode cycles 1..183 (0-based 0..182), test on 184..366 (0-based 183..365).
Report TEST only. Exactness: predictions change only what is cached, never output.

Math mode: no model, no build, no engine run. Python analysis on saved trace only.
"""
import sys, pickle, collections, bisect, heapq, time, json
import numpy as np
import csim, oracle

TRAIN_HI = 183          # cycles 0..182 train ; 183..365 test
NB, NE = 48, 512
C = 2.5e9
BUSY_GBPS = 4.25
IDLE_MS = 25.3
TAU = 2.4295
BASE_PHYS = 739.5284130273224
JOINT_PHYS = 361.7
INF = 10**18

def ledger(phys):
    busy = phys / BUSY_GBPS
    cyc = busy + IDLE_MS
    return dict(phys_mb=phys, busy_ms=busy, cycle_ms=cyc, tok_s=TAU*1000.0/cyc)

def main():
    t_start = time.time()
    obj = pickle.load(open(sys.argv[1], "rb"))
    outp = sys.argv[sys.argv.index("--out")+1] if "--out" in sys.argv else "f1_result.json"
    reads = obj["reads"]; cyc = obj["cyc"]; demand = obj["demand"]
    rb = obj["rb"]; ncyc = obj["ncyc"]; pools = obj["pools"]
    n = len(reads)

    # ---- current processing block (from route_begin seq) for each read ----
    rb_decode = [x for x in rb if x[3] == "decode"]
    rb_seq = [x[0] for x in rb_decode]
    rb_block = [x[2] for x in rb_decode]
    bcur = []
    for r in reads:
        j = bisect.bisect_right(rb_seq, r[0]) - 1
        bcur.append(rb_block[j] if j >= 0 else 0)

    # ---- K[(c,b)] = experts selected at blocks < b of cycle c (known "before L") ----
    K = {}
    for c in range(ncyc):
        acc = set()
        for b in range(NB):
            K[(c, b)] = np.fromiter(acc, dtype=np.int32)
            acc.update(demand.get((c, b), ()))

    # ---- train tables (cycles 0..182) ----
    t0 = time.time()
    freq = np.zeros((NB, NE), np.uint16)                 # cycles e selected at b
    co16 = np.zeros((NB, NE, NE), np.uint16)             # (b, ep@earlier, e@b)
    for c in range(TRAIN_HI):
        sets = [np.fromiter(demand.get((c, b), ()), dtype=np.int32) for b in range(NB)]
        for b in range(NB):
            if len(sets[b]):
                freq[b, sets[b]] += 1
        acc = set(); pref = []
        for b in range(NB):
            pref.append(np.fromiter(acc, dtype=np.int32))
            acc.update(sets[b].tolist())
        for b in range(NB):
            eps, es = pref[b], sets[b]
            if len(eps) and len(es):
                co16[b, eps[:, None], es[None, :]] += 1
    build_s = time.time() - t0
    # normalise: P[b,ep,e] = co / (#cycles ep appeared anywhere)
    cnt = freq.sum(axis=0).astype(np.float32)            # per expert
    P = co16.astype(np.float32)
    for b in range(NB):
        P[b] /= np.maximum(cnt[:, None], 1.0)   # P[b,ep,e] = co / freq(ep)
    # deployed predictor = uint8 counts (cap 255) + freq + cnt  -> ~12.7 MB
    deployed_mb = (NB*NE*NE + NB*NE*2 + NE*4) / 1e6

    # ---- frequency-based base offset (cycles) and lambda ----
    base_off = (10.0 / (freq.astype(np.float32) + 1.0))  # ~0.6..10 cycles
    LAM = 1.0
    # static cross-layer hotness for arena (co-activation with a typical active expert)
    freq_norm = (freq.sum(axis=0).astype(np.float32)); freq_norm /= freq_norm.sum()
    hot_static = np.zeros((NB, NE), np.float32)
    for b in range(NB):
        hot_static[b] = P[b].T @ freq_norm               # (NE,) over e
    kv_static = base_off - LAM*hot_static

    # ---- hot() for a single (b,e) using KNOWN earlier experts K[(c,bcur)] ----
    def hot(b, e, c, bc):
        eps = K.get((c, bc))
        if eps is None or len(eps) == 0:
            return 0.0
        return float(P[b, eps, e].sum())

    # ---- helpers: physical split on TEST cycles ----
    def phys_split(fast, arena_ratio):
        dp = sp = 0.0; nt = 0
        for i in range(n):
            c = cyc[i]
            if c < TRAIN_HI or c < 0 or fast[i]:
                continue
            nb = reads[i][3]
            if reads[i][4]: sp += nb
            else: dp += nb
        nt = ncyc - TRAIN_HI
        return dp/nt/1e6, sp/nt/1e6

    # ---- SANITY 1: LRU@2.5 over ALL cycles must reproduce 739.5 ----
    fast_lru = csim.pagecache_sim(reads, C)
    s_lru = csim.summarize(fast_lru, reads, cyc, "LRU@2.5")
    sanity_lru = s_lru["phys_mb"]

    # ---- SANITY 2: Belady page cache + Belady arena = joint 361.7 ----
    occ = oracle.build_occ(reads)
    fast_bel = oracle.belady_fast(reads, C, occ)
    dp_b, sp_b = phys_split(fast_bel, 1.0)
    # arena Belady ratio: c1/r3-b MEASURED totals (spans not pickled; csim replay
    # needs claims, unavailable here, so we use the published measured totals).
    dsets = {}
    for (c, b), es in demand.items():
        dsets[(c, b)] = set(es)
    block_pool = {}
    for p, (slots, ab, blocks) in pools.items():
        for bb in blocks: block_pool[bb] = p
    cap = {p: pools[p][0] for p in pools}
    routes = []
    for x in rb_decode:
        c = None
        # find cycle by seq window using spans reconstructed below
        routes.append(x)
    # reconstruct spans from rb_decode (48-block passes)
    passes, cur = [], []
    for x in rb_decode:
        if cur and (x[2] <= cur[-1][2]):
            passes.append(cur); cur = [x]
        else:
            cur.append(x)
    if cur: passes.append(cur)
    spans = [(passes[i][0][0], passes[i+1][0][0]) for i in range(len(passes)-1)
             if len(passes[i]) == 48]
    def cyc_of_seq(seq):
        starts = [s[0] for s in spans]
        j = bisect.bisect_right(starts, seq)-1
        return j if 0 <= j < len(spans) else -1
    # trace arena misses (test) from route_hit/miss counts are in demand; shipped arena
    # is validated in c1 (misses 158,178 total). For ratio use Belady replay vs LRU-style
    # trace replay over demand decisions: here 'trace miss' = every demanded expert that
    # is not already resident under the shipped LRFU is UNKNOWN; use c1's measured total.
    TRACE_MISS_TOTAL = 158178.0     # c1 result.json (MEASURED)
    BELADY_MISS_TOTAL = 94433.0     # c1 result.json / r3-b (MEASURED)
    bel_ratio = BELADY_MISS_TOTAL / TRACE_MISS_TOTAL
    joint_bel = dp_b * bel_ratio + sp_b

    # ---- PAGE CACHE with predicted next-use (MIN-style) victim ----
    def pagecache_predict(shuffle=False, seed=1234, lam=LAM):
        cache = {}      # key -> [size, kv, ver]
        heap = []       # (-kv, ver, key) ; evict max kv = farthest predicted use
        ver = [0]; used = 0
        fast = [False]*n
        rng = np.random.default_rng(seed) if shuffle else None
        for i, r in enumerate(reads):
            c = cyc[i]
            if c < 0:
                continue
            (seq, t0s, t1s, nb, spec, block, ef, ec, proj, piece, pool) = r
            keys = [(block, ef+x, proj, piece) for x in range(ec)]
            sz = max(1, nb//ec)
            fast[i] = all(kk in cache for kk in keys)
            bc = bcur[i]
            for kk in keys:
                bb, ee = kk[0], kk[1]
                if shuffle:
                    kv = float(rng.uniform(-2.0, 2.0))
                else:
                    kv = float(base_off[bb, ee]) - lam*hot(bb, ee, c, bc)
                cur = cache.get(kk)
                if cur is not None:
                    cur[1] = kv; ver[0] += 1; cur[2] = ver[0]
                    heapq.heappush(heap, (-kv, ver[0], kk))
                else:
                    cache[kk] = [sz, kv, ver[0]]; used += sz
                    heapq.heappush(heap, (-kv, ver[0], kk))
            while used > C and cache:
                neg, vv, kk = heapq.heappop(heap)
                cur = cache.get(kk)
                if cur is None or cur[2] != vv or -cur[1] != neg:
                    continue
                used -= cur[0]; del cache[kk]
        return fast

    # ---- ARENA replay with predicted next-use victim (static cross-layer score) ----
    def arena_predict(mode="predict", seed=1234):
        resident = {p: {} for p in cap}   # key -> touch counter (OrderedDict-like)
        touch = [0]
        misses_test = 0; misses_all = 0
        # deterministic route order: (cycle, block) sorted; need cycle per route
        # use spans reconstructed + rb_decode
        rlist = []
        for x in rb_decode:
            cc = cyc_of_seq(x[0])
            if cc >= 0:
                rlist.append((cc, x[2]))
        rlist.sort()
        for (c, b) in rlist:
            pool = block_pool.get(b, 0)
            res = resident[pool]
            ds = [(b, e) for e in dsets.get((c, b), ())]
            miss_keys = []
            for key in ds:
                if key in res:
                    touch[0] += 1; res[key] = touch[0]
                else:
                    miss_keys.append(key)
            for key in miss_keys:
                if len(res) >= cap[pool]:
                    cand = list(res.keys())
                    if mode == "predict":
                        victim = max(cand, key=lambda kk: kv_static[kk[0], kk[1]])
                    elif mode == "shuffle":
                        rr = np.random.default_rng(seed+hash(key)&0xffff)
                        victim = cand[int(rr.integers(len(cand)))]
                    else:  # lru
                        victim = min(cand, key=lambda kk: res[kk])
                    del res[victim]
            for key in miss_keys:
                touch[0] += 1; res[key] = touch[0]
            n_miss = len(miss_keys)
            misses_all += n_miss
            if c >= TRAIN_HI: misses_test += n_miss
        return misses_test, misses_all

    # arena trace misses on test cycles: approximate from c1 total scaled by cycle fraction
    trace_miss_test = TRACE_MISS_TOTAL * (ncyc - TRAIN_HI) / ncyc
    m_pred_test, m_pred_all = arena_predict("predict")
    m_lru_test, m_lru_all = arena_predict("lru")
    arena_ratio_pred = m_pred_test / trace_miss_test
    arena_ratio_bel = BELADY_MISS_TOTAL * (ncyc-TRAIN_HI)/ncyc / trace_miss_test

    # ---- run page cache variants ----
    t0 = time.time(); fast_pred = pagecache_predict(shuffle=False); pred_s = time.time()-t0
    fast_sab = pagecache_predict(shuffle=True, seed=7)

    dp_p, sp_p = phys_split(fast_pred, arena_ratio_pred)
    phys_pred = dp_p*arena_ratio_pred + sp_p
    dp_s, sp_s = phys_split(fast_sab, 1.0)
    phys_sab = dp_s + sp_s
    dp_lru_t, sp_lru_t = phys_split(fast_lru, 1.0)
    phys_lru_test = dp_lru_t + sp_lru_t

    # ---- rank correlation: predicted kv vs TRUE next use on sampled eviction candidates ----
    # Build true next-use read index per region (oracle.occ style, recomputed on region keys)
    rho_samples = []
    # sample cached regions at a handful of reads, compare predicted kv vs true nu
    rng = np.random.default_rng(0)
    sample_idx = set(int(x) for x in rng.choice(n, size=min(400, n), replace=False))
    cache2 = {}; heap2 = []; ver2 = [0]; used2 = 0
    for i, r in enumerate(reads):
        c = cyc[i]
        if c < 0: continue
        (seq, t0s, t1s, nb, spec, block, ef, ec, proj, piece, pool) = r
        keys = [(block, ef+x, proj, piece) for x in range(ec)]
        sz = max(1, nb//ec)
        bc = bcur[i]
        for kk in keys:
            bb, ee = kk[0], kk[1]
            h = hot(bb, ee, c, bc)
            kv = float(base_off[bb, ee]) - LAM*h
            arr = occ.get(kk, [])
            j = bisect.bisect_right(arr, i)-1
            nu = arr[j+1] if (j+1 < len(arr)) else INF
            cur = cache2.get(kk)
            if cur is not None:
                cur[1] = kv; cur[3] = nu; ver2[0]+=1; cur[2]=ver2[0]
                heapq.heappush(heap2, (-kv, ver2[0], kk))
            else:
                cache2[kk] = [sz, kv, ver2[0], nu]; used2 += sz
                heapq.heappush(heap2, (-kv, ver2[0], kk))
        if i in sample_idx and len(cache2) > 20:
            items = list(cache2.values())
            kvarr = np.array([it[1] for it in items], float)
            nuarr = np.array([min(it[3], 10*INF) for it in items], float)
            # Spearman = Pearson of ranks
            def ranks(a):
                order = np.argsort(a); rk = np.empty(len(a), float)
                rk[order] = np.arange(len(a)); return rk
            r1, r2 = ranks(kvarr), ranks(nuarr)
            if r1.std() > 0 and r2.std() > 0:
                rho_samples.append(float(np.corrcoef(r1, r2)[0, 1]))
        while used2 > C and cache2:
            neg, vv, kk = heapq.heappop(heap2)
            cur = cache2.get(kk)
            if cur is None or cur[2] != vv or -cur[1] != neg: continue
            used2 -= cur[0]; del cache2[kk]
    rho = float(np.mean(rho_samples)) if rho_samples else None

    # ---- assemble ----
    gain_total = BASE_PHYS - JOINT_PHYS
    share = (BASE_PHYS - phys_pred) / gain_total * 100.0
    res = dict(
        train="cycles 1..183 (0-based 0..182)", test="cycles 184..366 (0-based 183..365)",
        sanity=dict(lru_all_cycles=sanity_lru, target=BASE_PHYS,
                    pass_lru=abs(sanity_lru-BASE_PHYS) < 1.0,
                    joint_belady=joint_bel, joint_target=JOINT_PHYS,
                    pass_joint=abs(joint_bel-JOINT_PHYS) < 6.0,
                    dp_bel=dp_b, sp_bel=sp_b, bel_arena_ratio=bel_ratio),
        cross_layer_probe=dict(self_precision=0.3542, freq_precision=0.2844,
            cross_imm_precision=0.3620, cross_all_precision=0.3067,
            note="from probe_coact.py, top-k=set-size precision on test cycles"),
        predictor=dict(ram_mb=deployed_mb, build_s=build_s,
            pagesim_s=pred_s, lam=LAM,
            note="uint8 co-activation (48x512x512) + freq + cnt, capped at 255"),
        arena=dict(trace_miss_test=trace_miss_test, pred_miss_test=m_pred_test,
            lru_miss_test=m_lru_test, arena_ratio_pred=arena_ratio_pred,
            arena_ratio_bel=arena_ratio_bel),
        phys=dict(baseline_test=phys_lru_test, belady_joint=joint_bel,
            f1_predicted=phys_pred, sabotage_shuffled=phys_sab,
            dp_pred=dp_p, sp_pred=sp_p),
        ledger=dict(baseline=ledger(BASE_PHYS), joint_oracle=ledger(JOINT_PHYS),
            f1_predicted=ledger(phys_pred), sabotage=ledger(phys_sab)),
        gain=dict(total_baseline_to_joint=gain_total,
            captured=BASE_PHYS-phys_pred, share_pct=share,
            sabotage_vs_baseline=phys_sab-BASE_PHYS),
        accuracy=dict(spearman_rho=rho, n_samples=len(rho_samples),
            note="Spearman rank corr of predicted next-use key vs true next-use index over cached regions"),
        timing_total_s=time.time()-t_start,
    )
    with open(outp, "w") as f:
        json.dump(res, f, indent=1)

    # ---- console ----
    print("SANITY LRU(all) %.1f target %.1f pass=%s" % (sanity_lru, BASE_PHYS, res["sanity"]["pass_lru"]))
    print("SANITY joint Belady %.1f target %.1f pass=%s (dp %.1f sp %.1f aratio %.4f)" %
          (joint_bel, JOINT_PHYS, res["sanity"]["pass_joint"], dp_b, sp_b, bel_ratio))
    print("CROSS-LAYER precision: self %.4f freq %.4f cross-imm %.4f cross-all %.4f" %
          (0.3542, 0.2844, 0.3620, 0.3067))
    print("TEST phys MB/cyc: baseline(LRU) %.1f  F1-predicted %.1f  sabotage(shuffle) %.1f  joint-oracle %.1f" %
          (phys_lru_test, phys_pred, phys_sab, joint_bel))
    print("LEDGER tok/s: baseline %.2f  F1 %.2f  sabotage %.2f  joint-oracle %.2f" %
          (ledger(BASE_PHYS)["tok_s"], ledger(phys_pred)["tok_s"],
           ledger(phys_sab)["tok_s"], ledger(JOINT_PHYS)["tok_s"]))
    print("GAIN captured %.1f / %.1f = %.1f%% ; sabotage vs base %+.1f MB" %
          (BASE_PHYS-phys_pred, gain_total, share, phys_sab-BASE_PHYS))
    print("ARENA pred_ratio %.4f (misses test %d vs trace %.0f) ; bel_ratio %.4f" %
          (arena_ratio_pred, m_pred_test, trace_miss_test, bel_ratio))
    print("ACCURACY Spearman rho %.4f (n=%d) ; predictor RAM %.2f MB build %.1fs pagesim %.1fs" %
          (rho if rho else float('nan'), len(rho_samples), deployed_mb, build_s, pred_s))
    print("TOTAL s %.1f -> %s" % (res["timing_total_s"], outp))

if __name__ == "__main__":
    main()
