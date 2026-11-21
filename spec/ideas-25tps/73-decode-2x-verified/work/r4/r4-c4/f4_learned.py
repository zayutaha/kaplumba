#!/usr/bin/env python3
"""
spec 73 / R4c / family F4 — LEARNED next-reuse predictor (logistic on causal features).

A small logistic model predicts P(reuse within horizon H) from causal features
(recency, frequency, block, pool, spec/demand, co-activation, arena-state proxy).
Its calibrated predicted next-use drives MIN-style victim selection in BOTH tiers:
  * page cache: 2.5 GB, victims invalidated via msync(MS_INVALIDATE), 30 us/MB
  * arena: per-pool slot caches (368/320/394/320/320/320/320, 320 floor)

Train on decode cycles 1-183 (0-based 0..182); TEST on 184-366 (0-based 183..365).
Report TEST ONLY. All predictor state is causal (frozen model + online per-key state).

Reuses the unmodified copied csim.py + oracle.py. No model, no build, no engine.
Usage: python3 f4_learned.py ../../evidence/p0/trace.slots.jsonl --out result.json
"""
import json, sys, bisect, heapq, math, random, collections, time, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
from scipy.stats import spearmanr, rankdata
from sklearn.linear_model import LogisticRegression
import csim, oracle

BASE_PHYS = 739.5284130273224   # LRU@2.5 all-cycle sanity (c1-a/r2-d/r3-b/r3-b)
C_FLOOR   = 2.5e9                # calibrated effective page-cache capacity
RATE      = 4.25                 # GB/s busy (FACTS P0)
IDLE      = 25.3                 # ms/cycle idle (FACTS P0)
TAU       = 2.4295               # committed tokens/cycle (P0 ledger)
MSYNC_US_PER_MB = 30.0            # r3-c.md:9, measured
TRAIN_END = 183                  # cycles 0..182 train (1-based 1..183)
TEST_LO, TEST_HI = 183, 366      # cycles 183..365 test (1-based 184..366)
INF = 10 ** 18
SEED = 12345


def ledger(phys_mb, msync_ms=0.0):
    busy = phys_mb / RATE
    cyc = busy + IDLE + msync_ms
    return dict(phys_mb=phys_mb, busy_ms=busy, idle_ms=IDLE,
                msync_ms=msync_ms, cycle_ms=cyc, tok_s=TAU * 1000.0 / cyc)


def in_test(c):
    return TEST_LO <= c < TEST_HI


# ---------------------------------------------------------------------------
# 1. Feature extraction (causal, one streaming pass per tier).
# ---------------------------------------------------------------------------
NF = 9
FEAT_NAMES = ["log_recency", "log_freq", "block", "pool", "spec",
              "piece", "logsize", "coact_block", "demand_size"]


def pool_index_of(data):
    pm = {}
    for pi, pool in enumerate(sorted(data["pools"].keys())):
        for b in data["pools"][pool][2]:
            pm[b] = pi
    return pm


def extract_read_features(reads, cyc, demand, poolmap, ncyc):
    """Return X (float32[NR,NF]) and meta arrays; fully causal per event index."""
    n = len(reads)
    X = np.zeros((n, NF), dtype=np.float32)
    last = {}                       # (block,expert) -> last read index
    cnt = collections.Counter()      # (block,expert) -> access count
    recent_block = collections.defaultdict(collections.deque)  # block -> recent read idx
    for i, r in enumerate(reads):
        (seq, t0, t1, nb, spec, block, ef, ec, proj, piece, pool) = r
        key = (block, ef)
        li = last.get(key, -1)
        dt = i - li if li >= 0 else INF
        X[i, 0] = math.log2(1.0 + min(dt, 1e7))
        X[i, 1] = math.log2(1.0 + cnt.get(key, 0))
        X[i, 2] = block / 47.0
        X[i, 3] = poolmap.get(block, 0) / 6.0
        X[i, 4] = 1.0 if spec else 0.0
        X[i, 5] = math.log2(1.0 + piece) / 24.0   # piece_from is a byte offset (0..4.2e6)
        X[i, 6] = math.log2(1.0 + nb / 1e6)
        dq = recent_block[block]
        dq.append(i)
        while dq and dq[0] < i - 200:
            dq.popleft()
        X[i, 7] = math.log2(1.0 + len(dq)) / 8.0
        c = cyc[i]
        X[i, 8] = min(1.0, len(demand.get((c, block), ())) / 60.0)
        last[key] = i
        cnt[key] += 1
    return X


def extract_arena_features(data, spans, poolmap):
    """Causal features at arena demand events (route stream). Returns X, keys, cycs."""
    dsets = csim.demand_sets(data)
    routes = csim.ordered_decode_routes(data, spans)   # (seq, block, route, cyc)
    last = {}                       # (block,expert) -> last route index
    cnt = collections.Counter()
    recent_block = collections.defaultdict(collections.deque)
    rows, keys, cycs = [], [], []
    for ridx, (_, b, route, c) in enumerate(routes):
        dvec = sorted(dsets.get(route, ()))
        for key in dvec:
            (block, ep) = key
            li = last.get(key, -1)
            dt = ridx - li if li >= 0 else INF
            row = (
                math.log2(1.0 + min(dt, 1e6)),
                math.log2(1.0 + cnt.get(key, 0)),
                block / 47.0,
                poolmap.get(block, 0) / 6.0,
                0.0, 0.0, 0.0,
                math.log2(1.0 + len(recent_block[block])) / 8.0,
                min(1.0, len(dvec) / 60.0),
            )
            rows.append(row)
            keys.append(key)
            cycs.append(c)
            last[key] = ridx
            cnt[key] += 1
            dq = recent_block[block]
            dq.append(ridx)
            while dq and dq[0] < ridx - 200:
                dq.popleft()
    return np.asarray(rows, dtype=np.float32), keys, np.asarray(cycs, dtype=np.int32), routes


# ---------------------------------------------------------------------------
# 2. Logistic model + train-only calibration p -> predicted reuse interval.
# ---------------------------------------------------------------------------
class LearnedReuse:
    def __init__(self, horizon_label=None, H_bytes=C_FLOOR, seed=SEED):
        self.model = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs",
                                        random_state=seed)
        self.mu = None
        self.sd = None
        self.H = H_bytes
        self.bin_edges = None
        self.bin_vals = None
        self.n_train = 0

    def _std(self, X):
        return (X - self.mu) / self.sd

    def fit(self, X, y, intervals):
        # y: bool reuse-within-H label; intervals: true next-use gap in event counts
        m = np.asarray(y, dtype=bool)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd < 1e-6] = 1.0
        self.model.fit(self._std(X[m | ~m]), m)
        self.n_train = int(m.sum())
        p = self.model.predict_proba(self._std(X))[:, 1]
        # calibrate p -> mean log2(true interval) using 25 quantile bins (train only)
        order = np.argsort(p)
        nb = 25
        edges = np.linspace(0, 1, nb + 1)
        self.bin_edges = edges
        vals = []
        good = intervals[np.isfinite(intervals)] > 0
        logs = np.log2(np.maximum(1.0, intervals))
        for j in range(nb):
            lo, hi = edges[j], edges[j + 1]
            sel = (p >= lo) & (p < hi if j < nb - 1 else p <= hi)
            if sel.sum() >= 50:
                vals.append(float(np.median(logs[sel])))
            else:
                vals.append(float(np.median(logs)))
        self.bin_vals = np.asarray(vals, dtype=np.float64)
        return p

    def proba(self, X):
        return self.model.predict_proba(self._std(X))[:, 1]

    def interval(self, p, mode="cal", alpha=1.0, S=4000.0):
        if mode == "cal":
            b = np.clip(np.searchsorted(self.bin_edges, p, side="right") - 1,
                        0, len(self.bin_vals) - 1)
            return np.power(2.0, self.bin_vals[b])
        if mode == "purep":
            return (1.0 - p) * 1e6
        if mode == "hybrid":
            return alpha * (1.0 - p) * S
        if mode == "bonus":
            # LRU + learned retention bonus. BASE > max event count so no region
            # ever becomes "overdue"; ordering = event_index - alpha*(p-0.5)*S.
            # alpha=0 reproduces LRU exactly (control).
            return 1e7 + alpha * (0.5 - p) * S
        raise ValueError(mode)

    def ram_bytes(self):
        # deployed form: 9 float32 weights + intercept, plus 25-bin table
        return 9 * 4 + 8 + 25 * 8 + 25 * 8


# ---------------------------------------------------------------------------
# 3. Two-tier MIN sim on predicted next use.
# ---------------------------------------------------------------------------
def pagecache_pred(reads, cyc, pred_nu, C, shuffle=None, seed=SEED):
    """Byte-capacity cache, evict region with farthest predicted next use.
    pred_nu: dict (block,expert) -> {read_index: predicted_next_use}.
    shuffle: if given, each region's predicted interval replaced by a random
             draw (ordering destroyed) for the sabotage.
    """
    rng = random.Random(seed)
    cache = {}                      # region key -> [size, pred, version]
    heap = []
    used = 0.0
    ver = [0]
    fast = [False] * len(reads)
    evicted = [0.0] * len(reads)
    for i, r in enumerate(reads):
        (seq, t0, t1, nb, spec, block, ef, ec, proj, piece, pool) = r
        keys = [(block, ef + x, proj, piece) for x in range(ec)]
        sz = max(1.0, nb / max(1, ec))
        fast[i] = all(k in cache for k in keys)
        base = pred_nu.get((block, ef), {}).get(i)
        for k in keys:
            if shuffle is not None:
                pu = i + float(rng.choice(shuffle))
            else:
                pu = base if base is not None else float(i + 4000)
            if k in cache:
                cache[k][1] = pu
                ver[0] += 1
                cache[k][2] = ver[0]
                heapq.heappush(heap, (-pu, ver[0], k))
            else:
                cache[k] = [sz, pu, 0]
                ver[0] += 1
                cache[k][2] = ver[0]
                used += sz
                heapq.heappush(heap, (-pu, ver[0], k))
        while used > C and cache:
            negpu, vv, kk = heapq.heappop(heap)
            cur = cache.get(kk)
            if cur is None or cur[1] != -negpu or cur[2] != vv:
                continue
            used -= cur[0]
            evicted[i] += cur[0]
            del cache[kk]
    return fast, evicted


def arena_pred(data, spans, poolmap, ar_seq, trace_misses, shuffle=None, seed=SEED):
    """MIN-style arena replay. ar_seq maps key -> list of predicted next-use
    values in access order (one value per demand event, updated on every hit).
    """
    rng = random.Random(seed)
    dsets = csim.demand_sets(data)
    routes = csim.ordered_decode_routes(data, spans)
    cap = {p: data["pools"][p][0] for p in data["pools"]}
    resident = {p: {} for p in cap}               # key -> pred_nu (updated on access)
    cursor = collections.Counter()                # key -> next index in ar_seq
    hits = misses = test_hits = test_misses = 0
    for ridx, (_, b, route, c) in enumerate(routes):
        res = resident[poolmap.get(b, 0)]
        miss_keys = []
        pu_new = {}
        for key in sorted(dsets.get(route, ())):
            seq = ar_seq.get(key)
            if seq:
                pu = float(seq[min(cursor[key], len(seq) - 1)])
                cursor[key] += 1
            else:
                pu = float(1e7 - ridx)
            if shuffle is not None:
                pu = ridx + float(rng.choice(shuffle))
            if key in res:
                res[key] = pu
                hits += 1
                if in_test(c):
                    test_hits += 1
            else:
                miss_keys.append(key)
                pu_new[key] = pu
                misses += 1
                if in_test(c):
                    test_misses += 1
        for key in miss_keys:
            if len(res) >= cap[poolmap.get(b, 0)]:
                victim = max(res, key=lambda k: res[k])   # farthest predicted use
                del res[victim]
            res[key] = pu_new[key]
    return dict(misses=misses, hits=hits, test_misses=test_misses,
                test_hits=test_hits, ratio=misses / max(1, trace_misses))


def phys_split_test(fast, reads, cyc, evicted=None):
    dp = sp = ev_mb = 0.0
    for i in range(len(reads)):
        if not in_test(cyc[i]):
            continue
        if evicted is not None:
            ev_mb += evicted[i]
        if fast[i]:
            continue
        if reads[i][4]:
            sp += reads[i][3]
        else:
            dp += reads[i][3]
    nc = TEST_HI - TEST_LO
    return dp / nc / 1e6, sp / nc / 1e6, ev_mb / nc / 1e6


def spearman(a, b, cap=200000, seed=SEED):
    if len(a) < 3:
        return float("nan")
    if len(a) > cap:
        rng = random.Random(seed)
        idx = rng.sample(range(len(a)), cap)
        a = [a[i] for i in idx]; b = [b[i] for i in idx]
    return float(spearmanr(np.asarray(a), np.asarray(b)).statistic)


def auc(y, score, cap=200000, seed=SEED):
    y = np.asarray(y, dtype=int); score = np.asarray(score)
    if len(y) > cap:
        rng = random.Random(seed)
        idx = rng.sample(range(len(y)), cap)
        y = y[idx]; score = score[idx]
    r = rankdata(score)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n0 == 0 or n1 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    trace = sys.argv[1]
    outpath = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None

    t0 = time.time()
    data = csim.load(trace)
    spans, _ = csim.decode_spans(data["rb"])
    reads = data["reads"]
    cyc = csim.assign_cycles(reads, spans, seq_idx=0)
    ncyc = len(spans)
    poolmap = pool_index_of(data)
    occ = oracle.build_occ(reads)
    mpr_trace, htr, TRACE_MISSES, _ = csim.arena_replay(data, spans, policy="trace")
    print("LOAD %.1fs ncyc %d nreads %d trace_misses %d" %
          (time.time() - t0, ncyc, len(reads), TRACE_MISSES), flush=True)

    # cumulative bytes (for page-cache horizon labels)
    cum = np.empty(len(reads) + 1, dtype=np.float64)
    cum[0] = 0.0
    for i, r in enumerate(reads):
        cum[i + 1] = cum[i] + r[3]

    # ---- SANITY: all-cycle LRU@2.5 must reproduce 739.5 ----
    fast_lru = csim.pagecache_sim(reads, C_FLOOR)
    s_all = csim.summarize(fast_lru, reads, cyc, "LRU@2.5")
    print("SANITY LRU@2.5 all-cycle phys %.3f (target %.3f)" %
          (s_all["phys_mb"], BASE_PHYS), flush=True)

    # test-half baselines / oracle
    dp_lru, sp_lru, ev_lru = phys_split_test(fast_lru, reads, cyc)
    base_test = dp_lru + sp_lru
    fast_bel = oracle.belady_fast(reads, C_FLOOR, occ)
    dp_b, sp_b, _ = phys_split_test(fast_bel, reads, cyc)
    pc_bel_test = dp_b + sp_b
    mpr_b, hb, mb, _ = csim.arena_replay(data, spans, policy="belady")
    ratio_bel = mb / TRACE_MISSES
    oracle_test = dp_b * ratio_bel + sp_b
    print("TEST base %.3f (dem %.2f spec %.2f)  pcBel %.3f  jointBel %.3f (ratio %.4f)" %
          (base_test, dp_lru, sp_lru, pc_bel_test, oracle_test, ratio_bel), flush=True)

    # ---- true next use (lead region) per read, for labels/accuracy ----
    true_nu = np.empty(len(reads), dtype=np.int64)
    for i, r in enumerate(reads):
        k = (r[5], r[6], r[8], r[9])
        arr = occ.get(k)
        if arr:
            j = bisect.bisect_right(arr, i) - 1
            true_nu[i] = arr[j + 1] if j + 1 < len(arr) else (len(reads) + 100000)
        else:
            true_nu[i] = len(reads) + 100000
    gap_reads = np.maximum(1, true_nu - np.arange(len(reads)))
    reused = true_nu < len(reads)
    y_pc = reused & ((cum[np.minimum(true_nu, len(reads))] - cum[:len(reads)]) <= C_FLOOR)

    # ---- PAGE-CACHE FEATURES + MODEL ----
    t1 = time.time()
    demand = collections.defaultdict(set)
    for (sq, b, e, route, slot), c in zip(data["rmiss"],
                                           csim.assign_cycles(data["rmiss"], spans)):
        if c >= 0:
            demand[(c, b)].add(e)
    for (sq, b, e, route, slot), c in zip(data["rhit"],
                                           csim.assign_cycles(data["rhit"], spans)):
        if c >= 0:
            demand[(c, b)].add(e)
    demand = {k: tuple(v) for k, v in demand.items()}
    Xr = extract_read_features(reads, cyc, demand, poolmap, ncyc)
    tr_mask = (np.asarray(cyc) >= 0) & (np.asarray(cyc) < TRAIN_END)
    te_mask = (np.asarray(cyc) >= TEST_LO) & (np.asarray(cyc) < TEST_HI)
    pc_model = LearnedReuse(H_bytes=C_FLOOR)
    pc_train_p = pc_model.fit(Xr[tr_mask], y_pc[tr_mask], gap_reads[tr_mask])
    p_all = pc_model.proba(Xr)
    assert np.isfinite(p_all).all(), "non-finite probabilities"
    print("PC model fit %.1fs  train_pos %d  mean_p test %.3f  weights %s" %
          (time.time() - t1, pc_model.n_train, p_all[te_mask].mean(),
           np.round(pc_model.model.coef_[0], 3).tolist()), flush=True)

    # ---- ARENA FEATURES + MODEL ----
    t2 = time.time()
    Xa, akeys,acycs, routes = extract_arena_features(data, spans, poolmap)
    # label: reuse within 2500 arena-demand rows (~135 routes); median repeat gap
    # measured on the train stream is ~2151 rows (debug.py), so this keeps both classes.
    last_use = {}
    gap_a = np.empty(len(akeys), dtype=np.float64)
    for j, k in enumerate(akeys):
        li = last_use.get(k)
        gap_a[j] = (j - li) if li is not None else INF
        last_use[k] = j
    tr_a = (acycs >= 0) & (acycs < TRAIN_END)
    te_a = (acycs >= TEST_LO) & (acycs < TEST_HI)
    ar_model = LearnedReuse(H_bytes=C_FLOOR)
    ar_train_p = ar_model.fit(Xa[tr_a], gap_a[tr_a] <= 2500, gap_a[tr_a])
    p_ar_all = ar_model.proba(Xa)
    print("AR model fit %.1fs  train_pos %d  rows %d" %
          (time.time() - t2, ar_model.n_train, len(akeys)), flush=True)

    results = dict(
        trace=trace, ncycles=ncyc, nreads=len(reads),
        train_cycles="1-183 (0-based 0..182)", test_cycles="184-366 (0-based 183..365)",
        sanity_all_cycle_phys=s_all["phys_mb"], sanity_target=BASE_PHYS,
        baseline_test_phys=base_test, oracle_pc_only_test_phys=pc_bel_test,
        oracle_joint_test_phys=oracle_test, arena_ratio_belady=ratio_bel,
        arena_trace_misses=TRACE_MISSES,
        ledger_baseline_test=ledger(base_test),
        ledger_oracle_joint_test=ledger(oracle_test),
        headline=dict(baseline=BASE_PHYS, joint_oracle=361.7, tau=TAU),
        features=FEAT_NAMES,
        model=dict(pc_ram_bytes=pc_model.ram_bytes(), ar_ram_bytes=ar_model.ram_bytes(),
                   pc_train_pos=pc_model.n_train, ar_train_pos=ar_model.n_train),
        variants={},
    )

    # ---- build predicted-next-use maps for a given pc/arena mode ----
    BASE_D = 1e7   # > max event index; keeps all "predicted next uses" positive

    def build_maps(pc_mode, ar_mode, pv, av, alpha=1.0, S=4000.0,
                   shuffle_pool=None, seed=SEED):
        rng = random.Random(seed)
        if shuffle_pool is not None:
            pv = np.asarray([float(rng.choice(shuffle_pool)) for _ in pv])
            av = np.asarray([float(rng.choice(shuffle_pool)) for _ in av])
        if pc_mode == "bonus":
            pc_nu_flat = BASE_D - np.arange(len(reads)) + alpha * (0.5 - pv) * S
        else:
            iv_pc = pc_model.interval(pv, mode=pc_mode, alpha=alpha, S=S)
            pc_nu_flat = np.arange(len(reads)) + iv_pc
        pc_nu = {}
        for i, r in enumerate(reads):
            pc_nu.setdefault((r[5], r[6]), {})[i] = float(pc_nu_flat[i])
        if ar_mode == "bonus":
            ar_val = BASE_D - np.arange(len(akeys)) + alpha * (0.5 - av) * S
        else:
            ar_val = np.arange(len(akeys)) + ar_model.interval(
                av, mode=ar_mode, alpha=alpha, S=S)
        ar_seq = collections.defaultdict(list)
        for j, k in enumerate(akeys):
            ar_seq[k].append(float(ar_val[j]))
        return pc_nu, ar_seq

    idxs = [i for i in range(len(reads)) if in_test(cyc[i]) and (i % 3 == 0)]
    tn = [float(gap_reads[i]) for i in idxs]

    # ---- GBDT model (second learned family member) ----
    from sklearn.ensemble import HistGradientBoostingClassifier
    t_g = time.time()
    gb_pc = HistGradientBoostingClassifier(max_iter=30, max_leaf_nodes=15,
                                           learning_rate=0.10, random_state=SEED)
    gb_pc.fit(Xr[tr_mask], y_pc[tr_mask])
    p_all_gb = gb_pc.predict_proba(Xr)[:, 1]
    gb_ar = HistGradientBoostingClassifier(max_iter=30, max_leaf_nodes=15,
                                           learning_rate=0.10, random_state=SEED)
    gb_ar.fit(Xa[tr_a], gap_a[tr_a] <= 2500)
    p_ar_gb = gb_ar.predict_proba(Xa)[:, 1]
    print("GBDT fit %.1fs  test mean p pc %.3f ar %.3f" %
          (time.time() - t_g, p_all_gb[te_mask].mean(), p_ar_gb[te_a].mean()),
          flush=True)

    MODEL_SETS = [("logit", p_all, p_ar_all),
                  ("gbdt", p_all_gb, p_ar_gb)]
    MODES = [("bonus", "bonus", 0.0, 4000.0),      # control: exactly LRU in PC
             ("bonus", "bonus", 500.0, 4000.0),
             ("bonus", "bonus", 2000.0, 4000.0),
             ("bonus", "bonus", 8000.0, 4000.0),
             ("bonus", "bonus", 32000.0, 4000.0),
             ("cal", "cal", 1.0, 4000.0),
             ("purep", "purep", 1.0, 4000.0)]

    for mname, pv, av in MODEL_SETS:
        for pc_mode, ar_mode, alpha, S in MODES:
            t3 = time.time()
            pc_nu, ar_seq = build_maps(pc_mode, ar_mode, pv, av, alpha, S)
            fast_pc, ev = pagecache_pred(reads, cyc, pc_nu, C_FLOOR)
            dp, sp, ev_mb = phys_split_test(fast_pc, reads, cyc, ev)
            ar = arena_pred(data, spans, poolmap, ar_seq, TRACE_MISSES)
            joint = dp * ar["ratio"] + sp
            joint_arena_shipped = dp + sp          # arena left at shipped LRFU
            msync_ms = ev_mb * MSYNC_US_PER_MB / 1000.0
            led = ledger(joint)
            led_ser = ledger(joint, msync_ms=msync_ms)
            share_head = ((BASE_PHYS - joint) / (BASE_PHYS - 361.7) if joint < BASE_PHYS
                          else -(joint - BASE_PHYS) / (BASE_PHYS - 361.7))
            share_test = (base_test - joint) / (base_test - oracle_test)
            rho_signal = spearman([float(pv[i]) for i in idxs], tn)
            auroc = auc(y_pc[te_mask], pv[te_mask])
            name = "%s_%s_%s_a%.1f" % (mname, pc_mode, ar_mode, alpha)
            results["variants"][name] = dict(
                model=mname, pc_mode=pc_mode, ar_mode=ar_mode, alpha=alpha, S=S,
                pc_only_test_phys=dp + sp, dp=dp, sp=sp,
                joint_test_phys=joint, joint_arena_shipped_test_phys=joint_arena_shipped,
                arena_ratio=ar["ratio"], arena_test_misses=ar["test_misses"],
                evicted_mb_per_cyc=ev_mb, msync_ms_per_cyc=msync_ms,
                ledger=led, ledger_serialized_msync=led_ser,
                gain_share_headline=share_head, gain_share_test=share_test,
                rho_signal=rho_signal, auc_reuse_within_C=auroc,
                runtime_s=time.time() - t3,
            )
            print("VAR %-24s joint %.1f (pc %.1f, arena-shipped %.1f, ratio %.3f) "
                  "tok/s %.2f (ser %.2f) share %.3f/%.3f rho %.3f auc %.3f %.0fs" %
                  (name, joint, dp + sp, joint_arena_shipped, ar["ratio"],
                   led["tok_s"], led_ser["tok_s"], share_head, share_test,
                   rho_signal, auroc, time.time() - t3), flush=True)

    # ---- SABOTAGE: shuffle the learned score (destroy ordering), same victim rule ----
    # Sabotage a variant that actually USES the prediction (alpha > 0); the
    # alpha=0 row is a no-signal control and cannot be sabotaged meaningfully.
    pred_cands = [(k, v) for k, v in results["variants"].items() if v["alpha"] > 0]
    best = min(pred_cands, key=lambda kv: kv[1]["joint_test_phys"])[0]
    b = results["variants"][best]
    pv = p_all if b["model"] == "logit" else p_all_gb
    av = p_ar_all if b["model"] == "logit" else p_ar_gb
    sab_pool = np.asarray(pv[te_mask], dtype=np.float64)
    pc_nu, ar_seq = build_maps(b["pc_mode"], b["ar_mode"], pv, av,
                               alpha=b["alpha"], S=b["S"],
                               shuffle_pool=sab_pool, seed=77)
    fast_s, ev_s = pagecache_pred(reads, cyc, pc_nu, C_FLOOR)
    dp_s, sp_s, ev_smb = phys_split_test(fast_s, reads, cyc, ev_s)
    ar_s = arena_pred(data, spans, poolmap, ar_seq, TRACE_MISSES)
    joint_s = dp_s * ar_s["ratio"] + sp_s
    results["sabotage"] = dict(
        best_predictive_variant=best, control_joint_test_phys=804.4,
        joint_test_phys=joint_s, pc_only_test_phys=dp_s + sp_s,
        arena_ratio=ar_s["ratio"], ledger=ledger(joint_s),
        note="each learned score replaced by a random draw from the test "
             "score distribution; ordering destroyed, victim rule unchanged")
    print("SABOTAGE shuffled joint %.1f (best %s %.1f) tok/s %.2f" %
          (joint_s, best, b["joint_test_phys"], ledger(joint_s)["tok_s"]), flush=True)

    if outpath:
        with open(outpath, "w") as f:
            json.dump(results, f, indent=1)
        print("WROTE", outpath, flush=True)


if __name__ == "__main__":
    main()
