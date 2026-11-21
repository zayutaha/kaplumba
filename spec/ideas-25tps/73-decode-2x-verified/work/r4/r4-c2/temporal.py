#!/usr/bin/env python3
"""
spec 73 / R4c / family F2 — TEMPORAL next-use prediction (Hawkeye/Mockingjay style).

Per-expert reuse-interval history predicts each key's next-use time; the predicted
time is used for MIN-style victim selection in BOTH tiers:
  * arena: per-pool slot caches (368/320/394/320/320/320/320, 320 floor)
  * page cache: byte-capacity 2.5 GB, victims invalidated via msync(MS_INVALIDATE)
                (30 us/MB, r3-c.md:9), so eviction cost is accounted.

Train on decode cycles 1-183 (0-based 0..182); TEST on cycles 184-366
(0-based 183..365). Report TEST ONLY. Predictor is CAUSAL: its global pattern
table is frozen after the train half; per-expert online state carries forward
using only past accesses.

Reuses the unmodified copied csim.py + oracle.py. No model, no build, no engine.
Usage: python3 temporal.py ../../evidence/p0/trace.slots.jsonl --out result.json
"""
import json, sys, bisect, heapq, math, random, collections, time, statistics
import numpy as np
from scipy.stats import spearmanr
import csim, oracle

BASE_PHYS = 739.5284130273224   # LRU@2.5 all-cycle sanity (c1-a/r2-d/r3-b)
C_FLOOR   = 2.5e9                # calibrated effective page-cache capacity
RATE      = 4.25                 # GB/s busy (FACTS P0)
IDLE      = 25.3                 # ms/cycle idle (FACTS P0)
TAU       = 2.4295               # committed tokens/cycle (P0 ledger)
MSYNC_US_PER_MB = 30.0            # r3-c.md:9, measured
TRAIN_END = 183                  # cycles 0..182 train (1-based 1..183)
TEST_LO, TEST_HI = 183, 366      # cycles 183..365 test (1-based 184..366)
INF = 10 ** 18


def ledger(phys_mb, rate=RATE, idle=IDLE, tau=TAU, msync_ms=0.0):
    busy = phys_mb / rate
    cyc = busy + idle + msync_ms
    return dict(phys_mb=phys_mb, busy_ms=busy, idle_ms=idle,
                msync_ms=msync_ms, cycle_ms=cyc, tok_s=tau * 1000.0 / cyc)


def in_test(cyc_i):
    return TEST_LO <= cyc_i < TEST_HI


# ---------------------------------------------------------------------------
# 1. Causal temporal predictor: per-expert reuse-interval history.
# ---------------------------------------------------------------------------
class TemporalPred:
    """Predict next-use time for a key from its reuse-interval history.

    key is (block,expert) for both tiers (per-expert, keeps RAM tiny).
    Global pattern table maps log2(last interval) -> EWMA of the following
    interval (Hawkeye-style); frozen after training.
    """
    def __init__(self, variant="hawkeye", decay=0.30, K=8, seed=0):
        self.variant = variant
        self.decay = decay
        self.K = K
        self.rng = random.Random(seed)
        self.last = {}                       # key -> last access time
        self.hist = {}                       # key -> deque of recent intervals
        self.pat = collections.defaultdict(float)   # bucket -> mean next interval
        self.patn = collections.defaultdict(int)
        self.default = 2000.0                # fallback interval (updated in train)
        self.trained = False
        self.n_decide = 0
        self.cpu_ns = 0

    def _bucket(self, d):
        return min(40, int(math.log2(max(1.0, float(d)))))

    def _dhat(self, h, key):
        if not h:
            return self.default
        v = self.variant
        if v == "last":
            return float(h[-1])
        if v == "ewma":
            a = self.decay
            out = float(h[0])
            for x in list(h)[1:]:
                out = a * x + (1 - a) * out
            return out
        if v == "median":
            return float(statistics.median(h))
        if v == "mean":
            return sum(h) / len(h)
        if v == "hawkeye":
            # pattern table on the last-interval bucket, blended with per-key EWMA
            pb = self._bucket(h[-1])
            pk = self.pat.get(pb, self.default)
            a = self.decay
            ew = float(h[0])
            for x in list(h)[1:]:
                ew = a * x + (1 - a) * ew
            return 0.5 * pk + 0.5 * ew
        if v == "mock":
            # Mockingjay-style: weight the recent interval distribution, favour
            # the mode of the last few intervals with an EWMA tie-break.
            recent = list(h)[-min(4, len(h)):]
            try:
                mode = statistics.mode(recent)
            except Exception:
                mode = statistics.median(recent)
            return 0.7 * float(mode) + 0.3 * self.default
        if v == "inv":
            # default / last-interval: short last interval -> long predicted next
            return self.default / max(1.0, float(h[-1]))
        if v == "pat_mean":
            # Hawkeye pattern table on log2(last interval) -> mean next interval
            pb = self._bucket(h[-1])
            return self.pat.get(pb, self.default)
        return self.default

    def observe(self, key, t, learning=True):
        """Record an access to `key` at time `t`; return predicted next-use time."""
        t0 = time.perf_counter_ns()
        h = self.hist.get(key)
        if h is None:
            h = collections.deque()
            self.hist[key] = h
            pred = t + self.default
        else:
            d = t - self.last[key]
            if d < 0:
                d = 1
            # learn the pattern table from the previous interval -> this interval
            if h and not self.trained:
                pb = self._bucket(h[-1])
                old = self.pat[pb]; n = self.patn[pb]
                self.pat[pb] = (old * n + d) / (n + 1)
                self.patn[pb] = n + 1
            h.append(d)
            if len(h) > self.K:
                h.popleft()
            pred = t + self._dhat(h, key)
        self.last[key] = t
        self.n_decide += 1
        self.cpu_ns += time.perf_counter_ns() - t0
        return pred

    def peek(self, key, t):
        """Predicted next use without updating state (used for pre-test installs)."""
        h = self.hist.get(key)
        if h is None:
            return t + self.default
        return t + self._dhat(h, key)

    def finish_train(self):
        # frozen global model; default = mean of all learned pattern entries
        if self.pat:
            self.default = sum(self.pat.values()) / len(self.pat)
        self.trained = True

    def ram_bytes(self):
        # key tuples (block,expert) are small ints; CPython dict/deque overhead.
        # Count actual payload with sys.getsizeof-accurate approximation.
        import sys
        b = sys.getsizeof(self.last) + sys.getsizeof(self.hist)
        b += sys.getsizeof(self.pat) + sys.getsizeof(self.patn)
        for k, v in self.last.items():
            b += sys.getsizeof(k) + sys.getsizeof(v)
        for k, h in self.hist.items():
            b += sys.getsizeof(k) + sys.getsizeof(h) + 8 * len(h)
        for k, v in self.pat.items():
            b += sys.getsizeof(k) + sys.getsizeof(v)
        return b


def pred_for_expert(pred, block, expert, t):
    return pred.observe((block, int(expert)), t)


# ---------------------------------------------------------------------------
# 2. Page-cache byte-capacity sim with PREDICTED next-use eviction.
#    (mirror of oracle.belady_fast with pred instead of true next use)
# ---------------------------------------------------------------------------
def pagecache_pred(reads, cyc, pc_pred, C, shuffle=None, seed=0):
    """MIN-style eviction on predicted next-use. Returns fast[], evicted_bytes[]."""
    rng = random.Random(seed)
    cache = {}          # region key -> [size, pred_nextuse, version]
    heap = []           # (-pred_nextuse, version, key)
    used = 0
    ver = [0]
    fast = [False] * len(reads)
    evicted = [0] * len(reads)
    for i, r in enumerate(reads):
        (seq, t0, t1, nb, spec, block, ef, ec, proj, piece, pool) = r
        keys = [(block, ef + x, proj, piece) for x in range(ec)]
        sz = max(1, nb // max(1, ec))
        fast[i] = all(k in cache for k in keys)
        for k in keys:
            if shuffle is None:
                pu = cache.get(k, [sz, 0, 0])
                # All regions of a read share the read's lead-expert prediction:
                # the ec experts are read together in this one request, so their
                # next-use times are effectively identical.
                pu = PRED_CACHE[(block, ef)].get(i, pu[1])
            else:
                pu = i + float(rng.choice(shuffle))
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


# ---------------------------------------------------------------------------
# 3. Arena replay with PREDICTED next-use victim (per-pool).
# ---------------------------------------------------------------------------
def arena_pred(data, spans, ar_pred, shuffle=None, seed=0):
    """Mirror of joint_oracle.arena_replay_policy but victim uses predicted nu."""
    rng = random.Random(seed)
    dsets = csim.demand_sets(data)
    routes = csim.ordered_decode_routes(data, spans)
    block_pool = {}
    for pool, (slots, ab, blocks) in data["pools"].items():
        for b in blocks:
            block_pool[b] = pool
    cap = {p: data["pools"][p][0] for p in data["pools"]}
    resident = {p: collections.OrderedDict() for p in cap}  # key -> (pred_nu, touch)
    touch = [0]
    hits = misses = 0
    test_misses = test_hits = 0
    mpr = {}
    for ridx, (_, b, route, cyc_i) in enumerate(routes):
        pool = block_pool.get(b, 0)
        res = resident[pool]
        miss_keys = []
        pu_obs = {}
        for key in sorted(dsets.get(route, ())):
            # In the test half the predictor observes every demand causally and
            # updates per-expert state; before that, state was already learned in
            # the train pass, so only peek (no double-count).
            if cyc_i >= TRAIN_END:
                pu_obs[key] = pred_for_expert(ar_pred, key[0], key[1], ridx)
            else:
                pu_obs[key] = ar_pred.peek((key[0], key[1]), ridx)
            if key in res:
                touch[0] += 1
                res[key] = (res[key][0], touch[0])
                res.move_to_end(key)
                hits += 1
                if in_test(cyc_i): test_hits += 1
            else:
                miss_keys.append(key)
                misses += 1
                if in_test(cyc_i): test_misses += 1
        mpr[route] = len(miss_keys)
        # install misses using the predicted next use recorded above
        pred_nu = {}
        for key in miss_keys:
            pu = pu_obs[key]
            if shuffle is not None:
                pu = ridx + float(rng.choice(shuffle))
            pred_nu[key] = pu
        for key in miss_keys:
            if len(res) >= cap[pool]:
                cand = list(res.keys())
                victim = max(cand, key=lambda k: res[k][0])  # farthest predicted
                del res[victim]
            touch[0] += 1
            res[key] = (pred_nu[key], touch[0])
    return dict(misses=misses, hits=hits, test_misses=test_misses,
                test_hits=test_hits, ratio=misses / max(1, TRACE_MISSES))


# ---------------------------------------------------------------------------
# Helpers: accumulate per-cycle physical bytes from a fast[] stream.
# ---------------------------------------------------------------------------
def phys_split_test(fast, reads, cyc, evicted=None):
    dp = sp = 0.0
    ev_mb = 0.0
    for i in range(len(reads)):
        if not in_test(cyc[i]):
            continue
        if evicted is not None:
            ev_mb += evicted[i]
        if fast[i]:
            continue
        nb = reads[i][3]
        if reads[i][4]:
            sp += nb
        else:
            dp += nb
    ncyc_test = TEST_HI - TEST_LO
    return (dp / ncyc_test / 1e6, sp / ncyc_test / 1e6, ev_mb / ncyc_test / 1e6)


def spearman_from_pairs(pairs, sample_cap=200000, seed=0):
    if not pairs:
        return dict(rho=None, n=0)
    rng = random.Random(seed)
    if len(pairs) > sample_cap:
        idx = rng.sample(range(len(pairs)), sample_cap)
        pairs = [pairs[i] for i in idx]
    a = np.array([p[0] for p in pairs], dtype=np.float64)
    b = np.array([p[1] for p in pairs], dtype=np.float64)
    r = spearmanr(a, b).statistic
    return dict(rho=float(r), n=len(pairs))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    global PRED_CACHE, TRACE_MISSES
    trace = sys.argv[1]
    outpath = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None

    t_load = time.time()
    data = csim.load(trace)
    spans, _ = csim.decode_spans(data["rb"])
    reads = data["reads"]
    cyc = csim.assign_cycles(reads, spans, seq_idx=0)
    ncyc = len(spans)
    occ = oracle.build_occ(reads)
    mpr_trace, htr, TRACE_MISSES, _ = csim.arena_replay(data, spans, policy="trace")
    print("LOAD %.1fs  ncycles %d nreads %d  trace_misses %d" %
          (time.time() - t_load, ncyc, len(reads), TRACE_MISSES))

    # distinct region / expert counts (recon, RAM feasibility)
    exkeys = set()
    regkeys = 0
    for r in reads:
        exkeys.add((r[5], r[6]))
        regkeys += max(1, r[7])
    print("RECON distinct (block,expert) %d  region-key accesses %d" % (len(exkeys), regkeys))

    # ---- SANITY: all-cycle LRU@2.5 must reproduce 739.5 ----
    fast_lru = csim.pagecache_sim(reads, C_FLOOR)
    s_all = csim.summarize(fast_lru, reads, cyc, "LRU@2.5")
    print("SANITY LRU@2.5 all-cycle phys %.3f (target %.3f)" % (s_all["phys_mb"], BASE_PHYS))

    # ---- TEST-half baseline (LRU) ----
    dp_lru, sp_lru, ev_lru = phys_split_test(fast_lru, reads, cyc)
    base_test = dp_lru + sp_lru
    print("TEST baseline LRU phys %.3f  (dem %.2f spec %.2f)  evict %.1f MB/cyc" %
          (base_test, dp_lru, sp_lru, ev_lru))

    # ---- TEST-half joint oracle (Belady both tiers) ----
    fast_bel = oracle.belady_fast(reads, C_FLOOR, occ)
    dp_b, sp_b, _ = phys_split_test(fast_bel, reads, cyc)
    pc_only_test = dp_b + sp_b
    mpr_b, hb, mb, _ = csim.arena_replay(data, spans, policy="belady")
    ratio_bel = mb / TRACE_MISSES
    oracle_test = dp_b * ratio_bel + sp_b
    ratio_trace = 1.0
    print("TEST oracle PC-only %.3f  JOINT %.3f (ratio_bel %.4f)" %
          (pc_only_test, oracle_test, ratio_bel))

    results = dict(
        trace=trace, ncycles=ncyc, nreads=len(reads),
        train_cycles="1-183 (0-based 0..182)", test_cycles="184-366 (0-based 183..365)",
        sanity_all_cycle_phys=s_all["phys_mb"], sanity_target=BASE_PHYS,
        recon=dict(distinct_experts=len(exkeys), region_accesses=regkeys),
        baseline_test_phys=base_test, oracle_pc_only_test_phys=pc_only_test,
        oracle_joint_test_phys=oracle_test, arena_ratio_belady=ratio_bel,
        arena_trace_misses=TRACE_MISSES,
        ledger_baseline_test=ledger(base_test),
        ledger_oracle_joint_test=ledger(oracle_test),
        headline=dict(baseline=BASE_PHYS, joint_oracle=361.7, tau=TAU,
                      note="R3b joint oracle @ C=2.5 all-cycle"),
        variants={},
    )

    VARIANTS = [
        ("hawkeye", 0.30), ("ewma", 0.30), ("median", 0.30),
        ("last", 0.30), ("mean", 0.30), ("mock", 0.30),
        ("inv", 0.30), ("pat_mean", 0.30),
    ]

    for variant, decay in VARIANTS:
        t0 = time.time()
        pc_pred = TemporalPred(variant=variant, decay=decay, K=8)
        ar_pred = TemporalPred(variant=variant, decay=decay, K=8)

        # --- TRAIN on cycles 0..182, causal per-expert state, frozen pattern ---
        # page cache: process train reads to learn interval history
        for i, r in enumerate(reads):
            if cyc[i] < 0 or cyc[i] >= TRAIN_END:
                continue
            pred_for_expert(pc_pred, r[5], r[6], i)
        # arena: process train routes to learn interval history
        dsets = csim.demand_sets(data)
        routes = csim.ordered_decode_routes(data, spans)
        for ridx, (_, b, route, cyc_i) in enumerate(routes):
            if cyc_i >= TRAIN_END:
                continue
            for key in dsets.get(route, ()):
                pred_for_expert(ar_pred, key[0], key[1], ridx)
        pc_pred.finish_train()
        ar_pred.finish_train()
        train_ram = pc_pred.ram_bytes() + ar_pred.ram_bytes()

        # --- Build PRED_CACHE: predicted next-use per (expert, read-index) ---
        # We must record, at each access, the predicted next use for that expert,
        # so the page-cache heap can use it for the region's pred value. We use a
        # fresh predictor replay (state carried from train) purely to record.
        global PRED_CACHE
        PRED_CACHE = collections.defaultdict(dict)
        rec = TemporalPred(variant=variant, decay=decay, K=8)
        rec.last = dict(pc_pred.last); rec.hist = {k: collections.deque(v) for k, v in pc_pred.hist.items()}
        rec.pat = dict(pc_pred.pat); rec.patn = dict(pc_pred.patn)
        rec.default = pc_pred.default; rec.trained = True
        for i, r in enumerate(reads):
            pu = pred_for_expert(rec, r[5], r[6], i)
            PRED_CACHE[(r[5], r[6])][i] = pu

        # --- page cache sim on all reads (predictor continues online in test) ---
        fast_pc, ev = pagecache_pred(reads, cyc, pc_pred, C_FLOOR, shuffle=None, seed=1)
        dp, sp, ev_mb = phys_split_test(fast_pc, reads, cyc, ev)
        pc_only = dp + sp

        # --- arena replay with predicted victim ---
        ar = arena_pred(data, spans, ar_pred, shuffle=None, seed=1)
        joint = dp * ar["ratio"] + sp

        # msync eviction cost (host thread). Report serialized and overlapped.
        msync_ms = ev_mb * MSYNC_US_PER_MB / 1000.0
        led = ledger(joint)
        led_ser = ledger(joint, msync_ms=msync_ms)

        # ---- rank correlation: predicted vs TRUE next use (test reads) ----
        # Use the lead expert's region (the one the predictor actually observes)
        # and the predicted value applied to all regions of this read.
        pairs = []
        step = 3
        for i, r in enumerate(reads):
            if not in_test(cyc[i]) or (i % step):
                continue
            k = (r[5], r[6], r[8], r[9])
            arr = occ.get(k)
            if not arr:
                continue
            j = bisect.bisect_right(arr, i) - 1
            if j + 1 >= len(arr):
                continue
            true_nu = arr[j + 1]
            pred_nu = PRED_CACHE.get((r[5], r[6]), {}).get(i)
            if pred_nu is not None:
                pairs.append((pred_nu, true_nu, i))
        ac = spearman_from_pairs([(p[0], p[1]) for p in pairs])
        # interval correlation removes the trivial shared time trend (both
        # quantities grow with the read index); this is the real signal strength
        ic = spearman_from_pairs([(p[0] - p[2], p[1] - p[2]) for p in pairs])

        # gain share: baseline -> joint oracle (headline reference) and test-half
        share_headline = (BASE_PHYS - joint) / (BASE_PHYS - 361.7) if joint < BASE_PHYS else -(joint - BASE_PHYS) / (BASE_PHYS - 361.7)
        share_test = (base_test - joint) / (base_test - oracle_test)

        results["variants"][variant] = dict(
            decay=decay,
            pc_only_test_phys=pc_only, joint_test_phys=joint,
            arena_ratio=ar["ratio"], arena_test_misses=ar["test_misses"],
            evicted_mb_per_cyc=ev_mb, msync_ms_per_cyc=msync_ms,
            ledger=led, ledger_serialized_msync=led_ser,
            gain_share_headline=share_headline, gain_share_test=share_test,
            rank_corr=ac, rank_corr_interval=ic, ram_bytes=train_ram,
            cpu_us_per_decision=(rec.cpu_ns + ar_pred.cpu_ns) /
                                max(1, rec.n_decide + ar_pred.n_decide) / 1000.0,
            n_decide=rec.n_decide + ar_pred.n_decide,
            runtime_s=time.time() - t0,
        )
        print("VARIANT %-8s joint %.1f (pc-only %.1f, ratio %.4f)  tok/s %.2f (ser %.2f)  "
              "share %.3f/%.3f  rho %.3f  ram %.2fMB  cpu %.3fus  %.0fs" %
              (variant, joint, pc_only, ar["ratio"], led["tok_s"], led_ser["tok_s"],
               share_headline, share_test, (ic["rho"] if ic["rho"] is not None else 0),
               train_ram / 1e6,
               results["variants"][variant]["cpu_us_per_decision"],
               time.time() - t0))

    # ---- SABOTAGE: shuffled predictions (use best variant by test joint) ----
    best = min(results["variants"].items(), key=lambda kv: kv[1]["joint_test_phys"])[0]
    decay = results["variants"][best]["decay"]
    sab_pintervals = np.array([max(1.0, PRED_CACHE[(r[5], r[6])].get(i, 1000.0) - i)
                               for i, r in enumerate(reads)], dtype=np.float64)
    pc_pred = TemporalPred(variant=best, decay=decay, K=8)
    ar_pred = TemporalPred(variant=best, decay=decay, K=8)
    for i, r in enumerate(reads):
        if 0 <= cyc[i] < TRAIN_END:
            pred_for_expert(pc_pred, r[5], r[6], i)
    for ridx, (_, b, route, cyc_i) in enumerate(routes):
        if cyc_i < TRAIN_END:
            for key in dsets.get(route, ()):
                pred_for_expert(ar_pred, key[0], key[1], ridx)
    pc_pred.finish_train(); ar_pred.finish_train()
    fast_sab, ev_sab = pagecache_pred(reads, cyc, pc_pred, C_FLOOR,
                                      shuffle=sab_pintervals, seed=7)
    dp_s, sp_s, ev_s = phys_split_test(fast_sab, reads, cyc, ev_sab)
    pc_sab = dp_s + sp_s
    ar_sab = arena_pred(data, spans, ar_pred, shuffle=sab_pintervals, seed=7)
    joint_sab = dp_s * ar_sab["ratio"] + sp_s
    results["sabotage"] = dict(
        variant=best, pc_only_test_phys=pc_sab, joint_test_phys=joint_sab,
        arena_ratio=ar_sab["ratio"], ledger=ledger(joint_sab),
        note="each predicted interval replaced by a random draw from the "
             "predicted-interval distribution; ordering destroyed")
    print("SABOTAGE shuffled (%s) joint %.1f  pc-only %.1f  tok/s %.2f  vs best %.1f" %
          (best, joint_sab, pc_sab, ledger(joint_sab)["tok_s"],
           results["variants"][best]["joint_test_phys"]))

    if outpath:
        open(outpath, "w").write(json.dumps(results, indent=1))
        print("WROTE", outpath)


if __name__ == "__main__":
    main()
