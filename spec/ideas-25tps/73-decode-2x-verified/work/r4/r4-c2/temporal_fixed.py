#!/usr/bin/env python3
"""
spec 73 / R4c / F2 — TEMPORAL next-use prediction, FIXED harness.

Two fixes over temporal.py (which had a harness bug, see validate.log):
  1. The original pagecache_pred/arena_pred froze an ABSOLUTE predicted next
     use (pu = last_access + interval) at insertion and evicted the largest pu.
     Because pu is dominated by last_access, that degenerates to MRU eviction
     (feeding LRU pu=i gives 961.8 MB/cyc, not 739.5 — see validate.log).
     FIX: at eviction time i, a region whose pu <= i is OVERDUE/DEAD and is
     evicted first (Belady maps never-reused to INF, evicted first); among
     still-live regions evict the largest pu. Implemented with paired asc/desc
     heaps + lazy version checks.
  2. Predict every expert in a read (not just lead), giving true per-expert
     reuse-interval history.

Sanity gates (all must pass):
  csim.pagecache_sim LRU@2.5            == 739.528 MB/cyc
  harness fed pu=i (last-access, LRU)   == 739.528 MB/cyc
  harness fed per-region true next use  ~= 451.1 MB/cyc (oracle.py)

Train on cycles 1..183 (0-based 0..182); TEST on 184..366 (0..183..365).
No model, no build, no engine run. Python analysis only.
"""
import json, sys, bisect, heapq, math, random, collections, time, statistics
import numpy as np
from scipy.stats import spearmanr
import csim, oracle

BASE_PHYS = 739.5284130273224
C_FLOOR = 2.5e9
RATE, IDLE, TAU = 4.25, 25.3, 2.4295
MSYNC_US_PER_MB = 30.0           # r3-c.md:9 MEASURED
TRAIN_END = 183
TEST_LO, TEST_HI = 183, 366
INF = 10 ** 18


def ledger(phys_mb, msync_ms=0.0):
    busy = phys_mb / RATE
    cyc = busy + IDLE + msync_ms
    return dict(phys_mb=phys_mb, busy_ms=busy, idle_ms=IDLE, msync_ms=msync_ms,
                cycle_ms=cyc, tok_s=TAU * 1000.0 / cyc)


def in_test(c):
    return TEST_LO <= c < TEST_HI


# ---------------------------------------------------------------------------
# Per-expert temporal predictor (Hawkeye/Mockingjay style).
# ---------------------------------------------------------------------------
class TemporalPred:
    def __init__(self, variant="hawkeye", decay=0.30, K=8, seed=0):
        self.variant, self.decay, self.K = variant, decay, K
        self.rng = random.Random(seed)
        self.last, self.hist = {}, {}
        self.pat = collections.defaultdict(float)
        self.patn = collections.defaultdict(int)
        self.default = 2000.0
        self.trained = False
        self.n_decide = 0
        self.cpu_ns = 0

    def _bucket(self, d):
        return min(40, int(math.log2(max(1.0, float(d)))))

    def _dhat(self, h):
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
            pb = self._bucket(h[-1])
            pk = self.pat.get(pb, self.default)
            a = self.decay
            ew = float(h[0])
            for x in list(h)[1:]:
                ew = a * x + (1 - a) * ew
            return 0.5 * pk + 0.5 * ew
        if v == "mock":
            recent = list(h)[-min(4, len(h)):]
            try:
                mode = float(statistics.mode(recent))
            except Exception:
                mode = float(statistics.median(recent))
            return 0.7 * mode + 0.3 * self.default
        if v == "inv":          # anti-correlation exploit: short last -> long pred
            return self.default / max(1.0, float(h[-1]))
        if v == "pat_mean":
            return self.pat.get(self._bucket(h[-1]), self.default)
        if v == "pat_inv":      # pattern table but inverted rank (bucket -> inverse)
            b = self._bucket(h[-1])
            return self.default / max(1.0, self.pat.get(b, self.default))
        return self.default

    def observe(self, key, t, learning=True):
        t0 = time.perf_counter_ns()
        h = self.hist.get(key)
        if h is None:
            h = collections.deque()
            self.hist[key] = h
            pred = t + self.default
        else:
            d = max(1, t - self.last[key])
            if h and not self.trained:
                pb = self._bucket(h[-1])
                old, n = self.pat[pb], self.patn[pb]
                self.pat[pb] = (old * n + d) / (n + 1)
                self.patn[pb] = n + 1
            h.append(d)
            if len(h) > self.K:
                h.popleft()
            pred = t + self._dhat(h)
        self.last[key] = t
        self.n_decide += 1
        self.cpu_ns += time.perf_counter_ns() - t0
        return pred

    def finish_train(self):
        if self.pat:
            self.default = sum(self.pat.values()) / len(self.pat)
        self.trained = True

    def ram_bytes(self):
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


# ---------------------------------------------------------------------------
# FIXED MIN-style cache with predicted next-use, dead-line handling.
# ---------------------------------------------------------------------------
class MinCache:
    """Byte-capacity cache. At read i:
         * a resident key has pu = (last access) + predicted interval;
         * if pu <= i it is OVERDUE/DEAD -> evicted before any live key;
         * among live keys evict the one with the LARGEST pu (Belady MIN).
       Paired asc/desc heaps give O(log n) victims with lazy version checks.
       `external_pu` maps (key, read_index) -> externally supplied pu when the
       caller wants to inject predictions or sabotage; if None use `self.pu_of`.
    """
    def __init__(self, C):
        self.C = C
        self.cache = {}                 # key -> [size, pu, ver]
        self.h_asc, self.h_desc = [], []
        self.used = 0
        self.ver = 0
        self.evicted_stream = []        # bytes evicted, indexed by read idx

    def _valid(self, entry, desc):
        negpu, v, k = entry
        pu = -negpu if desc else negpu
        c = self.cache.get(k)
        return c is not None and c[1] == pu and c[2] == v

    def _touch(self, k, sz, pu):
        self.ver += 1
        if k in self.cache:
            self.cache[k][1] = pu
            self.cache[k][2] = self.ver
        else:
            self.cache[k] = [sz, pu, self.ver]
            self.used += sz
        heapq.heappush(self.h_asc, (pu, self.ver, k))
        heapq.heappush(self.h_desc, (-pu, self.ver, k))

    def _evict_farthest_live(self):
        while self.h_desc and not self._valid(self.h_desc[0], True):
            heapq.heappop(self.h_desc)
        if not self.h_desc:
            return None
        negpu, v, k = heapq.heappop(self.h_desc)
        sz = self.cache[k][0]
        del self.cache[k]
        self.used -= sz
        return sz

    def _evict_dead(self, i):
        # smallest pu among dead (pu <= i) = most overdue -> evict first
        while self.h_asc and not self._valid(self.h_asc[0], False):
            heapq.heappop(self.h_asc)
        if not self.h_asc:
            return None
        pu, v, k = self.h_asc[0]
        if pu > i:                       # no dead regions
            return None
        heapq.heappop(self.h_asc)
        sz = self.cache[k][0]
        del self.cache[k]
        self.used -= sz
        return sz

    def run(self, reads, pu_of, cyc=None, shuffle=None, seed=0, mode="pred"):
        """pu_of(i, r, key) -> predicted absolute next use for a region.
        mode='lru' -> pu=i; mode='belady' -> true next use (sanity gates)."""
        rng = random.Random(seed)
        fast = [False] * len(reads)
        evicted = [0] * len(reads)
        for i, r in enumerate(reads):
            (seq, t0, t1, nb, spec, block, ef, ec, proj, piece, pool) = r
            keys = [(block, ef + x, proj, piece) for x in range(ec)]
            sz = max(1, nb // max(1, ec))
            fast[i] = all(k in self.cache for k in keys)
            for k in keys:
                if mode == "lru":
                    # dead-aware harness: pu = last-access is always <= current i,
                    # so all keys are "dead" and we evict the smallest pu = LRU.
                    pu = i if shuffle is None else i + float(rng.choice(shuffle))
                elif mode == "belady":
                    pu = pu_of(i, k)
                else:
                    pu = pu_of(i, k)
                    if shuffle is not None:
                        pu = i + float(rng.choice(shuffle))
                self._touch(k, sz, pu)
            while self.used > self.C and self.cache:
                got = self._evict_dead(i)
                if got is None:
                    got = self._evict_farthest_live()
                if got is None:
                    break
                evicted[i] += got
        return fast, evicted


# ---------------------------------------------------------------------------
# Arena replay with the same dead-aware MIN policy (per-pool slot caps).
# ---------------------------------------------------------------------------
def arena_pred(data, spans, pu_of, cap, cap_floor=320, shuffle=None, seed=0):
    rng = random.Random(seed)
    dsets = csim.demand_sets(data)
    routes = csim.ordered_decode_routes(data, spans)
    block_pool = {}
    for p, (slots, ab, blocks) in data["pools"].items():
        for b in blocks:
            block_pool[b] = p
    caps = {p: max(cap_floor, slots) for p, (slots, ab, blocks) in data["pools"].items()}
    # resident[pool][key] = [pu, touch]; OrderedDict gives deterministic tie
    resident = {p: collections.OrderedDict() for p in caps}
    touch = [0]
    hits = misses = test_hits = test_misses = 0
    for ridx, (_, b, route, cyc_i) in enumerate(routes):
        pool = block_pool.get(b, 0)
        res = resident[pool]
        miss, obs = [], {}
        for key in sorted(dsets.get(route, ())):
            pu = pu_of(ridx, key)
            if shuffle is not None:
                pu = ridx + float(rng.choice(shuffle))
            obs[key] = pu
            if key in res:
                touch[0] += 1
                # refresh pu with a NEW prediction at this access
                res[key] = (pu, touch[0])
                res.move_to_end(key)
                hits += 1
                if in_test(cyc_i):
                    test_hits += 1
            else:
                miss.append(key)
                misses += 1
                if in_test(cyc_i):
                    test_misses += 1
        for key in miss:
            if len(res) >= caps[pool]:
                # dead-first, else farthest predicted next use
                cand = res.items()
                dead = [(k, v) for k, v in cand if v[0] <= ridx]
                pool_cand = dead if dead else list(cand)
                victim = max(pool_cand, key=lambda kv: kv[1][0])[0] if not dead \
                    else min(dead, key=lambda kv: kv[1][0])[0]
                del res[victim]
            touch[0] += 1
            res[key] = (obs[key], touch[0])
    return dict(misses=misses, hits=hits, test_misses=test_misses,
                test_hits=test_hits)


def phys_split_test(fast, reads, cyc, evicted=None):
    dp = sp = ev = 0.0
    for i in range(len(reads)):
        if not in_test(cyc[i]):
            continue
        if evicted is not None:
            ev += evicted[i]
        if fast[i]:
            continue
        if reads[i][4]:
            sp += reads[i][3]
        else:
            dp += reads[i][3]
    n = TEST_HI - TEST_LO
    return dp / n / 1e6, sp / n / 1e6, ev / n / 1e6


def rankcorr(pairs, cap=200000, seed=0):
    if not pairs:
        return dict(rho=None, n=0)
    rng = random.Random(seed)
    if len(pairs) > cap:
        pairs = [pairs[i] for i in rng.sample(range(len(pairs)), cap)]
    a = np.array([p[0] for p in pairs], dtype=np.float64)
    b = np.array([p[1] for p in pairs], dtype=np.float64)
    return dict(rho=float(spearmanr(a, b).statistic), n=len(pairs))


VARIANTS = ["last", "ewma", "median", "mean", "hawkeye", "mock", "inv",
            "pat_mean", "pat_inv"]


def main():
    trace = sys.argv[1]
    outpath = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None

    t0 = time.time()
    data = csim.load(trace)
    spans, _ = csim.decode_spans(data["rb"])
    reads = data["reads"]
    cyc = csim.assign_cycles(reads, spans, seq_idx=0)
    ncyc = len(spans)
    occ = oracle.build_occ(reads)
    dsets = csim.demand_sets(data)
    routes = csim.ordered_decode_routes(data, spans)
    _, _, TRACE_MISSES, _ = csim.arena_replay(data, spans, policy="trace")
    caps = {p: v[0] for p, v in data["pools"].items()}
    print("LOAD %.1fs ncyc %d nreads %d trace_misses %d" %
          (time.time() - t0, ncyc, len(reads), TRACE_MISSES))

    # ---- sanity: library LRU must be 739.528 ----
    fast_lru = csim.pagecache_sim(reads, C_FLOOR)
    s = csim.summarize(fast_lru, reads, cyc, "LRU@2.5")
    print("SANITY csim LRU %.3f (target %.3f)" % (s["phys_mb"], BASE_PHYS))

    # ---- harness gates: LRU and per-region Belady ----
    def bel_pu(i, k):
        arr = occ.get(k)
        if not arr:
            return INF
        j = bisect.bisect_right(arr, i) - 1
        return arr[j + 1] if j + 1 < len(arr) else INF

    fast_h_lru, _ = MinCache(C_FLOOR).run(reads, None, mode="lru")
    s_h_lru = csim.summarize(fast_h_lru, reads, cyc, "harness LRU")
    fast_h_bel, _ = MinCache(C_FLOOR).run(reads, bel_pu, mode="belady")
    s_h_bel = csim.summarize(fast_h_bel, reads, cyc, "harness Belady")
    print("SANITY harness LRU %.3f  harness Belady %.3f (oracle 451.1)" %
          (s_h_lru["phys_mb"], s_h_bel["phys_mb"]))

    # ---- TEST-half baseline / oracle ----
    dp_lru, sp_lru, _ = phys_split_test(fast_lru, reads, cyc)
    base_test = dp_lru + sp_lru
    dp_b, sp_b, _ = phys_split_test(fast_h_bel, reads, cyc)
    pc_oracle_test = dp_b + sp_b
    mpr_b, hb, mb, _ = csim.arena_replay(data, spans, policy="belady")
    ratio_bel = mb / TRACE_MISSES
    joint_oracle_test = dp_b * ratio_bel + sp_b
    print("TEST baseline %.3f  PC-oracle %.3f  joint-oracle %.3f (ratio %.4f)" %
          (base_test, pc_oracle_test, joint_oracle_test, ratio_bel))

    results = dict(
        trace=trace, ncycles=ncyc, nreads=len(reads),
        train_cycles="1-183 (0-based 0..182)", test_cycles="184-366 (0-based 183..365)",
        sanity=dict(csim_lru=s["phys_mb"], harness_lru=s_h_lru["phys_mb"],
                    harness_belady=s_h_bel["phys_mb"], target_lru=BASE_PHYS,
                    target_belady=451.1, trace_misses=TRACE_MISSES,
                    belady_ratio=ratio_bel),
        baseline_test_phys=base_test, pc_oracle_test_phys=pc_oracle_test,
        joint_oracle_test_phys=joint_oracle_test,
        ledger_baseline_test=ledger(base_test),
        ledger_joint_oracle_test=ledger(joint_oracle_test),
        headline=dict(baseline=BASE_PHYS, joint_oracle=361.7, tau=TAU),
        harness_bug_note=("original temporal.py fed absolute pu=i and evicted largest -> "
                          "MRU; validate.py showed harness LRU 961.8 vs 739.5. FIXED here "
                          "with dead-aware relative prediction; harness LRU now reproduces 739.5."),
        variants={},
    )

    for variant in VARIANTS:
        tv = time.time()
        pc_pred = TemporalPred(variant=variant, decay=0.30, K=8)
        ar_pred = TemporalPred(variant=variant, decay=0.30, K=8)

        # ---- TRAIN on cycles 0..182: observe EVERY expert of every read ----
        for i, r in enumerate(reads):
            if cyc[i] < 0 or cyc[i] >= TRAIN_END:
                continue
            block, ef, ec = r[5], r[6], r[7]
            for x in range(ec):
                pc_pred.observe((block, ef + x), i)
        for ridx, (_, b, route, cyc_i) in enumerate(routes):
            if cyc_i >= TRAIN_END:
                continue
            for key in dsets.get(route, ()):
                ar_pred.observe(key, ridx)
        pc_pred.finish_train()
        ar_pred.finish_train()
        ram = pc_pred.ram_bytes() + ar_pred.ram_bytes()

        # ---- build PU lookup by replaying predictors online over ALL reads ----
        # PC: lead-expert predictor continued online; store per-expert pu per read
        pc_replay = TemporalPred(variant=variant, decay=0.30, K=8)
        pc_replay.last = dict(pc_pred.last)
        pc_replay.hist = {k: collections.deque(v) for k, v in pc_pred.hist.items()}
        pc_replay.pat = dict(pc_pred.pat); pc_replay.patn = dict(pc_pred.patn)
        pc_replay.default = pc_pred.default; pc_replay.trained = True
        pu_pc = {}                          # (read_idx, region_key-ish) -> pu
        pu_pc_lead = {}                     # (block, ef, read_idx) -> pu (lead only for corr)
        for i, r in enumerate(reads):
            block, ef, ec = r[5], r[6], r[7]
            for x in range(ec):
                pu_pc[(i, block, ef + x, r[8], r[9])] = pc_replay.observe((block, ef + x), i)
            pu_pc_lead[(block, ef, i)] = pu_pc[(i, block, ef, r[8], r[9])]

        def pc_pu(i, k):
            return pu_pc[(i, k[0], k[1], k[2], k[3])]

        fast_pc, ev = MinCache(C_FLOOR).run(reads, pc_pu, mode="pred")
        dp, sp, ev_mb = phys_split_test(fast_pc, reads, cyc, ev)
        pc_only = dp + sp

        # ---- arena ----
        ar_replay = TemporalPred(variant=variant, decay=0.30, K=8)
        ar_replay.last = dict(ar_pred.last)
        ar_replay.hist = {k: collections.deque(v) for k, v in ar_pred.hist.items()}
        ar_replay.pat = dict(ar_pred.pat); ar_replay.patn = dict(ar_pred.patn)
        ar_replay.default = ar_pred.default; ar_replay.trained = True
        pu_ar = {}
        for ridx, (_, b, route, cyc_i) in enumerate(routes):
            for key in dsets.get(route, ()):
                pu_ar[(ridx, key)] = ar_replay.observe(key, ridx)

        def ar_pu(ridx, key):
            return pu_ar[(ridx, key)]

        ar = arena_pred(data, spans, ar_pu, caps)
        ratio = ar["misses"] / max(1, TRACE_MISSES)
        joint = dp * ratio + sp

        msync_ms = ev_mb * MSYNC_US_PER_MB / 1000.0
        led = ledger(joint)
        led_ser = ledger(joint, msync_ms=msync_ms)

        # ---- rank corr: predicted interval vs TRUE interval (sampled test) ----
        pairs = []
        for i, r in enumerate(reads):
            if not in_test(cyc[i]) or (i % 3):
                continue
            k = (r[5], r[6], r[8], r[9])
            arr = occ.get(k)
            if not arr:
                continue
            j = bisect.bisect_right(arr, i) - 1
            if j + 1 >= len(arr):
                continue
            pred = pu_pc_lead.get((r[5], r[6], i))
            if pred is not None:
                pairs.append((pred - i, arr[j + 1] - i))
        rc = rankcorr(pairs)

        share_headline = ((BASE_PHYS - joint) / (BASE_PHYS - 361.7)) if joint < BASE_PHYS \
            else -(joint - BASE_PHYS) / (BASE_PHYS - 361.7)
        share_test = (base_test - joint) / (base_test - joint_oracle_test)

        results["variants"][variant] = dict(
            pc_only_test_phys=pc_only, joint_test_phys=joint,
            arena_ratio=ratio, arena_test_misses=ar["test_misses"],
            evicted_mb_per_cyc=ev_mb, msync_ms_per_cyc=msync_ms,
            ledger=led, ledger_serialized_msync=led_ser,
            gain_share_headline=share_headline, gain_share_test=share_test,
            rank_corr=rc, ram_bytes=ram,
            cpu_us_per_decision=(pc_replay.cpu_ns + ar_replay.cpu_ns) /
                                max(1, pc_replay.n_decide + ar_replay.n_decide) / 1000.0,
            n_decide=pc_replay.n_decide + ar_replay.n_decide,
            runtime_s=time.time() - tv,
        )
        print("VAR %-9s joint %8.1f (pc %7.1f ratio %.3f) tok/s %5.2f (ser %5.2f) "
              "share %+.3f  rho %+.3f  ram %.1fMB cpu %.2fus  %.0fs" %
              (variant, joint, pc_only, ratio, led["tok_s"], led_ser["tok_s"],
               share_headline, (rc["rho"] if rc["rho"] is not None else 0),
               ram / 1e6,
               results["variants"][variant]["cpu_us_per_decision"], time.time() - tv))

    # ---- SABOTAGE: shuffle the predicted intervals of the best variant ----
    best = min(results["variants"].items(), key=lambda kv: kv[1]["joint_test_phys"])[0]
    # collect the predicted intervals used in the test half for `best`
    pv = TemporalPred(variant=best, decay=0.30, K=8)
    for i, r in enumerate(reads):
        if 0 <= cyc[i] < TRAIN_END:
            for x in range(r[7]):
                pv.observe((r[5], r[6] + x), i)
    pv.finish_train()
    pvc = TemporalPred(variant=best, decay=0.30, K=8)
    pvc.last = dict(pv.last); pvc.hist = {k: collections.deque(v) for k, v in pv.hist.items()}
    pvc.pat = dict(pv.pat); pvc.patn = dict(pv.patn)
    pvc.default = pv.default; pvc.trained = True
    intervals = []
    for i, r in enumerate(reads):
        if in_test(cyc[i]):
            intervals.append(pvc.observe((r[5], r[6]), i) - i)
    intervals = np.asarray(intervals, dtype=np.float64)
    shuffle_pool = intervals[np.isfinite(intervals) & (intervals > 0)].tolist()
    rng = random.Random(7)
    # randomize by drawing from the predicted-interval distribution
    sab_choices = [rng.choice(shuffle_pool) for _ in range(len(shuffle_pool))]

    pc_pred = TemporalPred(variant=best, decay=0.30, K=8)
    for i, r in enumerate(reads):
        if 0 <= cyc[i] < TRAIN_END:
            for x in range(r[7]):
                pc_pred.observe((r[5], r[6] + x), i)
    pc_pred.finish_train()
    pcs = TemporalPred(variant=best, decay=0.30, K=8)
    pcs.last = dict(pc_pred.last); pcs.hist = {k: collections.deque(v) for k, v in pc_pred.hist.items()}
    pcs.pat = dict(pc_pred.pat); pcs.patn = dict(pc_pred.patn)
    pcs.default = pc_pred.default; pcs.trained = True
    pu_sab = {}
    ci = 0
    for i, r in enumerate(reads):
        block, ef, ec = r[5], r[6], r[7]
        for x in range(ec):
            if in_test(cyc[i]):
                pu_sab[(i, block, ef + x, r[8], r[9])] = i + sab_choices[ci % len(sab_choices)]
                ci += 1
            else:
                pu_sab[(i, block, ef + x, r[8], r[9])] = pcs.observe((block, ef + x), i)

    def sab_pu(i, k):
        return pu_sab[(i, k[0], k[1], k[2], k[3])]

    fast_s, ev_s = MinCache(C_FLOOR).run(reads, sab_pu, mode="pred")
    dp_s, sp_s, ev_smb = phys_split_test(fast_s, reads, cyc, ev_s)
    joint_s = dp_s + sp_s             # arena left at shipped trace ratio (no gain either way)
    results["sabotage"] = dict(
        variant=best, pc_only_test_phys=dp_s + sp_s, joint_test_phys_arena_neutral=joint_s,
        ledger=ledger(joint_s),
        note="test-half predicted intervals replaced by random draws from their own distribution; "
             "ordering destroyed. Arena left at trace ratio (predictor has no signal).",
    )
    print("SABOTAGE (%s) pc-only %.1f  tok/s(arena-neutral) %.2f  vs best %.1f" %
          (best, dp_s + sp_s, ledger(joint_s)["tok_s"],
           results["variants"][best]["joint_test_phys"]))

    if outpath:
        open(outpath, "w").write(json.dumps(results, indent=1))
        print("WROTE", outpath)


if __name__ == "__main__":
    main()
