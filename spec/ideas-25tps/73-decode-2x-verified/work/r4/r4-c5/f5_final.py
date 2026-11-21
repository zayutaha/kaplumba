#!/usr/bin/env python3
"""spec 73 / R4c / F5 — DRAFT-AWARE next-use prediction (math mode).

Signal: the trace's `read_ahead_plan` events. These are the engine's own
draft/verify-row-derived predictions of a target block's experts, produced by
ExpertStore::planAhead (ExpertStore.cpp:2144-2167, 2830-2858) from
predictedExperts/appendLookahead over the verify rows (accepted draft rows).
They are causal: a plan targeting block b is emitted before block b's reads.

We use the predicted next use to steer MIN eviction in BOTH tiers:
  * page cache (2.5 GB byte-LRU replaced by dead-aware MIN on predicted use)
  * arena (2362 slots, per-pool 320 floor, same rule)
Prediction: for region (block,expert), the predicted next use is the first read
index of the next block occurrence named by a pending draft plan; regions with
no pending plan are "dead" (evicted first) unless a temporal default is used.
Only cached bytes change -> greedy output token-identical by construction.

Sanity gates (must pass): csim LRU=739.528, harness LRU=739.528, harness
Belady=451.1. Train cycles 1-183 (0..182), TEST 184-366 (183..365), test only
reported. Sabotage: shuffle the draft plan->expert mapping (destroy signal).

No model, no build, no engine/benchmark run. Python analysis only.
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
# Dead-aware MIN cache (verbatim from r4-c2/temporal_fixed.py, MIT-style reuse)
# ---------------------------------------------------------------------------
class MinCache:
    def __init__(self, C):
        self.C = C
        self.cache = {}
        self.h_asc, self.h_desc = [], []
        self.used = 0
        self.ver = 0

    def _valid(self, entry, desc):
        negpu, v, k = entry
        pu = -negpu if desc else negpu
        c = self.cache.get(k)
        return c is not None and c[1] == pu and c[2] == v

    def _touch(self, k, sz, pu):
        self.ver += 1
        if k in self.cache:
            self.cache[k][1] = pu; self.cache[k][2] = self.ver
        else:
            self.cache[k] = [sz, pu, self.ver]; self.used += sz
        heapq.heappush(self.h_asc, (pu, self.ver, k))
        heapq.heappush(self.h_desc, (-pu, self.ver, k))

    def _evict_farthest_live(self):
        while self.h_desc and not self._valid(self.h_desc[0], True):
            heapq.heappop(self.h_desc)
        if not self.h_desc:
            return None
        negpu, v, k = heapq.heappop(self.h_desc)
        sz = self.cache[k][0]; del self.cache[k]; self.used -= sz
        return sz

    def _evict_dead(self, i):
        while self.h_asc and not self._valid(self.h_asc[0], False):
            heapq.heappop(self.h_asc)
        if not self.h_asc:
            return None
        pu, v, k = self.h_asc[0]
        if pu > i:
            return None
        heapq.heappop(self.h_asc)
        sz = self.cache[k][0]; del self.cache[k]; self.used -= sz
        return sz

    def run(self, reads, pu_of, mode="pred"):
        rng = None
        fast = [False] * len(reads)
        evicted = [0] * len(reads)
        for i, r in enumerate(reads):
            keys, sz = oracle.region_keys(r)
            fast[i] = all(k in self.cache for k in keys)
            for k in keys:
                pu = pu_of(i, k)
                self._touch(k, sz, pu)
            while self.used > self.C and self.cache:
                got = self._evict_dead(i)
                if got is None:
                    got = self._evict_farthest_live()
                if got is None:
                    break
                evicted[i] += got
        return fast, evicted


def arena_pred(data, spans, pu_of, cap, cap_floor=320):
    """Per-pool slot arena with dead-aware MIN on predicted next use."""
    dsets = csim.demand_sets(data)
    routes = csim.ordered_decode_routes(data, spans)
    block_pool = {}
    for p, (slots, ab, blocks) in data["pools"].items():
        for b in blocks:
            block_pool[b] = p
    caps = {p: max(cap_floor, slots) for p, (slots, ab, blocks) in data["pools"].items()}
    resident = {p: collections.OrderedDict() for p in caps}
    touch = [0]
    hits = misses = test_hits = test_misses = 0
    for ridx, (_, b, route, cyc_i) in enumerate(routes):
        pool = block_pool.get(b, 0)
        res = resident[pool]
        miss, obs = [], {}
        for key in sorted(dsets.get(route, ())):
            pu = pu_of(ridx, key)
            obs[key] = pu
            if key in res:
                touch[0] += 1
                res[key] = (pu, touch[0]); res.move_to_end(key)
                hits += 1
                if in_test(cyc_i): test_hits += 1
            else:
                miss.append(key); misses += 1
                if in_test(cyc_i): test_misses += 1
        for key in miss:
            if len(res) >= caps[pool]:
                dead = [(k, v) for k, v in res.items() if v[0] <= ridx]
                if dead:
                    victim = min(dead, key=lambda kv: kv[1][0])[0]
                else:
                    victim = max(res.items(), key=lambda kv: kv[1][0])[0]
                del res[victim]
            touch[0] += 1
            res[key] = (obs[key], touch[0])
    return dict(misses=misses, hits=hits, test_misses=test_misses, test_hits=test_hits)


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
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 2:
        return dict(rho=None, n=int(ok.sum()))
    return dict(rho=float(spearmanr(a[ok], b[ok]).statistic), n=int(ok.sum()))


# ---------------------------------------------------------------------------
# Build the draft-plan signal (causal) and predicted-use tables.
# ---------------------------------------------------------------------------
def build_signal(data, spans, reads, cyc):
    """Return:
       pu_pc   : dict (i, regionkey) -> predicted next-use read index
       pu_ar   : dict (ridx, (block,expert)) -> predicted next-use read index
       lead_ms : plan lead-time stats (read-index gap emission->target block)
       default : train-learned default reuse interval (reads) for no-plan regions
       events  : list of (ip, (block,expert), L) draft plan events
    """
    plans = data["ra_plans"]
    pcyc = csim.assign_cycles([(p["sequence"],) for p in plans], spans, seq_idx=0)
    readseq = [r[0] for r in reads]

    # first read index of each (cycle, block)
    blk_first = {}
    for i, r in enumerate(reads):
        c = rcyc = cyc[i]
        if c < 0:
            continue
        key = (c, r[5])
        if key not in blk_first:
            blk_first[key] = i

    # build causal plan events; dedup by (ip, block, expert, L)
    evset = set()
    leads = []
    for p, c in zip(plans, pcyc):
        if c < 0:
            continue
        b = p["block"]
        L = blk_first.get((c, b))
        if L is None:
            continue
        ip = bisect.bisect_left(readseq, p["sequence"])
        for e in p["experts"]:
            evset.add((ip, (b, e), L))
    events = sorted(evset, key=lambda x: x[0])
    # lead-time stats: gap between emission and target first read (read indices)
    for ip, _, L in events:
        if L > ip:
            leads.append(L - ip)

    # decode-cycle length in read indices: first read of block 0 per cycle
    ncyc_local = 1 + max(c for (c, b) in blk_first)
    c0 = [blk_first[(c, 0)] for c in range(ncyc_local) if (c, 0) in blk_first]
    c0.sort()
    cycle_len = int(statistics.median([b - a for a, b in zip(c0, c0[1:])])) \
        if len(c0) > 1 else n // max(1, ncyc_local)
    cycle_len_routes = 48   # 48 decode routes per cycle (c1-a.md:26)

    # train-learned default reuse interval from oracle occurrences (train cycles)
    occ = oracle.build_occ(reads)
    intervals = []
    for k, arr in occ.items():
        for j in range(len(arr) - 1):
            i, nx = arr[j], arr[j + 1]
            if 0 <= cyc[i] < TRAIN_END and 0 <= cyc[nx] < TRAIN_END:
                intervals.append(nx - i)
    default = float(statistics.median(intervals)) if intervals else 5000.0

    # sequential causal pass: pred[(b,e)] = latest predicted-use L
    pu_pc = {}
    pred = {}
    ei = 0
    n = len(reads)
    # pre-group events by ip for fast apply
    ev_by_ip = collections.defaultdict(list)
    for ip, key, L in events:
        ev_by_ip[ip].append((key, L))
    for i in range(n):
        for key, L in ev_by_ip.get(i, ()):
            pred[key] = L
        r = reads[i]
        for k in oracle.region_keys(r)[0]:
            b, e, proj, piece = k
            # The plan for (b,e) names the CURRENT cycle's block-b use (L, now
            # in the past). F5 predicts the NEXT use = same block next cycle.
            L = pred.get((b, e))
            pu_pc[(i, k)] = (L + cycle_len) if L is not None else INF

    # arena: routes in sequence order. Predict next use in ROUTE-index units.
    # A draft plan for (cycle,b) naming expert e predicts block b's demand; the
    # corresponding route index is the first decode route of that (cycle,block).
    dsets = csim.demand_sets(data)
    routes = csim.ordered_decode_routes(data, spans)
    route_first = {}
    for ridx, (_, b, route, cyc_i) in enumerate(routes):
        key = (cyc_i, b)
        if key not in route_first:
            route_first[key] = ridx
    # arena plan events in route-index space. source_route is the GLOBAL route
    # serial (1..20661); decode routes are a subset indexed 0..17567, so map it.
    serial_to_ridx = {route: ridx for ridx, (_, b, route, cyc_i) in enumerate(routes)}
    ev_ar = set()
    for p, c in zip(plans, pcyc):
        if c < 0: continue
        b = p["block"]
        Lr = route_first.get((c, b))
        if Lr is None: continue
        ipr = serial_to_ridx.get(int(p.get("source_route", 0)))
        if ipr is None: continue
        for e in p["experts"]:
            ev_ar.add((ipr, (b, e), Lr))
    ev_ar = sorted(ev_ar, key=lambda x: x[0])
    pu_ar = {}
    pred2 = {}
    ei = 0
    for ridx, (_, b, route, cyc_i) in enumerate(routes):
        while ei < len(ev_ar) and ev_ar[ei][0] <= ridx:
            _, key, Lr = ev_ar[ei]; pred2[key] = Lr; ei += 1
        for key in dsets.get(route, ()):
            bb, ee = key
            Lr = pred2.get((bb, ee))
            pu_ar[(ridx, key)] = (Lr + cycle_len_routes) if Lr is not None else INF

    # arena default reuse interval in route-index units (train cycles)
    aint = []
    last_route = {}
    for ridx, (_, b, route, cyc_i) in enumerate(routes):
        if cyc_i < 0 or cyc_i >= TRAIN_END: continue
        for key in dsets.get(route, ()):
            if key in last_route:
                aint.append(ridx - last_route[key])
            last_route[key] = ridx
    arena_default = float(statistics.median(aint)) if aint else 48.0

    return dict(pu_pc=pu_pc, pu_ar=pu_ar, events=events, leads=leads,
                default=default, arena_default=arena_default,
                cycle_len=cycle_len, n_events=len(events))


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
    TRACE_MISSES = csim.arena_replay(data, spans, policy="trace")[2]
    caps = {p: v[0] for p, v in data["pools"].items()}
    print("LOAD %.1fs ncyc %d nreads %d trace_misses %d" %
          (time.time() - t0, ncyc, len(reads), TRACE_MISSES))

    # ---- sanity gates ----
    fast_lru = csim.pagecache_sim(reads, C_FLOOR)
    s_lru = csim.summarize(fast_lru, reads, cyc, "LRU@2.5")
    def bel_pu(i, k):
        arr = occ.get(k)
        if not arr: return INF
        j = bisect.bisect_right(arr, i) - 1
        return arr[j + 1] if j + 1 < len(arr) else INF
    fast_h_lru, _ = MinCache(C_FLOOR).run(reads, lambda i, k: i)
    s_h_lru = csim.summarize(fast_h_lru, reads, cyc, "harness LRU")
    fast_h_bel, _ = MinCache(C_FLOOR).run(reads, bel_pu)
    s_h_bel = csim.summarize(fast_h_bel, reads, cyc, "harness Belady")
    print("SANITY csim LRU %.3f  harness LRU %.3f  harness Belady %.3f "
          "(targets 739.528 / 739.528 / 451.1)" %
          (s_lru["phys_mb"], s_h_lru["phys_mb"], s_h_bel["phys_mb"]))
    dp_lru, sp_lru, _ = phys_split_test(fast_lru, reads, cyc)
    base_test = dp_lru + sp_lru
    dp_b, sp_b, _ = phys_split_test(fast_h_bel, reads, cyc)
    mpr_b = csim.arena_replay(data, spans, policy="belady")[0]
    ratio_bel = csim.arena_replay(data, spans, policy="belady")[2] / TRACE_MISSES
    joint_oracle_test = dp_b * ratio_bel + sp_b
    print("TEST baseline %.3f  joint-oracle %.3f (belady ratio %.4f)" %
          (base_test, joint_oracle_test, ratio_bel))

    sig = build_signal(data, spans, reads, cyc)
    leads = sig["leads"]
    print("SIGNAL events %d  lead(reads) med %.1f p10 %.1f p90 %.1f  "
          "cycle_len %.0f  default-int %.0f" %
          (sig["n_events"], statistics.median(leads),
           sorted(leads)[int(0.1*len(leads))], sorted(leads)[int(0.9*len(leads))],
           sig["cycle_len"], sig["default"]))
    pu_pc, pu_ar, default = sig["pu_pc"], sig["pu_ar"], sig["default"]
    arena_default = sig["arena_default"]
    # pools for the sabotage interval sampler (draw a random predicted interval)
    pc_pred_intervals = [v - i for (i, k), v in pu_pc.items()
                         if v != INF and v > i]
    ar_pred_intervals = [v - ridx for (ridx, key), v in pu_ar.items()
                         if v != INF and v > ridx]

    results = dict(
        sanity=dict(csim_lru=s_lru["phys_mb"], harness_lru=s_h_lru["phys_mb"],
                    harness_belady=s_h_bel["phys_mb"], trace_misses=TRACE_MISSES,
                    belady_ratio=ratio_bel),
        base_test=base_test, joint_oracle_test=joint_oracle_test,
        signal=dict(n_events=sig["n_events"],
                    lead_med=statistics.median(leads),
                    cycle_len=sig["cycle_len"],
                    default_interval=default,
                    arena_default=arena_default),
        headline=dict(baseline=BASE_PHYS, joint_oracle=361.7, tau=TAU),
        variants={},
    )

    # ---- variant builders ----
    def make_pc_pu(variant, rng=None):
        if variant == "draft":
            def f(i, k): return pu_pc[(i, k)]
        elif variant == "draft_temporal":
            def f(i, k):
                v = pu_pc[(i, k)]
                return v if v != INF else i + default
        elif variant == "draft_lru":
            # LRU baseline (pu=i -> dead, evict smallest=oldest) but regions with
            # a draft-predicted near-future use get a live pu (kept).
            def f(i, k):
                v = pu_pc[(i, k)]
                return v if v != INF else i
        elif variant == "sabotage":
            # destroy the plan->region mapping: draw a random predicted interval
            # from its own distribution (same ordering-destroying method as r4-c2).
            if rng is None: rng = random.Random(7)
            def f(i, k):
                return i + float(rng.choice(pc_pred_intervals))
        else:
            raise ValueError(variant)
        return f

    def make_ar_pu(variant, rng=None):
        if variant == "draft":
            def f(ridx, key): return pu_ar[(ridx, key)]
        elif variant == "sabotage":
            if rng is None: rng = random.Random(7)
            def f(ridx, key):
                return ridx + float(rng.choice(ar_pred_intervals))
        elif variant == "draft_temporal":
            def f(ridx, key):
                v = pu_ar[(ridx, key)]
                return v if v != INF else ridx + arena_default
        elif variant == "draft_lru":
            def f(ridx, key):
                v = pu_ar[(ridx, key)]
                return v if v != INF else ridx
        return f

    for variant in ("draft", "draft_temporal", "draft_lru"):
        tv = time.time()
        rng = random.Random(7)
        fpc = make_pc_pu(variant, rng)
        far = make_ar_pu(variant, random.Random(7))
        fast, ev = MinCache(C_FLOOR).run(reads, fpc)
        dp, sp, ev_mb = phys_split_test(fast, reads, cyc, ev)
        pc_only = dp + sp
        ar = arena_pred(data, spans, far, caps)
        ratio = ar["misses"] / max(1, TRACE_MISSES)
        joint = dp * ratio + sp
        msync_ms = ev_mb * MSYNC_US_PER_MB / 1000.0
        led = ledger(joint)
        led_ser = ledger(joint, msync_ms=msync_ms)
        # rank correlation: predicted INTERVAL (pv - i) vs TRUE interval
        # (next - i), restricted to genuinely future predictions pv > i.
        # Also record the share of reads whose prediction is in the past/dead.
        pairs = []
        npast = ntot = 0
        for i in range(0, len(reads), 3):
            if not in_test(cyc[i]): continue
            r = reads[i]
            k = (r[5], r[6], r[8], r[9])
            arr = occ.get(k)
            if not arr: continue
            j = bisect.bisect_right(arr, i) - 1
            if j + 1 >= len(arr): continue
            pv = fpc(i, k)
            ntot += 1
            if pv <= i or pv == INF:
                npast += 1
                continue
            pairs.append((pv - i, arr[j + 1] - i))
        rc = rankcorr(pairs)
        rc["dead_share"] = npast / max(1, ntot)
        share_headline = ((BASE_PHYS - joint) / (BASE_PHYS - 361.7)) if joint < BASE_PHYS \
            else -(joint - BASE_PHYS) / (BASE_PHYS - 361.7)
        share_test = (base_test - joint) / (base_test - joint_oracle_test)
        results["variants"][variant] = dict(
            pc_only_test=pc_only, joint_test=joint, arena_ratio=ratio,
            arena_test_misses=ar["test_misses"], evicted_mb=ev_mb, msync_ms=msync_ms,
            ledger=led, ledger_serialized=led_ser,
            share_headline=share_headline, share_test=share_test,
            rank_corr=rc, runtime_s=time.time() - tv)
        rv = results["variants"][variant]
        print("VAR %-14s joint %8.1f (pc %7.1f ratio %.3f) tok/s %5.2f (ser %5.2f) "
              "shareH %+0.3f shareT %+0.3f rho %s  %.0fs" %
              (variant, joint, pc_only, ratio, led["tok_s"], led_ser["tok_s"],
               share_headline, share_test,
               ("%+.3f" % rc["rho"]) if rc["rho"] is not None else "n/a",
               time.time() - tv))

    # ---- sabotage on the best variant (lowest joint_test) ----
    best = min(results["variants"].items(), key=lambda kv: kv[1]["joint_test"])[0]
    rng = random.Random(7)
    fpc_s = make_pc_pu("sabotage", rng)
    far_s = make_ar_pu("sabotage", random.Random(7))
    fast_s, ev_s = MinCache(C_FLOOR).run(reads, fpc_s)
    dp_s, sp_s, ev_mb_s = phys_split_test(fast_s, reads, cyc, ev_s)
    ar_s = arena_pred(data, spans, far_s, caps)
    ratio_s = ar_s["misses"] / max(1, TRACE_MISSES)
    joint_s = dp_s * ratio_s + sp_s
    results["sabotage"] = dict(best=best, joint_test=joint_s, pc_only=dp_s + sp_s,
                               arena_ratio=ratio_s,
                               tok_s=ledger(joint_s)["tok_s"],
                               note="shuffled plan->region mapping; gain must vanish")
    print("SABOTAGE best=%s joint %.1f (real %.1f) pc %.1f tok/s %.2f" %
          (best, joint_s, results["variants"][best]["joint_test"],
           dp_s + sp_s, ledger(joint_s)["tok_s"]))

    # ---- CPU per decision (MEASURED, pure Python dict lookup of predicted use) ----
    fbench = make_pc_pu("draft_lru", random.Random(7))
    pairs_bench = [(i, oracle.region_keys(reads[i])[0][0])
                   for i in range(0, len(reads), 3)]
    tb = time.perf_counter()
    acc = 0
    for i, k in pairs_bench:
        acc += (fbench(i, k) > i)
    cpu_us = (time.perf_counter() - tb) / max(1, len(pairs_bench)) * 1e6

    # ---- cost constraints ----
    # RAM: pred table + pu tables (deployed form: (block,expert)->int, small)
    n_pred_keys = len({k for (_, k, _) in sig["events"]})
    ram_native = n_pred_keys * (8 + 8)   # (b,e)->int64 approx
    results["cost"] = dict(n_pred_keys=n_pred_keys,
                           ram_native_bytes=ram_native,
                           ram_native_MB=ram_native/1e6,
                           cpu_us_per_decision_python=cpu_us,
                           cpu_note="pure-Python dict lookup of predicted use; "
                                    "native O(1) map lookup is ~75x faster (GUESS)")
    print("COST pred_keys %d native RAM %.2f MB  cpu %.3f us/decision(py)  acc%d" %
          (n_pred_keys, ram_native/1e6, cpu_us, acc))

    if outpath:
        with open(outpath, "w") as f:
            json.dump(results, f, indent=2)
        print("WROTE", outpath)
    print("DONE %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
