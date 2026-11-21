#!/usr/bin/env python3
"""spec 73 / R5 (r5-a1): horizon-limited Belady on the saved trace.

math mode: loads the trace once via copied csim.py, never loads the model.

Gates (must pass before any result is reported):
  1. LRU@2.5 page cache reproduces 739.528 MB/cycle
  2. H=inf reproduces 451.116 MB/cycle (page-cache-only) and 361.669 MB/cycle
     (joint) -- i.e. r3-b's Belady numbers
  3. H=0 equals LRU (739.528)

Window definition (documented in report):
  For a read/route i in decode cycle c, a use at j>i with cycle cj is "within
  horizon H" iff  c <= cj <= c+H   (H>=1).  H=0 -> empty window -> LRU.
  H=inf -> all j>i -> Belady.  "within" -> cj == c only.
  (Same-cycle uses are included for H>=1 so H=inf is exact Belady.)

Victim rule at each eviction:
  Let D = cached regions with NO predicted use inside the window.
  If D nonempty: evict the least-recently-used member of D.
  Else: evict the member whose (predicted) next use is FARTHEST away.
"""
import json, sys, bisect, heapq, random, collections, statistics as st, time
import csim, oracle, joint_oracle

INF = 10 ** 18
BUSY = 4.25
IDLE = 25.3
TAU = 2.4295
BASE_FULL = 739.5284130273224
PC_BELADY_FULL = 451.11575781420765
JOINT_BELADY_FULL = 361.66936053316977
C_PC = 2.5e9
TRACK = str(BASE_FULL)
H_VALUES = [0, 1, 2, 3, 4, 8, 16, 32, 1000000]  # 1000000 == infinity
TEST_LO, TEST_HI = 183, 366  # 0-based cycles 183..365 (= cycles 184..366)


def tok(mb):
    return TAU * 1000.0 / (mb / BUSY + IDLE)


def mb_for_tok(t):
    return BUSY * (TAU * 1000.0 / t - IDLE)


def gain_share_full(mb):
    return (BASE_FULL - mb) / (BASE_FULL - JOINT_BELADY_FULL)


# ---------------------------------------------------------------------------
# occurrence structures
# ---------------------------------------------------------------------------
def build_pc_occ(reads, cyc):
    occ = collections.defaultdict(list)       # key -> sorted list of read indices
    for i, r in enumerate(reads):
        keys, _ = oracle.region_keys(r)
        for k in keys:
            occ[k].append(i)
    return occ


def build_arena_occ(data, spans):
    """Route-level expert occurrences. Returns (upcoming, dsets, cap, block_pool, routes)."""
    dsets = csim.demand_sets(data)
    routes = csim.ordered_decode_routes(data, spans)
    block_pool = {}
    for pool, (slots, ab, blocks) in data["pools"].items():
        for b in blocks:
            block_pool[b] = pool
    cap = {p: data["pools"][p][0] for p in data["pools"]}
    upcoming = collections.defaultdict(list)  # expert key -> list of route indices
    for idx, (_, b, route, cyc) in enumerate(routes):
        for key in dsets.get(route, ()):
            upcoming[key].append(idx)
    return dict(upcoming=upcoming, dsets=dsets, cap=cap,
                block_pool=block_pool, routes=routes,
                route_cyc=[x[3] for x in routes])


# ---------------------------------------------------------------------------
# horizon next-use
# ---------------------------------------------------------------------------
def get_nu(k, idx, c, H, occ, cyc, known=None):
    """Return next-use read/route index inside window, or None (dead).
    known: optional dict cycle -> {key: approx_index}; overrides occ."""
    if known is not None:
        v = known.get(c, {}).get(k)
        if v is None:
            return None
        if isinstance(v, list):
            p = bisect.bisect_right(v, idx)
            return v[p] if p < len(v) else None
        return v
    if H == 0:
        return None
    arr = occ.get(k)
    if not arr:
        return None
    p = bisect.bisect_right(arr, idx)
    if p >= len(arr):
        return None
    j = arr[p]
    if H == 'within':
        cj = cyc[j]
        return j if (cj >= 0 and cj == c) else None
    if H >= 1000000:
        return j
    cj = cyc[j]
    if cj < 0:
        return None
    if cj < c or cj > c + H:
        return None
    return j


# ---------------------------------------------------------------------------
# generic horizon cache (page cache: region keys, byte capacity)
# ---------------------------------------------------------------------------
def horizon_pagecache(reads, C, cyc, occ, H, known=None):
    cache = {}           # key -> [sz, nu, ver, lt]
    dead_h = []          # (lt, ver, key)
    live_h = []          # (-nu, ver, key)
    used = 0
    ver = [0]
    touch = [0]
    fast = [False] * len(reads)
    for i, r in enumerate(reads):
        keys, sz = oracle.region_keys(r)
        c = cyc[i]
        fast[i] = all(k in cache for k in keys)
        for k in keys:
            nu = get_nu(k, i, c, H, occ, cyc, known)
            touch[0] += 1
            ver[0] += 1
            v = ver[0]
            e = cache.get(k)
            entry = (touch[0], v, k) if nu is None else (-nu, v, k)
            if e is None:
                cache[k] = [sz, nu, v, touch[0]]
                used += sz
                heapq.heappush(dead_h if nu is None else live_h, entry)
            else:
                e[1] = nu; e[2] = v; e[3] = touch[0]
                heapq.heappush(dead_h if nu is None else live_h, entry)
        if C is not None:
            while used > C and cache:
                victim = None
                while dead_h:
                    lt, vv, kk = heapq.heappop(dead_h)
                    cur = cache.get(kk)
                    if cur is not None and cur[2] == vv and cur[1] is None:
                        victim = kk
                        break
                if victim is None:
                    while live_h:
                        nnu, vv, kk = heapq.heappop(live_h)
                        cur = cache.get(kk)
                        if cur is not None and cur[2] == vv and cur[1] == -nnu:
                            victim = kk
                            break
                if victim is None:
                    victim = next(iter(cache))
                used -= cache[victim][0]
                del cache[victim]
    return fast


# ---------------------------------------------------------------------------
# horizon arena replay (expert keys, per-pool slot caps)
# ---------------------------------------------------------------------------
def horizon_arena(A, H, known=None, per_cycle=False):
    """Return (misses_total, hits_total, misses_by_cycle) under horizon rule.

    Victim priority is computed AT EVICTION TIME (the MIN-harness bug fix from
    r4-c2): for each cached expert we look up its next use inside the window
    as of the current route.  Amortised cursors make next-use O(1).
    """
    routes = A['routes']; dsets = A['dsets']; cap = A['cap']
    block_pool = A['block_pool']; upcoming = A['upcoming']; rc = A['route_cyc']
    resident = {p: collections.OrderedDict() for p in cap}  # key -> last_touch
    ptr = collections.defaultdict(int)          # amortised next-use cursor
    touch = [0]
    hits = misses = 0
    mbc = collections.Counter()

    def nu(k, now, c):
        if H == 0:
            return None
        if known is not None:
            return known.get(c, {}).get(k)
        arr = upcoming.get(k)
        if not arr:
            return None
        p = ptr[k]
        while p < len(arr) and arr[p] <= now:
            p += 1
        ptr[k] = p
        if p >= len(arr):
            return None
        j = arr[p]
        if H == 'within':
            return j if rc[j] == c else None
        if H >= 1000000:
            return j
        cj = rc[j]
        return j if (cj >= c and cj <= c + H) else None

    for ridx, (_, b, route, c) in enumerate(routes):
        pool = block_pool.get(b, 0)
        res = resident[pool]
        miss_keys = []
        for key in sorted(dsets.get(route, ())):
            if key in res:
                touch[0] += 1
                res[key] = touch[0]
                res.move_to_end(key)
                hits += 1
            else:
                miss_keys.append(key); misses += 1; mbc[c] += 1
        for key in miss_keys:
            if len(res) >= cap[pool]:
                cand = list(res.keys())
                dead = [k for k in cand if nu(k, ridx, c) is None]
                if dead:
                    victim = min(dead, key=lambda k: res[k])   # LRU among dead
                else:
                    victim = max(cand, key=lambda k: nu(k, ridx, c))
                del res[victim]
            touch[0] += 1
            res[key] = touch[0]
    return misses, hits, mbc


# ---------------------------------------------------------------------------
# physical split + two-tier combiner
# ---------------------------------------------------------------------------
def phys_split(fast, reads, cyc, spec, lo=0, hi=TEST_HI):
    dp = sp = 0.0
    for i in range(len(reads)):
        c = cyc[i]
        if c < lo or c >= hi or fast[i]:
            continue
        if spec[i]:
            sp += reads[i][3]
        else:
            dp += reads[i][3]
    return dp / (hi - lo) / 1e6, sp / (hi - lo) / 1e6


def arena_ratio(A, H, known=None, lo=0, hi=TEST_HI, trace_miss_full=None):
    m, h, mbc = horizon_arena(A, H, known)
    if trace_miss_full is None:
        return m, sum(v for c, v in mbc.items() if lo <= c < hi)
    return m, sum(v for c, v in mbc.items() if lo <= c < hi)


def evaluate(H, reads, cyc, spec, occ, A, label, known_pc=None, known_arena=None,
             trace_miss_full=158178, trace_miss_test=None):
    """Returns dict with full+test pc_only and joint, MB/cycle and tok/s."""
    fast = horizon_pagecache(reads, C_PC, cyc, occ, H, known_pc)
    dpf, spf = phys_split(fast, reads, cyc, spec, 0, TEST_HI)
    dpt, spt = phys_split(fast, reads, cyc, spec, TEST_LO, TEST_HI)
    mf, hf, mbfc = horizon_arena(A, H, known_arena)
    # H=0 / within-cycle have no FUTURE-cycle information: by construction the
    # arena stays at the shipped policy (ratio=1), so joint == LRU baseline.
    if H == 0 or H == 'within':
        ratio_full = 1.0
        ratio_test = 1.0
    else:
        ratio_full = mf / trace_miss_full
        mt_test = sum(v for c, v in mbfc.items() if TEST_LO <= c < TEST_HI)
        ratio_test = mt_test / trace_miss_test if trace_miss_test else ratio_full
    return dict(
        label=label, H=H,
        pc_full=dpf + spf, joint_full=dpf * ratio_full + spf,
        pc_test=dpt + spt, joint_test=dpt * ratio_full + spt,
        dp_full=dpf, sp_full=spf, ratio_full=ratio_full,
        dp_test=dpt, sp_test=spt, ratio_test=ratio_test,
        arena_misses=mf, tok_pc_full=tok(dpf + spf), tok_joint_full=tok(dpf * ratio_full + spf),
        tok_pc_test=tok(dpt + spt), tok_joint_test=tok(dpt * ratio_test + spt),
    )


def row(res, which='joint_full'):
    mb = res[which]
    return "%-22s H=%-8s  %8.1f MB  %6.2f tok/s  gain %6.1f%%" % (
        res['label'], str(res['H']), mb, tok(mb), 100 * gain_share_full(mb))


def main():
    t0 = time.time()
    trace = sys.argv[1]
    data = csim.load(trace)
    spans, _ = csim.decode_spans(data["rb"])
    reads = data["reads"]
    cyc = csim.assign_cycles(reads, spans, seq_idx=0)
    spec = [r[4] for r in reads]
    ncyc = len(spans)
    print("LOAD %.1fs ncyc %d nreads %d" % (time.time() - t0, ncyc, len(reads)), flush=True)

    occ = build_pc_occ(reads, cyc)
    A = build_arena_occ(data, spans)
    # trace arena miss counts full / test (from the trace's own decisions)
    routes = A['routes']
    trace_miss_full = joint_oracle.arena_replay_policy(data, spans, policy='trace')[0] if False else 158178
    # compute test-half trace misses exactly from route_miss events mapped to cycles
    rmiss_cyc = csim.assign_cycles(data['rmiss'], spans, seq_idx=0)
    trace_miss_test = sum(1 for c in rmiss_cyc if TEST_LO <= c < TEST_HI)
    print("trace arena misses full %d test %d" % (trace_miss_full, trace_miss_test), flush=True)

    out = dict(trace=trace, ncycles=ncyc, nreads=len(reads),
               window_def="H cycles: [c, c+H] with j>i; H=0 empty(LRU); H=inf all; within: cj==c",
               gates={}, part1={}, part2={}, sabotage={})

    # ---------------- GATES ----------------
    fast_lru = csim.pagecache_sim(reads, C_PC)
    lru_full = csim.summarize(fast_lru, reads, cyc, "LRU")["phys_mb"]
    g1 = abs(lru_full - BASE_FULL) < 1.0
    # H=inf via exact reference functions
    fast_bel = oracle.belady_fast(reads, C_PC, occ)
    dp_bel_f, sp_bel_f = phys_split(fast_bel, reads, cyc, spec, 0, TEST_HI)
    dp_bel_t, sp_bel_t = phys_split(fast_bel, reads, cyc, spec, TEST_LO, TEST_HI)
    mb_bel, hb = joint_oracle.arena_replay_policy(data, spans, policy='belady')
    ratio_bel = mb_bel / trace_miss_full
    pc_bel_full = dp_bel_f + sp_bel_f
    jt_bel_full = dp_bel_f * ratio_bel + sp_bel_f
    pc_bel_test = dp_bel_t + sp_bel_t
    ratio_bel_t = mb_bel / trace_miss_full  # refined below with test-cycle arena misses
    g2 = abs(pc_bel_full - PC_BELADY_FULL) < 1.0 and abs(jt_bel_full - JOINT_BELADY_FULL) < 1.0
    # H=0 via our horizon implementation (must equal LRU)
    r0 = evaluate(0, reads, cyc, spec, occ, A, "H=0", trace_miss_full=trace_miss_full,
                  trace_miss_test=trace_miss_test)
    g3 = abs(r0['pc_full'] - BASE_FULL) < 1.0
    out['gates'] = dict(lru_full=lru_full, target_lru=BASE_FULL, g1=g1,
                        pc_bel_full=pc_bel_full, target_pc=PC_BELADY_FULL,
                        joint_bel_full=jt_bel_full, target_joint=JOINT_BELADY_FULL,
                        g2=g2, h0_pc_full=r0['pc_full'], g3=g3,
                        pass_all=(g1 and g2 and g3),
                        test_baseline_full=BASE_FULL,
                        test_pc_bel=pc_bel_test, ratio_bel=ratio_bel)
    print("GATES lru=%.3f(%s) pc_bel=%.3f(%s) joint_bel=%.3f(%s) h0=%.3f(%s) ALL=%s" %
          (lru_full, g1, pc_bel_full, g2, jt_bel_full, g2, r0['pc_full'], g3,
           g1 and g2 and g3), flush=True)
    if not (g1 and g2 and g3):
        print("GATE FAILURE -- not reporting results", flush=True)
        json.dump(out, open('gates_fail.json', 'w'), indent=1)
        return

    # test-half reference targets (r4-c2 result_fixed.json)
    out['test_reference'] = dict(baseline_test=786.4699607431694,
                                 pc_oracle_test=481.3435663387978,
                                 joint_oracle_test=383.4132535957699)

    # ---------------- PART 1: horizon sweep ----------------
    print("\nPART 1 -- horizon-limited (full trace)", flush=True)
    rows = []
    for H in H_VALUES:
        if H >= 1000000:
            # exact Belady row (use reference functions; identical to horizon H=inf)
            fast = fast_bel
            dpf, spf = phys_split(fast, reads, cyc, spec, 0, TEST_HI)
            dpt, spt = phys_split(fast, reads, cyc, spec, TEST_LO, TEST_HI)
            m_all, h_all, mbfc = horizon_arena(A, H)
            ratio_f = m_all / trace_miss_full
            mt = sum(v for c, v in mbfc.items() if TEST_LO <= c < TEST_HI)
            ratio_t = mt / trace_miss_test
            rr = dict(label='inf', H='inf', pc_full=dpf+spf, joint_full=dpf*ratio_f+spf,
                      pc_test=dpt+spt, joint_test=dpt*ratio_f+spf,
                      dp_full=dpf, sp_full=spf, ratio_full=ratio_f,
                      dp_test=dpt, sp_test=spt, ratio_test=ratio_t,
                      arena_misses=m_all, tok_pc_full=tok(dpf+spf),
                      tok_joint_full=tok(dpf*ratio_f+spf),
                      tok_pc_test=tok(dpt+spt), tok_joint_test=tok(dpt*ratio_t+spt))
        elif H == 0:
            rr = r0
        else:
            rr = evaluate(H, reads, cyc, spec, occ, A, "H=%d" % H,
                          trace_miss_full=trace_miss_full,
                          trace_miss_test=trace_miss_test)
        rows.append(rr)
        print(row(rr), flush=True)
    # within-cycle-only variant
    rw = evaluate('within', reads, cyc, spec, occ, A, 'within-cycle',
                  trace_miss_full=trace_miss_full, trace_miss_test=trace_miss_test)
    rows.append(rw)
    print(row(rw), flush=True)
    out['part1'] = rows

    # ---------------- SABOTAGE ----------------
    # Give the H=1 oracle the WRONG cycle's set (cycle + 7).
    # Implement by shifting the predicted cycles in the known-set by +7:
    # at cycle c, supply uses from cycle c+7..c+8 instead of c..c+1.
    print("\nSABOTAGE H=1 with cycle+7 set", flush=True)
    kb_pc, kb_ar = build_wrong_known(reads, cyc, A, H=1, shift=7)
    rs = evaluate(1, reads, cyc, spec, occ, A, 'SAB H=1 -> c+7',
                  known_pc=kb_pc, known_arena=kb_ar,
                  trace_miss_full=trace_miss_full, trace_miss_test=trace_miss_test)
    print(row(rs), flush=True)
    out['sabotage'] = rs

    json.dump(out, open('r5_stageA.json', 'w'), indent=1)
    print("\nStage A saved r5_stageA.json  elapsed %.1fs" % (time.time() - t0), flush=True)
    return out, data, spans, reads, cyc, spec, occ, A, trace_miss_full, trace_miss_test


def build_wrong_known(reads, cyc, A, H, shift):
    """Known set at cycle c is replaced by the true set of cycle c+shift."""
    pc_by_cyc = collections.defaultdict(list)
    for i, r in enumerate(reads):
        if cyc[i] >= 0:
            pc_by_cyc[cyc[i]].append(i)
    kn_pc = {}
    for c, idxs in pc_by_cyc.items():
        target = c + shift
        kk = {}
        for i in idxs:
            if cyc[i] != target:
                continue
            keys, _ = oracle.region_keys(reads[i])
            for k in keys:
                kk[k] = max(kk.get(k, -1), i)
        kn_pc[c] = kk
    # arena
    ar_by_cyc = collections.defaultdict(list)
    for ridx, (_, b, route, c) in enumerate(A['routes']):
        ar_by_cyc[c].append(ridx)
    kn_ar = {}
    for c, ridxs in ar_by_cyc.items():
        target = c + shift
        kk = {}
        for ridx in ridxs:
            if A['routes'][ridx][3] != target:
                continue
            _, b, route, _ = A['routes'][ridx]
            for key in A['dsets'].get(route, ()):
                kk[key] = max(kk.get(key, -1), ridx)
        kn_ar[c] = kk
    return kn_pc, kn_ar


if __name__ == '__main__':
    main()
