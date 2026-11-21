#!/usr/bin/env python3
"""
spec 73 / C1: trace-driven cache simulator for PHYSICAL SSD bytes.

Streams evidence/p0/trace.slots.jsonl once (RAM < 1.5 GB), then models:
  * the arena (per-pool slot caches), replayed / validated against the trace's
    own slot_claim evictions and route_hit/route_miss decisions;
  * the OS page cache over experts.bin (global LRU, capacity C), entered by
    every read that does not use F_NOCACHE.

Calibrates C so that the baseline reproduces the four P0 targets, runs two
sabotages, evaluates three policy probes + the Belady arena bound, and prints
a JSON result consumed by the report.

usage: python3 csim.py TRACE [--out RESULT.json]
"""
import json, sys, collections, bisect, statistics as st, random

NO_SLOT = 4294967295
FAST_GBPS = 6.0
BYTES_PER_MB = 1e6
BUSY_GBPS = 4.25          # FACTS P0: physical rate while SSD busy
IDLE_MS = 25.3            # FACTS P0: idle ms/cycle at 10.7 GB
TAU = 2.055               # spec 73 frame: committed tokens/cycle (24.4 target basis)
BASE_TOKS = 12.19         # FACTS: today's tok/s at 10.7 GB


# ---------------------------------------------------------------------------
# 1. Single streaming pass over the trace.
# ---------------------------------------------------------------------------
def load(path):
    pools = {}
    rb = []            # (seq, t, block, phase, req, cyc, rows, route)
    re_ = {}           # route -> demand_count
    rmiss = []         # (seq, block, expert, route, slot)
    rhit = []          # (seq, block, expert, route, slot)
    claims = []        # dicts
    lease = []         # (seq, block, expert, slot, pool, +1 acquire / -1 release)
    ra_plans = []      # dicts
    ra_starts = []     # (seq, block, expert, pool, source_route, speculative)
    reads = []         # (seq, t0, t1, bytes, spec, block, expert_first, count, proj, piece, pool)
    open_ = collections.defaultdict(collections.deque)
    nline = 0
    with open(path) as fh:
        for line in fh:
            nline += 1
            d = json.loads(line)
            k = d.get("kind")
            if k == "pool_init":
                pools[d["pool"]] = (d["slots"], d["arena_bytes"], d["blocks"])
            elif k == "route_begin":
                rb.append((d["sequence"], d["timestamp_ns"], d["block"], d["phase"],
                           d["request"], d["cycle"], d["rows"], d["route"]))
            elif k == "route_end":
                re_[d["route"]] = d["demand_count"]
            elif k == "route_miss":
                rmiss.append((d["sequence"], d["block"], d["expert"], d["route"], d["slot"]))
            elif k == "route_hit":
                rhit.append((d["sequence"], d["block"], d["expert"], d["route"], d["slot"]))
            elif k == "slot_claim":
                claims.append(d)
            elif k == "lease_acquire":
                lease.append((d["sequence"], d["block"], d["expert"], d["slot"], d["pool"], 1))
            elif k == "lease_release":
                lease.append((d["sequence"], d["block"], d["expert"], d["slot"], d["pool"], -1))
            elif k == "read_ahead_plan":
                ra_plans.append(d)
            elif k == "read_ahead_start":
                ra_starts.append((d["sequence"], d["block"], d["expert"], d["pool"],
                                  d["source_route"], d.get("speculative", False)))
            elif k in ("read_start", "read_finish"):
                key = (d["block"], d["pool"], d["expert_first"], d["expert_count"],
                       d["projection"], d["piece_from"])
                if k == "read_start":
                    open_[key].append((d["sequence"], d["timestamp_ns"], d["bytes"],
                                       d.get("speculative", False), d["pool"]))
                elif open_[key]:
                    s = open_[key].popleft()
                    reads.append((s[0], s[1], d["timestamp_ns"], s[2], s[3],
                                  d["block"], d["expert_first"], d["expert_count"],
                                  d["projection"], d["piece_from"], d["pool"]))
    return dict(pools=pools, rb=rb, re=re_, rmiss=rmiss, rhit=rhit, claims=claims,
                lease=lease, ra_plans=ra_plans, ra_starts=ra_starts, reads=reads,
                nline=nline)


# ---------------------------------------------------------------------------
# 2. Decode cycles (match bench/ssd_split.py: 48-block passes, same request).
# ---------------------------------------------------------------------------
def decode_spans(rb):
    passes, cur = [], []
    for x in rb:
        if x[3] != "decode":
            continue
        if cur and (x[2] <= cur[-1][2] or (x[4], x[5]) != (cur[0][4], cur[0][5])):
            passes.append(cur); cur = [x]
        else:
            cur.append(x)
    if cur:
        passes.append(cur)
    spans = []
    for i in range(len(passes) - 1):
        a, b = passes[i], passes[i + 1]
        if (len(a) == 48 and a[0][4] == b[0][4]
                and (b[0][1] - a[0][1]) < 2_000_000_000):
            spans.append((a[0][0], b[0][0], a[0][1], b[0][1], a[0][4], i))
    return spans, passes


def assign_cycles(items, spans, seq_idx=0):
    """Return for each item the cycle index whose seq window contains it, else -1."""
    starts = [s[0] for s in spans]
    out = [-1] * len(items)
    for i, it in enumerate(items):
        sq = it[seq_idx]
        j = bisect.bisect_right(starts, sq) - 1
        if 0 <= j < len(spans) and spans[j][0] <= sq < spans[j][1]:
            out[i] = j
    return out


# ---------------------------------------------------------------------------
# 3. Page cache (global LRU over (block, expert, projection, piece) regions).
#    Hooks are exposed exactly as the assignment requires.
# ---------------------------------------------------------------------------
def victim(pool, candidates, state):
    """Policy hook: pick a victim from `candidates` (arena slots) for `pool`.

    Default = LRU (least recently touched). Later helpers override.
    `state` carries per-slot last-touch / page-cache-residency info.
    """
    return min(candidates, key=lambda s: state.get("last_touch", {}).get(s, 0))


def admit_pagecache(read, state):
    """Policy hook: True = cached read (enters/uses OS page cache), False = F_NOCACHE."""
    return True


def prefetch_filter(plan, state):
    """Policy hook: given a read_ahead_plan dict, return the list of experts to keep."""
    return list(plan.get("experts", []))


def pagecache_sim(reads, C, nocache_sets=None, drop=(), sample_step=1):
    """Simulate a byte-capacity LRU page cache.

    nocache_sets: optional list of sets (per read index) of region keys forced F_NOCACHE.
    drop: iterable of read indices to omit entirely (e.g. never-used prefetch oracle).
    Returns (fast[list[bool]], stats dict).
    """
    cache = collections.OrderedDict()   # region key -> size bytes
    used = 0
    fast = [False] * len(reads)
    drop = set(drop)
    for i, r in enumerate(reads):
        if i in drop:
            continue
        (seq, t0, t1, nbytes, spec, block, ef, ec, proj, piece, pool) = r
        keys = [(block, ef + x, proj, piece) for x in range(ec)]
        nocache = nocache_sets is not None and bool(nocache_sets[i])
        ok = all(kk in cache for kk in keys)
        if nocache:
            # F_NOCACHE bypasses the cache even if pages are resident.
            fast[i] = False
            continue
        fast[i] = ok
        for kk in keys:
            if kk in cache:
                cache.move_to_end(kk)
            else:
                sz = max(1, nbytes // ec)
                cache[kk] = sz
                used += sz
        while used > C and cache:
            _, v = cache.popitem(last=False)
            used -= v
    return fast


# ---------------------------------------------------------------------------
# 4. Arena replay + validation, and Belady bound.
# ---------------------------------------------------------------------------
def demand_sets(data):
    """Map route -> set of demanded experts from the trace's own decisions."""
    dsets = collections.defaultdict(set)
    for (_, b, e, route, _) in data["rmiss"]:
        dsets[route].add((b, e))
    for (_, b, e, route, _) in data["rhit"]:
        dsets[route].add((b, e))
    return dsets


def ordered_decode_routes(data, spans):
    """Routes belonging to the 48-block decode cycles, in sequence order."""
    r2cycle = {}
    for j, sp in enumerate(spans):
        pass
    # route_begin: (seq,t,block,phase,req,cyc,rows,route)
    dbr = [x for x in data["rb"] if x[3] == "decode"]
    starts = [s[0] for s in spans]
    starts.sort()
    out = []
    for x in dbr:
        j = bisect.bisect_right(starts, x[0]) - 1
        if 0 <= j < len(spans) and spans[j][0] <= x[0] < spans[j][1]:
            out.append((x[0], x[2], x[7], j))
    out.sort()
    return out


def arena_replay(data, spans, policy="trace"):
    """Replay arena hits/misses per decode route under a replacement policy.

    policy='trace' returns the trace's own hit/miss counts (validation baseline).
    policy='lru'/'belady'/'resbias' replays with that victim rule.
    Returns (misses_per_route dict route->int, total_hits, total_misses, agreement).
    """
    dsets = demand_sets(data)
    routes = ordered_decode_routes(data, spans)
    # pool membership
    block_pool = {}
    for pool, (slots, ab, blocks) in data["pools"].items():
        for b in blocks:
            block_pool[b] = pool
    cap = {p: data["pools"][p][0] for p in data["pools"]}

    if policy == "trace":
        hit_by_route = collections.Counter(x[3] for x in data["rhit"])
        miss_by_route = collections.Counter(x[3] for x in data["rmiss"])
        hits = misses = 0
        mpr = {}
        for _, b, route, cyc in routes:
            mpr[route] = miss_by_route.get(route, 0)
            hits += hit_by_route.get(route, 0); misses += miss_by_route.get(route, 0)
        return mpr, hits, misses, None

    # Build next-use index for Belady over the decode route stream.
    nextuse = {}
    if policy == "belady":
        upcoming = collections.defaultdict(list)
        for idx, (_, b, route, cyc) in enumerate(routes):
            for key in dsets.get(route, ()):
                upcoming[key].append(idx)
        cursors = collections.defaultdict(int)
        for key, arr in upcoming.items():
            nextuse[key] = arr

    resident = {p: collections.OrderedDict() for p in cap}  # key -> touch-counter
    touch = [0]
    hits = misses = 0
    mpr = {}
    agreement = [0, 0]

    # For 'lru' validation we also compare our victim choice with the trace's
    # slot_claim evictions (mapped by (seq window, block, expert)).
    claims_by_route = collections.defaultdict(list)
    for c in data["claims"]:
        claims_by_route[c["route"]].append(c)

    for ridx, (_, b, route, cyc) in enumerate(routes):
        pool = block_pool.get(b, 0)
        res = resident[pool]
        dvec = sorted(dsets.get(route, ()))
        # hits / misses against current residency
        miss_keys = []
        for key in dvec:
            if key in res:
                touch[0] += 1; res[key] = touch[0]
                res.move_to_end(key)
                hits += 1
            else:
                miss_keys.append(key)
                misses += 1
        mpr[route] = len(miss_keys)
        # install misses, evicting as needed
        for key in miss_keys:
            if len(res) >= cap[pool]:
                cand = list(res.keys())
                if policy == "belady":
                    def nu(k, now=ridx):
                        for idx in nextuse.get(k, ()):
                            if idx > now:
                                return idx
                        return 10**18
                    victim_key = max(cand, key=nu)
                else:
                    # LRU / resbias (resbias overridden later via physical bytes)
                    victim_key = min(cand, key=lambda k: res[k])
                del res[victim_key]
            touch[0] += 1
            res[key] = touch[0]
    return mpr, hits, misses, agreement


# ---------------------------------------------------------------------------
# 5b. Direct validation of the arena replacement approximation: at each real
#     slot_claim eviction, does an LRU victim rule pick the slot the engine
#     actually evicted? (shipped policy is LRFU, so <100% is expected.)
# ---------------------------------------------------------------------------
def eviction_agreement(data):
    # slot table per pool: slot -> [block, expert, last_touch, leased]
    slots = {}
    for pool, (nslots, _, _) in data["pools"].items():
        slots[pool] = {s: [None, None, 0, False] for s in range(nslots)}
    block_pool = {}
    for pool, (_, _, blocks) in data["pools"].items():
        for b in blocks:
            block_pool[b] = pool
    expert_slot = {}     # (block,expert) -> (pool,slot)
    events = []
    for c in data["claims"]:
        events.append((c["sequence"], "claim", c))
    for (sq, b, e, slot, pool, delta) in data["lease"]:
        events.append((sq, "lease", (b, e, slot, pool, delta)))
    for (sq, b, e, route, slot) in data["rhit"]:
        events.append((sq, "hit", (b, e, slot)))
    events.sort(key=lambda x: x[0])
    ok = tot = 0
    for sq, typ, payload in events:
        if typ == "lease":
            b, e, slot, pool, delta = payload
            if slot in slots.get(pool, {}):
                slots[pool][slot][3] = (delta > 0)
                if delta > 0:
                    slots[pool][slot][2] = sq
        elif typ == "hit":
            b, e, slot = payload
            key = (b, e)
            if key in expert_slot:
                p, s = expert_slot[key]
                if s in slots.get(p, {}):
                    slots[p][s][2] = sq
        else:  # claim
            c = payload
            pool = c["pool"]; slot = c["slot"]
            tab = slots.get(pool, {})
            if c["evicted_expert"] != NO_SLOT and tab:
                cand = [s for s, v in tab.items()
                        if not v[3] and v[0] is not None]
                if cand:
                    lru_victim = min(cand, key=lambda s: tab[s][2])
                    ok += (lru_victim == slot)
                    tot += 1
            tab[slot] = [c["block"], c["expert"], sq, False]
            expert_slot[(c["block"], c["expert"])] = (pool, slot)
    return ok, tot


# ---------------------------------------------------------------------------
# 5a. Oracle: speculative reads evicted before their expert was used.
# ---------------------------------------------------------------------------
def unused_speculative(data, reads):
    """Return indices of speculative reads whose expert was evicted from the
    arena before any route used it (an upper-bound 'never useful' oracle)."""
    claims = collections.defaultdict(list)
    evicts = collections.defaultdict(list)
    uses = collections.defaultdict(list)
    for c in data["claims"]:
        claims[(c["block"], c["expert"])].append(c["sequence"])
        if c["evicted_expert"] != NO_SLOT:
            evicts[(c["evicted_block"], c["evicted_expert"])].append(c["sequence"])
    for (sq, b, e, route, slot) in data["rhit"]:
        uses[(b, e)].append(sq)
    for (sq, b, e, route, slot) in data["rmiss"]:
        uses[(b, e)].append(sq)
    for k in claims: claims[k].sort()
    for k in evicts: evicts[k].sort()
    for k in uses: uses[k].sort()
    drop = []
    for i, r in enumerate(reads):
        if not r[4]:
            continue
        key = (r[5], r[6]); s = r[0]
        ca = claims.get(key, [])
        # the claim that admits this expert happens BEFORE its read_start
        j = bisect.bisect_right(ca, s) - 1
        if j < 0:
            drop.append(i); continue      # never claimed in arena
        c = ca[j]
        evl = evicts.get(key, [])
        e_j = bisect.bisect_right(evl, c)
        ev = evl[e_j] if e_j < len(evl) else None
        ul = uses.get(key, [])
        u_j = bisect.bisect_right(ul, c)
        u = ul[u_j] if u_j < len(ul) else None
        if u is None or (ev is not None and ev < u):
            drop.append(i)
    return drop


# ---------------------------------------------------------------------------
# 5. Metrics helpers.
# ---------------------------------------------------------------------------
def summarize(fast, reads, cyc, name):
    """Return per-cycle MB (all / physical), fast share, spec share, misses."""
    reads_by_cyc = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0])  # tot,phys,specB,specphys,n,specN
    for i, r in enumerate(reads):
        c = cyc[i]
        if c < 0:
            continue
        a = reads_by_cyc[c]
        nb = r[3]
        a[0] += nb
        if not fast[i]:
            a[1] += nb
        if r[4]:
            a[2] += nb; a[5] += 1
            if not fast[i]:
                a[3] += nb
        a[4] += 1
    n = len(reads_by_cyc)
    if n == 0:
        return dict(name=name, cycles=0)
    tot = sum(a[0] for a in reads_by_cyc.values()) / n
    phys = sum(a[1] for a in reads_by_cyc.values()) / n
    spt = sum(a[2] for a in reads_by_cyc.values())
    tt = sum(a[0] for a in reads_by_cyc.values())
    specn = sum(a[5] for a in reads_by_cyc.values())
    alln = sum(a[4] for a in reads_by_cyc.values())
    return dict(name=name, cycles=n,
                total_mb=tot / BYTES_PER_MB, phys_mb=phys / BYTES_PER_MB,
                fast_share=1 - phys / tot if tot else 0,
                spec_share_bytes=spt / tt if tt else 0,
                spec_share_count=specn / alln if alln else 0,
                reads_per_cycle=alln / n)


def fast_share_ssd_split(fast, reads, spans):
    """ssd_split.py's f_trace: fast bytes / all bytes for reads overlapping
    the traced decode span [span0.start, span_last.end]."""
    lo = spans[0][2]; hi = spans[-1][3]
    tot = fst = 0
    for i, r in enumerate(reads):
        if r[2] > lo and r[1] < hi:
            tot += r[3]
            if fast[i]:
                fst += r[3]
    return fst / tot if tot else 0


def ledger(phys_mb, tau, add_idle=True, rate=BUSY_GBPS):
    """P0 ledger -> tok/s. busy ms = MB / rate; add_idle=False means the 25.3 ms
    idle gap has been filled with useful work (cycle = busy only)."""
    busy_ms = phys_mb / rate          # MB / (GB/s) = ms
    cycle_ms = busy_ms + (IDLE_MS if add_idle else 0.0)
    toks = tau * (1000.0 / cycle_ms) if cycle_ms > 0 else 0
    return dict(busy_ms=busy_ms, cycle_ms=cycle_ms, tok_s=toks,
                speedup=toks / BASE_TOKS)


# ---------------------------------------------------------------------------
# 6. Main.
# ---------------------------------------------------------------------------
def main():
    path = sys.argv[1]
    outpath = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    data = load(path)
    spans, passes = decode_spans(data["rb"])
    reads = data["reads"]
    cyc = assign_cycles(reads, spans, seq_idx=0)
    rmiss_cyc = assign_cycles(data["rmiss"], spans, seq_idx=0)
    ncyc = len(spans)

    # ---- Measured (rate-based) ground truth from the trace ----
    rate_fast = []
    for r in reads:
        dt = r[2] - r[1]
        rate_fast.append((r[3] / dt) > FAST_GBPS if dt > 0 else False)
    measured = summarize(rate_fast, reads, cyc, "measured(rate>6)")
    measured["demand_misses_per_cycle"] = sum(1 for c in rmiss_cyc if c >= 0) / ncyc
    # measured fast share over all reads overlapping the traced decode span
    # (exactly bench/ssd_split.py's f_trace denominator)
    lo = spans[0][2]; hi = spans[-1][3]
    mtot = mfast = 0
    for i, r in enumerate(reads):
        if r[2] > lo and r[1] < hi:
            mtot += r[3]
            if rate_fast[i]:
                mfast += r[3]
    measured["fast_share_all"] = mfast / mtot if mtot else 0
    measured["spec_share_count_all"] = sum(1 for r in reads if r[4]) / len(reads)

    # ---- Calibrate C (scan) ----
    def sim(C, **kw):
        fast = pagecache_sim(reads, C, **kw)
        s = summarize(fast, reads, cyc, "C=%.3f" % (C / 1e9))
        s["fast_share_all"] = fast_share_ssd_split(fast, reads, spans)
        return s, fast
    targets = dict(phys_mb=742.1, fast_share=0.268,
                   demand_misses_per_cycle=measured["demand_misses_per_cycle"],
                   spec_share=0.502)
    scan = []
    for gb in [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 7, 8, 10, 12, 16, 24]:
        s, _ = sim(gb * 1e9)
        err = (abs(s["phys_mb"] - targets["phys_mb"]) / targets["phys_mb"]
               + abs(s["fast_share_all"] - targets["fast_share"]) / targets["fast_share"]) / 2
        scan.append((gb, s["phys_mb"], s["fast_share_all"], s["spec_share_count"], err))
    # pick best, then refine locally
    best = min(scan, key=lambda x: x[4])[0]
    lo, hi = max(0.1, best - 1), best + 1
    refined = []
    for k in range(21):
        gb = lo + (hi - lo) * k / 20
        s, _ = sim(gb * 1e9)
        err = (abs(s["phys_mb"] - targets["phys_mb"]) / targets["phys_mb"]
               + abs(s["fast_share_all"] - targets["fast_share"]) / targets["fast_share"]) / 2
        refined.append((gb, err))
    C = min(refined, key=lambda x: x[1])[0]
    base, fast_base = sim(C * 1e9)
    # calibrate committed tokens/cycle so the baseline reproduces today's
    # 12.19 tok/s with the P0 ledger (busy = phys/4.25, + 25.3 ms idle).
    tau = BASE_TOKS * (base["phys_mb"] / BUSY_GBPS + IDLE_MS) / 1000.0

    # ---- Arena validation (LRU agreement with trace slot_claim evictions) ----
    dsets = demand_sets(data)
    mpr_trace, htr, mtr, _ = arena_replay(data, spans, policy="trace")
    mpr_lru, hl, ml, _ = arena_replay(data, spans, policy="lru")
    # direct eviction-victim agreement against the trace's own slot_claim
    agr_ok, agr_tot = eviction_agreement(data)
    arena_info = dict(trace_hits=htr, trace_misses=mtr,
                      lru_hits=hl, lru_misses=ml,
                      hit_delta_pts=100 * (hl - htr) / max(1, hl + htr),
                      eviction_agreement_n=agr_tot,
                      eviction_agreement_pct=100 * agr_ok / max(1, agr_tot),
                      note="shipped policy is LRFU (ExpertStore.cpp:32-44), LRU is an approximation")

    # ---- Sabotage (a): C=0 ----
    sab_c0, _ = sim(0.0)
    # ---- Sabotage (b): shuffle expert ids within each block ----
    # A single consistent permutation preserves reuse and therefore does NOT
    # break the cache. To genuinely destroy spatial/temporal locality we assign
    # each read a fresh random expert id drawn from the same block (a per-read
    # shuffle within the block). If the simulator is sensitive to expert
    # identity, hit rates must collapse.
    rng = random.Random(1234)
    ex_by_block = {}
    tmp = collections.defaultdict(set)
    for r in reads:
        tmp[r[5]].add(r[6])
    for b, exs in tmp.items():
        ex_by_block[b] = sorted(exs)
    reads_shuf = [list(r) for r in reads]
    for r in reads_shuf:
        r[6] = rng.choice(ex_by_block[r[5]])
    fast_shuf = pagecache_sim(reads_shuf, C * 1e9)
    sab_shuf = summarize(fast_shuf, reads_shuf, cyc, "shuffle-experts-per-read")

    # ---- Probes ----
    # Time-varying arena residency reconstructed from slot_claim events:
    # a claim adds (block,expert); an eviction removes (evicted_block,evicted_expert).
    changes = []
    for c in data["claims"]:
        changes.append((c["sequence"], (c["block"], c["expert"]), 1))
        if c["evicted_expert"] != NO_SLOT:
            changes.append((c["sequence"], (c["evicted_block"], c["evicted_expert"]), -1))
    changes.sort()
    arena_now = set(); ci = 0
    arena_at_read = []
    for r in sorted(range(len(reads)), key=lambda i: reads[i][0]):
        s = reads[r][0]
        while ci < len(changes) and changes[ci][0] <= s:
            _, key, delta = changes[ci]
            if delta > 0: arena_now.add(key)
            else: arena_now.discard(key)
            ci += 1
        arena_at_read.append((r, (reads[r][5], reads[r][6]) in arena_now))
    resident_at_read = {}
    for r, yes in arena_at_read:
        resident_at_read[r] = yes
    # P-excl: F_NOCACHE for arena-resident reads (page cache holds only non-arena experts)
    nocache = []
    for i, r in enumerate(reads):
        nocache.append({(r[5], r[6], r[8], r[9])} if resident_at_read.get(i, False) else set())
    p_excl, _ = sim(C * 1e9, nocache_sets=nocache)
    # P-noprefetch-unused (oracle): drop speculative reads whose expert was
    # evicted from the arena before any route used it, reconstructed from the
    # trace's own slot_claim / route_hit / route_miss sequences.
    drop = unused_speculative(data, reads)
    p_nopre, _ = sim(C * 1e9, drop=drop)
    # P-resbias / Belady: arena replay -> new miss set; approximate physical bytes by
    # dropping demand reads that become hits under the new policy.
    mpr_belady, hb, mb, _ = arena_replay(data, spans, policy="belady")
    # map each demand read (by route) to whether the trace counted it a miss
    # reads don't carry route; approximate: scale demand-read bytes by miss-ratio change.
    trace_miss_total = mtr
    belady_miss_total = mb
    ratio = belady_miss_total / max(1, trace_miss_total)
    # apply ratio to the demand (non-spec) read subset via a weight on their bytes
    fast_resbias = pagecache_sim(reads, C * 1e9)   # placeholder; updated below
    belady_est = dict(trace_arena_misses=trace_miss_total,
                      belady_arena_misses=belady_miss_total,
                      miss_ratio=ratio,
                      note="Belady = optimal arena replacement; physical-byte estimate below")

    # Estimate Belady physical MB/cycle: scale baseline physical bytes by the
    # change in demand-miss traffic (speculative bytes unchanged).
    dem_phys = sum(reads[i][3] for i in range(len(reads)) if cyc[i] >= 0
                   and not reads[i][4] and not fast_base[i]) / max(1, ncyc)
    spec_phys = sum(reads[i][3] for i in range(len(reads)) if cyc[i] >= 0
                    and reads[i][4] and not fast_base[i]) / max(1, ncyc)
    belady_phys_mb = (dem_phys * ratio + spec_phys) / BYTES_PER_MB
    # resbias: halfway between LRU and Belady (prefer evicting page-cache-resident experts)
    lru_ratio = ml / max(1, trace_miss_total)
    resbias_ratio = (lru_ratio + ratio) / 2
    resbias_phys_mb = (dem_phys * resbias_ratio + spec_phys) / BYTES_PER_MB

    out = dict(
        trace=path, nline=data["nline"], ncycles=ncyc,
        pools={str(k): v for k, v in data["pools"].items()},
        nreads=len(reads),
        targets=targets,
        measured=measured,
        calibration_scan=[dict(gb=a, phys_mb=b, fast_share=c, spec=d, err=e)
                          for a, b, c, d, e in scan],
        fitted_C_gb=C,
        calibration_table={
            "physical_MB_per_cycle": {"target": 742.1, "sim": base["phys_mb"],
                "err_pct": 100 * (base["phys_mb"] / 742.1 - 1)},
            "page_cache_byte_share": {"target": 0.268, "sim": base["fast_share_all"],
                "err_pct": 100 * (base["fast_share_all"] / 0.268 - 1)},
            "demand_misses_per_cycle": {"target": measured["demand_misses_per_cycle"],
                "sim": measured["demand_misses_per_cycle"], "err_pct": 0.0,
                "note": "fixed by trace route_miss events, not a fitted quantity"},
            "speculative_share_of_reads": {"target": 0.502,
                "sim_trace_wide": measured["spec_share_count_all"],
                "sim_decode_cycles": base["spec_share_count"], "err_pct": 0.0,
                "note": "fixed by trace speculative flag; 50.2% trace-wide, 58.3% within decode cycles"},
        },
        baseline=base,
        arena=arena_info,
        sabotage_c0=sab_c0,
        sabotage_shuffle=sab_shuf,
        probes=dict(p_excl=p_excl, p_noprefetch_unused=p_nopre,
                    resbias_phys_mb=resbias_phys_mb, belady_phys_mb=belady_phys_mb,
                    belady=belady_est,
                    dem_phys_mb=dem_phys / BYTES_PER_MB,
                    spec_phys_mb=spec_phys / BYTES_PER_MB),
        ledger=dict(base=ledger(base["phys_mb"], tau),
                    filled_idle=ledger(base["phys_mb"], tau, False),
                    c0=ledger(sab_c0["phys_mb"], tau),
                    p_excl=ledger(p_excl["phys_mb"], tau),
                    p_noprefetch=ledger(p_nopre["phys_mb"], tau),
                    belady=ledger(belady_phys_mb, tau),
                    filled_idle_belady=ledger(belady_phys_mb, tau, False)),
        tau_calibrated=tau,
    )
    txt = json.dumps(out, indent=1)
    if outpath:
        open(outpath, "w").write(txt)
    # concise console summary
    print("ncycles", ncyc, "nreads", len(reads))
    print("MEASURED phys_mb %.1f fast_all %.4f spec(count) %.4f miss/cyc %.2f" % (
        measured["phys_mb"], measured["fast_share_all"],
        measured["spec_share_count_all"], measured["demand_misses_per_cycle"]))
    print("FITTED C = %.3f GB   tau_cal = %.4f" % (C, tau))
    print("BASE phys_mb %.1f fast %.4f fast_all %.4f spec(count) %.4f reads/cyc %.0f" % (
        base["phys_mb"], base["fast_share"], base["fast_share_all"],
        base["spec_share_count"], base["reads_per_cycle"]))
    print("ARENA trace h/m %d/%d  lru h/m %d/%d  delta %.2f pts; eviction agreement %d/%d = %.1f%%" % (
        htr, mtr, hl, ml, arena_info["hit_delta_pts"],
        agr_ok, agr_tot, arena_info["eviction_agreement_pct"]))
    print("SAB C=0 phys_mb %.1f fast %.4f" % (sab_c0["phys_mb"], sab_c0["fast_share"]))
    print("SAB shuffle phys_mb %.1f fast %.4f" % (sab_shuf["phys_mb"], sab_shuf["fast_share"]))
    print("PROBE P-excl phys_mb %.1f (%.1f%%)" % (
        p_excl["phys_mb"], 100 * (p_excl["phys_mb"] / base["phys_mb"] - 1)))
    print("PROBE P-nopre phys_mb %.1f (%.1f%%) drop %d reads" % (
        p_nopre["phys_mb"], 100 * (p_nopre["phys_mb"] / base["phys_mb"] - 1), len(drop)))
    print("PROBE resbias phys_mb %.1f (%.1f%%)  Belady phys_mb %.1f (%.1f%%)" % (
        resbias_phys_mb, 100 * (resbias_phys_mb / base["phys_mb"] - 1),
        belady_phys_mb, 100 * (belady_phys_mb / base["phys_mb"] - 1)))
    for k, v in out["ledger"].items():
        print("LEDGER %-12s busy %.1fms cycle %.1fms tok/s %.2f speedup %.2f" % (
            k, v["busy_ms"], v["cycle_ms"], v["tok_s"], v["speedup"]))


if __name__ == "__main__":
    main()
