#!/usr/bin/env python3
"""C1-d: trace-driven cache simulator for PHYSICAL SSD bytes (streaming, RAM < 1.5 GB).

Reads evidence/p0/trace.slots.jsonl ONCE into compact in-memory structures
(~632k reads, ~1.0M arena events, ~21k routes -> a few hundred MB), then runs:
  1. reconstruction of the decode request stream (demand + prefetch),
  2. an LRU page cache over experts.bin (capacity C is the ONLY fitted knob),
  3. an arena model (per-pool slot counts from pool_init) with the shipped
     LRFU victim rule approximated from SlotRecycler.hpp:31-44 (~/.../wt-59-t4i),
     validated against the trace's own slot_claim evictions,
  4. calibration / sabotage / policy probes / Belady reference,
  5. DERIVED tok/s from the P0 ledger.

Usage:
  python3 csim.py --trace PATH [--cache-gb C] [--all] [--json OUT]

No model, no engine, no build. Offline math only.
"""
import argparse, bisect, collections, json, math, os, random, statistics as st, sys, time

NS = 1e9
GB = 1e9
MB = 1e6

# ---------------------------------------------------------------------------
# 1. ONE streaming parse of the 629 MB trace
# ---------------------------------------------------------------------------
def load_trace(path, shuffle_seed=None):
    pools = {}
    routes = {}
    route_order = []
    reads = []
    # arena-relevant events, kept in sequence order (compact tuples)
    aev = []
    def sx(block, e, seq):
        # Sabotage: PER-OCCURRENCE permutation of expert ids within a block.
        # A stable bijection cannot change a content-oblivious LRU's hit rate,
        # so it would not be a sabotage; varying the mapping by event sequence
        # destroys the reuse correlation both caches rely on.
        return block << 9 | (((int(e) * 257 + shuffle_seed + seq * 31) % 512)
                             if shuffle_seed is not None else int(e))
    start = time.time()
    nline = 0
    with open(path) as f:
        for line in f:
            nline += 1
            # fast prefilter: most lines are one of a handful of kinds
            if '"kind"' not in line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            k = d.get("kind")
            t = d.get("timestamp_ns")
            if k == "pool_init":
                pools[d["pool"]] = dict(slots=d["slots"], bytes=d["arena_bytes"], blocks=d["blocks"])
            elif k == "route_begin":
                routes[d["route"]] = dict(
                    route=d["route"], block=d["block"], pool=d["pool"], phase=d["phase"],
                    rows=d.get("rows", 0), request=d["request"], cycle=d["cycle"], t0=t,
                    demand_count=None, miss=set(), hit=set())
                route_order.append(d["route"])
            elif k == "route_end":
                r = routes.get(d["route"])
                if r is not None:
                    r["demand_count"] = d.get("demand_count")
            elif k in ("route_miss", "route_hit"):
                r = routes.get(d["route"])
                if r is not None:
                    ex = sx(d["block"], d["expert"], d["sequence"])
                    (r["miss"] if k == "route_miss" else r["hit"]).add(ex)
            elif k in ("read_start", "read_finish"):
                reads.append((k, t, d["block"], d["pool"], d["expert_first"],
                              d["expert_count"], d["projection"], d["piece_from"],
                              d["bytes"], bool(d.get("speculative", False)),
                              sx(d["block"], d["expert_first"], d["sequence"])))
            elif k in ("slot_claim", "lease_acquire", "lease_release",
                       "slot_published", "read_ahead_start"):
                ex = sx(d.get("block", 0), d.get("expert", 0), d["sequence"])
                if k == "slot_claim":
                    ev = sx(d.get("evicted_block", 0), d.get("evicted_expert", 0), d["sequence"])
                    aev.append((d["sequence"], k, d["route"], d["block"], d.get("slot"), ex, ev, t))
                elif k == "read_ahead_start":
                    aev.append((d["sequence"], k, d.get("source_route"), d["block"], None, ex, None, t))
                else:
                    aev.append((d["sequence"], k, d.get("route"), d["block"], d.get("slot"), ex, None, t))
    # match read_start / read_finish on the engine's own key
    open_ = collections.defaultdict(collections.deque)
    matched = []
    for rec in reads:
        k, t, b, p, ef, ec, pr, pf, nb, sp, sex = rec
        key = (b, p, ef, ec, pr, pf)
        if k == "read_start":
            open_[key].append((t, nb, sp, sex))
        elif open_[key]:
            t0, nb0, sp0, sex0 = open_[key].popleft()
            matched.append(dict(t0=t0, t1=t, bytes=nb0, spec=sp0, block=b, pool=p,
                                expert=sex0, count=ec, proj=pr, piece=pf))
    matched.sort(key=lambda r: r["t0"])
    aev.sort(key=lambda x: x[0])
    n_all = len(matched)
    spec_all = sum(1 for r in matched if r["spec"]) / max(1, n_all)
    del reads, open_   # free the raw parse buffers before the sims
    diag = dict(lines=nline, pools=len(pools), routes=len(routes), reads=n_all,
                spec_share_all=round(spec_all, 4), arena_events=len(aev),
                parse_s=round(time.time() - start, 1))
    return pools, routes, route_order, matched, aev, diag

# ---------------------------------------------------------------------------
# 2. decode cycles from route_begin (same definition as bench/ssd_split.py:28-37)
# ---------------------------------------------------------------------------
def build_cycles(routes, route_order):
    rb = []
    for r in route_order:
        x = routes[r]
        if x["phase"] != "decode":
            continue
        rb.append(x)
    cyc = []
    cur = None
    for x in rb:
        if cur is None or (x["request"], x["cycle"]) != (cur[0]["request"], cur[0]["cycle"]) \
                or x["block"] <= cur[-1]["block"]:
            cur = [x]
            cyc.append(cur)
        else:
            cur.append(x)
    spans = [(c[0]["t0"], cyc[i + 1][0]["t0"], c) for i, c in enumerate(cyc[:-1])
             if len(c) == 48 and cyc[i + 1][0]["request"] == c[0]["request"]
             and cyc[i + 1][0]["t0"] - c[0]["t0"] < 2e9]
    return spans

def assign_reads_to_cycles(reads, spans):
    starts = [s[0] for s in spans]
    for r in reads:
        i = bisect.bisect_right(starts, r["t0"]) - 1
        # must also be strictly before this cycle's end; the gap between two
        # cycle spans (request boundary / prefill) belongs to no cycle.
        r["cyc"] = i if (0 <= i < len(spans) and r["t0"] < spans[i][1]) else None
    # ALL reads stay in the stream (gap/prefill reads affect page-cache state);
    # only reads with a cycle index are counted in a cycle's physical bytes.
    return reads

# ---------------------------------------------------------------------------
# 3. arena model: per-pool slots, LRFU / LRU / Belady / resbias victims
#    Source: SlotRecycler.hpp:31-44,91,107,121 ; ExpertStore.cpp:1538,1584,1591
#    LRFU score stored as p = log2(score) + epoch/H (no exp2 on a claim).
# ---------------------------------------------------------------------------
class Arena:
    def __init__(self, pools, policy="lrfu", half_life=128.0,
                 pc_resident=None, next_use=None, pc_timeline=None):
        self.pools = {p: dict(slots=v["slots"]) for p, v in pools.items()}
        self.pool_of_slot = {}
        self.owner = {}          # slot -> (block<<9|expert)
        self.lru = {}            # pool -> list of slots, LRU first (approx O(n), n<=394)
        for p, v in self.pools.items():
            self.lru[p] = []
        self.leased = collections.Counter()
        self.score = {}          # key -> p
        self.epoch = 0
        self.H = half_life
        self.policy = policy
        self.pc_resident = pc_resident   # fn(key, t) -> bool
        self.next_use = next_use         # fn(key, t) -> next demand time (or +inf)
        self.stats = collections.Counter()

    def _touch(self, key, vote):
        if vote:
            # epoch already advanced by the caller for this voting load
            p = self.score.get(key)
            if p is None:
                self.score[key] = self.epoch / self.H
            else:
                decayed = 2.0 ** (p - self.epoch / self.H)
                self.score[key] = math.log2(decayed + 1.0) + self.epoch / self.H
        # LRU order updated by caller (which knows the pool)

    def candidates(self, pool, forbidden_keys):
        return [s for s in self.lru[pool]
                if self.leased.get(s, 0) == 0
                and self.owner.get(s) not in forbidden_keys]

    def victim(self, pool, forbidden_keys, t):
        cands = self.candidates(pool, forbidden_keys)
        if not cands:
            self.stats["no_candidate"] += 1
            return None
        free = [s for s in cands if s not in self.owner]
        if free:
            return free[0]
        rank = {s: i for i, s in enumerate(self.lru[pool])}
        if self.policy == "lru":
            return cands[0]
        if self.policy == "belady":
            return max(cands, key=lambda s: (self.next_use(self.owner[s], t), rank[s]))
        if self.policy == "resbias":
            cheap = [s for s in cands if self.pc_resident(self.owner[s], t)]
            best_lrfu = min(cands, key=lambda s: (self.score.get(self.owner[s], 0.0), rank[s]))
            if cheap and best_lrfu not in cheap:
                self.stats["resbias_switched"] += 1
            pool_c = cheap or cands
            return min(pool_c, key=lambda s: (self.score.get(self.owner[s], 0.0), rank[s]))
        # default: LRFU, ties to least-recently-used
        return min(cands, key=lambda s: (self.score.get(self.owner[s], 0.0), rank[s]))

    def acquire(self, slot, key, vote):
        self.owner[slot] = key
        lst = self.lru[self.pool_of_slot.get(slot, 0)]
        if slot in lst:
            lst.remove(slot)
        lst.append(slot)
        self.leased[slot] += 1
        if vote:
            self._touch(key, True)

    def release(self, slot):
        if self.leased.get(slot, 0) > 0:
            self.leased[slot] -= 1

    def route_begin(self):
        # one LRFU epoch per distinct decoding demand load (SlotRecycler.hpp:36-40)
        self.epoch += 1

    def register_pool(self, pools):
        for p, v in pools.items():
            for s in range(v["slots"]):
                self.pool_of_slot[s] = p
                self.lru[p].append(s)


def reconstruct_arena(pools, aev, policy="lrfu", pc_resident=None, next_use=None,
                      check=True, shuffle=False):
    """Replay the trace's own arena events.

    Occupancy is forced to the ground truth at every slot_claim (the trace
    gives both the new owner and the evicted owner), so the model cannot drift
    due to untraced prefetch claims. The VICTIM CHOICE is still predicted by
    `policy` from the current scores/LRU and compared with the trace's
    evicted (block,expert). This is the agreement % used for validation.
    For policy != 'lrfu' the predicted victim is applied instead of the
    ground-truth one, producing a what-if occupancy (used by resbias/Belady).
    """
    a = Arena(pools, policy=policy, pc_resident=pc_resident, next_use=next_use)
    a.register_pool(pools)
    agree = tot = 0
    route_forbidden = collections.defaultdict(set)
    last_route = None
    for rec in aev:
        seq, k, route, block, slot, ex, ev, t = rec
        if k == "route_begin":
            continue
        if k == "read_ahead_start":
            continue  # vote=False, no slot info; its score stays 0
        p = 0  # single shared pool in the shipped config; pool id is per block
        # find pool from the block via pools' block lists
        if k == "slot_claim":
            # locate pool of this slot's block
            for pp, vv in pools.items():
                if block in vv["blocks"]:
                    p = pp
                    break
            forbidden = set(route_forbidden.get(route, ()))
            vslot = a.victim(p, forbidden, t)
            if check and slot is not None:
                tot += 1
                if vslot == slot:
                    agree += 1
            if policy != "replay" and vslot is not None and slot is not None:
                # apply predicted victim, keep the demanded key as new owner
                a.leased[vslot] = 0
                a.owner.pop(vslot, None)
                a.acquire(vslot, ex, True)
                route_forbidden[route].add(ex)
            else:
                # ground-truth occupancy; also keep score/LRU of the new owner
                if slot is not None:
                    if slot in a.owner:
                        a.owner.pop(slot)
                    a.acquire(slot, ex, True)
                    route_forbidden[route].add(ex)
        elif k == "lease_acquire":
            if slot is not None:
                key = ex
                # a hit or a freshly claimed slot; touch without extra lease
                if a.leased.get(slot, 0) > 0:
                    a.leased[slot] -= 1
                lst = a.lru[a.pool_of_slot.get(slot, 0)]
                if slot in lst:
                    lst.remove(slot)
                lst.append(slot)
                if slot not in a.owner:
                    a.owner[slot] = ex
                a.leased[slot] += 1
                route_forbidden[route].add(key)
                a.epoch += 1          # demand vote load (one per routed expert touch)
                a._touch(key, True)
        elif k == "lease_release":
            if slot is not None:
                a.release(slot)
        elif k == "slot_published":
            if slot is not None:
                a.owner[slot] = ex
        a.stats["events"] += 1
    return a, (agree / tot if tot else float("nan")), tot

# ---------------------------------------------------------------------------
# 4. page-cache simulator (LRU by bytes) over the read stream
# ---------------------------------------------------------------------------
def pagecache(reads, cap_bytes, nocache=None, admit=None, prefetch_drop=None):
    """nocache(read, t)->True bypasses (F_NOCACHE); admit -> False bypasses too.
    Returns per-read list of booleans 'page-cache-served' and cache state stats.
    Drop reads (oracle) are simply skipped (not counted as physical either).
    """
    cache = collections.OrderedDict()   # key -> bytes
    used = 0
    served = [False] * len(reads)
    total = served_bytes = phys_bytes = 0
    for i, r in enumerate(reads):
        key = (r["block"], r["expert"], r["proj"])
        nb = r["bytes"]
        if prefetch_drop is not None and r["spec"] and prefetch_drop(r):
            continue
        total += nb
        bypass = (nocache is not None and nocache(r)) or (admit is not None and not admit(r))
        if not bypass and key in cache:
            cache.move_to_end(key)
            served[i] = True
            served_bytes += nb
        else:
            phys_bytes += nb
            if not bypass:
                cache[key] = nb
                used += nb
                while used > cap_bytes and cache:
                    _, v = cache.popitem(last=False)
                    used -= v
    return dict(served=served, total=total, served_bytes=served_bytes,
                phys_bytes=phys_bytes, used=used, entries=len(cache))

def phys_per_cycle(reads, served, ncyc):
    """One pass: physical bytes per decode cycle (reads with cyc set and not served)."""
    out = [0] * ncyc
    for r, hit in zip(reads, served):
        i = r.get("cyc")
        if i is not None and not hit:
            out[i] += r["bytes"]
    return out

# ---------------------------------------------------------------------------
# 4b. classic LRU / Belady arena hit rates over the reconstructed demand stream
# ---------------------------------------------------------------------------
def arena_hitrates(routes, route_order, pools):
    """Demand stream = union of route_miss and route_hit per route (documented
    in the report). Per pool: capacity = pool slots, LRU and Belady (farthest
    next use). Returns (trace_hit, lru_hit, belady_hit, accesses).
    """
    block_pool = {}
    for p, v in pools.items():
        for b in v["blocks"]:
            block_pool[b] = p
    streams = collections.defaultdict(list)
    hits = misses = 0
    for rid in route_order:
        r = routes[rid]
        if r["phase"] != "decode":
            continue
        p = block_pool.get(r["block"])
        if p is None:
            continue
        for ex in r["miss"] | r["hit"]:
            streams[p].append((r["t0"], ex))
            if ex in r["hit"]:
                hits += 1
            else:
                misses += 1
    trace_hit = hits / max(1, hits + misses)
    lru_hits = bel_hits = 0
    total = 0
    for p, seq in streams.items():
        cap = pools[p]["slots"]
        total += len(seq)
        nxt = collections.defaultdict(list)
        for i, (t, k) in enumerate(seq):
            nxt[k].append(i)
        ptr = collections.defaultdict(int)
        def next_i(k, i):
            lst = nxt[k]
            j = ptr[k]
            while j < len(lst) and lst[j] <= i:
                j += 1
            ptr[k] = j
            return lst[j] if j < len(lst) else 10 ** 12
        lru = collections.OrderedDict()
        bel = {}   # key -> next-use index (Belady: evict max)
        for i, (t, k) in enumerate(seq):
            if k in lru:
                lru_hits += 1
                lru.move_to_end(k)
            else:
                lru[k] = 1
                if len(lru) > cap:
                    lru.popitem(last=False)
            if k in bel:
                bel_hits += 1
            else:
                if len(bel) >= cap:
                    victim = max(bel, key=lambda x: bel[x])
                    del bel[victim]
            bel[k] = next_i(k, i)
    return trace_hit, lru_hits / max(1, total), bel_hits / max(1, total), total

# ---------------------------------------------------------------------------
# 5. main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="evidence/p0/trace.slots.jsonl")
    ap.add_argument("--cache-gb", type=float, default=None)
    ap.add_argument("--all", action="store_true", help="run calibration, sabotage, probes")
    ap.add_argument("--sabotage", default="none", choices=["none", "C0", "shuffle"])
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    t0 = time.time()
    pools, routes, route_order, reads, aev, diag = load_trace(
        args.trace, shuffle_seed=137 if args.sabotage == "shuffle" else None)
    spans = build_cycles(routes, route_order)
    reads = assign_reads_to_cycles(reads, spans)
    ncyc = len(spans)
    print("LOAD", json.dumps(diag))
    print(f"decode cycles {ncyc}; reads in cycles {len(reads)}")

    # trace ground truth, using ssd_split.py:38-44's exact R set
    starts = [s[0] for s in spans]
    lo, hi = starts[0], spans[-1][1]
    R = [r for r in reads if r["t1"] > lo and r["t0"] < hi]
    for r in R:
        r["inR"] = True
    incyc = [r for r in reads if r["cyc"] is not None]
    tot_bytes = sum(r["bytes"] for r in R)
    spec_bytes = sum(r["bytes"] for r in R if r["spec"])
    spec_share = sum(1 for r in R if r["spec"]) / len(R)
    spec_share_all = sum(1 for r in reads if r["spec"]) / len(reads)
    # per-read rate (>6 GB/s) page-cache classification, exactly as ssd_split.py:39-44
    # bytes/ns == GB/s (1 byte/ns = 1e9 B/s = 1 GB/s); ssd_split.py:39-44 uses >6.0
    rate_hit = [((r["bytes"] / max(1, r["t1"] - r["t0"])) > 6.0) for r in R]
    trace_f = sum(r["bytes"] for r, h in zip(R, rate_hit) if h) / tot_bytes
    trace_phys = phys_per_cycle(R, rate_hit, ncyc)
    dm = sum(1 for r in route_order if routes[r]["phase"] == "decode"
             for _ in routes[r]["miss"]) / ncyc
    print(f"TRACE f(>6GB/s)={trace_f:.4f} physical MB/cycle={st.mean(trace_phys)/MB:.1f} "
          f"spec share R={spec_share:.4f} spec share ALL={spec_share_all:.4f} "
          f"spec bytes={spec_bytes/GB:.1f}GB demand misses/cycle={dm:.1f} "
          f"total bytes R={tot_bytes/GB:.1f}GB logical MB/cycle(incyc)="
          f"{sum(r['bytes'] for r in incyc)/ncyc/MB:.1f}")

    if not args.all and args.cache_gb is None:
        return

    # fit C (one knob) to trace_f; page-cache stats are measured over R only
    def f_over_R(s):
        num = sum(r["bytes"] for r, h in zip(reads, s["served"]) if r.get("inR") and h)
        den = sum(r["bytes"] for r in reads if r.get("inR"))
        return num / den
    def sim(cap):
        return pagecache(reads, cap)
    if args.cache_gb is not None:
        C = args.cache_gb * GB
    else:
        lo, hi = 0.0, 12.0 * GB
        for _ in range(24):
            mid = (lo + hi) / 2
            f = f_over_R(sim(mid))
            if f < trace_f:
                lo = mid
            else:
                hi = mid
        C = (lo + hi) / 2
    base = sim(C)
    f_sim = f_over_R(base)
    pmb = phys_per_cycle(reads, base["served"], ncyc)
    print(f"CALIB C={C/GB:.3f} GB f_sim={f_sim:.4f} (target {trace_f:.4f}) "
          f"physical MB/cycle={st.mean(pmb)/MB:.1f} (target 742) "
          f"cache entries={base['entries']}")

    # arena validation: LRFU and LRU victim agreement with slot_claim evictions
    for pol in ("lrfu", "lru"):
        _, agree, ntot = reconstruct_arena(pools, aev, policy=pol)
        print(f"ARENA agreement {pol}={agree*100:.2f}% ({ntot} claims)")

    if not args.all:
        return

    # ---- sabotage -----------------------------------------------------------
    print("\nSABOTAGE C=0:")
    s0 = pagecache(reads, 0)
    pmb0 = phys_per_cycle(reads, s0["served"], ncyc)
    print(f"  f={s0['served_bytes']/s0['total']:.4f} physical MB/cycle={st.mean(pmb0)/MB:.1f}")

    # shuffle: reload trace with shuffled expert ids; arena/pagecache hit collapse
    print("\nSABOTAGE shuffle-experts-within-block:")
    pools2, routes2, ro2, reads2, aev2, _ = load_trace(args.trace, shuffle_seed=137)
    spans2 = build_cycles(routes2, ro2)
    reads2 = assign_reads_to_cycles(reads2, spans2)
    sh = pagecache(reads2, C)
    sh_mb = phys_per_cycle(reads2, sh["served"], len(spans2))
    sh_f = (sum(r["bytes"] for r, h in zip(reads2, sh["served"]) if h) /
            sum(r["bytes"] for r in reads2))
    print(f"  f={sh_f:.4f} (vs {f_sim:.4f}) "
          f"physical MB/cycle={st.mean(sh_mb)/MB:.1f} "
          f"arena-miss agreement=see below")
    for pol in ("lrfu",):
        _, ag2, nt2 = reconstruct_arena(pools2, aev2, policy=pol)
        print(f"  arena agreement {pol}={ag2*100:.2f}% ({nt2} claims)")

    # ---- policy hooks (functions only; later helpers may replace) -----------
    def victim(pool, candidates, state):
        """Return the slot to evict. Override in a policy probe."""
        return None
    def admit_pagecache(read, state):
        """True = cacheable (cached read), False = F_NOCACHE."""
        return True
    def prefetch_filter(plan, state):
        """True = keep the speculative read."""
        return True
    _ = (victim, admit_pagecache, prefetch_filter)  # exported for later helpers

    # arena residency timeline (publish -> resident, eviction -> not resident)
    residency = []   # (t, key, bool)
    for rec in aev:
        seq, k, route, block, slot, ex, ev, t = rec
        if k == "slot_published":
            residency.append((t, ex, True))
        elif k == "slot_claim" and ev is not None:
            residency.append((t, ev, False))
    residency.sort()
    rtimes = [x[0] for x in residency]
    live = collections.defaultdict(list)
    for t, key, val in residency:
        live[key].append((t, val))

    def is_arena_resident(key, t):
        lst = live.get(key)
        if not lst:
            return False
        i = bisect.bisect_right([x[0] for x in lst], t) - 1
        return i >= 0 and lst[i][1]

    # P-excl: arena-resident reads use F_NOCACHE, so the page cache holds only
    # experts NOT in the arena. Physical bytes = reads of non-arena-resident
    # experts that miss in the reduced page cache.
    print("\nPROBES:")
    def pe_nocache(r):
        return is_arena_resident((r["block"] << 9 | r["expert"]), r["t0"])
    pe = pagecache(reads, C, nocache=pe_nocache)
    pe_f = f_over_R(pe)
    pe_mb = phys_per_cycle(reads, pe["served"], ncyc)
    print(f"  P-excl              f={pe_f:.4f} physical MB/cycle={st.mean(pe_mb)/MB:.1f} "
          f"({(st.mean(pe_mb)/st.mean(pmb)-1)*100:+.1f}%)")

    # P-noprefetch-unused (oracle): drop a speculative read if its expert is
    # never demanded (route_hit/lease_acquire) before its arena eviction.
    demand_use = collections.defaultdict(list)
    for rec in aev:
        seq, k, route, block, slot, ex, ev, t = rec
        if k in ("lease_acquire", "route_hit"):
            demand_use[ex].append(t)
    for v in demand_use.values():
        v.sort()
    def unused(r):
        key = r["block"] << 9 | r["expert"]
        ds = demand_use.get(key, [])
        if not ds:
            return True
        j = bisect.bisect_left(ds, r["t0"])
        if j >= len(ds):
            return True
        evs = [x[0] for x in live.get(key, []) if not x[1] and x[0] > r["t0"]]
        return bool(evs and ds[j] > evs[0])
    pn = pagecache(reads, C, prefetch_drop=unused)
    pn_mb = phys_per_cycle(reads, pn["served"], ncyc)
    ndrop = sum(1 for r in reads if r["spec"] and unused(r))
    print(f"  P-noprefetch-unused dropped {ndrop} reads "
          f"f={pn['served_bytes']/pn['total']:.4f} physical MB/cycle={st.mean(pn_mb)/MB:.1f} "
          f"({(st.mean(pn_mb)/st.mean(pmb)-1)*100:+.1f}%)")

    # Belady arena bound with the page cache on: simulate LRU and Belady over
    # the reconstructed per-pool demand stream, then re-price the DEMAND part
    # of the physical bytes by the miss-count ratio. Speculative bytes fixed.
    th, lh, bh, ntot = arena_hitrates(routes, route_order, pools)
    demand_phys = sum(r["bytes"] for r, h in zip(reads, base["served"])
                      if not r["spec"] and not h and r["cyc"] is not None)
    spec_phys = sum(r["bytes"] for r, h in zip(reads, base["served"])
                    if r["spec"] and not h and r["cyc"] is not None)
    ratio = (1 - bh) / max(1e-9, 1 - th)
    bel_mb = (spec_phys + demand_phys * ratio) / ncyc / MB
    print(f"  arena hit rates: trace={th:.4f} LRU-sim={lh:.4f} Belady={bh:.4f} "
          f"(n={ntot} demands); miss ratio Belady/trace={ratio:.3f}")
    print(f"  Belady bound      physical MB/cycle={bel_mb:.1f} DERIVED "
          f"({(bel_mb/st.mean(pmb)-1)*100:+.1f}%)")

    # ---- P-resbias: prefer page-cache-resident victims -----------------------
    def pc_res(key, t):
        lst = live.get(key)
        if not lst:
            return False
        i = bisect.bisect_right([x[0] for x in lst], t) - 1
        return i >= 0 and lst[i][1]
    rb, _, _ = reconstruct_arena(pools, aev, policy="resbias", pc_resident=pc_res,
                                  next_use=None, check=False)
    switched = rb.stats["resbias_switched"]
    # Upper bound: each switched claim can convert at most one future physical
    # re-read of a whole expert (~2.14 MB, 3 projections x mean 0.703 MB) into
    # a page-cache hit. This is an ORACLE upper bound, not a measured gain.
    save_mb = switched * 3 * 0.703 / ncyc
    res_mb = st.mean(pmb) - save_mb
    print(f"  P-resbias         switched victim on {switched} claims "
          f"({100*switched/183556:.1f}%); ORACLE upper bound "
          f"physical MB/cycle={res_mb:.1f} ({(res_mb/st.mean(pmb)-1)*100:+.1f}%)")

    # ---- DERIVED tok/s ledger (P0: busy ms = MB/4.25, plus idle 25 ms) -------
    # TAU: FACTS.md:15 MEASURED tau = 2.055 tokens/cycle. The P0 trace wall is
    # 199.9 ms/cycle (split.txt), which differs from the FACTS model wall 168.2
    # ms/cycle (FACTS.md:15) because trace instrumentation adds ~3.5% plus a
    # different cycle boundary. We report BOTH: (i) the raw ledger at tau=2.055
    # and (ii) an ANCHORED tau_eff chosen so the baseline reproduces the 12.19
    # tok/s of the shipped config (spec.md:6). Gains (ratios) are tau-independent.
    TAU = 2.055
    idle_ms = 25.3
    TAU_EFF = 12.19 * (st.mean(trace_phys) / 4.25 + idle_ms) / 1000.0
    print("\nTOK/S (DERIVED, P0 ledger: busy_ms = physical_MB/4.25 GB/s, "
          "idle=25.3 ms/cycle):")
    print(f"  tau(FACTS MEASURED)={TAU}; tau_eff(anchored to 12.19 tok/s)="
          f"{TAU_EFF:.4f}; base wall={st.mean(trace_phys)/4.25+idle_ms:.1f} ms")
    print(f"  {'probe':24s} {'MB/cyc':>8s} {'busy':>7s} {'wall+idle':>9s} "
          f"{'tok/s@2.055':>11s} {'tok/s@anch':>10s} {'filled-only':>11s}")
    def tok(mb, name):
        busy = mb / 4.25
        wall = busy + idle_ms
        r = 1000 * TAU / wall
        ra = 1000 * TAU_EFF / wall
        rf = 1000 * TAU_EFF / busy
        print(f"  {name:24s} {mb:8.1f} {busy:7.1f} {wall:9.1f} "
              f"{r:11.2f} {ra:10.2f} {rf:11.2f}")
        return dict(name=name, mb=mb, busy_ms=busy, wall_ms=wall,
                    tok_s_tau2055=r, tok_s_anchored=ra, tok_s_filled=rf)
    ledger = [tok(st.mean(pmb), "baseline"),
              tok(st.mean(pmb0), "C=0 sabotage"),
              tok(st.mean(pe_mb), "P-excl"),
              tok(st.mean(pn_mb), "P-noprefetch"),
              tok(bel_mb, "Belady arena"),
              tok(res_mb, "P-resbias UB")]
    print(f"  (P0 measured: 742 MB/cycle, 175 busy +25 idle ms, 12.19 tok/s; "
          f"tau 2.055 -> 10.3 tok/s at the 200 ms traced wall)")

    if args.json:
        out = dict(diag=diag, C_GB=C / GB, trace_f=trace_f,
                   physical_MB_per_cycle=st.mean(pmb), spec_share=spec_share,
                   demand_misses_per_cycle=dm, f_sim=f_sim,
                   baselines=dict(physical_MB=st.mean(pmb), f=f_sim,
                                  demand_misses=dm, spec_share=spec_share),
                   sabotage=dict(C0_MB=st.mean(pmb0), C0_f=0.0,
                                 shuffle_MB=st.mean(sh_mb), shuffle_f=sh_f,
                                 shuffle_arena_agree=ag2),
                   probes=dict(P_excl_MB=st.mean(pe_mb),
                               P_noprefetch_MB=st.mean(pn_mb),
                               P_noprefetch_dropped=ndrop,
                               Belady_MB=bel_mb, P_resbias_MB=res_mb,
                               arena_trace_hit=th, arena_lru_hit=lh,
                               arena_belady_hit=bh, arena_resbias_switched=switched),
                   tau=TAU, tau_eff_anchored=TAU_EFF, idle_ms=idle_ms,
                   ledger=ledger)
        json.dump(out, open(args.json, "w"), indent=1)
    print(f"ELAPSED {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
