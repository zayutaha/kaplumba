#!/usr/bin/env python3
"""csim.py — trace-driven cache simulator for PHYSICAL SSD bytes (spec73 C1, c1-b).

Streams evidence/p0/trace.slots.jsonl once, compacts it into a sequence-ordered
event list, then replays two caches and fits ONE free parameter, the OS page-cache
capacity C:

  * ARENA: 7 per-format slot pools (2362 slots). Shipped LRFU replacement
           (SlotRecycler.cpp:105-141, 307-338; half-life 128, ExpertCachePolicy.hpp:31)
           with lease exclusion. Validated against the trace's own slot_claim
           evictions (agreement %) and the trace's miss count.
  * PAGECACHE: LRU over experts.bin piece keys, capacity C bytes. A read that
           misses costs physical SSD bytes; a hit is page-cache-served. Ground
           truth = read's own rate > 6 GB/s (bench/ssd_split.py:5,39-40).

Only C is fitted. Policy hooks victim(), admit_pagecache(), prefetch_filter()
are module-level functions for later helpers to fill.

Usage: python3 csim.py [--quick]
"""
import json, sys, math, bisect, collections, os

TRACE = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl"
HERE = os.path.dirname(os.path.abspath(__file__))
HALF_LIFE = 128.0                 # ExpertCachePolicy.hpp:31
SENTINEL = 4294967295
FAST_GBPS = 6.0                   # bench/ssd_split.py:5
GB = 1e9
MB = 1e6


# ---------------------------------------------------------------------------
# 0. Trace compaction (one streaming pass, RAM < 1.5 GB)
# ---------------------------------------------------------------------------
def load(path=TRACE):
    """Compact trace -> (events, spans, starts, meta).

    events (sequence order):
      ('pool', pool, slots)
      ('rb', route, block, pool, phase)                       route_begin
      ('hit', route, block, pool, expert, slot)               route_hit
      ('miss', route, block, pool, expert, slot, evb, eve)    slot_claim (+ route_miss)
      ('lacq', pool, slot), ('lrel', pool, slot)
      ('read', t0, key, bytes, speculative, observed_fast)    paired read_start/finish
      ('raplan', source_route, block, speculative, cand_adm, experts_tuple)
      ('rastart', source_route, block, pool, expert)
    spans: decode-cycle (t0,t1) time spans; starts: their t0 list (for bisect).
    """
    pools = {}
    events = []
    routes = {}
    open_ = collections.defaultdict(collections.deque)
    rb_list = []
    demand = collections.defaultdict(set)
    claims = []
    nlines = 0
    with open(path) as f:
        for line in f:
            nlines += 1
            if ('"read_start"' not in line and '"read_finish"' not in line and
                '"route_begin"' not in line and '"route_hit"' not in line and
                '"slot_claim"' not in line and '"lease_acquire"' not in line and
                '"lease_release"' not in line and '"read_ahead_plan"' not in line and
                '"read_ahead_start"' not in line and '"pool_init"' not in line and
                '"route_miss_source"' not in line):
                continue
            d = json.loads(line); k = d.get("kind")
            if k == "pool_init":
                pools[d["pool"]] = d["slots"]
                events.append(('pool', d["pool"], d["slots"]))
            elif k == "route_begin":
                routes[d["route"]] = (d["block"], d["pool"], d["phase"])
                rb_list.append((d["timestamp_ns"], d["route"], d["block"],
                                d["phase"], d["request"], d["cycle"]))
                events.append(('rb', d["route"], d["block"], d["pool"], d["phase"]))
            elif k == "route_hit":
                demand[d["route"]].add(d["expert"])
                events.append(('hit', d["route"], d["block"], d["pool"], d["expert"], d["slot"]))
            elif k == "slot_claim":
                demand[d["route"]].add(d["expert"])
                events.append(('miss', d["route"], d["block"], d["pool"], d["expert"],
                               d["slot"], d["evicted_block"], d["evicted_expert"]))
            elif k == "lease_acquire":
                events.append(('lacq', d["pool"], d["slot"]))
            elif k == "lease_release":
                events.append(('lrel', d["pool"], d["slot"]))
            elif k == "read_start":
                key = (d["expert_first"], d["expert_count"], d["projection"], d["piece_from"])
                pk = (d["block"], d["pool"], key)
                open_[pk].append((d["timestamp_ns"], d["bytes"], bool(d["speculative"])))
            elif k == "read_finish":
                pk = (d["block"], d["pool"], (d["expert_first"], d["expert_count"],
                                              d["projection"], d["piece_from"]))
                if open_[pk]:
                    t0, nb, sp = open_[pk].popleft()
                    fast = (nb / max(1, d["timestamp_ns"] - t0)) > FAST_GBPS
                    # file byte range is (layer/block, expert, projection, piece offset):
                    # expert k in layer 0 != expert k in layer 1 (51 GB file).
                    events.append(('read', t0, (d["block"], d["expert_first"], d["expert_count"],
                                                d["projection"], d["piece_from"]), nb, sp, fast))
            elif k == "read_ahead_plan":
                events.append(('raplan', d["source_route"], d["block"], bool(d["speculative"]),
                               bool(d["candidate_admission"]), tuple(d["experts"])))
            elif k == "read_ahead_start":
                events.append(('rastart', d["source_route"], d["block"], d["pool"], d["expert"]))
            elif k == "route_miss_source":
                events.append(('rms', d["block"], d["expert"], bool(d["predicted"]),
                               bool(d["source_ready"])))
    cyc = []; cur = None
    for x in rb_list:
        if x[3] != "decode":
            cur = None; continue
        if cur is None or (x[4], x[5]) != (cur[0][4], cur[0][5]) or x[2] <= cur[-1][2]:
            cur = [x]; cyc.append(cur)
        else:
            cur.append(x)
    spans = [(c[0][0], cyc[i+1][0][0]) for i, c in enumerate(cyc[:-1])
             if len(c) == 48 and cyc[i+1][0][4] == c[0][4] and
             cyc[i+1][0][0] - c[0][0] < 2_000_000_000]
    starts = [a for a, b in spans]
    meta = dict(nlines=nlines, n_events=len(events), n_routes=len(routes),
                n_claims=sum(1 for e in events if e[0] == 'miss'),
                n_reads=sum(1 for e in events if e[0] == 'read'),
                n_cycles=len(spans), pools=pools, demand=demand, routes=routes,
                n_miss=sum(1 for e in events if e[0] == 'miss'),
                n_hit=sum(1 for e in events if e[0] == 'hit'),
                decode_reads=sum(1 for e in events if e[0] == 'read' and
                                 bisect.bisect_left(starts, e[1]) < len(spans) and
                                 e[1] < spans[bisect.bisect_right(starts, e[1]) - 1][1]))
    return events, spans, starts, meta


# ---------------------------------------------------------------------------
# 1. Hooks (filled by later helpers; kept as plain functions)
# ---------------------------------------------------------------------------
def victim(pool, candidates, state):
    """ARENA victim: return the slot to evict. state exposes lrfu_victim(),
    lru_victim(), slot_owner, pot (potentials) and pagecache set."""
    return state.lrfu_victim(pool, candidates)


def admit_pagecache(read, state):
    """True = cacheable (F_RDAHEAD, enters LRU); False = F_NOCACHE."""
    return True


def prefetch_filter(plan, state):
    """plan = (source_route, block, speculative, cand_adm, experts); return experts to read."""
    return list(plan[4])


# ---------------------------------------------------------------------------
# 2. Arena (exact occupancy from trace + policy prediction)
# ---------------------------------------------------------------------------
class Arena:
    def __init__(self, pools, hooks=None):
        self.pools = dict(pools)
        self.hooks = hooks or {}
        self.owner = {}                       # (pool,slot) -> (block,expert)
        self.slotof = {}                      # (pool,block,expert) -> slot
        self.lru = {p: [] for p in pools}     # MRU at end
        self.pot = {}                         # (pool,block,expert) -> potential
        self.leased = collections.Counter()
        self.lastload = {}                    # (pool,slot) -> route serial last touched
        self.epoch = 0
        self.phase = "prefill"                # longChunk(phase,rows) suppresses votes
        self.free = {p: list(reversed(range(n))) for p, n in pools.items()}
        self.victim_n = self.agree_lrfu = self.agree_lru = 0
        self.claims = self.free_claims = 0
        self.hooks = hooks or {}

    def vote(self, key):
        if self.phase != "decode":
            return                            # longChunk() disables LRFU votes in prefill
        now = self.epoch / HALF_LIFE
        p = self.pot.get(key, -math.inf)
        if p == -math.inf:
            self.pot[key] = now
        else:
            self.pot[key] = math.log2(2.0 ** (p - now) + 1.0) + now

    def touch(self, pool, slot):
        self.lastload[(pool, slot)] = self.epoch
        lst = self.lru[pool]
        try: lst.remove(slot)
        except ValueError: pass
        lst.append(slot)
        key = self.owner.get((pool, slot))
        if key is not None: self.vote((pool,) + key)

    def candidates(self, pool):
        return [s for s in self.lru[pool]
                if self.leased.get((pool, s), 0) == 0 and self.lastload.get((pool, s)) != self.epoch]

    def lrfu_victim(self, pool, candidates):
        best, bestp, bestpos = None, math.inf, -1
        lru = self.lru[pool]
        pos = {s: i for i, s in enumerate(lru)}
        for s in candidates:
            key = self.owner.get((pool, s))
            p = self.pot.get((pool,) + key, -math.inf) if key else -math.inf
            sp = pos.get(s, 0)
            if p < bestp or (p == bestp and sp < bestpos):
                best, bestp, bestpos = s, p, sp
        return best

    def lru_victim(self, pool, candidates):
        best, bestpos = None, math.inf
        for s in candidates:
            sp = self.lru[pool].index(s)
            if sp < bestpos: best, bestpos = s, sp
        return best

    def claim(self, route, block, pool, expert, slot, evb, eve):
        self.epoch = route
        self.claims += 1
        key = (pool, block, expert)
        if self.free[pool]:
            self.free[pool].pop()
            self.free_claims += 1
        else:
            cands = self.candidates(pool)
            pred = (self.hooks["victim"](pool, cands, self) if "victim" in self.hooks
                    else self.lrfu_victim(pool, cands))
            pred_key = self.owner.get((pool, pred)) if pred is not None else None
            self.victim_n += 1
            if evb != SENTINEL:
                if pred_key == (evb, eve): self.agree_lrfu += 1
                if self.lru_victim(pool, cands) == slot: self.agree_lru += 1
            old = self.owner.pop((pool, slot), None)
            if old is not None:
                self.slotof.pop((pool,) + old, None); self.pot.pop((pool,) + old, None)
                try: self.lru[pool].remove(slot)
                except ValueError: pass
        self.owner[(pool, slot)] = (block, expert)
        self.slotof[key] = slot
        self.lastload[(pool, slot)] = self.epoch
        self.vote(key)
        try: self.lru[pool].remove(slot)
        except ValueError: pass
        self.lru[pool].append(slot)

    def hit(self, pool, block, expert, slot):
        self.touch(pool, slot)


# ---------------------------------------------------------------------------
# 3. Page cache (LRU over piece keys)
# ---------------------------------------------------------------------------
class PageCache:
    def __init__(self, cap, hooks=None):
        self.cap = cap
        self.order = collections.OrderedDict()
        self.bytes = 0
        self.hooks = hooks or {}
        self.phys = self.fast = self.total = 0
        self.hits = self.misses = 0

    def access(self, key, nb):
        self.total += nb
        admit = self.hooks["admit_pagecache"](key, self) if "admit_pagecache" in self.hooks else True
        if admit and key in self.order:
            self.order.move_to_end(key); self.fast += nb; self.hits += 1
            return True
        self.misses += 1; self.phys += nb
        if not admit: return False
        self.order[key] = nb; self.bytes += nb
        while self.bytes > self.cap and self.order:
            _, v = self.order.popitem(last=False); self.bytes -= v
        return False


# ---------------------------------------------------------------------------
# 4. Replay
# ---------------------------------------------------------------------------
def replay(events, spans, starts, meta, cap, pc_hooks=None, arena_hooks=None,
           drop_spec_keys=None, shuffle_map=None, belady=False, no_arena=False):
    arena = Arena(meta["pools"], arena_hooks)
    pc = PageCache(cap, pc_hooks)
    # decode-cycle buckets (start ts in [c0,c1)); measured ground truth alongside
    phys_c = [0] * len(spans); fast_c = [0] * len(spans); tot_c = [0] * len(spans)
    obs_phys_c = [0] * len(spans); obs_fast_c = [0] * len(spans)
    spec_reads = spec_bytes = 0
    phys_spec = phys_demand = fast_spec = fast_demand = 0
    n = len(spans)
    for e in events:
        k = e[0]
        if not no_arena:
            if k == 'rb':
                arena.epoch = e[1]; arena.phase = e[4]
            elif k == 'lacq':
                arena.leased[(e[1], e[2])] += 1
            elif k == 'lrel':
                arena.leased[(e[1], e[2])] -= 1
            elif k == 'hit':
                arena.hit(e[3], e[2], e[4], e[5])
            elif k == 'miss':
                arena.claim(e[1], e[2], e[3], e[4], e[5], e[6], e[7])
        if k == 'read':
            _, t0, key, nb, sp, fast = e
            if drop_spec_keys is not None and sp and (key in drop_spec_keys or t0 in drop_spec_keys):
                continue
            pkey = key
            if shuffle_map is not None:
                ci = bisect.bisect_right(starts, t0) - 1 if starts else -1
                if (ci, key[0], key[1]) in shuffle_map:
                    pkey = (key[0], shuffle_map[(ci, key[0], key[1])], key[2], key[3], key[4])
                else:
                    pkey = (key[0], shuffle_map.get((key[0], key[1]), key[1]), key[2], key[3], key[4])
            hit = pc.access(pkey, nb)
            if sp:
                spec_reads += 1; spec_bytes += nb
                if hit: fast_spec += nb
                else: phys_spec += nb
            else:
                if hit: fast_demand += nb
                else: phys_demand += nb
            if n:
                i = bisect.bisect_right(starts, t0) - 1
                if i >= 0 and t0 < spans[i][1]:
                    tot_c[i] += nb
                    if hit: fast_c[i] += nb
                    else: phys_c[i] += nb
                    if fast: obs_fast_c[i] += nb
                    else: obs_phys_c[i] += nb
    return dict(cap=cap, phys=pc.phys, fast=pc.fast, total=pc.total,
                phys_c=phys_c, fast_c=fast_c, tot_c=tot_c,
                obs_phys_c=obs_phys_c, obs_fast_c=obs_fast_c,
                hits=pc.hits, misses=pc.misses, spec_reads=spec_reads,
                spec_bytes=spec_bytes, phys_spec=phys_spec, phys_demand=phys_demand,
                fast_spec=fast_spec, fast_demand=fast_demand,
                claims=arena.claims,
                free_claims=arena.free_claims, victim_n=arena.victim_n,
                agree_lrfu=arena.agree_lrfu, agree_lru=arena.agree_lru,
                pc_bytes=pc.bytes, pc_items=len(pc.order))


def summary(res, meta, spans):
    n = len(spans)
    # decode-cycle aggregates (the calibration domain)
    dtot = sum(res["tot_c"]); dphys = sum(res["phys_c"]); dfast = sum(res["fast_c"])
    otot = sum(res["obs_phys_c"]) + sum(res["obs_fast_c"])
    ofast = sum(res["obs_fast_c"])
    fs = dfast / dtot if dtot else 0.0
    pcyc = dphys / MB / n if n else 0.0
    ss = res["spec_reads"] / meta["n_reads"]
    ag = res["agree_lrfu"] / res["victim_n"] if res["victim_n"] else None
    agl = res["agree_lru"] / res["victim_n"] if res["victim_n"] else None
    return dict(cap_gb=round(res["cap"] / GB, 3), fast_share=round(fs, 4),
                phys_mb_cycle=round(pcyc, 1), spec_share=round(ss, 4),
                obs_fast_share=round(ofast / otot, 4) if otot else None,
                obs_phys_mb_cycle=round(sum(res["obs_phys_c"]) / MB / n, 1) if n else None,
                decode_total_mb=round(dtot / MB, 0),
                victim_agree_lrfu=(round(ag, 4) if ag is not None else None),
                victim_agree_lru=(round(agl, 4) if agl is not None else None),
                free_claims=res["free_claims"], claims=res["claims"],
                total_gb=round(res["total"] / GB, 2), phys_gb=round(res["phys"] / GB, 2))


def main():
    quick = "--quick" in sys.argv
    events, spans, starts, meta = load()
    print("# loaded", meta["nlines"], "lines;", meta["n_events"], "events;",
          meta["n_reads"], "reads (decode", meta["decode_reads"], ");",
          meta["n_claims"], "claims;", meta["n_cycles"], "cycles; pools", meta["pools"],
          file=sys.stderr)
    caps = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 7, 8, 10]
    if quick: caps = [0, 2, 3, 4, 4.5, 5, 6, 8, 10]
    sweep = []
    for cgb in caps:
        r = replay(events, spans, starts, meta, cgb * GB, no_arena=True)
        s = summary(r, meta, spans)
        sweep.append(s)
        print(f"C={cgb:5.1f}GB fast={s['fast_share']:.4f} phys={s['phys_mb_cycle']:7.1f}MB/cyc "
              f"spec={s['spec_share']:.4f} totalGB={s['total_gb']:.1f} "
              f"agreeLRFU={s['victim_agree_lrfu']} agreeLRU={s['victim_agree_lru']}", file=sys.stderr)
    out = dict(meta={k: meta[k] for k in ("nlines", "n_events", "n_reads", "decode_reads",
                                          "n_claims", "n_cycles", "pools", "n_miss", "n_hit")},
               targets=dict(phys_mb_cycle=742.1, fast_share=0.268, spec_share=0.502),
               sweep=sweep)
    json.dump(out, open(os.path.join(HERE, "csim_sweep.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
