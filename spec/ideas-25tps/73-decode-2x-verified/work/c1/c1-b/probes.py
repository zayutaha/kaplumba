#!/usr/bin/env python3
"""c1-b: calibration, sabotage, arena validation, policy probes, tok/s ledger."""
import csim, json, collections, math, bisect, random, os

HERE = csim.HERE
GB, MB = csim.GB, csim.MB
events, spans, starts, meta = csim.load()
res = {}

# ---------------------------------------------------------------- calibration
print("=== CALIBRATION SWEEP ===", flush=True)
sweep = []
for cgb in [0, 0.5, 1, 1.5, 2, 2.2, 2.3, 2.4, 2.45, 2.5, 2.6, 2.7, 2.8, 3, 3.5, 4, 4.5, 5, 6, 8]:
    r = csim.replay(events, spans, starts, meta, cgb * GB, no_arena=True)
    s = csim.summary(r, meta, spans)
    sweep.append(s)
    print(f"C={cgb:5.2f}GB fast={s['fast_share']:.4f} phys={s['phys_mb_cycle']:7.1f} "
          f"spec={s['spec_share']:.4f} obs_fast={s['obs_fast_share']} obs_phys={s['obs_phys_mb_cycle']}", flush=True)
targets = dict(phys_mb_cycle=742.1, fast_share=0.268, spec_share=0.502)
def err(s):
    return (abs(s['fast_share'] - targets['fast_share']) / targets['fast_share'] +
            abs(s['phys_mb_cycle'] - targets['phys_mb_cycle']) / targets['phys_mb_cycle'])
fit = min(sweep, key=err)
C = fit['cap_gb']
print("FIT", fit, "err", err(fit), flush=True)
res['calibration'] = dict(targets=targets, sweep=sweep, fit=fit, fit_error=err(fit))
# sabotage C=0 is in the sweep; record explicitly
res['sabotage_C0'] = [s for s in sweep if s['cap_gb'] == 0][0]

# ------------------------------------------------------------ arena validation
print("=== ARENA VALIDATION ===", flush=True)
# occupancy reconstruction check (exact)
owner = {}; n_real = 0; n_match = 0
for e in events:
    if e[0] == 'miss':
        p, s, evb, eve = e[3], e[5], e[6], e[7]
        old = owner.pop((p, s), None)
        if evb != csim.SENTINEL:
            n_real += 1
            n_match += (old == (evb, eve))
        owner[(p, s)] = (e[2], e[4])
occ_agree = n_match / n_real
print(f"occupancy reconstruction {n_match}/{n_real} = {occ_agree:.4f}", flush=True)
a = csim.Arena(meta['pools'])
n = 0; la = 0; lv = 0; early = {}
for e in events:
    if e[0] == 'rb': a.epoch = e[1]; a.phase = e[4]
    elif e[0] == 'lacq': a.leased[(e[1], e[2])] += 1
    elif e[0] == 'lrel': a.leased[(e[1], e[2])] -= 1
    elif e[0] == 'hit': a.hit(e[3], e[2], e[4], e[5])
    elif e[0] == 'miss':
        a.claim(e[1], e[2], e[3], e[4], e[5], e[6], e[7]); n += 1
        if n == 20000:
            early = dict(lrfu=a.agree_lrfu / a.victim_n, lru=a.agree_lru / a.victim_n,
                         n=a.victim_n)
victim = dict(lrfu=a.agree_lrfu / a.victim_n, lru=a.agree_lru / a.victim_n,
              n=a.victim_n, early=early, occupancy=occ_agree)
print("victim agreement", victim, flush=True)
res['arena'] = victim

# ------------------------------------- pure-prediction arena (LRU/LRFU/Belady)
print("=== ARENA PURE PREDICTION (from demand sets only) ===", flush=True)
routes = meta['routes']; demand = meta['demand']
# use lists per (block,expert) over decode routes; next use via bisect (Belady oracle)
uses = collections.defaultdict(list)
for route in sorted(routes):
    blk, pool, phase = routes[route]
    if phase != 'decode': continue
    for ex in demand[route]:
        uses[(blk, ex)].append(route)

def pred_arena(policy):
    own = {}; rev = {}; lru = {p: [] for p in meta['pools']}; pot = {}; free = {p: set(range(n)) for p, n in meta['pools'].items()}
    epoch = 0; phase = 'prefill'; miss = hit = 0; miss_cyc = collections.Counter()
    span_by_route = {}
    for route in sorted(routes):
        blk, pool, ph = routes[route]
        span_by_route[route] = ph
    for route in sorted(routes):
        blk, pool, ph = routes[route]
        epoch = route; phase = ph
        exps = sorted(demand[route])
        for ex in exps:
            key = (pool, blk, ex)
            if key in own:
                hit += 1
                lst = lru[pool]; lst.remove(own[key]); lst.append(own[key])
                if ph == 'decode':
                    now = epoch / csim.HALF_LIFE
                    p = pot.get(key, -math.inf)
                    pot[key] = now if p == -math.inf else math.log2(2**(p-now)+1)+now
                continue
            miss += 1
            if free[pool]:
                slot = free[pool].pop()
            else:
                cands = lru[pool]
                if policy == 'belady':
                    def nextuse_for(s, r=route):
                        k = rev.get((pool, s))
                        lst = uses.get((k[1], k[2]), ()) if k else ()
                        i = bisect.bisect_right(lst, r)
                        return lst[i] if i < len(lst) else 10**9
                    slot = min(cands, key=lambda s: -nextuse_for(s))
                elif policy == 'lru':
                    slot = cands[0]
                else:
                    slot = min(cands, key=lambda s: pot.get(rev.get((pool, s), (-1, -1, -1)), -math.inf))
                old = rev.pop((pool, slot), None)
                if old:
                    lru[pool].remove(slot); pot.pop(old, None); own.pop(old, None)
            own[key] = slot; rev[(pool, slot)] = key
            if ph == 'decode':
                now = epoch / csim.HALF_LIFE
                p = pot.get(key, -math.inf)
                pot[key] = now if p == -math.inf else math.log2(2**(p-now)+1)+now
            lru[pool].append(slot)
    return miss, hit

for pol in ('lru', 'lrfu', 'belady'):
    m, h = pred_arena(pol)
    print(f"arena {pol}: misses {m} hits {h} hit%={h/(m+h):.4f}", flush=True)
    res.setdefault('arena_pred', {})[pol] = dict(misses=m, hits=h, hit_rate=h/(m+h))

# ------------------------------------------------------------- sabotage shuffle
print("=== SABOTAGE: shuffle expert ids within each block ===", flush=True)
rng = random.Random(11)
# A consistent rename is LRU-invariant; break reuse by using a DIFFERENT
# permutation per decode cycle (and per block).
shuffle = {}
for ci in range(len(spans) + 1):
    for b in range(48):
        ids = list(range(512)); rng.shuffle(ids)
        for e, v in enumerate(ids): shuffle[(ci, b, e)] = v
for b in range(48):
    ids = list(range(512)); rng.shuffle(ids)
    for e, v in enumerate(ids): shuffle[(b, e)] = v
rs = csim.replay(events, spans, starts, meta, C * GB, shuffle_map=shuffle, no_arena=True)
ss = csim.summary(rs, meta, spans)
print("shuffled", ss, flush=True)
res['sabotage_shuffle'] = ss

# ------------------------------------------------------------------- probes
print("=== PROBES ===", flush=True)
base_r = csim.replay(events, spans, starts, meta, C * GB, no_arena=True)
base_s = csim.summary(base_r, meta, spans)
res['baseline'] = dict(summary=base_s,
                       phys_spec_gb=base_r['phys_spec']/GB, phys_demand_gb=base_r['phys_demand']/GB,
                       fast_spec_gb=base_r['fast_spec']/GB, fast_demand_gb=base_r['fast_demand']/GB)

# P-excl: read's expert is arena-resident at read time -> F_NOCACHE
resident_at = {}
live = set()
for e in events:
    if e[0] == 'miss':
        # old owner evicted from this slot
        old_owner = getattr(e, '_unused', None)
        live.discard((e[2], e[4]))   # placeholder, fixed below
    if e[0] == 'read':
        resident_at[e[1]] = None
# rebuild properly from slot_claim + read sequence order
live = {}
for e in events:
    if e[0] == 'miss':
        p, s, b, ex = e[3], e[5], e[2], e[4]
        if (p, s) in live: del live[(p, s)]
        live[(p, s)] = (b, ex)
    elif e[0] == 'read':
        t0, key = e[1], e[2]
        resident_at[t0] = (key[1] in {v[1] for v in live.values() if v[0] == key[0]})
def hook_excl(key, state):
    return not resident_at.get(state.last_t0, False)
# need t0 in state; wrap
class ExclHooks:
    def admit_pagecache(self, key, state):
        return not resident_at.get(state.last_t0, False)
# patch replay to set last_t0
def replay_excl(cap):
    pc_hooks = {"admit_pagecache": lambda key, state: not resident_at.get(state.last_t0, False)}
    return csim.replay(events, spans, starts, meta, cap, pc_hooks=pc_hooks, no_arena=True)
# monkey-patch PageCache.access to record t0 via a global t0 holder: simpler, precompute per-read decision
# Use a precomputed set of read t0 that are NOT arena resident.
nonres_t0 = set(t for t, v in resident_at.items() if not v)
def hook_excl2(key, state):
    return state.last_t0 in nonres_t0
# patch: set state.last_t0 before access by wrapping PageCache.access
orig_access = csim.PageCache.access
def access_with_t0(self, key, nb):
    return orig_access(self, key, nb)
csim.PageCache.access = access_with_t0
# Instead of fragile state threading, implement a dedicated replay for exclusivity.
def replay_with_admit(cap, admit_fn):
    pc = csim.PageCache(cap)
    phys_c = [0]*len(spans); fast_c = [0]*len(spans); tot_c = [0]*len(spans)
    obs_phys = [0]*len(spans); obs_fast = [0]*len(spans)
    phys_spec = phys_demand = 0
    n = len(spans)
    for e in events:
        if e[0] != 'read': continue
        t0, key, nb, sp, fast = e[1], e[2], e[3], e[4], e[5]
        if not admit_fn(t0, key, pc):
            pc.total += nb; pc.misses += 1; pc.phys += nb
            hit = False
        else:
            hit = pc.access(key, nb)
        if sp:
            if hit: pass
            else: phys_spec += nb
        else:
            if not hit: phys_demand += nb
        if n:
            i = bisect.bisect_right(starts, t0) - 1
            if i >= 0 and t0 < spans[i][1]:
                tot_c[i] += nb
                if hit: fast_c[i] += nb
                else: phys_c[i] += nb
                if fast: obs_fast[i] += nb
                else: obs_phys[i] += nb
    return dict(cap=cap, phys=pc.phys, fast=pc.fast, total=pc.total,
                phys_c=phys_c, fast_c=fast_c, tot_c=tot_c, obs_phys_c=obs_phys,
                obs_fast_c=obs_fast, phys_spec=phys_spec, phys_demand=phys_demand,
                fast_spec=0, fast_demand=0, spec_reads=sum(1 for e in events if e[0]=='read' and e[4]),
                hits=pc.hits, misses=pc.misses, claims=0, free_claims=0,
                victim_n=0, agree_lrfu=0, agree_lru=0, pc_bytes=pc.bytes, pc_items=len(pc.order))

r_excl = replay_with_admit(C*GB, lambda t0, key, pc: t0 in nonres_t0)
s_excl = csim.summary(r_excl, meta, spans)
print("P-excl", s_excl, flush=True)
res['P_excl'] = s_excl

# P-noprefetch-unused: oracle dropping speculative reads that did NOT satisfy
# their demand. Ground truth = route_miss_source(predicted=true, source_ready=false):
# the prediction named the expert but its bytes were not ready at claim time, so
# the prefetch was redundant. We drop speculative reads for (block,expert) pairs
# whose matching predicted misses are ALL source_ready=false.
rms_ready = collections.defaultdict(list)
rms_pred = collections.defaultdict(list)
for e in events:
    if e[0] == 'rms':
        rms_pred[(e[1], e[2])].append(e[3])
        rms_ready[(e[1], e[2])].append(e[4])
unused_pairs = {be for be, preds in rms_pred.items()
                if preds and all(preds) and not any(rms_ready[be])}
spec_t0_be = collections.defaultdict(list)
for e in events:
    if e[0] == 'read' and e[4]:
        spec_t0_be[(e[2][0], e[2][1])].append(e[1])
drop = set()
for be in unused_pairs:
    drop.update(spec_t0_be.get(be, ()))
spec_total = sum(1 for e in events if e[0]=='read' and e[4])
print(f"oracle: predicted pairs={len(rms_pred)} unused pairs={len(unused_pairs)} "
      f"drop spec reads={len(drop)}/{spec_total}", flush=True)
r_np = csim.replay(events, spans, starts, meta, C*GB, drop_spec_keys=drop, no_arena=True)
s_np = csim.summary(r_np, meta, spans)
print("P-noprefetch-unused", s_np, flush=True)
res['P_noprefetch_unused'] = dict(summary=s_np, dropped_spec_reads=len(drop),
                                  total_spec_reads=spec_total, unused_pairs=len(unused_pairs))

# ---- Aggressive upper-bound oracle (drop spec reads never re-read before eviction) ----
cache = collections.OrderedDict(); cbytes = 0
specs_since = collections.defaultdict(list); used_spec = set()
for e in events:
    if e[0] != 'read': continue
    t0, key, nb, sp = e[1], e[2], e[3], e[4]
    if key in cache:
        cache.move_to_end(key)
        for t in specs_since.pop(key, []): used_spec.add(t)
        if sp: specs_since[key].append(t0)
    else:
        specs_since.pop(key, None)
        cache[key] = nb; cbytes += nb
        while cbytes > C*GB and cache:
            _, v = cache.popitem(last=False); cbytes -= v
        if sp: specs_since[key].append(t0)
drop_agg = {e[1] for e in events if e[0]=='read' and e[4] and e[1] not in used_spec}
r_npa = csim.replay(events, spans, starts, meta, C*GB, drop_spec_keys=drop_agg, no_arena=True)
s_npa = csim.summary(r_npa, meta, spans)
print("P-noprefetch-unused AGGRESSIVE", s_npa, "dropped", len(drop_agg), flush=True)
res['P_noprefetch_unused_aggressive'] = dict(summary=s_npa, dropped_spec_reads=len(drop_agg))

# P-resbias: arena victim prefers page-cache-resident experts (victim hook with shared pc)
# Implement as a dedicated exact-mode arena replay with a pc state available at claim time.
def resbias_replay(cap):
    pc = csim.PageCache(cap)
    arena = csim.Arena(meta['pools'])
    n = len(spans); phys_c=[0]*n; fast_c=[0]*n; tot_c=[0]*n
    res_keys = set()
    def resident_keys():
        return res_keys
    for e in events:
        k = e[0]
        if k == 'rb': arena.epoch=e[1]; arena.phase=e[4]
        elif k=='lacq': arena.leased[(e[1],e[2])]+=1
        elif k=='lrel': arena.leased[(e[1],e[2])]-=1
        elif k=='hit': arena.hit(e[3],e[2],e[4],e[5])
        elif k=='miss': arena.claim(e[1],e[2],e[3],e[4],e[5],e[6],e[7])
        elif k=='read':
            hit = pc.access(e[2], e[3])
            # maintain a (block,expert) set approximation of page cache residency
            key=e[2]; be=(key[0],key[1])
            if hit: res_keys.add(be)
            elif be in res_keys and pc.bytes > cap*0.98: res_keys.discard(be)
    return pc
# A simpler, defensible resbias proxy: bias victim choice toward experts whose
# (block,expert) key is currently in the calibrated page cache. Implement by
# replaying with the victim hook reading pc.order.
pc_shared = csim.PageCache(C*GB)
def resbias_victim(pool, cands, state):
    pcset = set(k[:2] for k in pc_shared.order)
    def score(s):
        key = state.owner.get((pool, s))
        return (0 if key in pcset else 1, state.pot.get((pool,)+key, -math.inf) if key else -math.inf)
    return min(cands, key=score)
# run a combined replay where pc and arena advance in the same event loop
def replay_resbias(cap):
    pc = csim.PageCache(cap)
    a = csim.Arena(meta['pools'], hooks={'victim': resbias_victim})
    # make hook see this pc
    global pc_shared; pc_shared = pc
    phys_spec=phys_demand=0; spec_reads=0
    n=len(spans); phys_c=[0]*n; fast_c=[0]*n; tot_c=[0]*n
    for e in events:
        k=e[0]
        if k=='rb': a.epoch=e[1]; a.phase=e[4]
        elif k=='lacq': a.leased[(e[1],e[2])]+=1
        elif k=='lrel': a.leased[(e[1],e[2])]-=1
        elif k=='hit': a.hit(e[3],e[2],e[4],e[5])
        elif k=='miss': a.claim(e[1],e[2],e[3],e[4],e[5],e[6],e[7])
        elif k=='read':
            hit=pc.access(e[2],e[3])
            if e[4]: spec_reads+=1
            if not hit:
                if e[4]: phys_spec+=e[3]
                else: phys_demand+=e[3]
            i=bisect.bisect_right(starts,e[1])-1
            if n and i>=0 and e[1]<spans[i][1]:
                tot_c[i]+=e[3]
                if hit: fast_c[i]+=e[3]
                else: phys_c[i]+=e[3]
    return dict(cap=cap, phys=pc.phys, fast=pc.fast, total=pc.total,
                phys_c=phys_c, fast_c=fast_c, tot_c=tot_c, obs_phys_c=[0]*n, obs_fast_c=[0]*n,
                phys_spec=phys_spec, phys_demand=phys_demand, fast_spec=0, fast_demand=0,
                spec_reads=spec_reads, hits=pc.hits, misses=pc.misses, claims=a.claims,
                free_claims=a.free_claims, victim_n=a.victim_n, agree_lrfu=a.agree_lrfu,
                agree_lru=a.agree_lru, pc_bytes=pc.bytes, pc_items=len(pc.order))
r_rb = replay_resbias(C*GB)
s_rb = csim.summary(r_rb, meta, spans)
print("P-resbias", s_rb, flush=True)
res['P_resbias'] = s_rb

# --------------------------------------------------------------- Belady bound
# Full replay: same demand stream, same page cache, but ARENA evicts the resident
# expert whose next demand is farthest (Belady). Uses the exact trace occupancy;
# only the victim choice changes. next-use from demand sets over decode routes.
uses = collections.defaultdict(list)
for route in sorted(routes):
    blk, pool, ph = routes[route]
    if ph != 'decode': continue
    for ex in demand[route]:
        uses[(blk, ex)].append(route)
def belady_victim(pool, cands, state):
    r = state.epoch
    def nu(s):
        key = state.owner.get((pool, s))
        if not key: return 10**9
        lst = uses.get(key, ())
        i = bisect.bisect_right(lst, r)
        return lst[i] if i < len(lst) else 10**9
    return max(cands, key=nu)
def replay_belady(cap):
    pc = csim.PageCache(cap)
    a = csim.Arena(meta['pools'], hooks={'victim': belady_victim})
    n=len(spans); phys_c=[0]*n; fast_c=[0]*n; tot_c=[0]*n
    phys_spec=phys_demand=0; spec_reads=0
    for e in events:
        k=e[0]
        if k=='rb': a.epoch=e[1]; a.phase=e[4]
        elif k=='lacq': a.leased[(e[1],e[2])]+=1
        elif k=='lrel': a.leased[(e[1],e[2])]-=1
        elif k=='hit': a.hit(e[3],e[2],e[4],e[5])
        elif k=='miss': a.claim(e[1],e[2],e[3],e[4],e[5],e[6],e[7])
        elif k=='read':
            hit=pc.access(e[2],e[3])
            if e[4]: spec_reads+=1
            if not hit:
                if e[4]: phys_spec+=e[3]
                else: phys_demand+=e[3]
            i=bisect.bisect_right(starts,e[1])-1
            if n and i>=0 and e[1]<spans[i][1]:
                tot_c[i]+=e[3]
                if hit: fast_c[i]+=e[3]
                else: phys_c[i]+=e[3]
    return dict(cap=cap, phys=pc.phys, fast=pc.fast, total=pc.total,
                phys_c=phys_c, fast_c=fast_c, tot_c=tot_c, obs_phys_c=[0]*n, obs_fast_c=[0]*n,
                phys_spec=phys_spec, phys_demand=phys_demand, fast_spec=0, fast_demand=0,
                spec_reads=spec_reads, hits=pc.hits, misses=pc.misses, claims=a.claims,
                free_claims=a.free_claims, victim_n=a.victim_n, agree_lrfu=a.agree_lrfu,
                agree_lru=a.agree_lru, pc_bytes=pc.bytes, pc_items=len(pc.order))
r_bel = replay_belady(C*GB)
s_bel = csim.summary(r_bel, meta, spans)
print("Belady arena bound (full replay)", s_bel, flush=True)
res['belady_bound'] = dict(summary=s_bel,
                           pure_pred_lru_misses=res['arena_pred']['lru']['misses'],
                           pure_pred_belady_misses=res['arena_pred']['belady']['misses'])

# -------------------------------------------------------------- tok/s ledger
def tok_s(mb_cycle, tau, idle_ms=25.3, busy_rate=4.25):
    busy = mb_cycle / busy_rate
    wall = busy + idle_ms
    # tok/s = tau tokens/cycle / (wall ms/cycle / 1000)
    return tau*1000/wall, busy, wall
TAU = 2.3   # shipped 10.70 GB config, FACTS/done_lines 2.3-2.9 tok/cycle
for label, mb in [('baseline', fit['phys_mb_cycle']),
                  ('P-excl', s_excl['phys_mb_cycle']),
                  ('P-noprefetch-unused', s_np['phys_mb_cycle']),
                  ('P-noprefetch AGGRESSIVE', s_npa['phys_mb_cycle']),
                  ('P-resbias', s_rb['phys_mb_cycle']),
                  ('Belady bound', s_bel['phys_mb_cycle'])]:
    tps, busy, wall = tok_s(mb, TAU)
    tps_filled, _, wall_filled = tok_s(mb, TAU, idle_ms=0)
    print(f"LEDGER {label:22s} mb={mb:7.1f} busy={busy:6.1f}ms wall={wall:6.1f}ms "
          f"tok/s={tps:5.2f} (idle filled {tps_filled:5.2f})", flush=True)
    res.setdefault('ledger', {})[label] = dict(mb=mb, busy_ms=busy, wall_ms=wall,
                                              tok_s=tps, tok_s_idle_filled=tps_filled)
res['tau'] = TAU
json.dump(res, open(os.path.join(HERE, 'c1b_results.json'), 'w'), indent=1)
print("WROTE c1b_results.json", flush=True)
