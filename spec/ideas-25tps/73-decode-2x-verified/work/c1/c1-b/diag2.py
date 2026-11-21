#!/usr/bin/env python3
"""Find which victim policy matches slot_claim evictions, on first N real evictions."""
import csim, collections, math, random
events, spans, starts, meta = csim.load()

owner = {}          # (pool,slot)->(block,expert)
lru = {p: [] for p in meta['pools']}
pot = {}
leased = collections.Counter()
lastload = {}
epoch = 0
gen = {}            # (pool,slot) -> claim counter
cnt = [0]
agree = collections.Counter()
nreal = 0
examples = []

def vote(key):
    now = epoch / csim.HALF_LIFE
    p = pot.get(key, -math.inf)
    pot[key] = now if p == -math.inf else math.log2(2.0**(p-now)+1.0)+now

def touch(pool, slot):
    lastload[(pool,slot)] = epoch
    try: lru[pool].remove(slot)
    except ValueError: pass
    lru[pool].append(slot)
    k = owner.get((pool,slot))
    if k: vote((pool,)+k)

for e in events:
    k = e[0]
    if k == 'rb': epoch = e[1]
    elif k == 'lacq': leased[(e[1],e[2])] += 1
    elif k == 'lrel': leased[(e[1],e[2])] -= 1
    elif k == 'hit': touch(e[3], e[5])
    elif k == 'miss':
        route,block,pool,expert,slot,evb,eve = e[1],e[2],e[3],e[4],e[5],e[6],e[7]
        cands = [s for s in lru[pool] if leased.get((pool,s),0)==0 and lastload.get((pool,s))!=epoch]
        if evb != csim.SENTINEL and cands:
            nreal += 1
            pos = {s:i for i,s in enumerate(lru[pool])}
            preds = {}
            preds['lrfu'] = min(cands, key=lambda s:(pot.get((pool,)+owner[(pool,s)],-math.inf), pos[s]))
            preds['lru']  = min(cands, key=lambda s: pos[s])
            preds['minslot'] = min(cands)
            preds['maxslot'] = max(cands)
            preds['oldestgen'] = min(cands, key=lambda s: gen.get((pool,s),0))
            preds['newestgen'] = max(cands, key=lambda s: gen.get((pool,s),0))
            preds['minuse'] = min(cands, key=lambda s: len([1 for _ in ()]))  # placeholder
            for name,pred in preds.items():
                if owner.get((pool,pred)) == (evb,eve): agree[name] += 1
            if len(examples) < 8:
                examples.append((route,block,pool,slot,(evb,eve),
                                 {n:(p, owner.get((pool,p))) for n,p in preds.items()}, len(cands)))
        # update state with trace's slot
        if (pool,slot) in lru[pool]: lru[pool].remove(slot)
        old = owner.pop((pool,slot), None)
        if old: pot.pop((pool,)+old, None)
        owner[(pool,slot)] = (block,expert)
        cnt[0]+=1; gen[(pool,slot)]=cnt[0]
        vote((pool,block,expert))
        lastload[(pool,slot)]=epoch
        lru[pool].append(slot)
        if nreal > 8000: break
print("real evictions examined", nreal)
for name in ['lrfu','lru','minslot','maxslot','oldestgen','newestgen']:
    print(f"  {name:10s} {agree[name]/max(1,nreal):.4f}")
print("examples:")
for ex in examples:
    print(" ", ex)
