#!/usr/bin/env python3
"""Diagnose: (a) page-cache key space and observed fast/slow, (b) arena victim."""
import json, collections, bisect, csim, sys

events, spans, starts, meta = csim.load()

# ---- page cache key space ----
keys = collections.Counter(); fast_by_key = collections.Counter(); slow_by_key = collections.Counter()
nkeys = set()
decode_bytes = 0
for e in events:
    if e[0] != 'read': continue
    _, t0, key, nb, sp, fast = e
    i = bisect.bisect_right(starts, t0) - 1
    if not (i >= 0 and t0 < spans[i][1]): continue
    decode_bytes += nb
    keys[key] += 1
    nkeys.add(key)
    if fast: fast_by_key[key] += nb
    else: slow_by_key[key] += nb
print("decode bytes GB", decode_bytes/1e9, "distinct piece keys", len(nkeys))
print("total unique bytes if each key once GB", sum((k[1]*0) + 0 for k in keys)/1e9)
# count distinct expert ids and projections
exps = set(k[0] for k in nkeys); projs = set(k[2] for k in nkeys)
print("distinct expert_first", len(exps), "range", min(exps), max(exps), "projs", projs)
print("top keys by reads", keys.most_common(10))
# observed fast share by number of reads per key
buckets = collections.Counter()
for key,c in keys.items():
    b = min(c//100, 50)
    buckets[b] += 1
print("read-count buckets (nreads//100 -> nkeys)", sorted(buckets.items())[:20])
# per-key observed fast ratio distribution
ratios = []
for key,c in keys.items():
    f = fast_by_key[key]; s = slow_by_key[key]
    ratios.append(f/(f+s))
ratios.sort()
print("per-key observed fast ratio percentiles p10/p50/p90", ratios[len(ratios)//10], ratios[len(ratios)//2], ratios[9*len(ratios)//10])

# ---- arena victim diagnosis on first 3000 claims ----
class D(csim.Arena):
    def claim(self, route, block, pool, expert, slot, evb, eve):
        self.epoch = route
        self.claims += 1
        key = (pool, block, expert)
        if self.free[pool]:
            self.free[pool].pop(); self.free_claims += 1
        else:
            cands = self.candidates(pool)
            pred = self.lrfu_victim(pool, cands)
            predkey = self.owner.get((pool,pred))
            old = self.owner.pop((pool,slot), None)
            if old is not None:
                self.slotof.pop((pool,)+old, None); self.pot.pop((pool,)+old, None)
                try: self.lru[pool].remove(slot)
                except ValueError: pass
            if self.victim_n < 12:
                act = (evb,eve)
                lruv = self.lru_victim(pool,cands)
                lrukey = self.owner.get((pool,lruv))
                print(f"claim#{self.victim_n} r={route} blk={block} pool={pool} slot={slot} "
                      f"act_ev={act} actual_owner_now={old} predLRFU={pred}({predkey}) "
                      f"predLRU={lruv}({lrukey}) ncand={len(cands)}")
            self.victim_n += 1
        self.owner[(pool,slot)] = (block,expert); self.slotof[key]=slot; self.vote(key)
        try: self.lru[pool].remove(slot)
        except ValueError: pass
        self.lru[pool].append(slot)

a = D(meta['pools'])
n=0
for e in events:
    if e[0]=='rb': a.epoch=e[1]
    elif e[0]=='lacq': a.leased[(e[1],e[2])]+=1
    elif e[0]=='lrel': a.leased[(e[1],e[2])]-=1
    elif e[0]=='hit': a.hit(e[3],e[2],e[4],e[5])
    elif e[0]=='miss':
        a.claim(e[1],e[2],e[3],e[4],e[5],e[6],e[7]); n+=1
        if n>3000: break
