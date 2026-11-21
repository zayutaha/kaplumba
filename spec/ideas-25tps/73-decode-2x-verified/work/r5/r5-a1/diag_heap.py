#!/usr/bin/env python3
"""Instrumented copy of horizon_pagecache: count victim sources per H."""
import sys, bisect, heapq, collections, time
import csim, oracle, r5

def hpc(reads, C, cyc, occ, H):
    cache = {}; dead_h=[]; live_h=[]; used=0; ver=[0]; touch=[0]
    stats=collections.Counter()
    fast=[False]*len(reads)
    for i,r in enumerate(reads):
        keys,sz=oracle.region_keys(r); c=cyc[i]
        fast[i]=all(k in cache for k in keys)
        for k in keys:
            nu=r5.get_nu(k,i,c,H,occ,cyc)
            touch[0]+=1;ver[0]+=1;v=ver[0]
            e=cache.get(k)
            if e is None:
                cache[k]=[sz,nu,v,touch[0]];used+=sz
                (dead_h if nu is None else live_h).append(
                    (touch[0],v,k) if nu is None else (-nu,v,k))
            else:
                e[1]=nu;e[2]=v;e[3]=touch[0]
                (dead_h if nu is None else live_h).append(
                    (touch[0],v,k) if nu is None else (-nu,v,k))
        while used>C and cache:
            victim=None
            while dead_h:
                lt,vv,kk=heapq.heappop(dead_h);cur=cache.get(kk)
                if cur is not None and cur[2]==vv and cur[1] is None:
                    victim=kk;stats['dead_valid']+=1;break
                stats['dead_stale']+=1
            if victim is None:
                while live_h:
                    nnu,vv,kk=heapq.heappop(live_h);cur=cache.get(kk)
                    if cur is not None and cur[2]==vv and cur[1]==-nnu:
                        victim=kk;stats['live_valid']+=1;break
                    stats['live_stale']+=1
            if victim is None:
                victim=next(iter(cache));stats['fallback']+=1
            used-=cache[victim][0];del cache[victim]
    s=csim.summarize(fast,reads,cyc,'x')
    return s['phys_mb'],stats

trace=sys.argv[1]
data=csim.load(trace);spans,_=csim.decode_spans(data['rb'])
reads=data['reads'];cyc=csim.assign_cycles(reads,spans,seq_idx=0)
occ=r5.build_pc_occ(reads,cyc)
for H in [1,2,3,4,8,16,32,1000000]:
    t=time.time();mb,st=hpc(reads,2.5e9,cyc,occ,H)
    print('H=%-8s phys %.1f stats %s  %.1fs' % (H,mb,dict(st),time.time()-t),flush=True)
