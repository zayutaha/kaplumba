#!/usr/bin/env python3
"""Lockstep trace of first divergence: reference Belady vs my horizon (H=inf)."""
import sys, bisect, heapq
import csim, oracle, r5

trace=sys.argv[1]
data=csim.load(trace);spans,_=csim.decode_spans(data['rb'])
reads=data['reads'];cyc=csim.assign_cycles(reads,spans,seq_idx=0)
occ=r5.build_pc_occ(reads,cyc);C=3_000_000
STOP=2940

# reference state
cache={};heap=[];used=0;ver=[0];fast_ref=[False]*len(reads)
for i,r in enumerate(reads):
    keys,sz=oracle.region_keys(r)
    fast_ref[i]=all(k in cache for k in keys)
    for k in keys:
        arr=occ.get(k)
        if arr:
            q=bisect.bisect_right(arr,i)-1
            nu=arr[q+1] if (q+1<len(arr)) else r5.INF
        else: nu=r5.INF
        if k in cache:
            cache[k][1]=nu;ver[0]+=1;cache[k][2]=ver[0];heapq.heappush(heap,(-nu,ver[0],k))
        else:
            cache[k]=[sz,nu,ver[0]];ver[0]+=1;cache[k][2]=ver[0];used+=sz;heapq.heappush(heap,(-nu,ver[0],k))
    while used>C and cache:
        nnu,vv,kk=heapq.heappop(heap);cur=cache.get(kk)
        if cur is None or cur[1]!=-nnu or cur[2]!=vv: continue
        used-=cur[0];del cache[kk]
    if i>=STOP: break

# mine state
cache2={};dead=[];live=[];used2=0;ver2=[0];touch=[0];fast_m=[False]*len(reads)
for i,r in enumerate(reads):
    keys,sz=oracle.region_keys(r);c=cyc[i]
    fast_m[i]=all(k in cache2 for k in keys)
    for k in keys:
        nu=r5.get_nu(k,i,c,1000000,occ,cyc)
        touch[0]+=1;ver2[0]+=1;v=ver2[0]
        e=cache2.get(k)
        if e is None:
            cache2[k]=[sz,nu,v,touch[0]];used2+=sz
            (dead if nu is None else live).append((touch[0],v,k) if nu is None else (-nu,v,k))
        else:
            e[1]=nu;e[2]=v;e[3]=touch[0]
            (dead if nu is None else live).append((touch[0],v,k) if nu is None else (-nu,v,k))
    while used2>C and cache2:
        victim=None
        while dead:
            lt,vv,kk=heapq.heappop(dead);cur=cache2.get(kk)
            if cur is not None and cur[2]==vv and cur[1] is None: victim=kk;break
        if victim is None:
            while live:
                nnu,vv,kk=heapq.heappop(live);cur=cache2.get(kk)
                if cur is not None and cur[2]==vv and cur[1]==-nnu: victim=kk;break
        if victim is None: victim=next(iter(cache2))
        used2-=cache2[victim][0];del cache2[victim]
    if i>=STOP: break

print('cache sizes ref',len(cache),'mine',len(cache2))
print('used ref',used,'mine',used2)
div=[i for i in range(STOP+1) if fast_ref[i]!=fast_m[i]]
print('first div',div[:5])
i=div[0]
keys,_=oracle.region_keys(reads[i])
print('at read',i,'keys',keys,'ref fast',fast_ref[i],'mine',fast_m[i])
for k in keys:
    print('  key',k,'in ref',k in cache,'in mine',k in cache2)
