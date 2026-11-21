#!/usr/bin/env python3
"""Lockstep: record first eviction victim difference (H=inf, small C)."""
import sys, bisect, heapq
import csim, oracle, r5
trace=sys.argv[1]
data=csim.load(trace);spans,_=csim.decode_spans(data['rb'])
reads=data['reads'];cyc=csim.assign_cycles(reads,spans,seq_idx=0)
occ=r5.build_pc_occ(reads,cyc);C=3_000_000;STOP=4
ref_v={};mine_v={}

# ref
cache={};heap=[];used=0;ver=[0]
for i,r in enumerate(reads):
    keys,sz=oracle.region_keys(r)
    for k in keys:
        arr=occ.get(k);q=bisect.bisect_right(arr,i)-1 if arr else -1
        nu=arr[q+1] if (arr and q+1<len(arr)) else r5.INF
        if k in cache:
            cache[k][1]=nu;ver[0]+=1;cache[k][2]=ver[0];heapq.heappush(heap,(-nu,ver[0],k))
        else:
            cache[k]=[sz,nu,ver[0]];ver[0]+=1;cache[k][2]=ver[0];used+=sz;heapq.heappush(heap,(-nu,ver[0],k))
    ev=[]
    while used>C and cache:
        nnu,vv,kk=heapq.heappop(heap);cur=cache.get(kk)
        if cur is None or cur[1]!=-nnu or cur[2]!=vv: continue
        ev.append((kk,cur[1]));used-=cur[0];del cache[kk]
    ref_v[i]=ev
    if i>=STOP:break

# mine
cache2={};dead=[];live=[];used2=0;ver2=[0];touch=[0]
for i,r in enumerate(reads):
    keys,sz=oracle.region_keys(r);c=cyc[i]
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
    ev=[]
    if i==4:
        print('BEFORE EVICT read4 mine cache:',[(k,v[1],v[2]) for k,v in cache2.items()])
        print('BEFORE EVICT read4 live top:',sorted(live)[:6])
        print('BEFORE EVICT read4 dead top:',sorted(dead)[:6])
        import copy
        hh=copy.deepcopy(live)
        print('  direct pop test:',heapq.heappop(hh))
        nnu,vv,kk=heapq.heappop(copy.deepcopy(live))
        cur=cache2.get(kk)
        print('  validation:',cur[2],vv,cur[1],-nnu,'=>',cur is not None and cur[2]==vv and cur[1]==-nnu)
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
        if i==4: print('  MINE evict at read4:',victim,'nu',cache2[victim][1],'used2',used2,'C',C)
        ev.append((victim,cache2[victim][1]));used2-=cache2[victim][0];del cache2[victim]
    mine_v[i]=ev
    if i>=STOP:break

for i in range(STOP+1):
    if ref_v[i]!=mine_v[i]:
        print('FIRST EVICTION DIFF at read',i)
        print(' ref evictions:',ref_v[i])
        print(' mine evictions:',mine_v[i])
        print(' read keys',oracle.region_keys(reads[i])[0])
        print(' REF cache:',[(k,v[1]) for k,v in cache.items()] if i>=STOP else '(advanced past)')
        print(' MINE cache:',[(k,v[1]) for k,v in cache2.items()] if i>=STOP else '(advanced past)')
        break
else:
    print('no eviction diff through',STOP)
