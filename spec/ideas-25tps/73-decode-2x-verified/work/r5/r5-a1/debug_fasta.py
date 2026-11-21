#!/usr/bin/env python3
"""First victim difference: arena_fast vs scan (H=1)."""
import csim, r5, part2
data=csim.load(part2.TRACE);spans,_=csim.decode_spans(data['rb'])
A=r5.build_arena_occ(data,spans);H=1
routes=A['routes'];dsets=A['dsets'];cap=A['cap'];bp=A['block_pool']

def fast_victims():
    import heapq
    res={p:{} for p in cap};dh={p:[] for p in cap};lh={p:[] for p in cap}
    ver=[0];touch=[0];out={}
    for ridx,(_,b,route,c) in enumerate(routes):
        pool=bp.get(b,0);R=res[pool];miss=[]
        for k in sorted(dsets.get(route,())):
            if k in R:
                nu=part2.kn(k,ridx,c,None,A,H);touch[0]+=1;ver[0]+=1
                e=R[k];e[0]=nu;e[1]=ver[0];e[2]=touch[0]
                heapq.heappush(dh[pool] if nu is None else lh[pool],
                               (touch[0],ver[0],k) if nu is None else (-nu,ver[0],k))
            else: miss.append(k)
        ev=[]
        for k in miss:
            nu=part2.kn(k,ridx,c,None,A,H)
            if len(R)>=cap[pool]:
                v=None
                while dh[pool]:
                    lt,vv,kk=heapq.heappop(dh[pool]);cur=R.get(kk)
                    if cur is not None and cur[1]==vv and cur[0] is None:v=kk;break
                if v is None:
                    while lh[pool]:
                        nnu,vv,kk=heapq.heappop(lh[pool]);cur=R.get(kk)
                        if cur is not None and cur[1]==vv and cur[0]==-nnu:v=kk;break
                if v is None:v=next(iter(R))
                ev.append(v);del R[v]
            touch[0]+=1;ver[0]+=1;R[k]=[nu,ver[0],touch[0]]
            heapq.heappush(dh[pool] if nu is None else lh[pool],
                           (touch[0],ver[0],k) if nu is None else (-nu,ver[0],k))
        out[ridx]=ev
    return out

def scan_victims():
    import collections,bisect
    res={p:collections.OrderedDict() for p in cap};ptr=collections.defaultdict(int)
    touch=[0];out={}
    def nu(k,now,c):
        arr=A['upcoming'].get(k)
        if not arr:return None
        p=ptr[k]
        while p<len(arr) and arr[p]<=now:p+=1
        ptr[k]=p
        if p>=len(arr):return None
        j=arr[p];cj=A['route_cyc'][j]
        return j if (cj>=c and cj<=c+H) else None
    for ridx,(_,b,route,c) in enumerate(routes):
        pool=bp.get(b,0);R=res[pool];miss=[]
        for k in sorted(dsets.get(route,())):
            if k in R:
                touch[0]+=1;R[k]=touch[0];R.move_to_end(k)
            else: miss.append(k)
        ev=[]
        for k in miss:
            if len(R)>=cap[pool]:
                cand=list(R.keys());dead=[x for x in cand if nu(x,ridx,c) is None]
                v=min(dead,key=lambda x:R[x]) if dead else max(cand,key=lambda x:nu(x,ridx,c))
                ev.append(v);del R[v]
            touch[0]+=1;R[k]=touch[0]
        out[ridx]=ev
    return out

fv=fast_victims();sv=scan_victims()
for i in range(len(routes)):
    if fv[i]!=sv[i]:
        print('FIRST DIFF ridx',i,'route',routes[i])
        print(' fast victims',fv[i])
        print(' scan victims',sv[i])
        break
else: print('no diff')
