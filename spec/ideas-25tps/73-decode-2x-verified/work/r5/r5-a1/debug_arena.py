#!/usr/bin/env python3
"""Find first divergence between horizon_arena(H=inf) and reference Belady arena."""
import sys, collections, bisect
import csim, joint_oracle
import r5

trace = sys.argv[1]
data = csim.load(trace)
spans, _ = csim.decode_spans(data['rb'])
A = r5.build_arena_occ(data, spans)
routes = A['routes']; dsets = A['dsets']; cap = A['cap']; bp = A['block_pool']
upcoming = A['upcoming']; rc = A['route_cyc']

def nu_ref(k, now):
    for idx in upcoming.get(k, ()):
        if idx > now: return idx
    return r5.INF

# mirror horizon_arena with tracing
resident = {p: {} for p in cap}
dead_h = {p: [] for p in cap}; live_h = {p: [] for p in cap}
import heapq
ver=[0]; touch=[0]
diverged=False
for ridx, (_,b,route,c) in enumerate(routes):
    pool = bp.get(b,0); res=resident[pool]
    miss_keys=[]
    for key in sorted(dsets.get(route,())):
        e=res.get(key)
        if e is not None:
            touch[0]+=1; ver[0]+=1
            # reference does move_to_end on hit; our dict keeps insertion order,
            # mimic by reinserting key at end
            nu_hit = r5.get_nu(key,ridx,c,1000000,upcoming,rc)
            e[0]=nu_hit;e[1]=ver[0];e[2]=touch[0]
            (dead_h[pool] if nu_hit is None else live_h[pool]).append(
                (touch[0],ver[0],key) if nu_hit is None else (-nu_hit,ver[0],key))
        else:
            miss_keys.append(key)
    for key in miss_keys:
        nu = r5.get_nu(key,ridx,c,1000000,upcoming,rc)
        if len(res)>=cap[pool]:
            victim=None
            while dead_h[pool]:
                lt,vv,kk=heapq.heappop(dead_h[pool]);cur=res.get(kk)
                if cur is not None and cur[1]==vv and cur[0] is None:
                    victim=kk
                    if not diverged: print("  POP DEAD valid",kk,"ver",vv,"stored",cur[0])
                    break
                elif not diverged and cur is not None and cur[1]==vv:
                    print("  POP DEAD CAND with nu",cur[0],"kk",kk)
            if victim is None:
                while live_h[pool]:
                    nnu,vv,kk=heapq.heappop(live_h[pool]);cur=res.get(kk)
                    if cur is not None and cur[1]==vv and cur[0]==-nnu:
                        victim=kk
                        if not diverged: print("  POP LIVE valid",kk,"nu",-nnu)
                        break
            if victim is None: victim=next(iter(res))
            # compare victim to reference choice
            cand=list(res.keys())
            ref_victim=max(cand,key=lambda k: nu_ref(k,ridx))
            if victim!=ref_victim and not diverged:
                print("FIRST DIVERGENCE at ridx %d pool %d cap %d" % (ridx,pool,cap[pool]))
                print(" our victim",victim,"stored_nu",res[victim][0],"true_nu",nu_ref(victim,ridx))
                print(" ref victim",ref_victim,"stored_nu",res[ref_victim][0],"true_nu",nu_ref(ref_victim,ridx))
                print(" live_h top5:", sorted(live_h[pool])[:5])
                print(" n_dead_cand",sum(1 for k in cand if nu_ref(k,ridx)==r5.INF),
                      "n_live",sum(1 for k in cand if nu_ref(k,ridx)!=r5.INF))
                print(" our victim is dead?",nu_ref(victim,ridx)==r5.INF)
                diverged=True
            del res[victim]
        touch[0]+=1;ver[0]+=1
        res[key]=[nu,ver[0],touch[0]]
        (dead_h[pool] if nu is None else live_h[pool]).append(
            (touch[0],ver[0],key) if nu is None else (-nu,ver[0],key))
    if diverged:
        break
print("diverged",diverged)
