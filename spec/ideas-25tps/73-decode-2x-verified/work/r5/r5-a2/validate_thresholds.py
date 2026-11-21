#!/usr/bin/env python3
"""Direct noisy sims at H=4,8,16 to validate accuracy thresholds (3 seeds)."""
import sys,time,json,random,collections
sys.path.insert(0,'/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/r5/r5-a2')
import csim,horizon
BASE=739.5284130273224
trace='/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl'
t0=time.time();data=csim.load(trace)
spans,_=csim.decode_spans(data['rb']);reads=data['reads']
cyc=csim.assign_cycles(reads,spans,seq_idx=0);ncyc=len(spans);n=len(reads)
starts,clamped=horizon.build_cycle_info(reads,cyc,ncyc)
mpr_t,h_t,m_t,_=csim.arena_replay(data,spans,policy='trace')
flat_pc=[];block_exp=collections.defaultdict(collections.Counter)
for i,r in enumerate(reads):
    for k in horizon.region_keys(r)[0]:
        flat_pc.append((k,i));block_exp[k[0]][k[1]]+=1
routes=csim.ordered_decode_routes(data,spans);dsets=csim.demand_sets(data)
flat_ar=[]
for ridx,(_,b,route,c) in enumerate(routes):
    for key in dsets.get(route,()):
        flat_ar.append((key,ridx));block_exp[key[0]][key[1]]+=1
block_exp_w={b:list(c.elements()) for b,c in block_exp.items()}
def tok(mb):return 2.4295*1000/(mb/4.25+25.3)
def perturb(flat,p,r,seed,pc_mode):
    rng=random.Random(seed);out=collections.defaultdict(list);kept=0
    for k,idx in flat:
        if rng.random()<r:out[k].append(idx);kept+=1
    if kept and p<1.0:
        for _ in range(int(round(kept*(1-p)/p))):
            k,idx=rng.choice(flat);b=k[0];e=rng.choice(block_exp_w[b])
            out[(b,e,k[2],k[3]) if pc_mode else (b,e)].append(idx)
    for k in out:
        if len(out[k])>1:out[k].sort()
    return dict(out)
def evaluate(p,r,seed,H):
    fast=horizon.pagecache_horizon(reads,perturb(flat_pc,p,r,seed,True),2.5e9,starts,clamped,ncyc,H,'finite')
    dp,sp,_=horizon.phys_split(fast,reads,cyc)
    arp=perturb(flat_ar,p,r,seed+99991,False)
    am,_=horizon.arena_horizon(data,spans,ncyc,H,'finite',upcoming_override=arp)
    joint=dp*(am/m_t)+sp
    return joint,tok(joint)
res={}
for H in (4,8,16):
    for p in (0.7,0.8,0.9,1.0):
        vals=[evaluate(p,p,s,H) for s in (101,202,303)]
        js=sorted(v[0] for v in vals);ts=sorted(v[1] for v in vals)
        res['H%d_p%.1f'%(H,p)]=dict(H=H,p=p,joint_med=js[1],joint_spread=js[-1]-js[0],
                                   tok_med=ts[1],tok_spread=ts[-1]-ts[0])
        print('H=%-3d p=r=%.1f joint %7.2f tok %.2f (spread %.2f)  gain-share %.3f'%(
            H,p,js[1],ts[1],ts[-1]-ts[0],(BASE-js[1])/(BASE-361.669)))
json.dump(res,open('/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/r5/r5-a2/thresholds.json','w'),indent=1)
print('done %.1fs'%(time.time()-t0))
