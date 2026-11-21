#!/usr/bin/env python3
"""R5 Part 2: noisy short-range future knowledge.

Perturb the guesser's future-use stream: each true use kept with prob r; false
(block,expert) pairs added (drawn from block popularity) until precision p.
Run horizon-limited Belady at the best small H (2) and at H=1.  3 seeds.
"""
import sys, time, json, random, collections
sys.path.insert(0, '/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/r5/r5-a2')
import csim, horizon
BASE=739.5284130273224
JOINT_INF=361.66936053316977
trace='/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl'
t0=time.time(); data=csim.load(trace)
spans,_=csim.decode_spans(data['rb']); reads=data['reads']
cyc=csim.assign_cycles(reads,spans,seq_idx=0); ncyc=len(spans); n=len(reads)
starts,clamped=horizon.build_cycle_info(reads,cyc,ncyc)
occ_true=horizon.build_occ(reads)
mpr_t,h_t,m_t,_=csim.arena_replay(data,spans,policy='trace')

# flat list of (pc_key, idx) and (ar_key, route_idx); block-popularity experts
flat_pc=[]
block_exp=collections.defaultdict(collections.Counter)
for i,r in enumerate(reads):
    keys,sz=horizon.region_keys(r)
    for k in keys:
        flat_pc.append((k,i))
        block_exp[k[0]][k[1]]+=1
block_exp_w={b:list(c.elements()) for b,c in block_exp.items()}

routes=csim.ordered_decode_routes(data,spans)
dsets=csim.demand_sets(data)
flat_ar=[]
for ridx,(_,b,route,c) in enumerate(routes):
    for key in dsets.get(route,()):
        flat_ar.append((key,ridx))
        block_exp[key[0]][key[1]]+=1   # adds arena demand weight too
block_exp_w={b:list(c.elements()) for b,c in block_exp.items()}
print('load %.1fs flat_pc %d flat_ar %d'%(time.time()-t0,len(flat_pc),len(flat_ar)))

def tok(mb): return 2.4295*1000.0/(mb/4.25+25.3)

def perturb(flat, p, r, seed, pc_mode):
    rng=random.Random(seed)
    out=collections.defaultdict(list)
    kept=0
    for k,idx in flat:
        if rng.random()<r:
            out[k].append(idx); kept+=1
    if kept and p<1.0:
        nf=int(round(kept*(1-p)/p))
        for _ in range(nf):
            k,idx=rng.choice(flat)
            b=k[0]
            e=rng.choice(block_exp_w[b])
            if pc_mode:
                kk=(b,e,k[2],k[3])
            else:
                kk=(b,e)
            out[kk].append(idx)
    for k in out:
        if len(out[k])>1: out[k].sort()
    return dict(out)

def evaluate(p,r,seed,H):
    occp=perturb(flat_pc,p,r,seed,True)
    arp=perturb(flat_ar,p,r,seed+99991,False)
    fast=horizon.pagecache_horizon(reads,occp,2.5e9,starts,clamped,ncyc,H,'finite')
    dp,sp,_=horizon.phys_split(fast,reads,cyc)
    pc=dp+sp
    am,ah=horizon.arena_horizon(data,spans,ncyc,H,'finite',upcoming_override=arp)
    ratio=am/m_t
    joint=dp*ratio+sp
    return dict(pc=pc,joint=joint,tok_pc=tok(pc),tok_j=tok(joint),arena_miss=am,ratio=ratio)

grid=[0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]
SEEDS=[101,202,303]
results={'H2':{},'H1':{},'marked':{}}
tgrid=time.time()
for p in grid:
    for r in grid:
        vals=[evaluate(p,r,s,H=2) for s in SEEDS]
        j=[v['joint'] for v in vals]; pc=[v['pc'] for v in vals]
        results['H2']['%.1f_%.1f'%(p,r)]=dict(
            p=p,r=r,joint_med=sorted(j)[1],joint_spread=max(j)-min(j),
            pc_med=sorted(pc)[1],pc_spread=max(pc)-min(pc),
            tok_j=tok(sorted(j)[1]),tok_pc=tok(sorted(pc)[1]))
print('H2 grid %.1fs'%(time.time()-tgrid))

# Marked measured points (from work/r4/r4-c5/explore.log) at H2 and H1
marked=[('prev-cycle demand',0.41,0.41),
        ('lookahead same-cycle',0.76,0.31),
        ('plan->next-cycle',0.25,0.10),
        ('shadow 0.79',0.79,0.79),('shadow 0.88',0.88,0.88),
        ('perfect',1.0,1.0)]
for name,p,r in marked:
    for H in (1,2):
        vals=[evaluate(p,r,s,H) for s in SEEDS]
        j=sorted(v['joint'] for v in vals); pc=sorted(v['pc'] for v in vals)
        results['H1' if H==1 else 'H2']['MARK_'+name]=dict(
            name=name,p=p,r=r,joint_med=j[1],joint_spread=j[-1]-j[0],
            pc_med=pc[1],pc_spread=pc[-1]-pc[0],
            tok_j=tok(j[1]),tok_pc=tok(pc[1]))
    print('MARK %-24s p%.2f r%.2f  H1 tok(j) %.2f tok(pc) %.2f | H2 tok(j) %.2f tok(pc) %.2f'%(
        name,p,r,results['H1']['MARK_'+name]['tok_j'],results['H1']['MARK_'+name]['tok_pc'],
        results['H2']['MARK_'+name]['tok_j'],results['H2']['MARK_'+name]['tok_pc']))

json.dump(dict(base=BASE,results=results,grid=grid,seeds=SEEDS),
          open('/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/r5/r5-a2/part2.json','w'),indent=1)
print('\nwrote part2.json  %.1fs total'%(time.time()-t0))
