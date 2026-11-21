#!/usr/bin/env python3
"""R5 Part 1: horizon-limited Belady sweep + within-cycle + sabotage.
Reports FULL trace and TEST HALF (cycles 184..365)."""
import sys, time, json
sys.path.insert(0, '/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/r5/r5-a2')
import csim, horizon
BASE=739.5284130273224
JOINT_INF=361.66936053316977
trace='/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl'
t0=time.time(); data=csim.load(trace)
spans,_=csim.decode_spans(data['rb']); reads=data['reads']
cyc=csim.assign_cycles(reads,spans,seq_idx=0); ncyc=len(spans); n=len(reads)
starts,clamped=horizon.build_cycle_info(reads,cyc,ncyc)
occ=horizon.build_occ(reads)
mpr_t,h_t,m_t,_=csim.arena_replay(data,spans,policy='trace')
print('load+build %.1fs n=%d ncyc=%d trace_misses=%d'%(time.time()-t0,n,ncyc,m_t))

def tok(mb): return 2.4295*1000.0/(mb/4.25+25.3)

def one(H,mode,shift=None):
    t=time.time()
    fast=horizon.pagecache_horizon(reads,occ,2.5e9,starts,clamped,ncyc,H,mode,shift)
    dpf,spf,nf=horizon.phys_split(fast,reads,cyc)                 # full
    dpt,spt,nt=horizon.phys_split(fast,reads,cyc,184,366)        # test half
    am,ah=horizon.arena_horizon(data,spans,ncyc,H,mode,shift=shift)
    ratio=am/m_t
    res=dict(H=str(H),mode=mode,arena_miss=am,ratio=ratio,
             full_pc=dpf+spf,full_joint=dpf*ratio+spf,
             test_pc=dpt+spt,test_joint=dpt*ratio+spt,
             full_dp=dpf,full_sp=spf,test_dp=dpt,test_sp=spt,
             secs=time.time()-t)
    return res

HVALS=[0,1,2,3,4,8,16,32,'inf']
rows=[]
for H in HVALS:
    r=one(H,'inf' if H=='inf' else 'finite'); rows.append(r)
    print('H=%-4s pc %8.3f joint %8.3f  (test pc %8.3f joint %8.3f)  am %6d ratio %.4f  tokJ %5.2f  %.1fs'%(
        r['H'],r['full_pc'],r['full_joint'],r['test_pc'],r['test_joint'],
        r['arena_miss'],r['ratio'],tok(r['full_joint']),r['secs']))
rw=one(1,'within'); rows.append(rw)
print('within-cycle pc %8.3f joint %8.3f (test pc %8.3f joint %8.3f) am %d ratio %.4f tokJ %5.2f'%(
    rw['full_pc'],rw['full_joint'],rw['test_pc'],rw['test_joint'],rw['arena_miss'],rw['ratio'],tok(rw['full_joint'])))

# SABOTAGE: H=1 oracle given cycle+7's set (band offset +7)
sab=one(1,'finite',shift=7)
print('\nSABOTAGE H=1 +7  pc %.3f joint %.3f (test joint %.3f) tok(pc) %.2f tok(J) %.2f'%(
    sab['full_pc'],sab['full_joint'],sab['test_joint'],tok(sab['full_pc']),tok(sab['full_joint'])))
gain_h1=BASE-rows[1]['full_joint']; gain_sab=BASE-sab['full_joint']
print('gain H1 %.1f MB/cycle -> sabotage gain %.1f MB/cycle (vanished=%s)'%(
    gain_h1,gain_sab,abs(gain_sab)<0.25*gain_h1))
# also sabotage page-cache-only gain check
gpc_h1=BASE-rows[1]['full_pc']; gpc_sab=BASE-sab['full_pc']
print('pc-only gain H1 %.1f -> sabotage %.1f (vanished=%s)'%(gpc_h1,gpc_sab,abs(gpc_sab)<0.25*gpc_h1))

out=dict(trace=trace,n=n,ncyc=ncyc,trace_misses=m_t,base=BASE,joint_inf_target=JOINT_INF,
         rows=rows,within=rw,sabotage=sab,
         gains=dict(h1_joint=gain_h1,sab_joint=gain_sab,h1_pc=gpc_h1,sab_pc=gpc_sab))
json.dump(out,open('/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/r5/r5-a2/part1.json','w'),indent=1)
print('\nwrote part1.json  %.1fs total'%(time.time()-t0))
