#!/usr/bin/env python3
import sys, time, json
sys.path.insert(0, '/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/r5/r5-a2')
import csim, horizon
trace='/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl'
t0=time.time(); data=csim.load(trace)
spans,_=csim.decode_spans(data['rb']); reads=data['reads']
cyc=csim.assign_cycles(reads,spans,seq_idx=0); ncyc=len(spans); n=len(reads)
starts,clamped=horizon.build_cycle_info(reads,cyc,ncyc)
occ=horizon.build_occ(reads)
# trace arena misses for normalization
mpr_t,h_t,m_t,_=csim.arena_replay(data,spans,policy='trace')
print('load+build %.1fs  n %d ncyc %d trace_misses %d'%(time.time()-t0,n,ncyc,m_t))

def run(H,mode):
    t=time.time()
    fast=horizon.pagecache_horizon(reads,occ,2.5e9,starts,clamped,ncyc,H,mode)
    dp,sp,_=horizon.phys_split(fast,reads,cyc)
    pc=dp+sp
    am,ah=horizon.arena_horizon(data,spans,ncyc,H,mode)
    ratio=am/m_t
    joint=dp*ratio+sp
    tok=lambda mb: 2.4295*1000.0/(mb/4.25+25.3)
    print('H=%-6s mode=%-8s pc %8.3f joint %8.3f arena_miss %6d tok(pc) %5.2f tok(j) %5.2f  %.2fs'%(
        str(H),mode,pc,joint,am,tok(pc),tok(joint),time.time()-t))
    return dict(pc=pc,joint=joint,arena_miss=am,ratio=ratio,tok_pc=tok(pc),tok_j=tok(joint))

res={}
res['H0']=run(0,'finite')
res['H1']=run(1,'finite')
res['within']=run(1,'within')
res['Hinf']=run('inf','inf')

# Gate checks
base=csim.summarize(csim.pagecache_sim(reads,2.5e9),reads,cyc,'x')['phys_mb']
print('\nGATE1 csim LRU phys %.3f (target 739.528) pass=%s'%(base,abs(base-739.528)<1))
print('GATE2 inf pc %.3f (target 451.116) pass=%s ; joint %.3f (target 361.669) pass=%s'%(
    res['Hinf']['pc'],abs(res['Hinf']['pc']-451.116)<2,
    res['Hinf']['joint'],abs(res['Hinf']['joint']-361.669)<2))
print('GATE3 H0 pc %.3f (target 739.528) pass=%s'%(res['H0']['pc'],abs(res['H0']['pc']-739.528)<2))
json.dump(res,open('/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/r5/r5-a2/gates.json','w'),indent=1)
