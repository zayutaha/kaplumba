import sys,time
sys.path.insert(0,'/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/r5/r5-a2')
import csim,oracle,horizon
trace='/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl'
data=csim.load(trace)
spans,_=csim.decode_spans(data['rb']); reads=data['reads']; cyc=csim.assign_cycles(reads,spans,seq_idx=0)
ncyc=len(spans); n=len(reads)
starts,clamped=horizon.build_cycle_info(reads,cyc,ncyc)
occ=horizon.build_occ(reads)
print('reads',n,'occ keys',len(occ),'regions total',sum(len(v) for v in occ.values()))
t=time.time(); fast=oracle.belady_fast(reads,2.5e9,occ); s=horizon.phys_split(fast,reads,cyc)
print('belady_fast %.2fs phys %.3f'%(time.time()-t,s[0]+s[1]))
for H,mode in [(0,'finite'),('inf','inf'),(1,'finite')]:
    t=time.time(); fast=horizon.pagecache_horizon(reads,occ,2.5e9,starts,clamped,ncyc,H,mode)
    s=horizon.phys_split(fast,reads,cyc)
    print('horizon H=%s mode=%s %.2fs phys %.3f'%(H,mode,time.time()-t,s[0]+s[1]))
