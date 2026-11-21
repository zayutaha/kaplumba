import sys, time, collections, bisect
sys.path.insert(0, '/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/r5/r5-a2')
import csim
trace = '/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl'
t0=time.time(); data=csim.load(trace); print('load %.1fs'%(time.time()-t0))
spans,_=csim.decode_spans(data['rb']); reads=data['reads']
cyc=csim.assign_cycles(reads,spans,seq_idx=0)
n=len(reads); ncyc=len(spans)
print('n',n,'ncyc',ncyc,'spans first',spans[0][:3],'last',spans[-1][:3])
# monotonic seq?
seqs=[r[0] for r in reads]
print('seq monotonic', all(seqs[i]<=seqs[i+1] for i in range(n-1)))
# cyc=-1 count and position
neg=[i for i in range(n) if cyc[i]<0]
print('cyc=-1 count',len(neg),'first 10 idx',neg[:10],'last 10',neg[-10:])
# distinct keys
keys=set()
for r in reads:
    keys.add((r[5],r[6],r[8],r[9]))
print('distinct region keys',len(keys))
# sizes / rates
import statistics as st
nb=[r[3] for r in reads]
print('bytes/read median',st.median(nb),'mean',sum(nb)/n)
# cache occupancy at 2.5
occ=oracle.build_occ(reads) if False else None
# reads/cycle
cnt=collections.Counter(c for c in cyc if c>=0)
print('reads/cycle mean',sum(cnt.values())/ncyc)
# build cycle_start using cyc clamped to 0
def coarse(i):
    return cyc[i] if cyc[i]>=0 else 0
# approximate: first index with coarse>=j
starts=[-1]*(ncyc+1)
cur=0
for i in range(n):
    c=coarse(i)
    while cur<=c and cur<=ncyc:
        if starts[cur]<0: starts[cur]=i
        cur+=1
if starts[ncyc]<0: starts[ncyc]=n
print('cycle_start[0..5]',starts[:6],'cycle_start[last]',starts[ncyc-2:ncyc+1])
# check timing of one pagecache_sim
t0=time.time()
fast=csim.pagecache_sim(reads,2.5e9)
s=csim.summarize(fast,reads,cyc,'x')
print('pagecache_sim %.2fs phys %.3f'%(time.time()-t0,s['phys_mb']))
