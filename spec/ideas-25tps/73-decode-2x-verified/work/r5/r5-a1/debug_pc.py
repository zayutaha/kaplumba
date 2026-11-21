#!/usr/bin/env python3
"""Compare my horizon_pagecache(H=inf) to oracle.belady_fast on a SMALL cache."""
import sys, heapq, collections
import csim, oracle, r5

trace=sys.argv[1]
data=csim.load(trace);spans,_=csim.decode_spans(data['rb'])
reads=data['reads'];cyc=csim.assign_cycles(reads,spans,seq_idx=0)
occ=r5.build_pc_occ(reads,cyc)
C=3_000_000

# reference
fast_ref=oracle.belady_fast(reads,C,occ)
print('ref fast',sum(fast_ref))
# mine (instrumented with per-read fast divergence)
mine=r5.horizon_pagecache(reads,C,cyc,occ,1000000)
print('mine fast',sum(mine))
div=[i for i in range(len(reads)) if fast_ref[i]!=mine[i]]
print('divergent reads',len(div),'first',div[:10])
for i in div[:3]:
    print(' read',i,'ref',fast_ref[i],'mine',mine[i],'read',reads[i][:8])
