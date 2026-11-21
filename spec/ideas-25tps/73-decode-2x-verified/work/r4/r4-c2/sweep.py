#!/usr/bin/env python3
"""Sweep temporal predictor variants by Spearman rho of predicted vs true next-use
interval on the TEST half (causal, frozen pattern table from train half)."""
import sys, bisect, collections, math, statistics
import numpy as np
from scipy.stats import spearmanr
import csim, oracle
from temporal import TRAIN_END

trace=sys.argv[1]
data=csim.load(trace)
spans,_=csim.decode_spans(data["rb"])
reads=data["reads"]; cyc=csim.assign_cycles(reads,spans,seq_idx=0)
occ=oracle.build_occ(reads)

# per-expert interval sequences, train half
last={}; hist=collections.defaultdict(list)
for i,r in enumerate(reads):
    if 0<=cyc[i]<TRAIN_END:
        ek=(r[5],r[6])
        if ek in last:
            hist[ek].append(i-last[ek])
        last[ek]=i

# transition table: bucket(last interval) -> list of next intervals (train)
trans=collections.defaultdict(list)
allint=[x for v in hist.values() for x in v]
for ek,h in hist.items():
    for a,b in zip(h,h[1:]):
        trans[min(40,int(math.log2(max(1,a))))].append(b)
patmean={k:np.mean(v) for k,v in trans.items()}
patmed ={k:float(np.median(v)) for k,v in trans.items()}
default=float(np.mean(allint))
print("default",round(default,1),"train intervals n",len(allint),"experts",len(hist))

# collect test accesses: (expert, time, last_interval, hist, true interval)
tests=[]
for i,r in enumerate(reads):
    if not (183<=cyc[i]<366): continue
    ek=(r[5],r[6])
    k=(r[5],r[6],r[8],r[9])
    arr=occ.get(k)
    if not arr: continue
    j=bisect.bisect_right(arr,i)-1
    if j+1>=len(arr): continue
    li = i-last[ek] if ek in last else None
    tests.append((ek,i,li,list(hist.get(ek,[])),arr[j+1]-i,li))
print("test pairs",len(tests))

def rho(preds):
    a=np.array([p for p,_ in preds]); b=np.array([t for _,t in preds])
    return spearmanr(a,b).statistic

out={}
# v1 last interval
out['last']=[(float(t[2]) if t[2] else default,t[4]) for t in tests]
# v2 EWMA .3
def ewma(h):
    if not h: return default
    o=h[0]
    for x in h[1:]: o=0.3*x+0.7*o
    return o
out['ewma']=[(ewma(t[3]),t[4]) for t in tests]
# v3 pattern mean by bucket(last)
out['pat_mean']=[(patmean.get(min(40,int(math.log2(max(1,t[2])))),default) if t[2] else default,t[4]) for t in tests]
# v4 pattern median
out['pat_med']=[(patmed.get(min(40,int(math.log2(max(1,t[2])))),default) if t[2] else default,t[4]) for t in tests]
# v5 hawkeye blend
out['hawk']=[(0.5*patmean.get(min(40,int(math.log2(max(1,t[2])))),default)+0.5*ewma(t[3]) if t[2] else default,t[4]) for t in tests]
# v6 alternation: short last -> long pred; long last -> short pred
out['alt']=[(default if (t[2] is not None and t[2]<=2) else 1.0,t[4]) for t in tests]
# v7 inverse rank: pred = default/last
out['inv']=[(default/max(1,t[2]) if t[2] else default,t[4]) for t in tests]
# v8 median of recent 4
out['med4']=[(float(np.median(t[3][-4:])) if t[3] else default,t[4]) for t in tests]

for k,v in out.items():
    print("%-10s rho %+.4f  pred median %.0f" % (k, rho(v), np.median([p for p,_ in v])))
