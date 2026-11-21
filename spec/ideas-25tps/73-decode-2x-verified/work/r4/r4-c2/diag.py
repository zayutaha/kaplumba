#!/usr/bin/env python3
"""Diagnose F2 temporal prediction quality: pred interval vs true next-use interval."""
import sys, bisect, collections, statistics
import numpy as np
from scipy.stats import spearmanr
import csim, oracle
from temporal import TemporalPred, TRAIN_END

trace = sys.argv[1]
data = csim.load(trace)
spans, _ = csim.decode_spans(data["rb"])
reads = data["reads"]
cyc = csim.assign_cycles(reads, spans, seq_idx=0)
occ = oracle.build_occ(reads)

pr = TemporalPred(variant="hawkeye", decay=0.30, K=8)
# train on cycles 0..182
for i, r in enumerate(reads):
    if 0 <= cyc[i] < TRAIN_END:
        pr.observe((r[5], r[6]), i)
pr.finish_train()
print("default interval after train:", round(pr.default,1))
print("pat buckets (bucket: mean next-interval, n):")
for b in sorted(pr.pat)[:12]:
    print("  ", b, round(pr.pat[b],1), pr.patn[b])

# continue online on test, collect pred vs true (expert lead reads)
pairs=[]; dh=[]
for i, r in enumerate(reads):
    if not (183 <= cyc[i] < 366):
        continue
    ek=(r[5],r[6])
    arr=occ.get((r[5],r[6],r[8],r[9]))  # region of lead expert
    pu=pr.observe(ek,i)
    dh.append(pu-i)
    if arr:
        j=bisect.bisect_right(arr,i)-1
        if j+1<len(arr):
            pairs.append((pu-i, arr[j+1]-i))
print("test reads", len(dh), "pairs", len(pairs))
if pairs:
    a=np.array([p[0] for p in pairs]); b=np.array([p[1] for p in pairs])
    print("pred interval mean/median", round(np.mean(a),1), round(np.median(a),1))
    print("true interval mean/median", round(np.mean(b),1), round(np.median(b),1))
    print("spearman rho", spearmanr(a,b).statistic)
    print("pearson  rho", np.corrcoef(a,b)[0,1])
