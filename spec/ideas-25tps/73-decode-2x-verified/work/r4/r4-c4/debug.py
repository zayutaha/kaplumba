#!/usr/bin/env python3
import sys, numpy as np, collections, csim, f4_learned as F
data = csim.load(sys.argv[1])
spans,_ = csim.decode_spans(data["rb"])
reads = data["reads"]
cyc = csim.assign_cycles(reads, spans, seq_idx=0)
pm = F.pool_index_of(data)
# demand
d = collections.defaultdict(set)
rc = csim.assign_cycles(data["rmiss"], spans)
for (sq,b,e,rt,sl),c in zip(data["rmiss"], rc):
    if c>=0: d[(c,b)].add(e)
rc = csim.assign_cycles(data["rhit"], spans)
for (sq,b,e,rt,sl),c in zip(data["rhit"], rc):
    if c>=0: d[(c,b)].add(e)
d = {k:tuple(v) for k,v in d.items()}
Xr = F.extract_read_features(reads, cyc, d, pm, len(spans))
print("Xr shape", Xr.shape, "finite", np.isfinite(Xr).all(), "nan cols", np.isnan(Xr).sum(0))
print("Xr min", Xr.min(0), "max", Xr.max(0))
cy = np.asarray(cyc)
tr = (cy>=0)&(cy<F.TRAIN_END)
print("train rows", tr.sum())
# arena features
Xa, keys, acyc, routes = F.extract_arena_features(data, spans, pm)
print("Xa shape", Xa.shape, "finite", np.isfinite(Xa).all(), "nan", np.isnan(Xa).sum(0))
print("Xa min", Xa.min(0), "max", Xa.max(0))
last={}
gaps=np.empty(len(keys))
for j,k in enumerate(keys):
    li=last.get(k); gaps[j] = (j-li) if li is not None else F.INF
    last[k]=j
tra = (acyc>=0)&(acyc<F.TRAIN_END)
print("arena train rows", tra.sum(), "train pos(<=350)", (gaps[tra]<=350).sum(),
      "test pos", (gaps[(acyc>=F.TEST_LO)&(acyc<F.TEST_HI)]<=350).sum())
