#!/usr/bin/env python3
"""Check: verify_rows constant within each 48-record group? Boundary-gap distribution."""
import json, statistics, collections
PATH = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl"
recs=[]
with open(PATH) as f:
    for line in f:
        o=json.loads(line)
        if o.get("type")!="routes": continue
        recs.append((o["number"], o["block"], o["timestamp_ns"], o["verify_rows"][0]))
assert len(recs)==28416
# group into cycles of 48 consecutive records
vrows_multi=0
for c in range(len(recs)//48):
    vs=set(r[3] for r in recs[c*48:(c+1)*48])
    if len(vs)!=1: vrows_multi+=1
print("cycles with non-constant verify_rows:", vrows_multi, "of", len(recs)//48)
# boundary gaps: block47 -> next block0
gaps=[]
for c in range(len(recs)//48-1):
    g=(recs[(c+1)*48][2]-recs[c*48+47][2])/1e6
    gaps.append(g)
print("n boundary gaps:", len(gaps))
gs=sorted(gaps)
print("min/median/p90/p95/max ms:", round(gs[0],3), round(statistics.median(gs),3),
      round(gs[int(.9*len(gs))],3), round(gs[int(.95*len(gs))],3), round(gs[-1],3))
# histogram of large vs small
buckets=collections.Counter()
for g in gaps:
    if g<50: buckets['<50']+=1
    elif g<200: buckets['50-200']+=1
    elif g<1000: buckets['200-1000']+=1
    else: buckets['>=1000']+=1
print("gap buckets:", dict(buckets))
small=[g for g in gaps if g<50]
print("small-gap (<50ms) median ms:", round(statistics.median(small),3), " mean:", round(statistics.mean(small),3), " n:", len(small))
