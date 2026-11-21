#!/usr/bin/env python3
"""R4c/F6 exploration: how good is read_ahead_plan as a CAUSAL next-use signal?

One streaming pass via csim.load. For decode cycles only:
  * build (cycle,block,expert) -> min plan sequence that names it
  * for each read region, check if an earlier plan names it, and how far earlier
  * compare plan-predicted next-use rank vs true next-use rank on cached regions
Math mode: no model, no build, no engine run.
"""
import json, sys, bisect, collections, statistics, time, pickle
import csim

t0 = time.time()
TRACE = sys.argv[1] if len(sys.argv)>1 else "../../../evidence/p0/trace.slots.jsonl"
data = csim.load(TRACE)
spans, _ = csim.decode_spans(data["rb"])
reads = data["reads"]
rcyc = csim.assign_cycles(reads, spans, seq_idx=0)
ncyc = len(spans)
print("LOAD %.1fs ncyc %d nreads %d plans %d" % (time.time()-t0, ncyc, len(reads), len(data["ra_plans"])))

# earliest plan sequence naming each (cycle,block,expert), decode only
plans = data["ra_plans"]
pseq = [p["sequence"] for p in plans]
pcyc = csim.assign_cycles([(s,) for s in pseq], spans, seq_idx=0)
plan_seq = {}
plan_seq_spec = {}
for p, c in zip(plans, pcyc):
    if c < 0: continue
    b = p["block"]
    for e in p.get("experts", []):
        k = (c, b, e)
        if k not in plan_seq or p["sequence"] < plan_seq[k]:
            plan_seq[k] = p["sequence"]
            plan_seq_spec[k] = p.get("speculative", False)
print("distinct (cyc,blk,exp) named by plans:", len(plan_seq))

# region occurrence: true next use index per region key (decode reads only)
occ = collections.defaultdict(list)
for i, r in enumerate(reads):
    if rcyc[i] < 0: continue
    b, ef, ec, proj, piece = r[5], r[6], r[7], r[8], r[9]
    for x in range(ec):
        occ[(b, ef+x, proj, piece)].append(i)

# For each read region: earliest plan seq for (c,b,e) vs read seq (in read-index terms)
# Need read index -> sequence map to convert. Build sorted read sequences (monotonic).
rseq = [r[0] for r in reads]
lead_indices = []   # plan lead measured in read INDEX count (approx time)
has_plan = 0; tot = 0
# precompute plan lead by binary searching read index with pseq (sequences monotonic in reads list)
for i, r in enumerate(reads):
    c = rcyc[i]
    if c < 0: continue
    b, ef, ec = r[5], r[6], r[7]
    for x in range(ec):
        e = ef + x
        tot += 1
        ps = plan_seq.get((c, b, e))
        if ps is not None and ps < rseq[i]:
            has_plan += 1
            j = bisect.bisect_left(rseq, ps)
            lead_indices.append(i - j)
print("decode read regions with earlier plan naming it: %d/%d (%.3f)" % (has_plan, tot, has_plan/max(1,tot)))
if lead_indices:
    lead_indices.sort()
    print("plan lead in read indices: p10 %d p50 %d p90 %d mean %.1f max %d" % (
        lead_indices[len(lead_indices)//10], lead_indices[len(lead_indices)//2],
        lead_indices[9*len(lead_indices)//10], statistics.mean(lead_indices), lead_indices[-1]))

# Spearman of plan-based predicted next-use vs true next use on a sample of cached regions.
# Plan-based next use: the first read index >= now whose (c,b,e) has a plan seq < that read's seq
# and is the earliest such. Simpler: predicted next use = read index of earliest plan-named read.
try:
    from scipy.stats import spearmanr
except Exception:
    spearmanr = None

pred_next = {}   # region key -> read index of first read of that region whose (c,b,e) is plan-named early
# Build: for each (c,b,e), the set of read indices of that expert (any projection/piece)
exp_reads = collections.defaultdict(list)
for i, r in enumerate(reads):
    c = rcyc[i]
    if c < 0: continue
    b, ef, ec = r[5], r[6], r[7]
    for x in range(ec):
        exp_reads[(c, b, ef+x)].append(i)

# For each region sample, predicted nu = min read index of its expert where a plan existed before that read
pairs = []
import random
rng = random.Random(0)
keys = list(occ.keys())
rng.shuffle(keys)
for k in keys[:20000]:
    c = rcyc[k and 0 or 0]  # placeholder
    # k = (b,e,proj,piece); need a cycle; use first occurrence
    arr = occ[k]
    i0 = arr[0]
    c = rcyc[i0]
    if c < 183: continue   # test half
    b, e = k[0], k[1]
    # predicted next use: earliest read index of expert e in block b after i0 that had an earlier plan
    cand = exp_reads.get((c, b, e), [])
    pnu = None
    for j in cand:
        if j <= i0: continue
        ps = plan_seq.get((c, b, e))
        if ps is not None and ps < rseq[j]:
            pnu = j; break
    if pnu is None: continue
    # true next use after i0
    jj = bisect.bisect_right(arr, i0)
    if jj >= len(arr): continue
    tnu = arr[jj]
    pairs.append((pnu, tnu))
if pairs and spearmanr:
    a = [x[0] for x in pairs]; b2 = [x[1] for x in pairs]
    rho = spearmanr(a, b2).correlation
    print("plan-based next-use Spearman rho %.4f on %d sampled region next-use pairs" % (rho, len(pairs)))
else:
    print("no pairs for spearman", len(pairs))

# save compact plan structures for reuse
obj = dict(plan_seq=plan_seq, plan_seq_spec=plan_seq_spec,
           rseq=rseq, rcyc=rcyc, spans=spans, nreads=len(reads))
with open("plan_extract.pkl", "wb") as f:
    pickle.dump(obj, f, protocol=4)
print("DONE %.1fs" % (time.time()-t0))
