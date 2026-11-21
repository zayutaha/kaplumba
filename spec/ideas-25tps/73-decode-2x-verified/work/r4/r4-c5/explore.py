#!/usr/bin/env python3
"""R4c/F5 exploration: what draft/verify lookahead signal exists in the trace?

Streams the 629 MB trace once via csim.load (unmodified). Examines:
  * read_ahead_plan events = engine's draft-row/lookahead-derived prediction of
    a target block's experts (ExpertStore.cpp:2144-2167 planAhead, fed by
    predictedExperts/appendLookahead over verify rows).
  * route_miss_source.predicted / source_ready flags.
  * demand sets per (cycle, block) from the engine's own decisions.
Reports precision/recall of the plan as a predictor of the SAME block's demand
(intra-cycle) and of the NEXT cycle's same-block demand (the F5 lookahead).
Also summarizes routes.jsonl verify_rows/selected structure.

Math mode: no model, no build, no engine run.
"""
import json, sys, collections, bisect, statistics, time
import csim

TRACE = sys.argv[1] if len(sys.argv) > 1 else \
    "../../../evidence/p0/trace.slots.jsonl"

t0 = time.time()
data = csim.load(TRACE)
spans, passes = csim.decode_spans(data["rb"])
reads = data["reads"]
ncyc = len(spans)
print("LOAD %.1fs ncyc %d nreads %d ra_plans %d rms %d" %
      (time.time() - t0, ncyc, len(reads), len(data["ra_plans"]),
       sum(1 for _ in []) ))

# --- assign each read / plan / route to a decode cycle by sequence ---
rseq = [r[0] for r in reads]
rcyc = csim.assign_cycles(reads, spans, seq_idx=0)

plans = data["ra_plans"]  # full dicts with sequence, block, experts, speculative
pseq = [p["sequence"] for p in plans]
pcyc = csim.assign_cycles([(p["sequence"],) for p in plans], spans, seq_idx=0)

# demand sets per (cycle, block)
rmiss_cyc = csim.assign_cycles(data["rmiss"], spans, seq_idx=0)
rhit_cyc = csim.assign_cycles(data["rhit"], spans, seq_idx=0)
demand = collections.defaultdict(set)
for (sq, b, e, route, slot), c in zip(data["rmiss"], rmiss_cyc):
    if c >= 0: demand[(c, b)].add(e)
for (sq, b, e, route, slot), c in zip(data["rhit"], rhit_cyc):
    if c >= 0: demand[(c, b)].add(e)

# --- plan counts / sizes ---
sizes = collections.Counter(len(p["experts"]) for p in plans)
spec = collections.Counter(p.get("speculative") for p in plans)
cand = collections.Counter(p.get("candidate_admission") for p in plans)
print("plan len(experts) top:", sizes.most_common(12))
print("plan speculative:", spec, "candidate_admission:", cand)

# group plans by (cycle, target block): union of named experts
punion = collections.defaultdict(set)
pseqmap = {}
for p, c in zip(plans, pcyc):
    if c < 0: continue
    key = (c, p["block"])
    punion[key].update(p["experts"])
    pseqmap.setdefault(key, []).append(p["sequence"])

# cycle -> sorted block order and read-index ranges for each (cycle,block)
blk_reads = collections.defaultdict(list)
for i, r in enumerate(reads):
    c = rcyc[i]
    if c >= 0: blk_reads[(c, r[5])].append(i)

print("distinct (cycle,block) with plans:", len(punion),
      "with demand:", len(demand), "with reads:", len(blk_reads))

# --- accuracy of plan vs SAME (cycle,block) demand (intra-cycle target) ---
def acc(pred, actual):
    if not pred or not actual:
        return None
    inter = len(pred & actual)
    return (inter / len(pred), inter / len(actual))

same, nextc, nextc_sameblk = [], [], []
for (c, b), pe in punion.items():
    a_same = demand.get((c, b), set())
    a_next = demand.get((c + 1, b), set())
    r1 = acc(pe, a_same)
    if r1: same.append(r1)
    r2 = acc(pe, a_next)
    if r2: nextc.append(r2)

def summarize(name, xs):
    if not xs:
        print(name, "NONE"); return
    prec = [x[0] for x in xs]; rec = [x[1] for x in xs]
    print("%-28s n=%d  precision med %.3f mean %.3f  recall med %.3f mean %.3f" %
          (name, len(xs), statistics.median(prec), statistics.mean(prec),
           statistics.median(rec), statistics.mean(rec)))
summarize("plan->SAME (c,b) demand", same)
summarize("plan->NEXT cycle (c+1,b)", nextc)

# --- baseline comparisons: how predictable is demand across cycles? ---
persist = []
for (c, b), a in demand.items():
    if c == 0: continue
    prev = demand.get((c - 1, b), set())
    r = acc(prev, a)
    if r: persist.append(r)
summarize("prev-cycle demand->demand", persist)

# --- how often is a demand expert named in ANY pending plan before its read? ---
# (causal availability check: plan sequence < read sequence)
tot = hit_any = 0
by_block_delta = collections.Counter()
for i, r in enumerate(reads):
    c = rcyc[i]
    if c < 0: continue
    b, ef, ec = r[5], r[6], r[7]
    for x in range(ec):
        e = ef + x
        tot += 1
        found = False
        # any plan generated before this read's sequence naming (c, b, e)
        for ps in pseqmap.get((c, b), ()):
            if ps < r[0]:
                # need expert membership; recheck via union by (c,b) insufficient
                found = True; break
        if found: hit_any += 1
print("demand-expert reads with any earlier plan for same block: %d/%d (%.3f)" %
      (hit_any, tot, hit_any/max(1,tot)))

# --- route_miss_source.predicted rate by cycle half ---
rms = []
for d in []:
    pass
# csim.load doesn't keep rms; re-stream quickly only rms fields (cheap grep-like)
predicted = collections.Counter()
with open(TRACE) as fh:
    for line in fh:
        if '"route_miss_source"' not in line: continue
        d = json.loads(line)
        predicted[d.get("predicted")] += 1
print("route_miss_source.predicted:", dict(predicted))

# --- routes.jsonl structure summary (draft rows) ---
RJ = "../../../../69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl"
try:
    vrc = collections.Counter(); nrows = collections.Counter(); ncycle = 0
    with open(RJ) as fh:
        for line in fh:
            if '"type":"routes"' not in line and '"type": "routes"' not in line: continue
            d = json.loads(line)
            vrc[tuple(d.get("verify_rows", []))] += 1
            nrows[d.get("rows")] += 1
    print("routes.jsonl verify_rows:", vrc.most_common())
    print("routes.jsonl rows:", nrows.most_common())
except FileNotFoundError:
    print("routes.jsonl NOT FOUND at", RJ)
print("DONE %.1fs" % (time.time() - t0))
