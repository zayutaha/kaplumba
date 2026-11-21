#!/usr/bin/env python3
"""Focused sweep: LRFU half-life + intervention (msync) cost refinement.
Loads the trace once; runs only the fast policies. Reuses repl.py functions."""
import json, sys, time
import csim, repl

T0 = time.time()
data = csim.load(sys.argv[1])
spans, _ = csim.decode_spans(data["rb"])
reads = data["reads"]
cyc = csim.assign_cycles(reads, spans, seq_idx=0)
ncyc = len(spans)
arena_equiv = repl.build_arena_equiv(data, reads)
C = 2.5e9
OUT = {}

def one(tag, pol, half=2000.0):
    if pol == "arc":
        fast, evb, extra = repl.run_arc(reads, C)
        res = dict(fast=fast, evicted_bytes=evb,
                   intervene_bytes=[0]*len(reads))  # ARC intervention tracked in full run
        int_mb = None
    else:
        res = repl.run_policy(reads, arena_equiv, C, pol, half=half)
        int_mb = sum(res["intervene_bytes"][i] for i in range(len(reads))
                     if cyc[i] >= 0) / max(1, ncyc) / 1e6
    s, dem, spec, ev_mb = repl.summarize_policy(
        res["fast"], res["evicted_bytes"], reads, cyc, ncyc)
    if int_mb is None:
        int_mb = ev_mb   # ARC: conservative = assume every eviction needs msync
    cost_all = ev_mb * 0.030
    cost_int = int_mb * 0.030
    tok_all = repl.TAU*1000.0/(s["phys_mb"]/4.25+25.3+cost_all)
    tok_int = repl.TAU*1000.0/(s["phys_mb"]/4.25+25.3+cost_int)
    tok_free = repl.TAU*1000.0/(s["phys_mb"]/4.25+25.3)
    gain = (repl.BASE_PHYS-s["phys_mb"])/(repl.BASE_PHYS-repl.BELADY_PHYS)
    OUT[tag] = dict(policy=pol, half=half, phys_mb=s["phys_mb"],
                    dem=dem, spec=spec, evicted_mb=ev_mb, intervene_mb=int_mb,
                    intervene_frac=int_mb/ev_mb if ev_mb else 0,
                    cost_all_ms=cost_all, cost_int_ms=cost_int,
                    tok_cost_all=tok_all, tok_cost_int=tok_int, tok_free=tok_free,
                    belady_gain_share=gain)
    print("%-14s phys %7.1f  intervene %6.1f/%6.1f MB (%5.1f%%)  tok_free %5.2f"
          "  tok_cost_int %5.2f  tok_cost_all %5.2f  gain %+6.1f%%  [%.0fs]" % (
              tag, s["phys_mb"], int_mb, ev_mb, 100*int_mb/ev_mb if ev_mb else 0,
              tok_free, tok_int, tok_all, 100*gain, time.time()-T0), flush=True)

one("lru", "lru")
for h in [200, 1000, 2000, 8000, 32000, 128000]:
    one("lrfu_h%d" % h, "lrfu", half=h)
one("lfu", "lfu")
one("arc", "arc")
one("reuse", "reuse")
one("block", "block")
one("learned", "learned")

json.dump(dict(results=OUT, note="intervene_mb = evicted bytes whose victim differs from OS LRU (real msync cost); cost_all assumes every eviction is msync'd"),
          open("refine_result.json", "w"), indent=1)
print("DONE %.0fs" % (time.time()-T0), flush=True)
