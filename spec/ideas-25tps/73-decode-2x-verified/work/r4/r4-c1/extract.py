#!/usr/bin/env python3
"""R4c/F1 — one-pass extraction of compact structures from the 629 MB trace.

Reuses the unmodified calibrated csim.py (load / decode_spans / assign_cycles).
Saves a pickle with:
  reads   : csim's reads list (read_start order), each tuple
            (seq,t0,t1,bytes,spec,block,expert_first,count,proj,piece,pool)
  cyc     : cycle index per read (-1 if outside a decode cycle)
  demand  : dict (cycle,block) -> sorted tuple of expert ids demanded
  spans   : decode cycle seq windows
  ncyc    : number of decode cycles (366)
  pools   : pool config
Train = cycles 1..183, test = cycles 184..366 (1-based indices -> 0-based 1..183 / 183..365).

Math mode: no model, no build, no engine run. Python only.
"""
import sys, pickle, collections
import csim

def main():
    trace = sys.argv[1]
    outp = sys.argv[sys.argv.index("--out")+1] if "--out" in sys.argv else "extract.pkl"
    data = csim.load(trace)
    spans, passes = csim.decode_spans(data["rb"])
    reads = data["reads"]
    cyc = csim.assign_cycles(reads, spans, seq_idx=0)
    ncyc = len(spans)

    # demand sets per (cycle, block) from the engine's own hit/miss decisions
    rmiss_cyc = csim.assign_cycles(data["rmiss"], spans, seq_idx=0)
    rhit_cyc  = csim.assign_cycles(data["rhit"],  spans, seq_idx=0)
    demand = collections.defaultdict(set)
    for (sq, b, e, route, slot), c in zip(data["rmiss"], rmiss_cyc):
        if c >= 0: demand[(c, b)].add(e)
    for (sq, b, e, route, slot), c in zip(data["rhit"], rhit_cyc):
        if c >= 0: demand[(c, b)].add(e)
    demand = {k: tuple(sorted(v)) for k, v in demand.items()}

    # project reads to compact tuples (keep full tuple; it is what csim sims use)
    obj = dict(reads=reads, cyc=cyc, demand=demand, spans=spans,
               ncyc=ncyc, pools=data["pools"], nreads=len(reads),
               rb=data["rb"])   # route_begin: (seq,t,block,phase,req,cyc,rows,route)
    with open(outp, "wb") as f:
        pickle.dump(obj, f, protocol=4)

    # quick console facts
    tot_demand = sum(len(v) for v in demand.values())
    print("ncyc", ncyc, "nreads", len(reads))
    print("demand (cycle,block) keys", len(demand), "total (cycle,block,expert) decisions", tot_demand)
    print("mean demand experts per (cycle,block)", tot_demand/max(1,len(demand)))
    # split sanity: cycles 1..183 train, 184..366 test -> 0-based 0..182 / 183..365
    tr = sum(1 for (c,b) in demand if 0 <= c <= 182)
    te = sum(1 for (c,b) in demand if 183 <= c <= 365)
    print("demand keys train(c<=182)", tr, "test(183<=c<=365)", te)
    rtr = sum(1 for c in cyc if 0 <= c <= 182)
    rte = sum(1 for c in cyc if 183 <= c <= 365)
    print("reads train", rtr, "test", rte)
    # size of pickle
    import os
    print("pickle bytes", os.path.getsize(outp))

if __name__ == "__main__":
    main()
