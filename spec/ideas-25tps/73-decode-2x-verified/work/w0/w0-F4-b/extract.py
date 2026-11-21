#!/usr/bin/env python3
"""F4 helper: extract per-token decode metrics from spec-69 / spec-72 result.json files.
Uses the same field logic as spec69/bench/table69.py plus extras."""
import glob, json, os, sys, statistics

def g(d, *path, default=0):
    key = ".".join(path)
    if isinstance(d, dict) and key in d:
        v = d[key]; return default if v is None else v
    for p in path:
        if not isinstance(d, dict): return default
        d = d.get(p)
        if d is None: return default
    return d

def metrics(d):
    r = json.load(open(d))
    steps = r.get("steps") or []
    toks = sum(g(s.get("usage") or {}, "completion_tokens") for s in steps)
    tgs = [s["tgs"] for s in steps if s.get("tgs")]
    reads = sum(g(s.get("status_delta") or {}, "streamed_experts","decode","read") for s in steps)
    routed = sum(g(s.get("status_delta") or {}, "streamed_experts","decode","routed") for s in steps)
    rb = sum(g(s.get("status_delta") or {}, "streamed_experts","decode","read_bytes") for s in steps)
    pb = sum(g(s.get("status_delta") or {}, "streamed_experts","decode","prefetch_read_bytes") for s in steps)
    ub = sum(g(s.get("status_delta") or {}, "streamed_experts","decode","prefetch_unused_bytes") for s in steps)
    gpu = sum(g(s.get("status_delta") or {}, "model_timing","decode","total_gpu_ms") for s in steps)
    wall = sum(g(s.get("status_delta") or {}, "model_timing","decode","total_wall_ms") for s in steps)
    hw = sum(g(s.get("status_delta") or {}, "model_timing","decode","total_host_wait_ms") for s in steps)
    cyc = sum(g(s.get("status_delta") or {}, "metrics","decode_cycle_ms") for s in steps)
    drafted = sum(g(s.get("status_delta") or {}, "metrics","drafted_tokens") for s in steps)
    accepted = sum(g(s.get("status_delta") or {}, "metrics","accepted_draft_tokens") for s in steps)
    n = max(toks,1)
    t = statistics.median(tgs) if tgs else 0
    return dict(
        path=d, em=r.get("expert_memory"), bin=os.path.basename(r.get("bin","")),
        tgs_med=round(t,2), tgs_all=tgs, toks=toks, spread=round(max(tgs)-min(tgs),2) if tgs else 0,
        read_tok=round(reads/n,1), routed=routed, hit=round(100*(routed-reads)/routed,1) if routed else 0,
        mb_tok=round(rb/n/1e6,1), waste=round(ub/max(pb,1),2),
        gpu=round(100*gpu/wall,1) if wall else 0,
        wall_tok_ms=round(wall/n,2) if n else 0,   # measured model decode wall ms/token
        hostwait_tok_ms=round(hw/n,2), cyc_ms_tok=round(cyc/n,2),
        ssd_gbs=round(rb/max(wall,1)/1e6,2),       # MB/ms == GB/s
        drafted=drafted, accepted=accepted,
        tau=round((drafted+toks)/max(cyc,1),2) if cyc else 0,
        idle=round((r.get("fp_idle") or 0)/1e9,2), peak=round((r.get("fp_peak") or 0)/1e9,2),
        steady=round((r.get("fp_steady") or 0)/1e9,2),
    )

if __name__ == "__main__":
    for d in sys.argv[1:]:
        for f in sorted(glob.glob(os.path.join(d,"result.json"))+glob.glob(os.path.join(d,"*","result.json"))):
            m = metrics(f)
            print(json.dumps(m))
