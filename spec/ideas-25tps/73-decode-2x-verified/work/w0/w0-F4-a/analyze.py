#!/usr/bin/env python3
"""Read-mode analysis of spec69 result.json files. Replicates table69.py logic.
Prints per-arm/per-rep: tokens, tgs median, read/tok, hit%, MB/tok, gpu/wall/cycle/host ms per tok.
"""
import glob, json, os, sys

def median(xs):
    s=sorted(xs)
    n=len(s)
    if n==0: return 0
    if n%2: return s[n//2]
    return (s[n//2-1]+s[n//2])/2.0

def g(d, *path, default=0):
    key = ".".join(path)
    if isinstance(d, dict) and key in d:
        v = d[key]
        return default if v is None else v
    for p in path:
        if not isinstance(d, dict):
            return default
        d = d.get(p)
        if d is None:
            return default
    return d

def analyze(d):
    r = json.load(open(d))
    steps = r.get("steps") or []
    toks = sum(g(s.get("usage") or {}, "completion_tokens") for s in steps)
    tgs_list = sorted(s["tgs"] for s in steps if s.get("tgs"))
    reads = sum(g(s.get("status_delta") or {}, "streamed_experts","decode","read") for s in steps)
    routed = sum(g(s.get("status_delta") or {}, "streamed_experts","decode","routed") for s in steps)
    rb = sum(g(s.get("status_delta") or {}, "streamed_experts","decode","read_bytes") for s in steps)
    pb = sum(g(s.get("status_delta") or {}, "streamed_experts","decode","prefetch_read_bytes") for s in steps)
    ub = sum(g(s.get("status_delta") or {}, "streamed_experts","decode","prefetch_unused_bytes") for s in steps)
    gpu = sum(g(s.get("status_delta") or {}, "model_timing","decode","total_gpu_ms") for s in steps)
    wall = sum(g(s.get("status_delta") or {}, "model_timing","decode","total_wall_ms") for s in steps)
    hw = sum(g(s.get("status_delta") or {}, "model_timing","decode","total_host_wait_ms") for s in steps)
    hwtime = sum(g(s.get("status_delta") or {}, "streamed_experts","decode","host_steps","work_ms","total") for s in steps)
    cyc = sum(g(s.get("status_delta") or {}, "metrics","decode_cycle_ms") for s in steps)
    ntok = max(toks,1)
    med = median(tgs_list)
    return dict(
        run="/".join(d.split("/")[-3:-1]),
        toks=toks, tgs=med, tgs_list=tgs_list,
        read_tok=reads/ntok, routed=routed,
        hit=(routed-reads)/routed if routed else 0,
        mb_tok=rb/ntok/1e6,
        waste=ub/max(pb,1),
        gpu_pct=100*gpu/wall if wall else 0,
        wall_ms_tok=wall/ntok, gpu_ms_tok=gpu/ntok,
        cyc_ms_tok=cyc/ntok, host_work_ms_tok=hwtime/ntok,
        idle=r.get("fp_idle"), peak=r.get("fp_peak"), steady=r.get("fp_steady"),
        em=r.get("expert_memory"),
    )

def main():
    roots = sys.argv[1:]
    rows=[]
    for root in roots:
        for d in sorted(glob.glob(os.path.join(root,"*","result.json"))):
            if "_1" not in d and "_2" not in d:
                pass
            rows.append(analyze(d))
        rp=os.path.join(root,"result.json")
        if os.path.exists(rp):
            rows.append(analyze(rp))
    hdr=(f"{'run':34s} {'em':>7s} {'tok':>5s} {'tgs':>6s} {'spread':>6s} {'rd/tok':>7s} {'hit%':>6s} "
         f"{'MB/tok':>7s} {'wallms/t':>9s} {'gpums/t':>8s} {'cycms/t':>8s} {'hostms/t':>9s} {'idleGB':>6s} {'peakGB':>6s}")
    print(hdr)
    for x in rows:
        print(f"{x['run']:34s} {str(x['em']):>7s} {x['toks']:5d} {x['tgs']:6.3f} "
              f"{(max(x['tgs_list'])-min(x['tgs_list']) if x['tgs_list'] else 0):6.2f} "
              f"{x['read_tok']:7.1f} {100*x['hit']:6.1f} {x['mb_tok']:7.1f} "
              f"{x['wall_ms_tok']:9.3f} {x['gpu_ms_tok']:8.3f} {x['cyc_ms_tok']:8.3f} {x['host_work_ms_tok']:9.3f} "
              f"{(x['idle'] or 0)/1e9:6.2f} {(x['peak'] or 0)/1e9:6.2f}")
        print(f"     tgs_list={x['tgs_list']}  gpu%={x['gpu_pct']:.1f} waste={x['waste']:.3f} steadyGB={(x['steady'] or 0)/1e9:.2f}")

if __name__=="__main__":
    main()
