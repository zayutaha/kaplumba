#!/usr/bin/env python3
"""Extract per-run decode metrics from result.json files (F4 assignment).
Field logic mirrors 69/bench/table69.py:21-48. Reads only; writes nothing."""
import json, os, statistics, sys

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

def summarize(path):
    r = json.load(open(path))
    steps = r.get("steps") or []
    toks = sum(g(s.get("usage") or {}, "completion_tokens") for s in steps)
    tgs = [s["tgs"] for s in steps if s.get("tgs")]
    reads = sum(g(s.get("status_delta") or {}, "streamed_experts", "decode", "read") for s in steps)
    routed = sum(g(s.get("status_delta") or {}, "streamed_experts", "decode", "routed") for s in steps)
    rb = sum(g(s.get("status_delta") or {}, "streamed_experts", "decode", "read_bytes") for s in steps)
    pb = sum(g(s.get("status_delta") or {}, "streamed_experts", "decode", "prefetch_read_bytes") for s in steps)
    ub = sum(g(s.get("status_delta") or {}, "streamed_experts", "decode", "prefetch_unused_bytes") for s in steps)
    wall = sum(g(s.get("status_delta") or {}, "model_timing", "decode", "total_wall_ms") for s in steps)
    gpu = sum(g(s.get("status_delta") or {}, "model_timing", "decode", "total_gpu_ms") for s in steps)
    cyc = sum(g(s.get("status_delta") or {}, "metrics", "decode_cycle_ms") for s in steps)
    # status-delta hit rate (cumulative last turn) plus a few console counters
    hit_last = None
    ple_hit = None
    if steps:
        sd = steps[-1].get("status_delta") or {}
        hit_last = sd.get("streamed_experts.decode.hit_rate")
        ple_hit = sd.get("streamed_table.decode.hit_rate")
    n = max(toks, 1)
    return dict(
        run=os.path.relpath(path, "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps"),
        tgs=tgs, tgs_med=statistics.median(tgs) if tgs else None,
        tok=toks,
        read_tok=reads/n, hit_sd=(routed-reads)/routed if routed else 0,
        mb_tok=rb/n/1e6, waste=ub/max(pb,1),
        wall_ms_tok=wall/n, gpu_ms_tok=gpu/n, cyc_ms_tok=cyc/n,
        hit_last=hit_last, ple_hit=ple_hit,
        idle=(r.get("fp_idle") or 0), steady=(r.get("fp_steady") or 0), peak=(r.get("fp_peak") or 0),
        em=r.get("expert_memory"),
    )

if __name__ == "__main__":
    for p in sys.argv[1:]:
        try:
            s = summarize(p)
            print(f"{s['run']:70s} em={str(s['em']):6s} tgs={s['tgs']} med={s['tgs_med']:.3f} "
                  f"MB/tok={s['mb_tok']:.1f} hit_sd={100*s['hit_sd']:.1f}% hit_last={s['hit_last']} "
                  f"ple_hit={s['ple_hit']} wall_ms/tok={s['wall_ms_tok']:.2f} "
                  f"rd/tok={s['read_tok']:.1f} idle={s['idle']/1e9:.2f} steady={s['steady']/1e9:.2f} "
                  f"peak={s['peak']/1e9:.2f}")
        except Exception as e:
            print(p, "ERROR", repr(e))
