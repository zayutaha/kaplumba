#!/usr/bin/env python3
"""Tabulate spec-69 run dirs: tg/s, footprint, per-token expert reads/bytes,
prefetch waste, and GPU-busy vs wall (C1). Usage: table69.py <dir>..."""
import glob, json, os, sys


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


def rows(root):
    for d in sorted(glob.glob(os.path.join(root, "*", "result.json"))) + \
             ([os.path.join(root, "result.json")] if os.path.exists(os.path.join(root, "result.json")) else []):
        r = json.load(open(d))
        steps = r.get("steps") or []
        toks = sum(g(s.get("usage") or {}, "completion_tokens") for s in steps)
        tgs = sorted(s["tgs"] for s in steps if s.get("tgs"))
        reads = sum(g(s.get("status_delta") or {}, "streamed_experts", "decode", "read") for s in steps)
        routed = sum(g(s.get("status_delta") or {}, "streamed_experts", "decode", "routed") for s in steps)
        rb = sum(g(s.get("status_delta") or {}, "streamed_experts", "decode", "read_bytes") for s in steps)
        pb = sum(g(s.get("status_delta") or {}, "streamed_experts", "decode", "prefetch_read_bytes") for s in steps)
        ub = sum(g(s.get("status_delta") or {}, "streamed_experts", "decode", "prefetch_unused_bytes") for s in steps)
        gpu = sum(g(s.get("status_delta") or {}, "model_timing", "decode", "total_gpu_ms") for s in steps)
        wall = sum(g(s.get("status_delta") or {}, "model_timing", "decode", "total_wall_ms") for s in steps)
        hw = sum(g(s.get("status_delta") or {}, "model_timing", "decode", "total_host_wait_ms") for s in steps)
        cyc = sum(g(s.get("status_delta") or {}, "metrics", "decode_cycle_ms") for s in steps)
        ntok = max(toks, 1)
        med = sorted(tgs)[len(tgs) // 2] if tgs else 0
        yield dict(
            run="/".join(d.split("/")[-3:-1]) if os.path.basename(d) == "result.json" else d,
            tgs=med, spread=(max(tgs) - min(tgs)) if tgs else 0, tok=toks,
            read_tok=reads / ntok, routed=routed,
            hit=(routed - reads) / routed if routed else 0,
            mb_tok=rb / ntok / 1e6, waste=ub / max(pb, 1),
            gpu=100 * gpu / wall if wall else 0, wait_ns=hw / ntok / 1e6,
            cyc=cyc / ntok, idle=(r.get("fp_idle") or 0), peak=r.get("fp_peak") or 0,
            em=r.get("expert_memory"),
        )


def main(argv):
    root = argv[1] if len(argv) > 1 else "."
    hdr = f"{'run':26s} {'em':>7s} {'tgs':>5s} {'spr':>5s} {'rd/tok':>7s} {'hit%':>5s} {'MB/tok':>7s} {'waste':>6s} {'gpums%':>6s} {'cycms':>6s} {'idleGB':>6s} {'peakGB':>6s}"
    print(hdr)
    for x in rows(root):
        print(f"{x['run']:26s} {str(x['em']):>7s} {x['tgs']:5.2f} {x['spread']:5.2f} {x['read_tok']:7.1f} "
              f"{100*x['hit']:5.1f} {x['mb_tok']:7.1f} {x['waste']:6.2f} {x['gpu']:6.1f} {x['cyc']:6.1f} "
              f"{x['idle']/1e9:6.2f} {x['peak']/1e9:6.2f}")


if __name__ == "__main__":
    main(sys.argv)
