#!/usr/bin/env python3
"""Extract decode timing/byte counters from result.json files (read-only analysis).

For each config (one or more reps x turns) compute aggregate counters:
  completion_tokens, decode_batches (= cycles), decode.read_bytes,
  decode.total_wall_ms, decode_cycle_ms, demand/prefetch/source bytes,
  unused prefetch bytes, tgs per turn.
Derived: tau (committed tokens/cycle), MB/token, wall ms/token, logical GB/s.
"""
import json, os, statistics, sys

REPO = "/Users/zayaantaha/coding/kaplumba"
DEV = "/Users/zayaantaha/.kaplumba/dev"
E69 = os.path.join(REPO, "spec/ideas-25tps/69-ten-gb-no-loss/evidence")
SW = os.path.join(E69, "t2/sweep")
T9 = os.path.join(E69, "t9/tenGB")
T4 = os.path.join(E69, "t4/cache")
W23 = os.path.join(DEV, "wt-72-d23/out/abab")
W30 = os.path.join(DEV, "wt-72-d30/out-d30/ab")

CONFIGS = {
    "iso8300":  [f"{SW}/iso8300_{i}/result.json" for i in (1, 2)],
    "shared9200":[f"{SW}/shared9200_{i}/result.json" for i in (1, 2)],
    "shared8100":[f"{SW}/shared8100_{i}/result.json" for i in (1, 2)],
    "shared7000":[f"{SW}/shared7000_{i}/result.json" for i in (1, 2)],
    "shared6000":[f"{SW}/shared6000_{i}/result.json" for i in (1, 2)],
    "shared4950":[f"{SW}/shared4950_{i}/result.json" for i in (1, 2)],
    "t9_BASE":  [f"{T9}/BASE_1/result.json"],
    "t9_TOK":   [f"{T9}/TOK_1/result.json"],
    "t4_A":     [f"{T4}/A_{i}/result.json" for i in (1, 2)],
    "t4_B":     [f"{T4}/B_{i}/result.json" for i in (1, 2)],
    "D23_A":    [f"{W23}/A_{i}/result.json" for i in (1, 2, 3)],
    "D23_B":    [f"{W23}/B_{i}/result.json" for i in (1, 2, 3)],
    "D30_A":    [f"{W30}/A_{i}/result.json" for i in (1, 2, 3)],
    "D30_B":    [f"{W30}/B_{i}/result.json" for i in (1, 2, 3)],
}

def g(d, key, default=0.0):
    return d.get(key, default)

def extract_file(path):
    d = json.load(open(path))
    sd_all = [s["status_delta"] for s in d["steps"]]
    def summ(key):
        return sum(g(sd, key) for sd in sd_all)
    comp = summ("metrics.decode_output_tokens")
    # usage completion_tokens equals decode_output_tokens normally; keep both
    comp_usage = sum(s["usage"]["completion_tokens"] for s in d["steps"])
    cycles = summ("scheduler.decode_batches")
    rb = summ("streamed_experts.decode.read_bytes")             # demand+prefetch expert bytes
    demand = summ("streamed_experts.decode.demand_read_bytes")
    prefetch = summ("streamed_experts.decode.prefetch_read_bytes")
    unused = summ("streamed_experts.decode.prefetch_unused_bytes")
    source = summ("expert_cache_status.read_pipeline.source_read_bytes")
    wall = summ("model_timing.decode.total_wall_ms")
    gpu = summ("model_timing.decode.total_gpu_ms")
    cyc_ms = summ("metrics.decode_cycle_ms")
    # file-backed (page cache proxy) from sysm snapshots if present
    fb = None
    if d.get("sysm"):
        fbs = [g(x, "file_backed_bytes", None) for x in d["sysm"] if isinstance(x, dict)]
        fbs = [x for x in fbs if x is not None]
        if fbs:
            fb = (min(fbs), max(fbs))
    tgs = [s["tgs"] for s in d["steps"] if s.get("tgs")]
    return dict(comp=comp, comp_usage=comp_usage, cycles=cycles, rb=rb,
                demand=demand, prefetch=prefetch, unused=unused, source=source,
                wall=wall, gpu=gpu, cyc_ms=cyc_ms, tgs=tgs, fb=fb,
                file=path)

def aggregate(paths):
    reps = [extract_file(p) for p in paths]
    def s(k): return sum(r[k] for r in reps)
    comp, cycles, rb = s("comp"), s("cycles"), s("rb")
    wall, gpu, cyc_ms = s("wall"), s("gpu"), s("cyc_ms")
    demand, prefetch, unused, source = s("demand"), s("prefetch"), s("unused"), s("source")
    med_tgs = statistics.median([x for r in reps for x in r["tgs"]])
    fbs = [r["fb"] for r in reps if r["fb"]]
    fb = (min(x[0] for x in fbs), max(x[1] for x in fbs)) if fbs else None
    return dict(
        nreps=len(reps), comp=comp, cycles=cycles,
        tau=comp / cycles,
        mb_per_tok=rb / comp / 1e6,
        wall_per_tok=wall / comp,
        gpu_per_tok=gpu / comp,
        cycle_ms=cyc_ms / cycles,
        tgs_med=med_tgs,
        logical_GBs=rb / wall / 1e3,        # bytes/ms = GB/s
        demand_mb_tok=demand / comp / 1e6,
        prefetch_mb_tok=prefetch / comp / 1e6,
        unused_mb_tok=unused / comp / 1e6,
        unused_frac=unused / rb,
        source_mb_tok=source / comp / 1e6,
        fb_GB=([x/1e9 for x in fb] if fb else None),
    )

def fmt(v, n=3):
    return f"{v:.{n}f}"

if __name__ == "__main__":
    print(f"{'config':12s} {'tau':>6s} {'MB/tok':>8s} {'wall/tok':>9s} {'cyc_ms':>8s} "
          f"{'tgs':>7s} {'GB/s':>6s} {'demMB':>7s} {'preMB':>7s} {'unused%':>7s} {'fbGB':>16s}")
    for name, paths in CONFIGS.items():
        a = aggregate(paths)
        fbs = a["fb_GB"]
        fbs = f"{fbs[0]:.2f}-{fbs[1]:.2f}" if fbs else "NA"
        print(f"{name:12s} {fmt(a['tau']):>6s} {fmt(a['mb_per_tok'],1):>8s} "
              f"{fmt(a['wall_per_tok'],2):>9s} {fmt(a['cycle_ms'],2):>8s} {fmt(a['tgs_med'],2):>7s} "
              f"{fmt(a['logical_GBs'],2):>6s} {fmt(a['demand_mb_tok'],1):>7s} "
              f"{fmt(a['prefetch_mb_tok'],1):>7s} {fmt(a['unused_frac']*100,1):>7s} {fbs:>16s}")
