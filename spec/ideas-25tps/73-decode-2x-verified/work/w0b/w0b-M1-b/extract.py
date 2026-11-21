"""Extract per-config physical counters from cited result.json files.
Read-only on source; writes only inside this job dir. No model loaded.
"""
import json, glob, statistics, os

REPO = "/Users/zayaantaha/coding/kaplumba"
EV = os.path.join(REPO, "spec/ideas-25tps/69-ten-gb-no-loss/evidence")
W23 = "/Users/zayaantaha/.kaplumba/dev/wt-72-d23/out/abab"
W30 = "/Users/zayaantaha/.kaplumba/dev/wt-72-d30/out-d30/ab"

# config name -> list of result.json paths (reps)
CFG = {
    "iso8300":   [f"{EV}/t2/sweep/iso8300_{i}/result.json" for i in (1,2)],
    "shared9200":[f"{EV}/t2/sweep/shared9200_{i}/result.json" for i in (1,2)],
    "shared8100":[f"{EV}/t2/sweep/shared8100_{i}/result.json" for i in (1,2)],
    "shared7000":[f"{EV}/t2/sweep/shared7000_{i}/result.json" for i in (1,2)],
    "shared6000":[f"{EV}/t2/sweep/shared6000_{i}/result.json" for i in (1,2)],
    "shared4950":[f"{EV}/t2/sweep/shared4950_{i}/result.json" for i in (1,2)],
    "t9BASE":    [f"{EV}/t9/tenGB/BASE_1/result.json"],
    "t9TOK":     [f"{EV}/t9/tenGB/TOK_1/result.json"],
    "t4A":       [f"{EV}/t4/cache/A_{i}/result.json" for i in (1,2)],
    "t4B":       [f"{EV}/t4/cache/B_{i}/result.json" for i in (1,2)],
    "D23A":      [f"{W23}/A_{i}/result.json" for i in (1,2,3)],
    "D23B":      [f"{W23}/B_{i}/result.json" for i in (1,2,3)],
    "D30A":      [f"{W30}/A_{i}/result.json" for i in (1,2,3)],
    "D30B":      [f"{W30}/B_{i}/result.json" for i in (1,2,3)],
}

SUMKEYS = [
    "metrics.decode_cycle_ms", "metrics.decode_wall_ms",
    "scheduler.decode_batches", "streamed_experts.decode.read_bytes",
    "streamed_experts.decode.routed", "streamed_experts.decode.read",
    "model_timing.decode.total_wall_ms", "model_timing.decode.total_gpu_ms",
    "expert_cache_status.read_pipeline.source_read_bytes",
    "expert_cache_status.read_pipeline.demand_read_bytes",
    "expert_cache_status.read_pipeline.prefetch_read_bytes",
    "expert_cache_status.read_pipeline.unused_prefetch_bytes",
]

def summarize(paths):
    tot = {k: 0.0 for k in SUMKEYS}
    comp = 0
    tgs = []
    for p in paths:
        d = json.load(open(p))
        for s in d["steps"]:
            comp += s["usage"]["completion_tokens"]
            tgs.append(s["tgs"])
            sd = s["status_delta"]
            for k in SUMKEYS:
                tot[k] += float(sd.get(k, 0))
    out = {
        "completion_tokens": comp,
        "tgs_median": statistics.median(tgs),
        "tgs_all": tgs,
        "decode_batches": tot["scheduler.decode_batches"],
        "tau": comp / tot["scheduler.decode_batches"],
        "MB_per_tok": tot["streamed_experts.decode.read_bytes"]/1e6/comp,
        "read_bytes_total": tot["streamed_experts.decode.read_bytes"],
        "wall_per_tok": tot["model_timing.decode.total_wall_ms"]/comp,
        "wall_total_ms": tot["model_timing.decode.total_wall_ms"],
        "gpu_per_tok": tot["model_timing.decode.total_gpu_ms"]/comp,
        "GBs_logical": tot["streamed_experts.decode.read_bytes"]/1e9/(tot["model_timing.decode.total_wall_ms"]/1000),
        "routed_per_tok": tot["streamed_experts.decode.routed"]/comp,
        "reads_per_tok": tot["streamed_experts.decode.read"]/comp,
        "source_read_GBs": tot["expert_cache_status.read_pipeline.source_read_bytes"]/1e9/(tot["model_timing.decode.total_wall_ms"]/1000),
        "source_per_tok_MB": tot["expert_cache_status.read_pipeline.source_read_bytes"]/1e6/comp,
        "unused_prefetch_frac": tot["expert_cache_status.read_pipeline.unused_prefetch_bytes"]/tot["streamed_experts.decode.read_bytes"],
        "n_reps": len(paths),
    }
    # System-wide file-backed bytes (the OS page cache) sampled by the harness.
    fb = []
    for p in paths:
        d = json.load(open(p))
        for m in d.get("sysm", []):
            if "file_backed_bytes" in m:
                fb.append(m["file_backed_bytes"]/1e9)
    out["file_backed_GB_median"] = statistics.median(fb) if fb else None
    out["file_backed_GB_all"] = fb
    return out
    return out

if __name__ == "__main__":
    allres = {}
    hdr = f"{'cfg':12s} {'tau':>6s} {'MB/tok':>8s} {'wall/tok':>9s} {'tgs_med':>8s} {'GB/s(log)':>9s} {'gpu/tok':>8s} {'src MB/t':>9s}"
    print(hdr)
    for name, paths in CFG.items():
        r = summarize(paths)
        allres[name] = r
        print(f"{name:12s} {r['tau']:6.3f} {r['MB_per_tok']:8.1f} {r['wall_per_tok']:9.2f} "
              f"{r['tgs_median']:8.3f} {r['GBs_logical']:9.3f} {r['gpu_per_tok']:8.2f} "
              f"{r['source_per_tok_MB']:9.1f}")
    json.dump(allres, open(os.path.join(os.path.dirname(__file__),"extracted.json"),"w"), indent=2)
    print("\nsaved extracted.json")
