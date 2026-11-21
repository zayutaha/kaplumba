#!/usr/bin/env python3
"""Independent extraction of decode counters from cited result.json files.
Read-only on sources; writes extracted.json into this job dir. No model loaded."""
import json, os, statistics, glob

ROOT = "/Users/zayaantaha/coding/kaplumba"
EV = f"{ROOT}/spec/ideas-25tps/69-ten-gb-no-loss/evidence"
W23 = "/Users/zayaantaha/.kaplumba/dev/wt-72-d23/out/abab"
W30 = "/Users/zayaantaha/.kaplumba/dev/wt-72-d30/out-d30/ab"
OUT = os.path.dirname(os.path.abspath(__file__))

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
    def sdsum(*path):
        return sum(g(s.get("status_delta") or {}, *path) for s in steps)
    reads = sdsum("streamed_experts", "decode", "read")
    routed = sdsum("streamed_experts", "decode", "routed")
    rb = sdsum("streamed_experts", "decode", "read_bytes")
    pb = sdsum("streamed_experts", "decode", "prefetch_read_bytes")
    ub = sdsum("streamed_experts", "decode", "prefetch_unused_bytes")
    db = sdsum("streamed_experts", "decode", "demand_read_bytes")
    wall = sdsum("model_timing", "decode", "total_wall_ms")
    gpu = sdsum("model_timing", "decode", "total_gpu_ms")
    cyc = sdsum("metrics", "decode_cycle_ms")
    batches = sdsum("scheduler", "decode_batches")
    # counters that proxy page-cache / source-ready behaviour (SUM over steps: status_delta is per-step)
    srh = sdsum("streamed_experts", "decode", "source_ready_hits")
    crh = sdsum("streamed_experts", "decode", "compute_ready_hits")
    rh = sdsum("streamed_experts", "decode", "resident_hits")
    sd = steps[-1].get("status_delta") or {} if steps else {}
    hit = sd.get("streamed_experts.decode.hit_rate")
    # system-wide file-backed bytes samples (the OS page cache)
    fbs = []
    for row in (r.get("sysm") or []):
        if isinstance(row, dict):
            v = row.get("file_backed_bytes")
            if v is not None:
                fbs.append(v)
    n = max(toks, 1)
    res = dict(
        run=os.path.relpath(path, ROOT), file=os.path.basename(os.path.dirname(path)),
        tgs=tgs, tgs_med=statistics.median(tgs) if tgs else None,
        tok=toks, cycles=batches,
        tau=toks / batches if batches else None,
        mb_tok=rb / n / 1e6, read_tok=reads / n,
        hit_sd=(routed - reads) / routed if routed else 0,
        wall_ms_tok=wall / n, gpu_ms_tok=gpu / n, cyc_ms_tok=cyc / n,
        wall=wall, rb=rb, pb=pb, ub=ub, db=db,
        gpu=gpu, ssrate_gbs=rb / 1e9 / (wall / 1000) if wall else None,
        srh=srh, crh=crh, rh=rh, hit_last=hit,
        srh_tok=srh / toks if srh is not None else None,
        srh_per_read=srh / reads if (srh is not None and reads) else None,
        FB_GB=statistics.median(fbs) / 1e9 if fbs else None,
        FB_max_GB=max(fbs) / 1e9 if fbs else None,
        idle=r.get("fp_idle"), steady=r.get("fp_steady"), peak=r.get("fp_peak"),
        em=r.get("expert_memory"), binary=r.get("bin"),
    )
    return res

GROUPS = {
    "iso8300": f"{EV}/t2/sweep/iso8300_*/result.json",
    "shared9200": f"{EV}/t2/sweep/shared9200_*/result.json",
    "shared8100": f"{EV}/t2/sweep/shared8100_*/result.json",
    "shared7000": f"{EV}/t2/sweep/shared7000_*/result.json",
    "shared6000": f"{EV}/t2/sweep/shared6000_*/result.json",
    "shared4950": f"{EV}/t2/sweep/shared4950_*/result.json",
    "t9BASE": f"{EV}/t9/tenGB/BASE_1/result.json",
    "t9TOK": f"{EV}/t9/tenGB/TOK_1/result.json",
    "t4A": f"{EV}/t4/cache/A_*/result.json",
    "t4B": f"{EV}/t4/cache/B_*/result.json",
    "d23A": f"{W23}/A_*/result.json",
    "d23B": f"{W23}/B_*/result.json",
    "d30A": f"{W30}/A_*/result.json",
    "d30B": f"{W30}/B_*/result.json",
}

if __name__ == "__main__":
    data = {}
    for name, pat in GROUPS.items():
        fs = sorted(glob.glob(pat))
        rs = []
        for f in fs:
            try:
                rs.append(summarize(f))
            except Exception as e:
                print("ERR", f, repr(e))
        data[name] = rs
        print(f"\n=== {name} ({len(rs)} reps) ===")
        for s in rs:
            print(f"  {s['file']:12s} tau={s['tau']:.3f} tgs_med={s['tgs_med']:.3f} "
                  f"MB/tok={s['mb_tok']:.1f} wall/tok={s['wall_ms_tok']:.2f} "
                  f"SSR={s['ssrate_gbs']:.2f}GB/s hit_sd={100*s['hit_sd']:.1f}% "
                  f"SRH={s['srh']} ({s['srh_per_read']:.3f}/read, {s['srh_tok']:.2f}/tok) "
                  f"FB={s['FB_GB']:.2f}GB bin={s['binary']}")
    json.dump(data, open(f"{OUT}/extracted.json", "w"), indent=1)
    print(f"\nwrote {OUT}/extracted.json")
