#!/usr/bin/env python3
"""Extract per-config decode counters from raw result.json files.
Everything here is MEASURED (read from disk) or DERIVED by simple arithmetic
from MEASURED counters. No model is loaded; this is offline analysis only.
"""
import json, os, glob

REPO = "/Users/zayaantaha/coding/kaplumba"
E69 = REPO + "/spec/ideas-25tps/69-ten-gb-no-loss/evidence"
D23 = os.path.expanduser("~/.kaplumba/dev/wt-72-d23/out/abab")
D30 = os.path.expanduser("~/.kaplumba/dev/wt-72-d30/out-d30/ab")

# config -> (label, list-of-result.json paths, flags_on, ssd_rate_note)
CONFIGS = {}
for arm in ["iso8300", "shared9200", "shared8100", "shared7000", "shared6000", "shared4950"]:
    CONFIGS["sweep_"+arm] = ("sweep/"+arm, sorted(glob.glob(f"{E69}/t2/sweep/{arm}_*/result.json")), False)
CONFIGS["t9_BASE"] = ("t9/BASE", [f"{E69}/t9/tenGB/BASE_1/result.json"], True)
CONFIGS["t9_TOK"]  = ("t9/TOK",  [f"{E69}/t9/tenGB/TOK_1/result.json"],  True)
CONFIGS["t4_A"] = ("t4/cacheA", sorted(glob.glob(f"{E69}/t4/cache/A_*/result.json")), False)
CONFIGS["t4_B"] = ("t4/cacheB", sorted(glob.glob(f"{E69}/t4/cache/B_*/result.json")), True)
CONFIGS["d23_A"] = ("D23/A", sorted(glob.glob(f"{D23}/A_*/result.json")), True)
CONFIGS["d23_B"] = ("D23/B", sorted(glob.glob(f"{D23}/B_*/result.json")), True)
CONFIGS["d30_A"] = ("D30/A", sorted(glob.glob(f"{D30}/A_*/result.json")), True)
CONFIGS["d30_B"] = ("D30/B", sorted(glob.glob(f"{D30}/B_*/result.json")), True)


def fmt(x):
    if x != x: return "NA"
    return f"{x:.4f}"


def gv(sd, key, default=0.0):
    return sd.get(key, default)


def process(path):
    d = json.load(open(path))
    tok = bat = 0
    rdb = sdb = pdb = pub = pun = src = 0.0
    wall = gpu = 0.0
    tgs_list = []
    for st in d["steps"]:
        tok += st["usage"]["completion_tokens"]
        sd = st["status_delta"]
        bat += gv(sd, "scheduler.decode_batches")
        rdb += gv(sd, "streamed_experts.decode.read_bytes")
        sdb += gv(sd, "expert_cache_status.read_pipeline.source_read_bytes")
        pdb += gv(sd, "streamed_experts.decode.prefetch_read_bytes")
        pub += gv(sd, "streamed_experts.decode.prefetch_useful_bytes")
        pun += gv(sd, "streamed_experts.decode.prefetch_unused_bytes")
        mt = [k for k in sd if k.startswith("model_timing.decode.total_wall_ms")]
        wall += gv(sd, "model_timing.decode.total_wall_ms")
        gpu += gv(sd, "model_timing.decode.total_gpu_ms")
        if "tgs" in st:
            tgs_list.append(st["tgs"])
    tau = tok / bat if bat else float("nan")
    mb_tok = rdb / tok / 1e6 if tok else float("nan")
    wall_tok = wall / tok if tok else float("nan")
    wall_cyc = wall / bat if bat else float("nan")
    gpu_cyc = gpu / bat if bat else float("nan")
    B = rdb / bat / 1e6 if bat else float("nan")   # MB read / cycle
    rate = rdb / wall / 1e6 if wall else float("nan")  # MB/ms = GB/s effective
    import statistics
    tgs_med = statistics.median(tgs_list) if tgs_list else float("nan")
    return dict(tok=tok, bat=bat, tau=tau, mb_tok=mb_tok, wall_tok=wall_tok,
                wall_cyc=wall_cyc, gpu_cyc=gpu_cyc, B=B, rate=rate,
                tgs_med=tgs_med, rdb=rdb, sdb=sdb, pun=pun,
                src_rate=(sdb/wall/1e6 if wall else float("nan")),
                unused_frac=(pun/rdb if rdb else float("nan")))


if __name__ == "__main__":
    hdr = ("config", "reps", "tok", "batches", "tau", "MB/tok", "MB/cyc(B)",
           "wall/tok ms", "wall/cyc ms", "gpu/cyc ms", "eff GB/s", "src GB/s",
           "unused%", "tgs_med")
    print("\t".join(hdr))
    allrows = {}
    for cfg, (lbl, paths, fon) in CONFIGS.items():
        rows = [process(p) for p in paths]
        allrows[cfg] = rows
        # print per-rep then mean
        for i, r in enumerate(rows):
            print("\t".join([f"{cfg}#{i}"] + [fmt(r[k]) for k in
                  ("tok","bat","tau","mb_tok","B","wall_tok","wall_cyc",
                   "gpu_cyc","rate","src_rate","unused_frac","tgs_med")]))
        # mean across reps
        mean = {k: sum(r[k] for r in rows)/len(rows) for k in rows[0]}
        print("\t".join([f"{cfg} MEAN"] + [fmt(mean[k]) for k in
              ("tok","bat","tau","mb_tok","B","wall_tok","wall_cyc",
               "gpu_cyc","rate","src_rate","unused_frac","tgs_med")]))
    json.dump(allrows, open(os.path.join(os.path.dirname(__file__), "extracted.json"), "w"), indent=1)
