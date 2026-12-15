#!/usr/bin/env python3
"""T6 analyzer for the dev (wt-rebuild) engine's /status counters.

Per-request deltas between consecutive records of the same server (arm, round). The first record of a server has no
preceding snapshot (warm-up happened before), so it is reported as rate-only.
Usage: analyze_dev.py records.jsonl [...]
"""
import json
import statistics
import sys


def get(d, path, default=0):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


FIELDS = {
    "out": "metrics.decode_output_tokens",
    "drafted": "metrics.drafted_tokens",
    "accepted": "metrics.accepted_draft_tokens",
    "dec_wall": "metrics.decode_wall_ms",
    "gpu": "model_timing.decode.total_gpu_ms",
    "spin": "model_timing.decode.total_host_spin_gpu_ms",
    "routed": "streamed_experts.decode.routed",
    "hits": "streamed_experts.decode.resident_hits",
    "read": "streamed_experts.decode.read_bytes",
    "demand": "streamed_experts.decode.demand_read_bytes",
    "pf": "streamed_experts.decode.prefetch_read_bytes",
    "pf_unused": "streamed_experts.decode.prefetch_unused_bytes",
    "late": "streamed_experts.decode.correct_but_late_predictions",
}


def analyze(paths):
    rows = []
    for p in paths:
        prev = {}
        for line in open(p):
            r = json.loads(line)
            s = r.get("status_snapshot") or {}
            key = (p, r["arm"], r["round"])
            cur = {k: float(get(s, v)) for k, v in FIELDS.items()}
            row = {"arm": r["arm"], "round": r["round"], "prompt": r["prompt_id"], "tok_s": r["decode_tok_s"],
                   "complete": r.get("complete"), "fp": (r.get("footprint") or {}).get("phys_footprint", 0) / 2**30,
                   "fp_peak": (r.get("footprint") or {}).get("phys_footprint_peak", 0) / 2**30}
            if key in prev:
                d = {k: cur[k] - prev[key][k] for k in cur}
                out = max(d["out"], 1)
                cycles = max(d["out"] - d["accepted"], 1)
                row.update(
                    tok_cycle=out / cycles,
                    accept=d["accepted"] / max(d["drafted"], 1),
                    ms_cycle=d["dec_wall"] / cycles,
                    mb_tok=d["read"] / out / 1e6,
                    demand_mb_tok=d["demand"] / out / 1e6,
                    pf_waste=d["pf_unused"] / max(d["pf"], 1),
                    hit=d["hits"] / max(d["routed"], 1),
                    routed_cycle=d["routed"] / cycles,
                    gbps=d["read"] / max(d["dec_wall"], 1) / 1e6,
                )
            prev[key] = cur
            rows.append(row)
    return rows


def main():
    rows = analyze(sys.argv[1:])
    cols = ["arm", "round", "prompt", "tok_s", "tok_cycle", "accept", "ms_cycle", "mb_tok", "demand_mb_tok",
            "pf_waste", "hit", "routed_cycle", "gbps", "fp", "fp_peak"]
    print("\t".join(cols))
    for r in rows:
        print("\t".join(f"{r[c]:.3f}" if isinstance(r.get(c), float) else str(r.get(c, "-")) for c in cols))
    by = {}
    for r in rows:
        by.setdefault(r["arm"], []).append(r["tok_s"])
    for arm, v in by.items():
        print(f"{arm}: n={len(v)} median {statistics.median(v):.2f} min {min(v):.2f} max {max(v):.2f} "
              f"gate30 {'PASS' if all(x >= 30 for x in v) else 'FAIL'}")


if __name__ == "__main__":
    main()
