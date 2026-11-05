#!/usr/bin/env python3
"""compare.py EVDIR -> EVDIR/summary.md + divergence.json.
Token IDs from SPLASH_TOKEN_TRACE; cycle records from SPLASH_DECODE_TRACE."""
import json, os, sys

PROMPTS = ["prose", "code", "repeat", "long"]
KEYS = ("cycle", "position", "generated_before", "verified", "retained", "accepted", "input", "proposals", "output")


def toks(d):
    reqs = {}
    for ln in open(d + "/tokens.jsonl"):
        j = json.loads(ln)
        if j["type"] == "tokens":
            r = reqs.setdefault(int(j["request"]), [])
            assert j["offset"] == len(r), (d, j["request"], j["offset"], len(r))
            r.extend(j["tokens"])
    return [reqs[k] for k in sorted(reqs)]


def cycles(d):
    out = {}
    for ln in open(d + "/cycles.jsonl"):
        j = json.loads(ln)
        if j.get("type") == "cycle":
            out.setdefault(int(j["request"]), []).append(j)
    return [out[k] for k in sorted(out)]


def first_diff(a, b):
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def cycle_at(cs, idx):
    for c in cs:
        if c["generated_before"] <= idx < c["generated_before"] + len(c["output"]) + 1:
            return {k: c[k] for k in KEYS}
    return None


def main(ev):
    arms = [a for a in ["T", "T2", "auto", "auto2", "fixed2", "fixed3", "all"] if os.path.exists(f"{ev}/{a}/tokens.jsonl")]
    T = {a: toks(f"{ev}/{a}") for a in arms}
    C = {a: cycles(f"{ev}/{a}") for a in arms}
    rows = ["| comparison | " + " | ".join(PROMPTS) + " |", "|---|" + "---|" * len(PROMPTS)]
    det = {}

    def cmp(a, b, label):
        cells = []
        for pi, p in enumerate(PROMPTS):
            x = T[a][pi] if pi < len(T[a]) else []
            y = T[b][pi] if pi < len(T[b]) else []
            d = first_diff(x, y)
            if d is None:
                cells.append(f"identical ({len(x)})")
            else:
                cells.append(f"DIFF @{d} (n={len(x)}/{len(y)})")
                det[f"{b}-vs-{a}/{p}"] = {
                    "index": d, "ref_ctx": x[max(0, d - 5):d + 6], "arm_ctx": y[max(0, d - 5):d + 6],
                    "ref_cycle": cycle_at(C[a][pi], d), "arm_cycle": cycle_at(C[b][pi], d)}
        rows.append(f"| {label} | " + " | ".join(cells) + " |")

    for a in arms:
        if a != "T":
            cmp("T", a, f"{a} vs T")
    if "auto2" in arms and "auto" in arms:
        cmp("auto", "auto2", "auto2 vs auto")
    open(f"{ev}/summary.md", "w").write("\n".join(rows) + "\n")
    json.dump(det, open(f"{ev}/divergence.json", "w"), indent=1)
    print("\n".join(rows))


main(sys.argv[1])
