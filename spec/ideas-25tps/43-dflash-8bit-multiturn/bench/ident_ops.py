#!/usr/bin/env python3
"""spec 43 R2/R3. usage: ident_ops.py <outdir> NAME:K=V;K=V [NAME2:...]
Per arm, ONE server: greedy 2 prompts x 256 tok (token trace), then (second server) op times at 8 vs 280 greedy tokens."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mt, re
S = mt.S
out = os.path.abspath(sys.argv[1])
arms = []
for a in sys.argv[2:]:
    n, _, kv = a.partition(":"); arms.append((n, dict(x.split("=", 1) for x in kv.split(";") if x)))
SAB = os.environ.get("SABOTAGE") == "1"
def ident(name, extra):
    d = os.path.join(out, "ident", name); os.makedirs(d, exist_ok=True)
    tf = d + "/tokens.jsonl"
    def work(before):
        for pn, pt in (("prose", S.PROSE), ("long", S.LONG)):
            S.request(pt, 256, sampled=False)
        a = S.status(); m0, m1 = before["metrics"], a["metrics"]
        return dict(drafted=m1["drafted_tokens"] - m0["drafted_tokens"], accepted=m1["accepted_draft_tokens"] - m0["accepted_draft_tokens"],
                    tok=m1["decode_output_tokens"] - m0["decode_output_tokens"], weights=a.get("weights"), mem=a.get("memory_actual"))
    r = S.serve("c", d, dict(extra, SPLASH_TOKEN_TRACE=tf), work)
    toks = S.extract_tokens(tf)
    r["tau"] = round(r["tok"] / max(1, r["tok"] - r["accepted"]), 3)
    return toks, r
def ops(name, extra):
    tabs = {}
    for n in (8, 280):
        d = os.path.join(out, "ops", name, f"n{n}"); os.makedirs(d, exist_ok=True)
        f = d + "/optimes.txt"
        S.serve("c", d, dict(extra, SPLASH_GPU_OP_TIMES="1", SPLASH_GPU_OP_TIMES_FILE=f),
                lambda b, n=n: S.request("Write a short story about a lighthouse keeper and a storm.", n, sampled=False))
        tabs[n] = S.parse_optimes(f)
    (c0, t0), (c1, t1) = tabs[8], tabs[280]; dc = c1 - c0
    rows = {k: (t1[k][0] - t0.get(k, (0, 0))[0]) / dc for k in t1} if dc > 0 else {}
    return dc, rows
res = {}
for name, extra in ([] if os.environ.get('SKIP_IDENT') else arms):
    toks, r = ident(name, extra); res[name] = dict(toks=toks, r=r)
    print("IDENT", name, json.dumps({k: v for k, v in r.items() if k not in ("weights", "mem")}), "ntok", [len(t) for t in toks], flush=True)
    json.dump(r, open(os.path.join(out, f"ident-{name}.json"), "w"), default=str)
base = arms[0][0]
for name, _ in ([] if os.environ.get('SKIP_IDENT') else arms[1:]):
    for i, pn in enumerate(("prose", "long")):
        a, b = res[base]["toks"][i], res[name]["toks"][i]
        fd = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), None)
        print("IDCHECK", name, pn, "PASS" if a == b and a else "FAIL", len(a), len(b), "first_diff", fd, flush=True)
if os.environ.get("OPS", "1") == "1":
    for name, extra in arms:
        dc, rows = ops(name, extra)
        d_rows = {k: v for k, v in rows.items() if "draft" in k}
        print("OPS", name, "cycles", dc, "total_ms/cycle", round(sum(rows.values()), 2), "draft_ms/cycle", round(sum(d_rows.values()), 3),
              json.dumps({k: round(v, 3) for k, v in sorted(d_rows.items(), key=lambda x: -x[1])}), flush=True)
        json.dump(rows, open(os.path.join(out, f"ops-{name}.json"), "w"))
