#!/usr/bin/env python3
"""Greedy token-identity: arms given as NAME:KEY=VAL,KEY=VAL ('base' = no extra env). Runs the stack config (arm c)
with SPLASH_TOKEN_TRACE, 2 prompts x N tokens, compares every arm to the first.
usage: ident.py <outdir> <ntok> base ARM2:K=V,K=V [...]   (env SABOTAGE=1 corrupts the 2nd arm's token list as a self-test)"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ssd_run  # sets S.ROOT/BINARY
S = ssd_run.S
out, n = sys.argv[1], int(sys.argv[2])
arms = []
for a in sys.argv[3:]:
    name, _, kv = a.partition(":")
    arms.append((name, dict(x.split("=", 1) for x in kv.split(",") if x)))
res = {}
RJ = os.path.join(out, "res.json")
if os.environ.get("REANALYZE") == "1":
    res = json.load(open(RJ))
for name, extra in ([] if os.environ.get("REANALYZE") == "1" else arms):
    d = os.path.join(out, name); os.makedirs(d, exist_ok=True)
    tf = os.path.join(d, "tokens.jsonl")
    if os.path.exists(tf): os.remove(tf)
    def work(_):
        for pn, p in (("prose", S.PROSE), ("long", S.LONG)):
            b = S.status()["metrics"]
            S.request(p, n, sampled=False)
            a = S.status()["metrics"]
            out = a["decode_output_tokens"] - b["decode_output_tokens"]
            acc = a["accepted_draft_tokens"] - b["accepted_draft_tokens"]
            drf = a["drafted_tokens"] - b["drafted_tokens"]
            print(f"TAU {name} {pn} out {out} accepted {acc} drafted {drf} tau {out / (out - acc):.4f} accept {acc / max(drf, 1):.4f}", flush=True)
    S.serve("c", d, dict(extra, SPLASH_TOKEN_TRACE=tf), work)
    res[name] = S.extract_tokens(tf)
    print(name, [len(t) for t in res[name]], flush=True)
if os.environ.get("REANALYZE") != "1": json.dump(res, open(RJ, "w"))
base = arms[0][0]
ok = True
for name, _ in arms[1:]:
    for i, pn in enumerate(("prose", "long")):
        a, b = res[base][i], list(res[name][i])
        if os.environ.get("SABOTAGE") == "1" and b: b[len(b) // 2] ^= 1
        match = a == b and len(a) >= n
        first = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), None)
        print(f"{name} vs {base} {pn}: {'PASS' if match else 'FAIL'} len {len(a)}/{len(b)} first_diff={first}")
        ok &= match
print("OVERALL", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
