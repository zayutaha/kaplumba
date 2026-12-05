"""Recompute R1 samples as time-to-first-token of ANY kind (reasoning or content), per the 2026-12-05 clarification.
Reads data/samples.jsonl. Prints one row per sample and medians per scenario."""
import json, os, statistics, sys
HERE = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in open(os.path.join(HERE, "data", "samples.jsonl"))]
def any_ms(r):
    c = [x for x in (r.get("first_reasoning_ms"), r.get("first_visible_ms")) if x is not None]
    return min(c) if c else None
print("scenario | step | label | ttft_any_ms | prompt_tokens | cached | new_prefill_tokens | prefill_wall_ms | splash_prefill_tok_s | gateway_port")
groups = {}
for r in rows:
    u = r.get("usage") or {}
    pt = u.get("prompt_tokens"); cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    new = (pt - cached) if pt is not None and cached is not None else None
    sd = r.get("splash_delta") or {}
    pw = sd.get("splash_prefill_wall_milliseconds_total"); pin = sd.get("splash_prefill_input_tokens_total")
    rate = round(pin / (pw / 1000), 1) if pw and pin else None
    t = any_ms(r)
    print(f"{r['batch']} | {r['step']} | {r['label'][:44]} | {t} | {pt} | {cached} | {new} | {pw} | {rate} | {r.get('addr')}")
    if r["batch"] != "gateway_overhead":
        groups.setdefault(r["label"], []).append(t)
print("\nmedian and spread (min..max) of ttft_any_ms per label, n = samples")
for k, v in groups.items():
    v = [x for x in v if x is not None]
    if v: print(f"{k[:60]}: median {statistics.median(v)} ms, range {min(v)}..{max(v)}, n={len(v)}")
