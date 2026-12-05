"""R7 tables from data/r7.jsonl and data/cpu_prepare.jsonl. Prefill TTFT = done_ms of a max_tokens=1 request
(first token of any kind arrives with the end of prefill); prefill rate = Splash prefill tokens / prefill wall time."""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "data")
R = [json.loads(l) for l in open(os.path.join(D, "r7.jsonl"))]
print("## Prefill curve (max_tokens=1)")
print("| target | mode | prompt_tokens | cached | new tokens | prefill ms (Splash) | done ms | Splash prefill tok/s |")
print("|---|---|---|---|---|---|---|---|")
for r in R:
    if not r["label"].startswith("prefill"): continue
    sp = r["splash"]; pt = r["prompt_tokens"]; c = r["cached_tokens"]
    rate = round(sp["prefill_tokens"] / (sp["prefill_ms"] / 1000)) if sp["prefill_ms"] else None
    print(f"| {r['target_tokens']} | {r['mode']} | {pt} | {c} | {pt-c} | {sp['prefill_ms']} | {r['done_ms']} | {rate} |")
print("\n## Image first turn and follow-ups (IMG_8663 original, 4070 image tokens)")
print("| step | prompt_tokens | cached | new | image encodes | embedding reuses | prefill ms | ttft_any ms |")
print("|---|---|---|---|---|---|---|---|")
for r in R:
    if "imgchat" in r["label"] or r["label"].startswith("warmup"):
        sp = r["splash"]; u = r.get("usage") or {}
        pt = r.get("prompt_tokens", u.get("prompt_tokens")); c = r.get("cached_tokens", (u.get("prompt_tokens_details") or {}).get("cached_tokens"))
        print(f"| {r['label']} | {pt} | {c} | {(pt or 0)-(c or 0)} | {sp['img_encodes']} | {sp['img_reuses']} | {sp['prefill_ms']} | {r.get('first_any_ms')} |")
print("\n## Image tokens by resolution (Splash prefill of single turn; text-only baseline subtracted)")
base = next(r for r in R if r["label"] == "imgres text-only")
print("| size | file bytes | prompt tokens | image tokens | Splash prefill ms | done ms |")
print("|---|---|---|---|---|---|")
for r in R:
    if r["label"].startswith("imgres") and r["label"] != "imgres text-only":
        it = r["prompt_tokens"] - base["prompt_tokens"]
        print(f"| {r['label_res']} | {r['file_bytes']} | {r['prompt_tokens']} | {it} | {r['splash']['prefill_ms']} | {r['done_ms']} |")
print("\n## CPU image preparation (Splash images.prepare_inkling, min of 3)")
for l in open(os.path.join(D, "cpu_prepare.jsonl")):
    c = json.loads(l); print(f"- {c['file']}: {c['bytes']} bytes -> content {c['content_hw']}, grid {c['grid_h']}x{c['grid_w']}, {c['tokens']} tokens, prepare {c['prepare_ms_min']} ms")
