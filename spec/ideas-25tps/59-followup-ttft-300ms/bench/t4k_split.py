#!/usr/bin/env python3
"""T4k answer-level split matrix. Invoke one rep per gpujob fb59 job."""
import argparse, importlib.util, json, os, sys

SPEC = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/59-followup-ttft-300ms"
T3B = os.path.join(SPEC, "bench", "t3b0_split.py")
OFFSETS = [5, 16, 31, 32, 33, 64, 128, 200, 323, 382]

spec = importlib.util.spec_from_file_location("t3b0_split", T3B)
t3b = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = t3b
spec.loader.exec_module(t3b)

# The server startup helper copies ENGINE_ENV after inheriting this job's env.
# Set both flags there as well so the helper cannot mask the required job flags.
t3b.sc.ENGINE_ENV["SPLASH_SPLIT_INVARIANT"] = "1"
t3b.sc.ENGINE_ENV["SPLASH_TYPEAHEAD"] = "1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", type=int, choices=(1, 2), required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if os.environ.get("SPLASH_SPLIT_INVARIANT") != "1" or os.environ.get("SPLASH_TYPEAHEAD") != "1":
        raise SystemExit("required split/typeahead flags are not set inside the gpujob command")
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    t3b.OUT = out
    t3b.P0 = None
    records = []

    s0 = t3b.run_case(args.rep, "S0", 0, enabled=True)
    prompt_tokens = s0["real"].get("prompt_tokens")
    p0 = s0.get("p0")
    available = max(0, prompt_tokens - p0) if prompt_tokens is not None and p0 is not None else 0
    records.append({"d": 0, "rep": args.rep, "status": "ran", "prompt_tokens": prompt_tokens,
                    "p0": p0, "available_tokens": available, "result": s0,
                    "failure": s0.get("failure")})
    reference_md5 = s0["real"].get("answer_md5")

    for d in OFFSETS:
        item = {"d": d, "rep": args.rep, "prompt_tokens": prompt_tokens,
                "p0": p0, "available_tokens": available}
        if d > available:
            item.update(status="not_run", failure=f"d={d} exceeds prompt_tokens-P0={available}",
                        answer_md5=None, ttft_ms=None, cached_tokens=None)
            records.append(item)
            print(f"rep{args.rep} d={d} not run: prompt_tokens={prompt_tokens} P0={p0} available={available}", flush=True)
            continue
        try:
            result = t3b.run_case(args.rep, f"d{d}", d, enabled=True)
            item.update(status="ran", result=result, failure=result.get("failure"),
                        answer_md5=result["real"].get("answer_md5"),
                        ttft_ms=result["real"].get("ttft_ms"),
                        cached_tokens=result["real"].get("cached_tokens"),
                        actual_prompt_tokens=result["real"].get("prompt_tokens"))
        except Exception as e:
            item.update(status="failed", failure=f"{type(e).__name__}: {e}", answer_md5=None,
                        ttft_ms=None, cached_tokens=None)
        item["equal_to_S0"] = item.get("answer_md5") == reference_md5 if item.get("answer_md5") else False
        records.append(item)
        print(f"rep{args.rep} d={d} md5={item.get('answer_md5')} TTFT={item.get('ttft_ms')} "
              f"cached={item.get('cached_tokens')} prompt={item.get('actual_prompt_tokens')} "
              f"equal={item.get('equal_to_S0')} failure={item.get('failure')}", flush=True)

    with open(os.path.join(out, "raw_results.json"), "w") as f:
        json.dump({"rep": args.rep, "S0_md5": reference_md5, "prompt_tokens": prompt_tokens,
                   "P0": p0, "available_tokens": available, "results": records}, f, indent=2)
    print(f"wrote {os.path.join(out, 'raw_results.json')}", flush=True)

if __name__ == "__main__":
    main()
