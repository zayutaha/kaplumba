#!/usr/bin/env python3
"""T4k answer-level split matrix. Invoke one rep per gpujob fb59 job."""
import argparse, glob, hashlib, importlib.util, json, os, re, sys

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


def extract_logits_md5(dump_dir, prompt_tokens=802):
    files = glob.glob(os.path.join(dump_dir, "first-token-logits-lane-0-start-*-rows-*.bin"))
    if not files: return None
    candidates = []
    for f in files:
        m = re.search(r"start-(\d+)-rows-(\d+)\.bin", os.path.basename(f))
        if m:
            start, rows = int(m.group(1)), int(m.group(2))
            if start + rows == prompt_tokens:
                candidates.append((os.path.getmtime(f), f))
    if not candidates:
        files.sort(key=os.path.getmtime)
        with open(files[-1], "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
    candidates.sort(key=lambda x: x[0])
    with open(candidates[-1][1], "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def extract_final_hidden_md5(dump_dir, prompt_tokens=802):
    files = glob.glob(os.path.join(dump_dir, "layer-*-final_hidden-start-*-rows-*.bin"))
    if not files: return None
    candidates = []
    for f in files:
        m = re.search(r"start-(\d+)-rows-(\d+)\.bin", os.path.basename(f))
        if m:
            start, rows = int(m.group(1)), int(m.group(2))
            if start + rows == prompt_tokens:
                candidates.append((os.path.getmtime(f), f))
    if not candidates:
        files.sort(key=os.path.getmtime)
        with open(files[-1], "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
    candidates.sort(key=lambda x: x[0])
    with open(candidates[-1][1], "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def check_stateprobe(server_log_path):
    if not os.path.exists(server_log_path): return None
    lines = [line.strip() for line in open(server_log_path, errors="replace") if "STATEPROBE" in line]
    if not lines: return None
    diffs = 0
    for line in lines:
        m = re.search(r"differing=(\d+)", line)
        if m:
            diffs += int(m.group(1))
    return {"lines": len(lines), "total_differing": diffs, "equal": (diffs == 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", type=int, choices=(1, 2), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--binary", default=None)
    ap.add_argument("--server-root", default=None)
    args = ap.parse_args()
    if os.environ.get("SPLASH_SPLIT_INVARIANT") != "1" or os.environ.get("SPLASH_TYPEAHEAD") != "1":
        raise SystemExit("required split/typeahead flags are not set inside the gpujob command")
    if args.binary:
        t3b.BUILDBIN = os.path.abspath(args.binary)
    if args.server_root:
        t3b.SERVER_ROOT = os.path.abspath(args.server_root)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    t3b.OUT = out
    t3b.P0 = None
    records = []

    s0_dump_dir = os.path.join(out, f"rep{args.rep}_S0", "dumps")
    os.makedirs(s0_dump_dir, exist_ok=True)
    t3b.sc.ENGINE_ENV["SPLASH_PREFILL_DUMP"] = s0_dump_dir

    s0 = t3b.run_case(args.rep, "S0", 0, binary=t3b.BUILDBIN, enabled=True)
    prompt_tokens = s0["real"].get("prompt_tokens")
    p0 = s0.get("p0")
    available = max(0, prompt_tokens - p0) if prompt_tokens is not None and p0 is not None else 0
    reference_md5 = s0["real"].get("answer_md5")
    s0_logits_md5 = extract_logits_md5(s0_dump_dir, prompt_tokens)
    s0_hidden_md5 = extract_final_hidden_md5(s0_dump_dir, prompt_tokens)
    s0_state = check_stateprobe(os.path.join(out, f"rep{args.rep}_S0", "server.log"))

    records.append({"d": 0, "rep": args.rep, "status": "ran", "prompt_tokens": prompt_tokens,
                    "p0": p0, "available_tokens": available, "result": s0,
                    "failure": s0.get("failure"), "answer_md5": reference_md5,
                    "logits_md5": s0_logits_md5, "hidden_md5": s0_hidden_md5, "stateprobe": s0_state})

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
            d_dump_dir = os.path.join(out, f"rep{args.rep}_d{d}", "dumps")
            os.makedirs(d_dump_dir, exist_ok=True)
            t3b.sc.ENGINE_ENV["SPLASH_PREFILL_DUMP"] = d_dump_dir
            result = t3b.run_case(args.rep, f"d{d}", d, binary=t3b.BUILDBIN, enabled=True)
            actual_prompt = result["real"].get("prompt_tokens") or prompt_tokens
            d_logits_md5 = extract_logits_md5(d_dump_dir, actual_prompt)
            d_hidden_md5 = extract_final_hidden_md5(d_dump_dir, actual_prompt)
            d_state = check_stateprobe(os.path.join(out, f"rep{args.rep}_d{d}", "server.log"))
            item.update(status="ran", result=result, failure=result.get("failure"),
                        answer_md5=result["real"].get("answer_md5"),
                        ttft_ms=result["real"].get("ttft_ms"),
                        cached_tokens=result["real"].get("cached_tokens"),
                        actual_prompt_tokens=actual_prompt,
                        logits_md5=d_logits_md5,
                        hidden_md5=d_hidden_md5,
                        stateprobe=d_state)
        except Exception as e:
            item.update(status="failed", failure=f"{type(e).__name__}: {e}", answer_md5=None,
                        ttft_ms=None, cached_tokens=None)
        item["equal_to_S0"] = item.get("answer_md5") == reference_md5 if item.get("answer_md5") else False
        item["logits_equal_to_S0"] = (item.get("logits_md5") == s0_logits_md5) if (item.get("logits_md5") and s0_logits_md5) else False
        item["hidden_equal_to_S0"] = (item.get("hidden_md5") == s0_hidden_md5) if (item.get("hidden_md5") and s0_hidden_md5) else False
        records.append(item)
        print(f"rep{args.rep} d={d} md5={item.get('answer_md5')} TTFT={item.get('ttft_ms')} "
              f"cached={item.get('cached_tokens')} prompt={item.get('actual_prompt_tokens')} "
              f"equal={item.get('equal_to_S0')} logits_equal={item.get('logits_equal_to_S0')} "
              f"hidden_equal={item.get('hidden_equal_to_S0')} failure={item.get('failure')}", flush=True)

    with open(os.path.join(out, "raw_results.json"), "w") as f:
        json.dump({"rep": args.rep, "S0_md5": reference_md5, "S0_logits_md5": s0_logits_md5,
                   "S0_hidden_md5": s0_hidden_md5,
                   "prompt_tokens": prompt_tokens, "P0": p0, "available_tokens": available,
                   "results": records}, f, indent=2)
    print(f"wrote {os.path.join(out, 'raw_results.json')}", flush=True)

if __name__ == "__main__":
    main()
