#!/usr/bin/env python3
"""A/B of SPLASH_EXPERT_TOKEN_TABLE in ~/.kaplumba/dev/wt-token-table (adapted from middle_down_ab.py).

Usage: tt_ab.py ident|tps|quick [outdir]
Arms: off: SPLASH_EXPERT_TOKEN_TABLE=0   on: SPLASH_EXPERT_TOKEN_TABLE=$TT_LAYERS (default 3) plus $TT_ON_ENV (json)
Env: TT_BINARY (default wt-token-table/build/splash), TT_REPS (ABAB pairs, default 3), TT_N (quick tokens).
Model: ~/.kaplumba/models/splash-iq3-abliterated/IQ3_S (selection dir below). Sampled = temp .7 top_p .8 top_k 20 presence 1.5 seed 42.
"""
import os, sys, time, signal, subprocess, urllib.request, json, statistics, hashlib, re

PYTHON = "/Users/zayaantaha/.kaplumba/splash-runtime/.venv/bin/python"
ROOT = "/Users/zayaantaha/.kaplumba/dev/wt-token-table"
BINARY = os.environ.get("TT_BINARY", ROOT + "/build/splash")
MODEL_DIR = "/Users/zayaantaha/.kaplumba/dev/wt-middle-down/install/models/.resolved/c10afed1834cafa6b13b64c36a7278e82a816538888852994d8606edc1c6011b"
MODEL_ID = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S"
PORT = 18907
LOCK = "/private/tmp/claude-501/kaplumba-disk.lock"
LIVE_EVICT = "/Users/zayaantaha/coding/kaplumba/spec/splash-ssd-read-ceiling/bench/live_ab/evict"
SHARDS = [
    "/Users/zayaantaha/.kaplumba/models/splash-iq3-abliterated/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf",
    "/Users/zayaantaha/.kaplumba/models/splash-iq3-abliterated/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00002-of-00002.gguf"
]

PROSE = (
    "Write a comprehensive field guide for a systems engineer designing a reliable, "
    "high-performance single-user AI inference server. Cover model loading, memory "
    "budgeting, file-backed expert weights, speculative decoding, exact token "
    "verification, SSD read scheduling, concurrency, observability, failure recovery, "
    "and performance testing. Use 12 numbered sections. For every section, explain the "
    "key design choices, give a concrete example, and list at least three failure modes "
    "with mitigations. Write at least 1,500 words, continue through every section, and "
    "do not end with a short summary."
)

LONG = (
    "Here is a ledger of shipments.\n"
    + "".join(
        f"Record {i}: vessel Kestrel-{(i*7)%97} carried {(i*131)%900+100} crates of {['salt','copper','barley','timber','wool','glass'][i%6]} "
        f"from port {chr(65+i%26)}{i%13} to port {chr(65+(i*5)%26)}{(i*3)%11}.\n"
        for i in range(1, 66)
    )
    + "\nQuestion: which three records carried the most crates, and what is the total number of crates of copper? Explain step by step."
)

BASE_ENV = {
    "SPLASH_FORCE_LOAD": "1",
    "SPLASH_EXPERT_EXECUTION": "overlap",
    "SPLASH_WEIGHT_NOCACHE": "1",
    "SPLASH_MOE_TILE": "staged",
    "SPLASH_EXPERT_STAGING_LANES": "1",
    "SPLASH_EXPERT_ISOLATE_BLOCKS": "1",
    "SPLASH_EXPERT_READ_AHEAD": "baseline",
    "SPLASH_EXPERT_EARLY_AHEAD": "1",
    "SPLASH_EXPERT_PREFETCH_LIMIT": "10",
    "SPLASH_SSD_READERS": "8",
    "SPLASH_AHEAD_READERS": "4",
    "SPLASH_EXPERT_DEFER_AHEAD_WAIT": "1",
    "SPLASH_EXPERT_CACHE_POLICY": "lrfu",
    "SPLASH_DRAFT_MATCH_SAMPLER": "1",
    "SPLASH_VERIFY_ADAPTIVE_SAMPLED": "1",
    "SPLASH_EXPERT_SERVICE_TIMING": "1",
}


def ensure_no_engine():
    """Another agent's engine may be running: wait (engine lock = one model process at a time)."""
    deadline = time.time() + 4 * 3600
    while time.time() < deadline:
        pids = subprocess.run(["pgrep", "-x", "splash"], capture_output=True, text=True).stdout.split()
        if not pids:
            return
        time.sleep(5)
    raise RuntimeError("ABORT: splash still running after 4h")


def evict_shards():
    res = subprocess.run([LIVE_EVICT] + SHARDS, capture_output=True, text=True)
    print("evict:", res.stdout.strip())


def wait_ready(timeout=14400):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/status")
            with urllib.request.urlopen(req, timeout=5) as r:
                s = json.loads(r.read())
                if s.get("ready") is True or s.get("status") == "ready":
                    return s
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("Server did not become ready")


def status():
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/status")
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def serve(arm, work_dir, env_extra, work_fn):
    ensure_no_engine()
    evict_shards()
    os.makedirs(work_dir, exist_ok=True)

    env = dict(os.environ)
    env.update(BASE_ENV)
    env.update(env_extra)
    env["PYTHONPATH"] = ROOT
    env["SPLASH_EXPERT_TOKEN_TABLE"] = os.environ.get("TT_LAYERS", "3") if arm.startswith("on") else "0"
    if arm.startswith("on"): env.update(json.loads(os.environ.get("TT_ON_ENV", "{}")))

    args = [
        "/usr/bin/lockf", "-k", LOCK,
        PYTHON, "-m", "server.server", MODEL_DIR,
        "--model", MODEL_ID,
        "--port", str(PORT),
        "--binary", BINARY,
        "--expert-memory", "9200M",
        "--ple-memory", "25165824",
        "--max-context", "8192",
        "--kv-format", "int8",
        "--state-format", "fp32",
        "--verify-rows", "auto"
    ]

    print(f"[{time.strftime('%X')}] Starting server for arm={arm} (TOKEN_TABLE={env['SPLASH_EXPERT_TOKEN_TABLE']})...")
    with open(f"{work_dir}/server.log", "w") as srv_log:
        srv = subprocess.Popen(
            args,
            cwd=ROOT,
            env=env,
            stdout=srv_log,
            stderr=subprocess.STDOUT,
            start_new_session=True
        )

    try:
        before = wait_ready()
        print(f"[{time.strftime('%X')}] Server ready, executing workload...")
        return work_fn(before)
    finally:
        print(f"[{time.strftime('%X')}] Stopping server (pid {srv.pid})...")
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(srv.pid, sig)
                srv.wait(timeout=30)
                break
            except (PermissionError, ProcessLookupError):
                break
            except Exception:
                continue
        time.sleep(2)
        res = subprocess.run(["pgrep", "-x", "splash"], capture_output=True, text=True)
        if res.stdout.strip():
            for pid in res.stdout.strip().split():
                try: os.kill(int(pid), signal.SIGKILL)
                except Exception: pass
            time.sleep(1)
        print(f"[{time.strftime('%X')}] Server stopped cleanly.")


def request(prompt, n, sampled=True, seed=42):
    body = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": n,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if sampled:
        body.update({
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
        })
    else:
        body.update({
            "temperature": 0.0,
            "top_p": 1.0,
        })
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=3600) as r:
        payload = r.read()
    return time.monotonic() - t0, payload


def extract_content(payload_bytes):
    text = ""
    for line in payload_bytes.decode("utf-8", "replace").splitlines():
        if line.startswith("data:") and line.strip() != "data: [DONE]":
            try:
                j = json.loads(line[5:])
                for c in j.get("choices", []):
                    delta = c.get("delta", {})
                    if "content" in delta and delta["content"]:
                        text += delta["content"]
            except Exception:
                pass
    return text


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def extract_tokens(tokens_jsonl_path):
    reqs = {}
    if not os.path.exists(tokens_jsonl_path):
        return []
    for ln in open(tokens_jsonl_path):
        j = json.loads(ln)
        if j.get("type") == "tokens":
            reqs.setdefault(int(j["request"]), []).extend(j["tokens"])
    return [reqs[k] for k in sorted(reqs)]


def run_ident(base_dir):
    out_dir = os.path.join(base_dir, "ident")
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    CODE = ("Write a complete Python module implementing a thread-safe LRU cache with per-entry TTL, type hints, docstrings, "
            "and a pytest test suite covering eviction order, expiry, and concurrent access. Show the full code, then explain "
            "the design briefly.")
    REPEAT = 'Output the word "the" repeated 400 times, separated by single spaces. Output only the repeated word, nothing else.'
    allp = {"prose": (PROSE, 512), "long": (LONG, 512), "code": (CODE, 512), "repeat": (REPEAT, 512)}
    names = os.environ.get("TT_PROMPTS", "prose,long").split(",")
    prompts = [(n, allp[n][0], allp[n][1]) for n in names]
    arms = os.environ.get("TT_ARMS", "off,on").split(",")   # TT_ARMS=off,off2 is the baseline-vs-baseline control

    for arm in arms:
        arm_dir = os.path.join(out_dir, arm)
        trace_file = os.path.join(arm_dir, "tokens.jsonl")

        def work(_):
            texts = {}
            for name, prompt_text, n in prompts:
                print(f"[{time.strftime('%X')}] Running greedy prompt '{name}' (max {n} tok) for arm={arm}...")
                elapsed, payload = request(prompt_text, n, sampled=False)
                content = extract_content(payload)
                with open(os.path.join(arm_dir, f"{name}.sse"), "wb") as f:
                    f.write(payload)
                texts[name] = content
                print(f"  done {name} in {elapsed:.2f}s, chars={len(content)}, hash={sha256_text(content)}")
            return texts

        texts = serve(arm, arm_dir, {"SPLASH_TOKEN_TRACE": trace_file}, work)
        tok_lists = extract_tokens(trace_file)
        results[arm] = {"texts": texts, "tokens": tok_lists}

    print("\n=== GREEDY IDENTITY CHECK RESULTS ===")
    all_pass = True
    summary = []
    for i, (name, _, n) in enumerate(prompts):
        tok_off = results[arms[0]]["tokens"][i] if i < len(results[arms[0]]["tokens"]) else []
        tok_on = results[arms[1]]["tokens"][i] if i < len(results[arms[1]]["tokens"]) else []
        text_off = results[arms[0]]["texts"][name]
        text_on = results[arms[1]]["texts"][name]

        tok_match = (tok_off == tok_on) and len(tok_off) > 0
        text_match = (text_off == text_on) and len(text_off) > 0

        first_diff_tok = None
        if not tok_match:
            for idx in range(min(len(tok_off), len(tok_on))):
                if tok_off[idx] != tok_on[idx]:
                    first_diff_tok = idx
                    break

        status_str = "PASS" if (tok_match and text_match) else "FAIL"
        if not (tok_match and text_match):
            all_pass = False

        res_line = (
            f"Prompt '{name}': {status_str} | tokens match={tok_match} "
            f"({len(tok_off)} vs {len(tok_on)}, first_diff={first_diff_tok}) | "
            f"text match={text_match} (hash off={sha256_text(text_off)} on={sha256_text(text_on)})"
        )
        print(res_line)
        summary.append(res_line)

    overall = "PASS" if all_pass else "FAIL"
    print(f"\nGreedy Identity Check Overall: {overall}\n")
    return {"overall": overall, "summary": summary, "results": results}


def run_tps(base_dir, n_pairs=3):
    out_dir = os.path.join(base_dir, "tps")
    os.makedirs(out_dir, exist_ok=True)
    sequence = []
    for pair in range(n_pairs):
        sequence.append(("off", pair))
        sequence.append(("on", pair))

    records = {"off": [], "on": []}

    print(f"\n=== INTERLEAVED SAMPLED TG/S (ABAB x{n_pairs}) ===")
    for arm, rep in sequence:
        run_name = f"{arm}_{rep+1}"
        run_dir = os.path.join(out_dir, run_name)
        s0 = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
        used0 = float(re.search(r"used = ([0-9.]+)M", s0).group(1)) if "used =" in s0 else 0.0

        def work(before):
            t0 = time.time()
            elapsed, payload = request(PROSE, 1024, sampled=True, seed=42)
            t1 = time.time()
            time.sleep(8)
            after = status()

            json.dump(before, open(os.path.join(run_dir, "status-before.json"), "w"), indent=2)
            json.dump(after, open(os.path.join(run_dir, "status-after.json"), "w"), indent=2)
            with open(os.path.join(run_dir, "out.sse"), "wb") as f:
                f.write(payload)

            text = extract_content(payload)
            h = sha256_text(text)

            mb = before["metrics"]
            ma = after["metrics"]
            k = lambda key: ma.get(key, 0) - mb.get(key, 0)
            tok = k("decode_output_tokens")
            wall = k("decode_wall_ms")
            tgs = round(tok / wall * 1000, 2) if wall > 0 else 0.0

            d = after["streamed_experts"]["decode"]
            f = before["streamed_experts"]["decode"]
            routed = d["routed"] - f["routed"]
            read = d["read"] - f["read"]
            read_bytes = d["read_bytes"] - f["read_bytes"]
            hit = round(1 - read / max(1, routed), 3)
            mb_tok = round(read_bytes / max(tok, 1) / 1e6, 1)

            s1 = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
            used1 = float(re.search(r"used = ([0-9.]+)M", s1).group(1)) if "used =" in s1 else 0.0
            swap_delta = round(used1 - used0, 1)

            fp = subprocess.run("footprint $(pgrep -x splash | head -1) 2>/dev/null | grep -i -m1 -E 'phys_footprint|Footprint:'",
                                shell=True, capture_output=True, text=True).stdout.strip()
            tt = after.get("streamed_experts", {}).get("token_table")
            rec = {
                "footprint": fp,
                "token_table": tt,
                "arm": arm,
                "rep": rep + 1,
                "tgs": tgs,
                "tok": tok,
                "wall_ms": wall,
                "hit": hit,
                "mb_tok": mb_tok,
                "drafted": k("drafted_tokens"),
                "accepted": k("accepted_draft_tokens"),
                "hash": h,
                "swap_delta_mb": swap_delta,
                "elapsed": round(elapsed, 2)
            }
            return rec

        rec = serve(arm, run_dir, {}, work)
        records[arm].append(rec)
        print(f"Run {run_name}: {rec['tgs']} tok/s | tok={rec['tok']} | hit={rec['hit']} | MB/tok={rec['mb_tok']} | drafted={rec['drafted']} accepted={rec['accepted']} | swapΔ={rec['swap_delta_mb']}MB | hash={rec['hash']}")

    print("\n=== SAMPLED TG/S SUMMARY ===")
    summary = {}
    for arm in ("off", "on"):
        speeds = [r["tgs"] for r in records[arm]]
        med = statistics.median(speeds)
        sp_min = min(speeds)
        sp_max = max(speeds)
        spread = round(sp_max - sp_min, 2)
        summary[arm] = {
            "speeds": speeds,
            "median": round(med, 2),
            "min": round(sp_min, 2),
            "max": round(sp_max, 2),
            "spread": spread,
            "hashes": [r["hash"] for r in records[arm]],
            "hits": [r["hit"] for r in records[arm]],
            "mb_toks": [r["mb_tok"] for r in records[arm]],
        }
        print(f"Arm {arm}: median={summary[arm]['median']} tok/s (min={summary[arm]['min']}, max={summary[arm]['max']}, spread={spread}) | runs={speeds}")

    ratio = round(summary["on"]["median"] / summary["off"]["median"], 4)
    delta_pct = round((ratio - 1.0) * 100, 2)
    print(f"Ratio on/off median: {ratio} ({'+' if delta_pct >= 0 else ''}{delta_pct}%)")
    return {"summary": summary, "records": records, "ratio": ratio, "delta_pct": delta_pct}


def run_quick(base_dir):
    """One `on` server, N sampled tokens of PROSE: prints the token-table counters (precision / recall online)."""
    d = os.path.join(base_dir, "quick")
    n = int(os.environ.get("TT_N", "256"))
    def work(before):
        elapsed, payload = request(PROSE, n, sampled=True)
        time.sleep(8)
        after = status()
        json.dump(after, open(os.path.join(d, "status-after.json"), "w"), indent=2)
        tt = after.get("streamed_experts", {}).get("token_table")
        mb, ma = before["metrics"], after["metrics"]
        tok = ma.get("decode_output_tokens", 0) - mb.get("decode_output_tokens", 0)
        wall = ma.get("decode_wall_ms", 0) - mb.get("decode_wall_ms", 0)
        print("tok/s", round(tok / wall * 1000, 2) if wall else None, "tok", tok)
        print(json.dumps(tt, indent=1))
        return tt
    return serve("on", d, {}, work)


def parse_optimes(path):
    cycles = 0
    ops = {}
    if not os.path.exists(path):
        return cycles, ops
    for ln in open(path):
        if ln.startswith("SPLASH_GPU_OP_TIMES"):
            m = re.search(r"cycles=(\d+)", ln)
            if m: cycles = int(m.group(1))
        elif ln.startswith("op "):
            parts = ln.split()
            # op name total_ms ms_per_cycle dispatches_per_cycle
            if len(parts) >= 5:
                ops[parts[1]] = (float(parts[2]), float(parts[4]))
    return cycles, ops


def run_ops(base_dir):
    out_dir = os.path.join(base_dir, "ops")
    os.makedirs(out_dir, exist_ok=True)
    summary = {}

    print("\n=== PER-CYCLE GPU OP TIMES (moe_* ms) ===")
    prompt = "Write a short story about a lighthouse keeper and a storm."

    for arm in ("off", "on"):
        arm_dir = os.path.join(out_dir, arm)
        tables = {}
        for n in (8, 280):
            step_dir = os.path.join(arm_dir, f"n{n}")
            optimes_file = os.path.join(step_dir, "optimes.txt")

            def work(_):
                print(f"[{time.strftime('%X')}] Running {n} greedy tokens with SPLASH_GPU_OP_TIMES for arm={arm}...")
                request(prompt, n, sampled=False)

            serve(arm, step_dir, {
                "SPLASH_GPU_OP_TIMES": "1",
                "SPLASH_GPU_OP_TIMES_FILE": optimes_file,
                "SPLASH_DECODE_MODE": "target-only-greedy"
            }, work)
            tables[n] = parse_optimes(optimes_file)

        (c0, t0), (c1, t1) = tables[8], tables[280]
        dc = c1 - c0
        print(f"Arm {arm}: decode cycles = {dc} (run 280 ({c1}) minus run 8 ({c0}))")

        rows = {}
        for k in t1:
            total_ms1 = t1[k][0]
            total_ms0 = t0.get(k, (0.0, 0))[0]
            rows[k] = (total_ms1 - total_ms0) / dc if dc > 0 else 0.0

        moe_ops = {k: v for k, v in rows.items() if k.startswith("moe_")}
        total_moe = sum(moe_ops.values())
        total_attributed = sum(rows.values())

        summary[arm] = {
            "dc": dc,
            "rows": rows,
            "moe_ops": moe_ops,
            "total_moe": round(total_moe, 3),
            "total_attributed": round(total_attributed, 3)
        }
        print(f"Arm {arm}: total attributed = {total_attributed:.2f} ms/cycle, moe_* = {total_moe:.2f} ms/cycle")

    all_moe_keys = sorted(set(summary["off"]["moe_ops"].keys()) | set(summary["on"]["moe_ops"].keys()))
    print("\nTop moe_* ops per decode cycle (ms):")
    print(f"{'Op name':<35} {'off (ms)':<10} {'on (ms)':<10} {'delta (ms)':<10}")
    print("-" * 65)
    per_op_table = []
    for k in sorted(all_moe_keys, key=lambda x: -max(summary["off"]["moe_ops"].get(x, 0), summary["on"]["moe_ops"].get(x, 0))):
        v_off = summary["off"]["moe_ops"].get(k, 0.0)
        v_on = summary["on"]["moe_ops"].get(k, 0.0)
        delta = v_on - v_off
        per_op_table.append((k, v_off, v_on, delta))
        print(f"{k:<35} {v_off:<10.3f} {v_on:<10.3f} {delta:<+10.3f}")

    moe_off = summary["off"]["total_moe"]
    moe_on = summary["on"]["total_moe"]
    moe_delta = round(moe_on - moe_off, 3)
    moe_delta_pct = round((moe_on / moe_off - 1) * 100, 2) if moe_off > 0 else 0.0
    print(f"\nTotal moe_* GPU ms: off={moe_off:.3f} ms, on={moe_on:.3f} ms (delta={moe_delta:+.3f} ms, {moe_delta_pct:+.2f}%)")

    return {
        "summary": summary,
        "moe_off": moe_off,
        "moe_on": moe_on,
        "moe_delta": moe_delta,
        "moe_delta_pct": moe_delta_pct,
        "per_op_table": per_op_table
    }


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    base_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/.kaplumba/scratch/tt/out")
    os.makedirs(base_dir, exist_ok=True)

    final_res = {}
    if mode in ("ident", "all"):
        final_res["ident"] = run_ident(base_dir)
    if mode in ("tps", "all"):
        final_res["tps"] = run_tps(base_dir, int(os.environ.get("TT_REPS", "3")))
    if mode == "quick":
        final_res["quick"] = run_quick(base_dir)
    if mode in ("ops", "all"):
        final_res["ops"] = run_ops(base_dir)

    with open(os.path.join(base_dir, "summary-%s.json" % mode), "w") as f:
        json.dump(final_res, f, indent=2, default=str)
    print("\nBenchmark complete. Summary written to", os.path.join(base_dir, "summary-%s.json" % mode))
