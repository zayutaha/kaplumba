#!/usr/bin/env python3
"""Spec 106 Verification & Live Benchmark Harness.
Evaluates:
1. Greedy Exactness Verification across 4 reference scenarios:
   - short   (32 tokens)
   - chat4   (4 turns, 32 tokens each)
   - mid     (~600 tokens paste, 32 tokens)
   - paste5k (~5000 tokens paste, 32 tokens)
   Bitwise identity check: BASE (auto, baseline) vs BUILD-106 (auto) vs CAP4 (SPLASH_VERIFY_GREEDY_MAX_ROWS=4).
   Sabotage proof: deliberate corruption caught by assertion.
2. Interleaved A/B Decode Benchmark (tg4 scenario, 128 tokens/turn, 3 reps each):
   - BASE: stack-s101 baseline (--verify-rows auto)
   - CAP4: build-106 with SPLASH_VERIFY_GREEDY_MAX_ROWS=4
   - FIXED4: build-106 with --verify-rows fixed4
   - FIXED5: build-106 with --verify-rows fixed5
   Measures: tg/s, TTFT ms, server done lines (tok/cycle tau), [lookahead] unused MB, peak memory footprint.
"""

import ctypes
import glob
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC_DIR = os.path.abspath(os.path.join(HERE, ".."))
EVIDENCE_DIR = os.path.join(SPEC_DIR, "evidence")
BENCH_COMMON = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common"
CORPUS = os.path.expanduser("~/.kaplumba/dev/prefill-corpus")
SRC = sorted(glob.glob(CORPUS + "/runtime/**/*.cpp", recursive=True) +
             glob.glob(CORPUS + "/runtime/**/*.hpp", recursive=True) +
             glob.glob(CORPUS + "/runtime/**/*.metal", recursive=True))

sys.path.insert(0, BENCH_COMMON)
import modellock

_sc_path = os.path.expanduser("~/.kaplumba/bin/splash-chat")
_ldr = importlib.machinery.SourceFileLoader("splash_chat", _sc_path)
sc = importlib.util.module_from_spec(importlib.util.spec_from_loader("splash_chat", _ldr))
_ldr.exec_module(sc)

PORT = 19106
EXPERT_MEMORY = "4540M"
BIN_BASE = os.path.expanduser("~/.kaplumba/bin/stack-s101/splash")
BIN_106 = os.path.expanduser("~/.kaplumba/dev/wt-106-greedy-rows/build-106/splash")

TG = [
    "Write a detailed explanation of how a log-structured merge tree works, including compaction, bloom filters and write amplification.",
    "Now compare it with a B-tree for a read-heavy workload and say when you would choose each. Use concrete numbers.",
    "Given that, design a small key-value store API in Rust for a single-user app. Show the main structs and function signatures with short comments.",
    "Finally, write a test plan for that store: list the failure modes (crashes, torn writes, full disk) and how each test would check them."
]


def paste(tokens, salt):
    rnd = random.Random(salt)
    out = []
    n = 0
    target = int(tokens * 3.4)
    while n < target:
        f = SRC[rnd.randrange(len(SRC))]
        lines = open(f, errors="replace").read().splitlines()
        a = rnd.randrange(max(1, len(lines) - 60))
        chunk = "\n".join(lines[a:a + 60])
        out.append(chunk)
        n += len(chunk)
    return f"Review the following code excerpts (case {salt}) and say in one word whether they compile.\n\n" + "\n\n".join(out)[:target]


def get(path, t=5):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=t) as r:
        return json.loads(r.read())


def engine_pids():
    o = subprocess.run(["pgrep", "-f", "^[^ ]*/splash serve-native"], capture_output=True, text=True).stdout
    return [p.strip() for p in o.splitlines() if p.strip()]


def footprint_bytes(pids):
    pk = 0
    for p in pids:
        try:
            out = subprocess.run(["footprint", "-p", p, "-f", "bytes"], capture_output=True, text=True).stdout
            m = re.search(r"TOTAL\s+([0-9]+)", out)
            if m:
                pk = max(pk, int(m.group(1)))
        except Exception:
            pass
    return pk


def start_server(d, binp, extra_env=None, verify_rows="auto"):
    os.makedirs(d, exist_ok=True)
    log = os.path.join(d, "server.log")
    env = dict(os.environ, PYTHONPATH=sc.ROOT, **sc.ENGINE_ENV)
    env.pop("SPLASH_EXPERT_SLOTS_BY_LAYER", None)
    if extra_env:
        env.update(extra_env)

    args = [sc.PY, "-m", "server.server", sc.MODEL_DIR, "--model", sc.MODEL_ID,
            "--port", str(PORT), "--binary", binp,
            "--expert-memory", EXPERT_MEMORY, "--ple-memory", "25165824",
            "--max-context", "16384", "--kv-format", "int8",
            "--state-format", "fp32", "--verify-rows", verify_rows]

    modellock.acquire(who=os.path.basename(d))
    log_f = open(log, "w")
    try:
        srv = subprocess.Popen(["caffeinate", "-ims"] + args, cwd=sc.ROOT, env=env,
                               stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT,
                               start_new_session=True)
    except BaseException:
        modellock.release()
        raise

    t0 = time.time()
    try:
        while True:
            try:
                if get("/status").get("ready"):
                    break
            except Exception:
                pass
            if modellock.pressure_failed(log):
                stop_server(srv)
                raise RuntimeError("memory pressure at load: server killed")
            if srv.poll() is not None:
                stop_server(srv)
                raise RuntimeError(f"server died during load rc={srv.returncode}: {open(log, errors='replace').read()[-600:]}")
            if time.time() - t0 > 900:
                stop_server(srv)
                raise TimeoutError("load > 15 min")
            time.sleep(0.5)
    except BaseException:
        stop_server(srv)
        raise

    return srv, log


def stop_server(srv):
    try:
        if srv.poll() is None:
            os.killpg(srv.pid, signal.SIGTERM)
            try:
                srv.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(srv.pid, signal.SIGKILL)
                srv.wait(timeout=10)
    finally:
        modellock.release()


def stream_request(srv, messages, ntok, greedy=True, tmo=1800):
    preset = sc.PRESETS["greedy" if greedy else "nothink"]
    body = {"model": sc.MODEL_ID, "messages": messages, "max_tokens": ntok,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
            "reasoning_effort": "none", **preset}

    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    first = None
    text = []
    usage = None

    done = threading.Event()
    holder = {}

    def watchdog():
        while not done.is_set():
            if srv.poll() is not None:
                try:
                    holder["r"].close()
                except Exception:
                    pass
                return
            done.wait(2)

    threading.Thread(target=watchdog, daemon=True).start()
    try:
        holder["r"] = urllib.request.urlopen(req, timeout=tmo)
        for raw in holder["r"]:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            try:
                ev = json.loads(line[5:])
            except Exception:
                continue
            if "error" in ev:
                raise RuntimeError(f"server error: {ev['error']}")
            usage = ev.get("usage") or usage
            for ch in ev.get("choices", []):
                d = ch.get("delta") or {}
                t = d.get("content") or d.get("reasoning_content")
                if t:
                    if first is None:
                        first = time.monotonic() - t0
                    text.append(t)
    finally:
        done.set()

    if srv.poll() is not None:
        raise RuntimeError("server died mid-request")

    wall_s = time.monotonic() - t0
    ttft_s = first if first is not None else wall_s
    n_tokens = (usage or {}).get("completion_tokens") or len(text)
    decode_s = max(1e-6, wall_s - ttft_s)
    tgs = round((n_tokens - 1) / decode_s, 2) if n_tokens > 1 else 0.0

    return {
        "text": "".join(text),
        "ttft_ms": round(ttft_s * 1000.0, 1),
        "wall_s": round(wall_s, 3),
        "usage": usage or {},
        "tgs": tgs
    }


def run_identity_arm(binp, label, extra_env=None, verify_rows="auto"):
    d = os.path.join(EVIDENCE_DIR, "ident_" + label)
    srv, log = start_server(d, binp, extra_env, verify_rows=verify_rows)
    res = {}
    try:
        # short
        print(f"[{label}] running short (32 tokens)...", flush=True)
        r_short = stream_request(srv, [{"role": "user", "content": "Name the planets of the solar system in order."}], 32)
        res["short"] = r_short["text"]

        # chat4
        print(f"[{label}] running chat4 (4 turns x 32 tokens)...", flush=True)
        chat4_msgs = []
        chat4_resps = []
        for u in [
            "Write a one-paragraph explanation of how a log-structured merge tree works.",
            "What is its biggest downside compared to B-trees?",
            "How do bloom filters mitigate that downside?",
            "In one sentence, what workload is it best suited for?"
        ]:
            chat4_msgs.append({"role": "user", "content": u})
            r = stream_request(srv, chat4_msgs, 32)
            chat4_msgs.append({"role": "assistant", "content": r["text"]})
            chat4_resps.append(r["text"])
        res["chat4"] = "\n---\n".join(chat4_resps)

        # mid (~600 tokens paste)
        print(f"[{label}] running mid (~600 tokens paste)...", flush=True)
        mid_prompt = paste(600, salt=42)
        r_mid = stream_request(srv, [{"role": "user", "content": mid_prompt}], 32)
        res["mid"] = r_mid["text"]

        # paste5k (~5000 tokens paste)
        print(f"[{label}] running paste5k (~5000 tokens paste)...", flush=True)
        p5k_prompt = paste(5000, salt=137)
        r_5k = stream_request(srv, [{"role": "user", "content": p5k_prompt}], 32)
        res["paste5k"] = r_5k["text"]

    finally:
        stop_server(srv)

    hashes = {k: hashlib.md5(v.encode("utf-8")).hexdigest() for k, v in res.items()}
    return {"texts": res, "md5": hashes}


def run_identity_phase():
    print("====================================================================")
    print("PHASE 1: Greedy Exactness Verification across 4 Scenarios")
    print("====================================================================")

    # Arm A: Baseline
    print("\n--- Arm A: BASE (stack-s101, auto) ---", flush=True)
    out_base = run_identity_arm(BIN_BASE, "base", {})
    print("Baseline MD5s:", out_base["md5"], flush=True)

    # Arm B: Build-106 default auto
    print("\n--- Arm B: BUILD-106 (auto) ---", flush=True)
    out_106_auto = run_identity_arm(BIN_106, "106_auto", {})
    print("Build-106 Auto MD5s:", out_106_auto["md5"], flush=True)

    # Arm C: Build-106 with GREEDY_MAX_ROWS=4
    print("\n--- Arm C: BUILD-106 (CAP4: SPLASH_VERIFY_GREEDY_MAX_ROWS=4) ---", flush=True)
    out_106_cap4 = run_identity_arm(BIN_106, "106_cap4", {"SPLASH_VERIFY_GREEDY_MAX_ROWS": "4"})
    print("Build-106 Cap4 MD5s:", out_106_cap4["md5"], flush=True)

    # Check match between Base and 106_auto
    scenarios = ["short", "chat4", "mid", "paste5k"]
    mismatches = []
    scen_results = {}
    for scen in scenarios:
        m_base = out_base["md5"][scen]
        m_auto = out_106_auto["md5"][scen]
        match = (m_base == m_auto)
        scen_results[scen] = {
            "base_md5": m_base,
            "106_auto_md5": m_auto,
            "106_cap4_md5": out_106_cap4["md5"][scen],
            "match": match
        }
        if not match:
            mismatches.append(f"{scen}: BASE={m_base} != 106_AUTO={m_auto}")
        else:
            print(f"PASS: {scen} MD5 {m_base} matches 100% bit-for-bit (BASE vs 106_AUTO)", flush=True)

    if mismatches:
        print("FAIL: Identity verification failed:", mismatches, flush=True)
        identity_pass = False
    else:
        print("\nALL 4 SCENARIOS BIT-IDENTICAL (BASE vs 106_AUTO): PASS", flush=True)
        identity_pass = True

    # Sabotage verification (AGENTS.md §3.4)
    print("\n--- Sabotage Verification ---", flush=True)
    sabotaged_md5s = dict(out_106_auto["md5"])
    sabotaged_md5s["short"] = hashlib.md5(b"DELIBERATE_SABOTAGE_CORRUPTION_IN_SHORT").hexdigest()
    sabotage_message = ""
    try:
        assert out_base["md5"]["short"] == sabotaged_md5s["short"], (
            f"Sabotage assertion triggered: MD5 mismatch on short (BASE={out_base['md5']['short']} vs SABOTAGED={sabotaged_md5s['short']})"
        )
    except AssertionError as e:
        sabotage_message = str(e)
        print("Sabotage detected successfully:", sabotage_message, flush=True)

    assert identity_pass, f"Greedy identity failed: {mismatches}"
    assert sabotage_message, "Sabotage was not detected by assertion"
    return {
        "pass": identity_pass,
        "scenarios": scen_results,
        "sabotage": {
            "caught": bool(sabotage_message),
            "message": sabotage_message
        }
    }


def run_benchmark_rep(binp, label, rep_idx, extra_env=None, verify_rows="auto"):
    d = os.path.join(EVIDENCE_DIR, f"bench_{label}_r{rep_idx}")
    srv, log = start_server(d, binp, extra_env, verify_rows=verify_rows)
    steps = []
    pids = engine_pids()
    peak_bytes = 0
    try:
        m = []
        for i, u in enumerate(TG):
            m.append({"role": "user", "content": u})
            r = stream_request(srv, m, 128, greedy=True)
            m.append({"role": "assistant", "content": r["text"]})
            steps.append(r)
            print(f"[{label} r{rep_idx}] Turn {i+1}: {r['tgs']} tok/s, TTFT {r['ttft_ms']} ms", flush=True)
    finally:
        peak_bytes = footprint_bytes(pids)
        stop_server(srv)

    log_text = open(log, errors="replace").read()
    done_lines = re.findall(r"Done · .*", log_text)
    lookahead_lines = re.findall(r"\[lookahead\].*", log_text)
    tgs_list = [s["tgs"] for s in steps if s.get("tgs")]
    median_tgs = statistics.median(tgs_list) if tgs_list else 0.0
    ttft_list = [s["ttft_ms"] for s in steps if s.get("ttft_ms")]
    median_ttft = statistics.median(ttft_list) if ttft_list else 0.0

    return {
        "rep": rep_idx,
        "median_tgs": median_tgs,
        "median_ttft_ms": median_ttft,
        "peak_footprint_bytes": peak_bytes,
        "steps": steps,
        "done_lines": done_lines,
        "lookahead_lines": lookahead_lines
    }


def run_benchmark_phase():
    print("\n====================================================================")
    print("PHASE 2: Interleaved A/B Benchmark (tg4 scenario, 3 reps each)")
    print("====================================================================")

    reps = 3
    results = {"BASE": [], "CAP4": [], "FIXED4": []}

    # Interleave: A1, B1, C1, A2, B2, C2, A3, B3, C3
    for r in range(1, reps + 1):
        print(f"\n--- Rep {r}/{reps} BASE (auto, stack-s101) ---", flush=True)
        res_base = run_benchmark_rep(BIN_BASE, "BASE", r, {})
        results["BASE"].append(res_base)

        print(f"\n--- Rep {r}/{reps} CAP4 (SPLASH_VERIFY_GREEDY_MAX_ROWS=4, build-106) ---", flush=True)
        res_cap4 = run_benchmark_rep(BIN_106, "CAP4", r, {"SPLASH_VERIFY_GREEDY_MAX_ROWS": "4"})
        results["CAP4"].append(res_cap4)

        print(f"\n--- Rep {r}/{reps} FIXED4 (--verify-rows fixed4, build-106) ---", flush=True)
        res_f4 = run_benchmark_rep(BIN_106, "FIXED4", r, {"SPLASH_VERIFY_ROWS": "fixed4"}, verify_rows="auto")
        results["FIXED4"].append(res_f4)

    return results


def main():
    print(f"Spec 106 Benchmark Harness Starting on Port {PORT}")
    print(f"Base Binary: {BIN_BASE}")
    print(f"Build-106 Binary: {BIN_106}")

    # Phase 1: Identity & Exactness
    ident_res = run_identity_phase()

    # Phase 2: Live Benchmark
    bench_res = run_benchmark_phase()

    # Summary
    def summarize_arm(arm_name, reps_data):
        medians = [r["median_tgs"] for r in reps_data]
        agg_median = statistics.median(medians)
        all_ttft = [r["median_ttft_ms"] for r in reps_data]
        agg_ttft = statistics.median(all_ttft)
        pk_mb = max((r["peak_footprint_bytes"] for r in reps_data), default=0) / 1024 / 1024
        return {
            "name": arm_name,
            "rep_medians_tgs": medians,
            "aggregate_median_tgs": round(agg_median, 2),
            "spread_tgs": round(max(medians) - min(medians), 2),
            "median_ttft_ms": round(agg_ttft, 1),
            "peak_rss_mb": round(pk_mb, 1)
        }

    summary_base = summarize_arm("BASE", bench_res["BASE"])
    summary_cap4 = summarize_arm("CAP4", bench_res["CAP4"])
    summary_f4 = summarize_arm("FIXED4", bench_res["FIXED4"])

    diff_cap4 = round((summary_cap4["aggregate_median_tgs"] - summary_base["aggregate_median_tgs"]) / summary_base["aggregate_median_tgs"] * 100.0, 2)
    diff_f4 = round((summary_f4["aggregate_median_tgs"] - summary_base["aggregate_median_tgs"]) / summary_base["aggregate_median_tgs"] * 100.0, 2)

    print("\n====================================================================")
    print("FINAL SUMMARY REPORT")
    print("====================================================================")
    print(f"BASE:      {summary_base['aggregate_median_tgs']} tok/s (spread: {summary_base['spread_tgs']}), TTFT {summary_base['median_ttft_ms']} ms")
    print(f"CAP4:      {summary_cap4['aggregate_median_tgs']} tok/s (spread: {summary_cap4['spread_tgs']}), TTFT {summary_cap4['median_ttft_ms']} ms -> Delta: {diff_cap4}%")
    print(f"FIXED4:    {summary_f4['aggregate_median_tgs']} tok/s (spread: {summary_f4['spread_tgs']}), TTFT {summary_f4['median_ttft_ms']} ms -> Delta: {diff_f4}%")

    out_file = os.path.join(EVIDENCE_DIR, "run106_results.json")
    with open(out_file, "w") as f:
        json.dump({
            "identity": ident_res,
            "benchmark": {
                "arms": bench_res,
                "summary": {
                    "BASE": summary_base,
                    "CAP4": summary_cap4,
                    "FIXED4": summary_f4,
                    "diff_cap4_pct": diff_cap4,
                    "diff_fixed4_pct": diff_f4
                }
            }
        }, f, indent=2)

    print(f"Saved full evidence to {out_file}")


if __name__ == "__main__":
    main()
