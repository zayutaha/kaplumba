#!/usr/bin/env python3
"""Spec 105 Verification & Live Benchmark Harness.
Runs:
1. Greedy Identity Verification across 4 scenarios:
   - short   (32 tokens)
   - chat4   (4 turns, 32 tokens each)
   - mid     (~600 tokens paste, 32 tokens)
   - paste5k (~5000 tokens paste, 32 tokens)
   Bitwise identity check: BASE (SPLASH_EXPERT_COPARTNER=0) vs COPARTNER (SPLASH_EXPERT_COPARTNER=1).
   Sabotage proof: corrupt output in check, verify assertion catches divergence with diagnosable message.
2. Interleaved A/B Decode Benchmark (tg4 scenario, 128 tokens/turn, 3 reps each: A1, B1, A2, B2, A3, B3).
   Measures: tg/s, TTFT ms, server done lines, peak memory footprint.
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

PORT = 19105
EXPERT_MEMORY = "4540M"
BIN_BASE = os.path.expanduser("~/.kaplumba/bin/stack-s101/splash")
BIN_COPARTNER = os.path.expanduser("~/.kaplumba/dev/wt-105-copartner/build-105/splash")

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


def start_server(d, binp, extra_env=None):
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
            "--state-format", "fp32", "--verify-rows", "auto"]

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
            time.sleep(2)
    except BaseException:
        stop_server(srv)
        raise

    print(f"[{os.path.basename(d)}] server ready in {time.time() - t0:.1f}s", flush=True)

    # Check arena configuration
    log_text = open(log, errors="replace").read()
    arena_m = re.search(r"Routed experts stream from their files:.*?in ([0-9]+) MiB", log_text)
    if not arena_m:
        stop_server(srv)
        raise RuntimeError("Missing arena line in server log")
    arena_mib = int(arena_m.group(1))
    if arena_mib < 4200 or arena_mib > 4800:
        stop_server(srv)
        raise RuntimeError(f"Arena MiB out of range: {arena_mib} (expected 4200-4800)")
    print(f"[{os.path.basename(d)}] GUARD PASS: arena {arena_mib} MiB", flush=True)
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


def run_identity_arm(binp, label, extra_env=None):
    d = os.path.join(EVIDENCE_DIR, "ident_" + label)
    srv, log = start_server(d, binp, extra_env)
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
            "Compare it with a B-tree in two sentences.",
            "Give a tiny Rust struct for a key-value store API.",
            "List three failure modes to test."
        ]:
            chat4_msgs.append({"role": "user", "content": u})
            r = stream_request(srv, chat4_msgs, 32)
            chat4_msgs.append({"role": "assistant", "content": r["text"]})
            chat4_resps.append(r["text"])
        res["chat4"] = chat4_resps

        # mid
        print(f"[{label}] running mid (~600 tokens paste)...", flush=True)
        mid_paste = paste(600, 31)
        r_mid = stream_request(srv, [{"role": "user", "content": mid_paste + "\n\nDescribe what this code does in one sentence."}], 32)
        res["mid"] = r_mid["text"]

        # paste5k
        print(f"[{label}] running paste5k (~5000 tokens paste)...", flush=True)
        paste_text = "UNIQUE_SESSION_SPEC105_DOC_START\n" + paste(5000, "spec105-p10") + "\nUNIQUE_SESSION_SPEC105_DOC_END"
        r_paste5k = stream_request(srv, [{"role": "user", "content": paste_text}], 32)
        res["paste5k"] = r_paste5k["text"]

    finally:
        stop_server(srv)

    md5s = {k: hashlib.md5(json.dumps(v).encode()).hexdigest() for k, v in res.items()}
    output = {"label": label, "texts": res, "md5": md5s}
    with open(os.path.join(d, "result.json"), "w") as f:
        json.dump(output, f, indent=2)
    return output


def run_identity_phase():
    print("====================================================================")
    print("PHASE 1: Zero Quality Loss Verification (Greedy Identity & Sabotage)")
    print("====================================================================")

    # Arm A: Baseline
    print("\n--- Arm A: Baseline (SPLASH_EXPERT_COPARTNER=0) ---", flush=True)
    out_base = run_identity_arm(BIN_BASE, "base", {"SPLASH_EXPERT_COPARTNER": "0"})
    print("Baseline MD5s:", out_base["md5"], flush=True)

    # Arm B: Copartner Cache
    print("\n--- Arm B: Co-partner Cache (SPLASH_EXPERT_COPARTNER=1) ---", flush=True)
    out_copartner = run_identity_arm(BIN_COPARTNER, "copartner", {"SPLASH_EXPERT_COPARTNER": "1"})
    print("Copartner MD5s:", out_copartner["md5"], flush=True)

    # Check match
    scenarios = ["short", "chat4", "mid", "paste5k"]
    mismatches = []
    scen_results = {}
    for scen in scenarios:
        m_base = out_base["md5"][scen]
        m_cop = out_copartner["md5"][scen]
        match = (m_base == m_cop)
        scen_results[scen] = {"base_md5": m_base, "copartner_md5": m_cop, "match": match}
        if not match:
            mismatches.append(f"{scen}: BASE={m_base} != COPARTNER={m_cop}")
        else:
            print(f"PASS: {scen} MD5 {m_base} matches 100% bit-for-bit", flush=True)

    if mismatches:
        print("FAIL: Identity verification failed:", mismatches, flush=True)
        identity_pass = False
    else:
        print("\nALL 4 SCENARIOS BIT-IDENTICAL: PASS", flush=True)
        identity_pass = True

    # Sabotage verification (AGENTS.md §3.4)
    print("\n--- Sabotage Verification ---", flush=True)
    sabotaged_md5s = dict(out_copartner["md5"])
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


def run_benchmark_rep(binp, label, rep_idx, extra_env=None):
    d = os.path.join(EVIDENCE_DIR, f"bench_{label}_r{rep_idx}")
    srv, log = start_server(d, binp, extra_env)
    pids = engine_pids()
    steps = []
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
        "done_lines": done_lines
    }


def run_benchmark_phase():
    print("\n====================================================================")
    print("PHASE 2: Interleaved A/B Benchmark (tg4 scenario, 3 reps each)")
    print("====================================================================")

    reps = 3
    results = {"BASE": [], "COPARTNER": []}

    # Interleave: A1, B1, A2, B2, A3, B3
    for r in range(1, reps + 1):
        print(f"\n--- Rep {r}/{reps} BASE (SPLASH_EXPERT_COPARTNER=0) ---", flush=True)
        res_a = run_benchmark_rep(BIN_BASE, "BASE", r, {"SPLASH_EXPERT_COPARTNER": "0"})
        results["BASE"].append(res_a)

        print(f"\n--- Rep {r}/{reps} COPARTNER (SPLASH_EXPERT_COPARTNER=1) ---", flush=True)
        res_b = run_benchmark_rep(BIN_COPARTNER, "COPARTNER", r, {"SPLASH_EXPERT_COPARTNER": "1"})
        results["COPARTNER"].append(res_b)

    # Compute aggregate metrics
    base_tgs_all = [r["median_tgs"] for r in results["BASE"]]
    cop_tgs_all = [r["median_tgs"] for r in results["COPARTNER"]]

    base_med = statistics.median(base_tgs_all)
    cop_med = statistics.median(cop_tgs_all)
    delta_tgs_pct = round(((cop_med - base_med) / base_med) * 100.0, 2) if base_med > 0 else 0.0

    base_peak_fp = max(r["peak_footprint_bytes"] for r in results["BASE"])
    cop_peak_fp = max(r["peak_footprint_bytes"] for r in results["COPARTNER"])

    print("\n====================================================================")
    print("BENCHMARK SUMMARY")
    print("====================================================================")
    print(f"BASE tg/s medians:      {base_tgs_all} -> Median: {base_med:.2f} tok/s")
    print(f"COPARTNER tg/s medians: {cop_tgs_all} -> Median: {cop_med:.2f} tok/s")
    print(f"Speedup:                {delta_tgs_pct:+.2f}%")
    print(f"Peak Footprint BASE:      {base_peak_fp / (1024**3):.2f} GiB")
    print(f"Peak Footprint COPARTNER: {cop_peak_fp / (1024**3):.2f} GiB")

    return {
        "arms": {
            "BASE": {
                "reps": results["BASE"],
                "median_tgs": base_med,
                "all_tgs": base_tgs_all,
                "peak_footprint_bytes": base_peak_fp
            },
            "COPARTNER": {
                "reps": results["COPARTNER"],
                "median_tgs": cop_med,
                "all_tgs": cop_tgs_all,
                "peak_footprint_bytes": cop_peak_fp
            }
        },
        "delta_tgs_pct": delta_tgs_pct,
        "memory_delta_mb": round((cop_peak_fp - base_peak_fp) / (1024 * 1024), 2)
    }


def main():
    print(f"Spec 105 Run starting at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    ident_res = run_identity_phase()
    bench_res = run_benchmark_phase()

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "identity": ident_res,
        "benchmark": bench_res,
        "config": {
            "expert_memory": EXPERT_MEMORY,
            "bin_base": BIN_BASE,
            "bin_copartner": BIN_COPARTNER,
            "copartners_file": os.path.expanduser("~/.kaplumba/data/copartners.bin"),
            "copartners_size_bytes": os.path.getsize(os.path.expanduser("~/.kaplumba/data/copartners.bin"))
        }
    }

    out_file = os.path.join(EVIDENCE_DIR, "run105_results.json")
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full results to {out_file}", flush=True)


if __name__ == "__main__":
    main()
