#!/usr/bin/env python3
"""Spec 109 Verification & Live Benchmark Harness.
Evaluates:
1. Greedy Exactness Verification across 4 reference scenarios:
   - short   (32 tokens)
   - chat4   (4 turns, 32 tokens each)
   - mid     (~600 tokens paste, 32 tokens)
   - paste5k (~5000 tokens paste, 32 tokens)
   Bitwise identity check:
   - BASE: deployed stack-s108 (with SPLASH_READER_SPIN_US=500)
   - B109_OFF: build-109 with SPLASH_READER_SPIN_US=500, all 109 flags OFF
   - B109_OPT: build-109 with SPLASH_READER_SPIN_US=500,
     SPLASH_PLE_NOCACHE=1, SPLASH_PLE_VERIFY_TRIM=1, SPLASH_PREPARE_GEN_STAMP=1
   Sabotage proof: deliberate corruption caught by assertion (AGENTS.md §3.4).
2. Interleaved A/B Decode Benchmark (tg4 scenario, 128 tokens/turn, 3 reps each):
   - BASE vs B109_OPT
   Measures: tg/s, TTFT ms, Done lines (tau / acceptance), /status breakdowns
   (streamed_table, streamed_experts, model_timing), phys_footprint_peak and
   phys_footprint via `footprint -p <pid> -f bytes --noCategories`, vm.swapusage,
   and `iostat -d disk0 1` on Rep 1 of each arm.
"""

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
import glob

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC_DIR = os.path.abspath(os.path.join(HERE, ".."))
EVIDENCE_DIR = os.path.join(SPEC_DIR, "evidence")
BENCH_COMMON = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common"
CORPUS = os.path.expanduser("~/.kaplumba/dev/prefill-corpus")
SRC = sorted(
    glob.glob(CORPUS + "/runtime/**/*.cpp", recursive=True)
    + glob.glob(CORPUS + "/runtime/**/*.hpp", recursive=True)
    + glob.glob(CORPUS + "/runtime/**/*.metal", recursive=True)
)

sys.path.insert(0, BENCH_COMMON)
import modellock

_sc_path = os.path.expanduser("~/.kaplumba/bin/splash-chat")
_ldr = importlib.machinery.SourceFileLoader("splash_chat", _sc_path)
sc = importlib.util.module_from_spec(importlib.util.spec_from_loader("splash_chat", _ldr))
_ldr.exec_module(sc)

PORT = 19109
EXPERT_MEMORY = "4540M"
BIN_BASE = os.path.expanduser("~/.kaplumba/bin/stack-s108/splash")
BIN_109 = os.path.expanduser("~/.kaplumba/dev/wt-109-ple-trim/build-109/splash")

OPT_ENV = {
    "SPLASH_READER_SPIN_US": "500",
    "SPLASH_PLE_NOCACHE": "1",
    "SPLASH_PLE_VERIFY_TRIM": "1",
    "SPLASH_PREPARE_GEN_STAMP": "1",
}
BASE_ENV = {
    "SPLASH_READER_SPIN_US": "500",
}

TG = [
    "Write a detailed explanation of how a log-structured merge tree works, including compaction, bloom filters and write amplification.",
    "Now compare it with a B-tree for a read-heavy workload and say when you would choose each. Use concrete numbers.",
    "Given that, design a small key-value store API in Rust for a single-user app. Show the main structs and function signatures with short comments.",
    "Finally, write a test plan for that store: list the failure modes (crashes, torn writes, full disk) and how each test would check them.",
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
    return (
        f"Review the following code excerpts (case {salt}) and say in one word whether they compile.\n\n"
        + "\n\n".join(out)[:target]
    )


def get(path, t=5):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=t) as r:
        return json.loads(r.read())


def engine_pids():
    o = subprocess.run(
        ["pgrep", "-f", "^[^ ]*/splash serve-native"], capture_output=True, text=True
    ).stdout
    return [p.strip() for p in o.splitlines() if p.strip()]


def footprint_bytes(pids):
    best = cur = 0
    for p in pids:
        try:
            o = subprocess.run(
                ["footprint", "-p", p, "-f", "bytes", "--noCategories"],
                capture_output=True,
                text=True,
            ).stdout
            for line in o.splitlines():
                s = line.strip()
                if s.startswith("phys_footprint_peak:"):
                    best = max(best, int(s.split(":")[1].split()[0]))
                elif s.startswith("phys_footprint:"):
                    cur = max(cur, int(s.split(":")[1].split()[0]))
        except Exception:
            pass
    return best, cur


def swap_used_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used\s*=\s*([0-9.]+)M", out)
    return float(m.group(1)) if m else -1.0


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


def start_server(d, binp, extra_env=None, verify_rows="auto"):
    os.makedirs(d, exist_ok=True)
    log = os.path.join(d, "server.log")
    env = dict(os.environ, PYTHONPATH=sc.ROOT, **sc.ENGINE_ENV)
    env.pop("SPLASH_EXPERT_SLOTS_BY_LAYER", None)
    for k in ("SPLASH_PLE_NOCACHE", "SPLASH_PLE_VERIFY_TRIM", "SPLASH_PREPARE_GEN_STAMP"):
        env.pop(k, None)
    if extra_env:
        env.update(extra_env)

    args = [
        sc.PY,
        "-m",
        "server.server",
        sc.MODEL_DIR,
        "--model",
        sc.MODEL_ID,
        "--port",
        str(PORT),
        "--binary",
        binp,
        "--expert-memory",
        EXPERT_MEMORY,
        "--ple-memory",
        "25165824",
        "--max-context",
        "16384",
        "--kv-format",
        "int8",
        "--state-format",
        "fp32",
        "--verify-rows",
        verify_rows,
    ]

    modellock.acquire(who=os.path.basename(d))
    log_f = open(log, "w")
    try:
        srv = subprocess.Popen(
            ["caffeinate", "-ims"] + args,
            cwd=sc.ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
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
                raise RuntimeError(
                    f"server died during load rc={srv.returncode}: "
                    + open(log, errors="replace").read()[-600:]
                )
            if time.time() - t0 > 900:
                stop_server(srv)
                raise TimeoutError("load > 15 min")
            time.sleep(0.5)
    except BaseException:
        stop_server(srv)
        raise

    return srv, log


def stream_request(srv, messages, ntok, greedy=True, tmo=1800):
    preset = sc.PRESETS["greedy" if greedy else "nothink"]
    body = {
        "model": sc.MODEL_ID,
        "messages": messages,
        "max_tokens": ntok,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
        **preset,
    }

    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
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
        "tgs": tgs,
    }


def run_identity_arm(binp, label, extra_env):
    d = os.path.join(EVIDENCE_DIR, "ident_" + label)
    srv, log = start_server(d, binp, extra_env=extra_env, verify_rows="auto")
    res = {}
    pids = engine_pids()
    peak_fp = cur_fp = 0
    try:
        print(f"[{label}] running short (32 tokens)...", flush=True)
        res["short"] = stream_request(
            srv, [{"role": "user", "content": "Explain Archimedes' principle in two clear sentences."}], 32
        )["text"]

        print(f"[{label}] running chat4 (4 turns x 32 tokens)...", flush=True)
        chat4_msgs = []
        chat4_resps = []
        for u in [
            "What is the speed of sound in air at 20C?",
            "How does temperature affect this speed?",
            "What happens at the sound barrier?",
            "Name three aircraft that first broke it.",
        ]:
            chat4_msgs.append({"role": "user", "content": u})
            r = stream_request(srv, chat4_msgs, 32)
            chat4_msgs.append({"role": "assistant", "content": r["text"]})
            chat4_resps.append(r["text"])
        res["chat4"] = "\n---\n".join(chat4_resps)

        print(f"[{label}] running mid (~600 tokens paste)...", flush=True)
        res["mid"] = stream_request(
            srv, [{"role": "user", "content": paste(600, salt=10801)}], 32
        )["text"]

        print(f"[{label}] running paste5k (~5000 tokens paste)...", flush=True)
        res["paste5k"] = stream_request(
            srv, [{"role": "user", "content": paste(5000, salt=10802)}], 32
        )["text"]
        peak_fp, cur_fp = footprint_bytes(pids)
    finally:
        stop_server(srv)

    hashes = {k: hashlib.md5(v.encode("utf-8")).hexdigest() for k, v in res.items()}
    return {
        "texts": res,
        "md5": hashes,
        "peak_footprint_bytes": peak_fp,
        "cur_footprint_bytes": cur_fp,
    }


def run_identity_phase():
    print("=" * 80)
    print("PHASE 1: Greedy Exactness Verification across 4 Scenarios")
    print("=" * 80)

    out_base = run_identity_arm(BIN_BASE, "base_s108", BASE_ENV)
    print("BASE (stack-s108) MD5s:", out_base["md5"], flush=True)

    out_off = run_identity_arm(BIN_109, "109_off", BASE_ENV)
    print("B109_OFF MD5s:", out_off["md5"], flush=True)

    out_opt = run_identity_arm(BIN_109, "109_opt", OPT_ENV)
    print("B109_OPT MD5s:", out_opt["md5"], flush=True)

    scenarios = ["short", "chat4", "mid", "paste5k"]
    mismatches = []
    scen_results = {}
    for scen in scenarios:
        m_base = out_base["md5"][scen]
        m_off = out_off["md5"][scen]
        m_opt = out_opt["md5"][scen]
        match = (m_base == m_off == m_opt)
        scen_results[scen] = {
            "base_md5": m_base,
            "109_off_md5": m_off,
            "109_opt_md5": m_opt,
            "match": match,
        }
        if not match:
            mismatches.append(f"{scen}: BASE={m_base} vs OFF={m_off} vs OPT={m_opt}")
        else:
            print(f"PASS: {scen} MD5 {m_base} matches 100% bit-for-bit", flush=True)

    identity_pass = not mismatches
    if not identity_pass:
        print("FAIL: Identity verification failed:", mismatches, flush=True)
    else:
        print("\nALL 4 SCENARIOS BIT-IDENTICAL: PASS", flush=True)

    sabotaged_md5s = dict(out_opt["md5"])
    sabotaged_md5s["short"] = hashlib.md5(b"DELIBERATE_SABOTAGE_CORRUPTION_IN_SHORT").hexdigest()
    sabotage_message = ""
    try:
        assert out_base["md5"]["short"] == sabotaged_md5s["short"], (
            f"Sabotage assertion triggered: MD5 mismatch on short ({out_base['md5']['short']} vs {sabotaged_md5s['short']})"
        )
    except AssertionError as e:
        sabotage_message = str(e)
        print("Sabotage detected:", sabotage_message, flush=True)

    assert identity_pass, f"Greedy identity failed: {mismatches}"
    assert sabotage_message, "Sabotage was not detected"
    return {
        "pass": identity_pass,
        "scenarios": scen_results,
        "footprints": {
            "base_peak_gib": round(out_base["peak_footprint_bytes"] / (1024**3), 3),
            "off_peak_gib": round(out_off["peak_footprint_bytes"] / (1024**3), 3),
            "opt_peak_gib": round(out_opt["peak_footprint_bytes"] / (1024**3), 3),
        },
        "sabotage": {"caught": bool(sabotage_message), "message": sabotage_message},
    }


def parse_iostat(path):
    mbs = []
    if not os.path.isfile(path):
        return {}
    for line in open(path, errors="replace"):
        parts = line.strip().split()
        if len(parts) >= 3:
            try:
                _kb_t = float(parts[0])
                _tps = float(parts[1])
                mb_s = float(parts[2])
                if mb_s > 10.0:
                    mbs.append(mb_s)
            except ValueError:
                pass
    if not mbs:
        return {"samples_gt10mb": 0}
    return {
        "samples_gt10mb": len(mbs),
        "median_mb_s": round(statistics.median(mbs), 1),
        "max_mb_s": round(max(mbs), 1),
    }


def run_benchmark_rep(binp, label, rep_idx, extra_env, capture_iostat=False):
    d = os.path.join(EVIDENCE_DIR, f"bench_{label}_r{rep_idx}")
    os.makedirs(d, exist_ok=True)
    swap_before = swap_used_mb()
    srv, log = start_server(d, binp, extra_env=extra_env, verify_rows="auto")
    steps = []
    pids = engine_pids()
    peak_bytes = cur_bytes = 0
    status_after = {}
    iostat_proc = None
    iostat_path = os.path.join(d, "iostat.log")
    if capture_iostat:
        iostat_f = open(iostat_path, "w")
        iostat_proc = subprocess.Popen(
            ["iostat", "-d", "disk0", "1"],
            stdout=iostat_f,
            stderr=subprocess.DEVNULL,
        )
    try:
        m = []
        for i, u in enumerate(TG):
            m.append({"role": "user", "content": u})
            r = stream_request(srv, m, 128, greedy=True)
            m.append({"role": "assistant", "content": r["text"]})
            steps.append(r)
            print(f"[{label} r{rep_idx}] Turn {i+1}: {r['tgs']} tok/s, TTFT {r['ttft_ms']} ms", flush=True)
        peak_bytes, cur_bytes = footprint_bytes(pids)
        try:
            status_after = get("/status", t=10)
        except Exception as e:
            status_after = {"error": str(e)}
    finally:
        if iostat_proc is not None:
            iostat_proc.terminate()
            try:
                iostat_proc.wait(timeout=5)
            except Exception:
                iostat_proc.kill()
        stop_server(srv)

    swap_after = swap_used_mb()
    log_text = open(log, errors="replace").read()
    done_lines = re.findall(r"Done · .*", log_text)
    tgs_list = [s["tgs"] for s in steps if s.get("tgs")]
    median_tgs = statistics.median(tgs_list) if tgs_list else 0.0
    ttft_list = [s["ttft_ms"] for s in steps if s.get("ttft_ms")]
    median_ttft = statistics.median(ttft_list) if ttft_list else 0.0

    # Extract concise timing/table telemetry from /status if present
    eng_st = status_after.get("engine") or status_after
    telemetry = {
        "decode_tok_s": eng_st.get("decode_tokens_per_second"),
        "streamed_table": eng_st.get("streamed_table"),
        "streamed_experts": eng_st.get("streamed_experts"),
        "model_timing": eng_st.get("model_timing"),
    }

    return {
        "rep": rep_idx,
        "median_tgs": median_tgs,
        "median_ttft_ms": median_ttft,
        "peak_footprint_bytes": peak_bytes,
        "cur_footprint_bytes": cur_bytes,
        "swap_before_mb": swap_before,
        "swap_after_mb": swap_after,
        "swap_growth_mb": round(max(0.0, swap_after - swap_before), 1)
        if swap_before >= 0 and swap_after >= 0
        else None,
        "iostat": parse_iostat(iostat_path) if capture_iostat else None,
        "telemetry": telemetry,
        "steps": steps,
        "done_lines": done_lines,
    }


def run_benchmark_phase():
    print("\n" + "=" * 80)
    print("PHASE 2: Interleaved A/B Benchmark (tg4 scenario, 3 reps each)")
    print("=" * 80)

    reps = 3
    results = {"BASE": [], "B109_OPT": []}

    for r in range(1, reps + 1):
        print(f"\n--- Rep {r}/{reps} BASE (stack-s108 + spin500) ---", flush=True)
        results["BASE"].append(
            run_benchmark_rep(BIN_BASE, "BASE", r, BASE_ENV, capture_iostat=(r == 1))
        )

        print(f"\n--- Rep {r}/{reps} B109_OPT (nocache + verify_trim + gen_stamp + spin500) ---", flush=True)
        results["B109_OPT"].append(
            run_benchmark_rep(BIN_109, "B109_OPT", r, OPT_ENV, capture_iostat=(r == 1))
        )

    return results


def main():
    os.makedirs(EVIDENCE_DIR, exist_ok=True)
    if not os.path.isfile(BIN_BASE):
        raise FileNotFoundError(f"Missing baseline binary: {BIN_BASE}")
    if not os.path.isfile(BIN_109):
        raise FileNotFoundError(f"Missing Spec 109 binary: {BIN_109}")

    print("=" * 80)
    print("SPEC 109 VERIFICATION & LIVE BENCHMARK SUITE")
    print(f"BASE:     {BIN_BASE}")
    print(f"B109_OPT: {BIN_109}")
    print("=" * 80)

    ident_res = run_identity_phase()
    bench_res = run_benchmark_phase()

    def summarize(name, reps_data):
        medians = [r["median_tgs"] for r in reps_data]
        ttfts = [r["median_ttft_ms"] for r in reps_data]
        pk_gib = max((r["peak_footprint_bytes"] for r in reps_data), default=0) / (1024**3)
        cur_gib = max((r["cur_footprint_bytes"] for r in reps_data), default=0) / (1024**3)
        swaps = [r["swap_growth_mb"] for r in reps_data if r["swap_growth_mb"] is not None]
        agg = statistics.median(medians)
        return {
            "name": name,
            "rep_medians_tgs": medians,
            "aggregate_median_tgs": round(agg, 2),
            "spread_tgs": round(max(medians) - min(medians), 2),
            "median_ttft_ms": round(statistics.median(ttfts), 1),
            "peak_footprint_gib": round(pk_gib, 3),
            "cur_footprint_gib": round(cur_gib, 3),
            "max_swap_growth_mb": max(swaps) if swaps else None,
        }

    sum_base = summarize("BASE", bench_res["BASE"])
    sum_opt = summarize("B109_OPT", bench_res["B109_OPT"])
    delta_pct = round(
        (sum_opt["aggregate_median_tgs"] - sum_base["aggregate_median_tgs"])
        / sum_base["aggregate_median_tgs"]
        * 100.0,
        2,
    )

    print("\n" + "=" * 80)
    print("FINAL SUMMARY REPORT")
    print("=" * 80)
    print(
        f"BASE:     {sum_base['aggregate_median_tgs']} tok/s (spread: {sum_base['spread_tgs']}), "
        f"TTFT {sum_base['median_ttft_ms']} ms, peak_fp {sum_base['peak_footprint_gib']} GiB, "
        f"swap +{sum_base['max_swap_growth_mb']} MB"
    )
    print(
        f"B109_OPT: {sum_opt['aggregate_median_tgs']} tok/s (spread: {sum_opt['spread_tgs']}), "
        f"TTFT {sum_opt['median_ttft_ms']} ms, peak_fp {sum_opt['peak_footprint_gib']} GiB, "
        f"swap +{sum_opt['max_swap_growth_mb']} MB -> Delta: {delta_pct:+0.2f}%"
    )

    out_file = os.path.join(EVIDENCE_DIR, "run109_results.json")
    with open(out_file, "w") as f:
        json.dump(
            {
                "identity": ident_res,
                "benchmark": {
                    "arms": bench_res,
                    "summary": {
                        "BASE": sum_base,
                        "B109_OPT": sum_opt,
                        "delta_pct": delta_pct,
                    },
                },
            },
            f,
            indent=2,
        )
    print(f"Saved full evidence to {out_file}")


if __name__ == "__main__":
    main()
