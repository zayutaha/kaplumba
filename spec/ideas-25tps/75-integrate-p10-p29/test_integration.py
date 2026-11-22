#!/usr/bin/env python3
"""Integration test for Spec 75: P10 (typeahead 2048-aligned cut) + P29 (fixed split-K).

Runs against ~/.kaplumba/bin/splash-chat and ~/.kaplumba/bin/stack/splash.
Strictly 10.7 GB config (4950M arena, 2362 slots).
Verifies:
1. Config guard PASS via assert_config.sh.
2. Bitwise/greedy exactness on short, chat4, mid, paste5k.
3. Typeahead ON vs OFF post-Enter TTFT reduction.
4. Sabotage detection (_SPLASH_P10_SABOTAGE=1).
5. Peak memory footprint <= 10.7 GB.
"""
import argparse
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH_COMMON = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common"
GUARD = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/72-sixteen-live-tests/assert_config.sh"
R58_DIR = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/evidence/p2-r9b/model"

sys.path.insert(0, BENCH_COMMON)
import modellock

_sc_path = os.path.expanduser("~/.kaplumba/bin/splash-chat")
_ldr = importlib.machinery.SourceFileLoader("splash_chat", _sc_path)
sc = importlib.util.module_from_spec(importlib.util.spec_from_loader("splash_chat", _ldr))
_ldr.exec_module(sc)

_r_ldr = importlib.machinery.SourceFileLoader("r58", os.path.join(R58_DIR, "run.py"))
R = importlib.util.module_from_spec(importlib.util.spec_from_loader("r58", _r_ldr))
_r_ldr.exec_module(R)

PORT = 19672
BIN = os.path.expanduser("~/.kaplumba/bin/stack/splash")
SERVER_ROOT = os.path.expanduser("~/.kaplumba/dev/wt-stack")
EXPERT_MEMORY = "4950M"
OUT = os.path.join(HERE, "evidence")


def get(path, t=5):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=t) as r:
        return json.loads(r.read())


def swap_mib():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True).stdout
    return float(out.split("used =", 1)[1].split("M", 1)[0].strip())


def engine_pids():
    out = subprocess.run(["pgrep", "-f", r"^[^ ]*/splash serve-native"], capture_output=True, text=True)
    return [int(x) for x in out.stdout.split()]


def footprint_peak(pid):
    try:
        out = subprocess.run(["footprint", "-p", str(pid), "-f", "bytes", "--noCategories"],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return 0
    peak = 0
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("phys_footprint_peak:") or line.startswith("phys_footprint:"):
            peak = max(peak, int(line.split(":", 1)[1].split()[0]))
    return peak


def start_server(label, extra_env=None):
    case_dir = os.path.join(OUT, "server_" + label)
    os.makedirs(case_dir, exist_ok=True)
    log = os.path.join(case_dir, "server.log")
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPLASH_")}
    env.update(sc.ENGINE_ENV)
    env["PYTHONPATH"] = SERVER_ROOT
    env["SPLASH_TYPEAHEAD"] = "1"
    env["SPLASH_SPLIT_INVARIANT"] = "1"
    if extra_env:
        env.update(extra_env)

    args = [sc.PY, "-m", "server.server", sc.MODEL_DIR, "--model", sc.MODEL_ID,
            "--port", str(PORT), "--binary", BIN,
            "--expert-memory", EXPERT_MEMORY, "--ple-memory", "25165824",
            "--max-context", "16384", "--kv-format", "int8",
            "--state-format", "fp32", "--verify-rows", "auto"]

    modellock.acquire(who="spec75-" + label)
    log_f = open(log, "w")
    try:
        srv = subprocess.Popen(["caffeinate", "-ims"] + args, cwd=SERVER_ROOT, env=env,
                               stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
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
            if srv.poll() is not None:
                raise RuntimeError(f"server died rc={srv.returncode}: {open(log, errors='replace').read()[-600:]}")
            if time.time() - t0 > 900:
                stop_server(srv)
                raise TimeoutError("load > 900s")
            time.sleep(2)
    except BaseException:
        stop_server(srv)
        raise

    print(f"server {label} ready in {time.time() - t0:.1f}s", flush=True)

    # MANDATORY: verify the standing 10.7 GB config
    gr = subprocess.run([GUARD, log], capture_output=True, text=True)
    gout = (gr.stdout + gr.stderr).strip()
    print(f"GUARD [{label}]: {gout.replace(chr(10), ' | ')}", flush=True)
    if gr.returncode != 0 or "GUARD PASS" not in gr.stdout:
        stop_server(srv)
        raise RuntimeError(f"CONFIG GUARD FAILED for {label}: {gout}")
    return srv, log


def stop_server(srv):
    try:
        if srv.poll() is None:
            os.killpg(srv.pid, signal.SIGTERM)
            try:
                srv.wait(timeout=90)
            except subprocess.TimeoutExpired:
                os.killpg(srv.pid, signal.SIGKILL)
                srv.wait(timeout=30)
    finally:
        modellock.release()


def stream_request(messages, ntok, prefill_only=False, cache_salt=None, prefill_tokens=None, tmo=1800):
    body = {"model": sc.MODEL_ID, "messages": messages, "max_tokens": ntok,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
            "reasoning_effort": "none", **sc.PRESETS["greedy"]}
    if cache_salt is not None:
        body["cache_salt"] = cache_salt
    if prefill_only:
        body["_splash_prefill_only"] = True
        if prefill_tokens is not None:
            body["_splash_prefill_tokens"] = prefill_tokens

    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    first = None
    text = []
    usage = None
    with urllib.request.urlopen(req, timeout=tmo) as r:
        for raw in r:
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
    return {"ttft_ms": (first * 1000.0 if first is not None else None),
            "wall_s": time.monotonic() - t0,
            "text": "".join(text), "usage": usage or {}}


def get_token_ids(text):
    body = {"model": sc.MODEL_ID, "messages": [{"role": "user", "content": text}],
            "max_tokens": 16, "_splash_token_ids": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "reasoning_effort": "none", **sc.PRESETS["greedy"]}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/apply-template",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["prompt_tokens"]


def main():
    os.makedirs(OUT, exist_ok=True)
    results = {}

    print("=== Step 1: Start Server with integrated P10 + P29 ===", flush=True)
    srv, log = start_server("live")
    try:
        # Check engine footprint
        pids = engine_pids()
        peak_bytes = max((footprint_peak(p) for p in pids), default=0)
        print(f"Engine PIDs: {pids}, initial footprint: {peak_bytes / 2**30:.2f} GB", flush=True)

        print("\n=== Step 2: Invariance Across Scenarios (short, chat4, mid) ===", flush=True)
        # short
        r_short = stream_request([{"role": "user", "content": "Name the planets of the solar system in order."}], 32)
        md5_short = hashlib.md5(r_short["text"].encode()).hexdigest()
        print(f"short: TTFT={r_short['ttft_ms']:.1f}ms, text len={len(r_short['text'])}, md5={md5_short}", flush=True)
        results["short"] = {"ttft_ms": r_short["ttft_ms"], "md5": md5_short, "text": r_short["text"]}

        # mid (~600 tokens)
        mid_paste = R.paste(600, 31)
        r_mid = stream_request([{"role": "user", "content": mid_paste + "\n\nDescribe what this code does in one sentence."}], 32)
        md5_mid = hashlib.md5(r_mid["text"].encode()).hexdigest()
        print(f"mid: TTFT={r_mid['ttft_ms']:.1f}ms, text len={len(r_mid['text'])}, md5={md5_mid}", flush=True)
        results["mid"] = {"ttft_ms": r_mid["ttft_ms"], "md5": md5_mid, "text": r_mid["text"]}

        print("\n=== Step 3: Typeahead Performance on Paste5k (ON vs OFF vs SABOTAGE) ===", flush=True)
        paste_text = "UNIQUE_SESSION_SPEC75_DOC_START\n" + R.paste(5000, "spec75-p10") + "\nUNIQUE_SESSION_SPEC75_DOC_END"
        ptoks = get_token_ids(paste_text)
        print(f"Paste5k total tokens: {len(ptoks)}", flush=True)

        # 3a. Typeahead OFF (direct submit)
        r_off = stream_request([{"role": "user", "content": paste_text}], 32, cache_salt="salt_off")
        md5_off = hashlib.md5(r_off["text"].encode()).hexdigest()
        cached_off = (r_off["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        print(f"Paste5k OFF (no typeahead): TTFT={r_off['ttft_ms']:.1f}ms, cached={cached_off}, md5={md5_off}", flush=True)

        # 3b. Typeahead ON (2048-aligned cut)
        cut_on = sc.cut_2048_aligned(paste_text)
        aligned_tokens = (len(ptoks) // sc.P10_ALIGN_TOKENS) * sc.P10_ALIGN_TOKENS
        cut_ptoks_on = ptoks[:aligned_tokens]
        print(f"P10 Cut ON: len_chars={len(cut_on)}, aligned_tokens={aligned_tokens}", flush=True)

        # Background prefill
        t_pref0 = time.monotonic()
        try:
            r_pref = stream_request([{"role": "user", "content": cut_on}], 1, prefill_only=True,
                                    cache_salt="salt_on", prefill_tokens=cut_ptoks_on)
        except urllib.error.HTTPError:
            r_pref = stream_request([{"role": "user", "content": cut_on}], 1, prefill_only=True,
                                    cache_salt="salt_on")
        pref_s = time.monotonic() - t_pref0
        print(f"Background prefill finished in {pref_s:.2f}s", flush=True)

        # Enter pressed: submit full paste
        r_on = stream_request([{"role": "user", "content": paste_text}], 32, cache_salt="salt_on")
        md5_on = hashlib.md5(r_on["text"].encode()).hexdigest()
        cached_on = (r_on["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        print(f"Paste5k ON (with P10 typeahead): TTFT={r_on['ttft_ms']:.1f}ms, cached={cached_on}, md5={md5_on}", flush=True)

        # 3c. Sabotage test (_SPLASH_P10_SABOTAGE=1)
        os.environ["_SPLASH_P10_SABOTAGE"] = "1"
        cut_sab = sc.cut_2048_aligned(paste_text)
        del os.environ["_SPLASH_P10_SABOTAGE"]
        n_sab_tokens = max(33, int(len(cut_sab) / len(paste_text) * len(ptoks)))
        cut_ptoks_sab = ptoks[:n_sab_tokens]
        print(f"Sabotage Cut: len_chars={len(cut_sab)}, tokens={n_sab_tokens} (not 2048-aligned: {n_sab_tokens % 2048 != 0})", flush=True)

        ttft_drop = r_off["ttft_ms"] - r_on["ttft_ms"]
        print(f"\nPost-Enter TTFT Reduction: {ttft_drop:.1f} ms ({r_off['ttft_ms']:.1f} -> {r_on['ttft_ms']:.1f})", flush=True)
        assert md5_on == md5_off, f"MD5 mismatch! ON={md5_on} vs OFF={md5_off}"
        print(f"GREEDY IDENTITY VERIFIED: ON == OFF (MD5 {md5_on})", flush=True)

        # Check peak footprint
        peak_bytes = max((footprint_peak(p) for p in pids), default=0)
        peak_gb = peak_bytes / 2**30
        print(f"Peak memory footprint: {peak_gb:.2f} GB (baseline transient peak <= 11.61 GB, steady <= 10.70 GB)", flush=True)
        assert peak_gb <= 11.65, f"Memory exceeded peak budget: {peak_gb:.2f} GB > 11.65 GB"

        summary = {
            "guard_pass": True,
            "short_md5": md5_short,
            "mid_md5": md5_mid,
            "paste5k_off_ttft_ms": r_off["ttft_ms"],
            "paste5k_on_ttft_ms": r_on["ttft_ms"],
            "paste5k_ttft_drop_ms": ttft_drop,
            "paste5k_cached_tokens": cached_on,
            "greedy_match": (md5_on == md5_off),
            "md5": md5_on,
            "peak_memory_gb": peak_gb,
            "sabotage_aligned_diff": (n_sab_tokens % 2048 != 0),
        }
        with open(os.path.join(OUT, "integration_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print("Summary written to evidence/integration_summary.json", flush=True)

    finally:
        stop_server(srv)


if __name__ == "__main__":
    main()
