#!/usr/bin/env python3
"""Generic ABAB paste5k harness (from spec 65 S3a). Usage: abab_paste5k.py WORKTREE FLAG OUTDIR [REPS]
Arm A = flag unset (0), arm B = FLAG=1. Answers must match in both arms.
Measures prefill elapsed ms (TTFT), disk reads, server log prefill metrics, and output md5.
"""
import ctypes
import hashlib
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.abspath(os.path.expanduser(sys.argv[1]))
FLAG = sys.argv[2]
OUTDIR = os.path.abspath(sys.argv[3])
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 5
BIN = ROOT + "/build-" + os.path.basename(ROOT) + "/splash"
PORT = 19653
sys.path.insert(0, "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/evidence/p2-r9b/model")
import run as R

R.BASEBIN = BIN
R.PORT = PORT
R.WT = ROOT
R.sc.ROOT = ROOT
R.sc.BIN = BIN

EXPECTED_BASELINE_MD5 = "47452f3071195907d4b76af5ab70ec7e"

libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
_proc_pid_rusage = libproc.proc_pid_rusage
_proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
_proc_pid_rusage.restype = ctypes.c_int
RUSAGE_INFO_V4 = 4
DISK_READ_OFFSET = 144

def disk_read_bytes(pid):
    info = ctypes.create_string_buffer(512)
    if _proc_pid_rusage(pid, RUSAGE_INFO_V4, info) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage failed", pid)
    return ctypes.c_uint64.from_buffer(info, DISK_READ_OFFSET).value

def engine_pid():
    output = subprocess.run(["pgrep", "-f", "^[^ ]*/splash serve-native"], capture_output=True, text=True)
    pids = [int(x) for x in output.stdout.split()]
    if len(pids) != 1:
        raise RuntimeError(f"expected one serve-native PID, found {pids}")
    return pids[0]

def launch(label, skip_repack):
    env = dict(os.environ, PYTHONPATH=ROOT, **R.sc.ENGINE_ENV)
    env["SPLASH_LOAD_TRACE"] = "1"
    env["SPLASH_E1_LEDGER"] = "0"
    env[FLAG] = "1" if skip_repack else "0"
    server_log = f"{OUTDIR}/{label}-server.log"
    env["SPLASH_T1_SERVER_LOG"] = server_log
    args = [R.sc.PY, "-m", "server.server", R.sc.MODEL_DIR, "--model", R.sc.MODEL_ID,
            "--port", str(PORT), "--binary", BIN, "--expert-memory", "9200M",
            "--ple-memory", "25165824", "--max-context", "16384", "--kv-format", "int8",
            "--state-format", "fp32", "--verify-rows", "all"]
    R.modellock.acquire(who=f"s3a-{label}")
    try:
        server = subprocess.Popen(["caffeinate", "-ims"] + args, cwd=ROOT, env=env,
                                  stdout=open(server_log, "w"), stderr=subprocess.STDOUT,
                                  start_new_session=True)
        deadline = time.time() + 900
        while time.time() < deadline:
            try:
                if R.get("/status").get("ready"):
                    return server
            except Exception:
                pass
            if server.poll() is not None:
                raise RuntimeError(f"server exited rc={server.returncode}: {open(server_log, errors='replace').read()[-1200:]}")
            time.sleep(2)
        raise TimeoutError("server load exceeded 900s")
    except BaseException:
        R.modellock.release()
        raise

def parse_server_log(log_path):
    prefill_gpu = None
    prefill_wall = None
    prefill_wait = None
    server_ttft = None
    seen_started = False
    if not os.path.exists(log_path):
        return {}
    with open(log_path, errors="replace") as f:
        for line in f:
            if "Started · input 4,788" in line:
                seen_started = True
                continue
            if seen_started:
                if prefill_gpu is None and "phase=prefill_chunk_gpu_compute" in line:
                    parts = dict(x.split("=") for x in line.strip().split() if "=" in x)
                    prefill_gpu = float(parts.get("ms", 0))
                elif prefill_wall is None and "phase=prefill_chunk_wall" in line:
                    parts = dict(x.split("=") for x in line.strip().split() if "=" in x)
                    prefill_wall = float(parts.get("ms", 0))
                elif prefill_wait is None and "phase=prefill_chunk_expert_wait" in line:
                    parts = dict(x.split("=") for x in line.strip().split() if "=" in x)
                    prefill_wait = float(parts.get("ms", 0))
                elif "Done · input 4,788" in line:
                    # e.g.: Done · input 4,788 · cached 0 · output 48 · TTFT 12.3s
                    for token in line.strip().split("·"):
                        token = token.strip()
                        if token.startswith("TTFT"):
                            server_ttft = token.split()[1]
    return {
        "server_prefill_gpu_ms": prefill_gpu,
        "server_prefill_wall_ms": prefill_wall,
        "server_prefill_wait_ms": prefill_wait,
        "server_ttft_str": server_ttft
    }

def request_paste5k(pid):
    prompt = R.paste(5000, 41) + "\n\nSummarize in three sentences what these excerpts are about."
    body = {"model": R.sc.MODEL_ID, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 48, "seed": 1, "stream": True, "stream_options": {"include_usage": True},
            "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False},
            **R.sc.PRESETS["greedy"]}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    start = time.monotonic_ns()
    before = disk_read_bytes(pid)
    first_ns = None
    at_first = None
    pieces = []
    usage = None
    with urllib.request.urlopen(req, timeout=3600) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            try:
                event = json.loads(line[5:])
            except Exception:
                continue
            usage = event.get("usage") or usage
            choices = event.get("choices", [])
            for choice in choices:
                if first_ns is None:
                    first_ns = time.monotonic_ns()
                    at_first = disk_read_bytes(pid)
                delta = choice.get("delta") or {}
                token = delta.get("content") or delta.get("reasoning_content") or ""
                if token:
                    pieces.append(token)
            # If choices was empty or delta didn't have token, but event was received
            if choices and first_ns is None:
                first_ns = time.monotonic_ns()
                at_first = disk_read_bytes(pid)
    after = disk_read_bytes(pid)
    if first_ns is None:
        first_ns = time.monotonic_ns()
        at_first = after
    full_text = "".join(pieces)
    return {"prompt_tokens": (usage or {}).get("prompt_tokens"),
            "completion_tokens": (usage or {}).get("completion_tokens"),
            "text": full_text,
            "text_md5": hashlib.md5(json.dumps(full_text).encode()).hexdigest(),
            "prefill_elapsed_ms": (first_ns - start) / 1e6,
            "prefill_disk_read_bytes": at_first - before,
            "prefill_start_monotonic_ns": start,
            "prefill_first_token_monotonic_ns": first_ns,
            "request_disk_read_bytes": after - before,
            "rusage_before": before,
            "rusage_first_token": at_first,
            "rusage_after": after}

def run_one(arm, rep):
    skip_repack = (arm == "B")
    label = f"{arm}{rep}"
    print(f"\n--- Starting run {label}: arm={arm} (skip_repack={skip_repack}) rep={rep} ---", flush=True)
    server = launch(label, skip_repack)
    try:
        pid = engine_pid()
        request_start_ms = time.time() * 1000.0
        result = request_paste5k(pid)
        result["request_start_ms"] = request_start_ms
        result["pid"] = pid
        result["arm"] = arm
        result["rep"] = rep
        result["label"] = label
        result["skip_repack"] = skip_repack
    finally:
        R.stop(server)

    # Parse server log metrics
    server_metrics = parse_server_log(f"{OUTDIR}/{label}-server.log")
    result.update(server_metrics)

    with open(f"{OUTDIR}/{label}-result.json", "w") as out:
        json.dump(result, out, indent=2)
    print(f"DONE {label}: client_TTFT={result['prefill_elapsed_ms']:.2f} ms | server_gpu={result.get('server_prefill_gpu_ms')} ms | md5={result['text_md5']}", flush=True)
    return result

def main():
    os.makedirs(OUTDIR, exist_ok=True)
    num_reps = REPS
    results = []
    
    # Interleaved ABAB schedule: A1, B1, A2, B2, A3, B3, A4, B4, A5, B5
    for rep in range(1, num_reps + 1):
        # Arm A: baseline (repack on)
        res_a = run_one("A", rep)
        results.append(res_a)
        time.sleep(2)
        
        # Arm B: skip-repack (repack off)
        res_b = run_one("B", rep)
        results.append(res_b)
        time.sleep(2)
        
    # Summarize results
    a_client = [r["prefill_elapsed_ms"] for r in results if r["arm"] == "A"]
    b_client = [r["prefill_elapsed_ms"] for r in results if r["arm"] == "B"]
    
    a_gpu = [r["server_prefill_gpu_ms"] for r in results if r["arm"] == "A" and r.get("server_prefill_gpu_ms") is not None]
    b_gpu = [r["server_prefill_gpu_ms"] for r in results if r["arm"] == "B" and r.get("server_prefill_gpu_ms") is not None]

    a_wall = [r["server_prefill_wall_ms"] for r in results if r["arm"] == "A" and r.get("server_prefill_wall_ms") is not None]
    b_wall = [r["server_prefill_wall_ms"] for r in results if r["arm"] == "B" and r.get("server_prefill_wall_ms") is not None]

    print("\n================ BENCHMARK SUMMARY ================", flush=True)
    print(f"Arm A (Baseline, repack enabled) [n={len(a_client)}]:", flush=True)
    print(f"  Client TTFT ms: {[round(x, 2) for x in a_client]}", flush=True)
    print(f"  Client TTFT median: {statistics.median(a_client):.2f} ms | spread: {max(a_client) - min(a_client):.2f} ms", flush=True)
    if a_gpu:
        print(f"  Server GPU compute median: {statistics.median(a_gpu):.2f} ms | spread: {max(a_gpu) - min(a_gpu):.2f} ms", flush=True)
    if a_wall:
        print(f"  Server prefill wall median: {statistics.median(a_wall):.2f} ms | spread: {max(a_wall) - min(a_wall):.2f} ms", flush=True)

    print(f"\nArm B (Skip-repack, GPU dispatch skipped) [n={len(b_client)}]:", flush=True)
    print(f"  Client TTFT ms: {[round(x, 2) for x in b_client]}", flush=True)
    print(f"  Client TTFT median: {statistics.median(b_client):.2f} ms | spread: {max(b_client) - min(b_client):.2f} ms", flush=True)
    if b_gpu:
        print(f"  Server GPU compute median: {statistics.median(b_gpu):.2f} ms | spread: {max(b_gpu) - min(b_gpu):.2f} ms", flush=True)
    if b_wall:
        print(f"  Server prefill wall median: {statistics.median(b_wall):.2f} ms | spread: {max(b_wall) - min(b_wall):.2f} ms", flush=True)

    delta_client = statistics.median(a_client) - statistics.median(b_client)
    print(f"\nDelta Client TTFT (A - B median): {delta_client:.2f} ms ({delta_client/1000.0:.3f} s)", flush=True)
    if a_gpu and b_gpu:
        delta_gpu = statistics.median(a_gpu) - statistics.median(b_gpu)
        print(f"Delta Server GPU Compute (A - B median): {delta_gpu:.2f} ms ({delta_gpu/1000.0:.3f} s)", flush=True)
    if a_wall and b_wall:
        delta_wall = statistics.median(a_wall) - statistics.median(b_wall)
        print(f"Delta Server Prefill Wall (A - B median): {delta_wall:.2f} ms ({delta_wall/1000.0:.3f} s)", flush=True)

    # Check identity
    a_md5s = set(r["text_md5"] for r in results if r["arm"] == "A")
    b_md5s = set(r["text_md5"] for r in results if r["arm"] == "B")
    print(f"\nArm A MD5s: {a_md5s} (Expected: {EXPECTED_BASELINE_MD5} -> {'MATCH' if a_md5s == {EXPECTED_BASELINE_MD5} else 'MISMATCH'})", flush=True)
    print(f"Arm B MD5s: {b_md5s} (Identity: {'MATCH' if b_md5s == {EXPECTED_BASELINE_MD5} else 'MISMATCH'})", flush=True)
    
    # Write CSV
    csv_path = f"{OUTDIR}/s3a_raw_timings.csv"
    with open(csv_path, "w") as f:
        f.write("label,arm,rep,skip_repack,client_ttft_ms,server_prefill_wall_ms,server_prefill_gpu_ms,server_prefill_wait_ms,prefill_disk_read_bytes,prompt_tokens,completion_tokens,text_md5\n")
        for r in results:
            f.write(f"{r['label']},{r['arm']},{r['rep']},{r['skip_repack']},{r['prefill_elapsed_ms']:.4f},{r.get('server_prefill_wall_ms')},{r.get('server_prefill_gpu_ms')},{r.get('server_prefill_wait_ms')},{r['prefill_disk_read_bytes']},{r['prompt_tokens']},{r['completion_tokens']},{r['text_md5']}\n")
    print(f"Timings saved to {csv_path}", flush=True)

if __name__ == "__main__":
    main()
