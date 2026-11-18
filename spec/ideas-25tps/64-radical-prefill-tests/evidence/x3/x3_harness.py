#!/usr/bin/env python3
"""Spec 63 E1: two fresh-server paste5k requests, process rusage + engine ledger."""
import ctypes
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.request

EVIDENCE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/Users/zayaantaha/.kaplumba/dev/wt-64a"
BIN = ROOT + "/build-wt-64a/splash"
PORT = 19641
sys.path.insert(0, "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/evidence/p2-r9b/model")
import run as R

# Same launcher/model/prompt construction as the accepted spec 58 identity.
R.BASEBIN = BIN
R.PORT = PORT
R.WT = ROOT
R.sc.ROOT = ROOT
R.sc.BIN = BIN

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

def launch(label, trace):
    env = dict(os.environ, PYTHONPATH=ROOT, **R.sc.ENGINE_ENV)
    env["SPLASH_LOAD_TRACE"] = "1"
    env["SPLASH_E1_LEDGER"] = "0"
    if trace:
        env["SPLASH_OP_TRACE"] = f"{EVIDENCE}/{label}-optrace.jsonl"
    env["SPLASH_T1_SERVER_LOG"] = f"{EVIDENCE}/{label}-server.log"
    args = [R.sc.PY, "-m", "server.server", R.sc.MODEL_DIR, "--model", R.sc.MODEL_ID,
            "--port", str(PORT), "--binary", BIN, "--expert-memory", "9200M",
            "--ple-memory", "25165824", "--max-context", "16384", "--kv-format", "int8",
            "--state-format", "fp32", "--verify-rows", "all"]
    R.modellock.acquire(who=f"e1-{label}")
    try:
        server = subprocess.Popen(["caffeinate", "-ims"] + args, cwd=ROOT, env=env,
                                  stdout=open(env["SPLASH_T1_SERVER_LOG"], "w"), stderr=subprocess.STDOUT,
                                  start_new_session=True)
        deadline = time.time() + 900
        while time.time() < deadline:
            try:
                if R.get("/status").get("ready"):
                    return server
            except Exception:
                pass
            if server.poll() is not None:
                raise RuntimeError(f"server exited rc={server.returncode}: {open(env['SPLASH_T1_SERVER_LOG'], errors='replace').read()[-1200:]}")
            time.sleep(2)
        raise TimeoutError("server load exceeded 900s")
    except BaseException:
        R.modellock.release()
        raise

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
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                token = delta.get("content") or delta.get("reasoning_content")
                if token:
                    if first_ns is None:
                        first_ns = time.monotonic_ns()
                        at_first = disk_read_bytes(pid)
                    pieces.append(token)
    after = disk_read_bytes(pid)
    if first_ns is None:
        raise RuntimeError("stream ended without visible output")
    return {"prompt_tokens": (usage or {}).get("prompt_tokens"), "completion_tokens": (usage or {}).get("completion_tokens"),
            "text": "".join(pieces), "text_md5": hashlib.md5(json.dumps("".join(pieces)).encode()).hexdigest(),
            "prefill_elapsed_ms": (first_ns - start) / 1e6, "prefill_disk_read_bytes": at_first - before,
            "prefill_start_monotonic_ns": start, "prefill_first_token_monotonic_ns": first_ns,
            "request_disk_read_bytes": after - before, "rusage_before": before, "rusage_first_token": at_first,
            "rusage_after": after}

def run(label, trace):
    server = launch(label, trace)
    try:
        pid = engine_pid()
        trace_path = f"{EVIDENCE}/{label}-optrace.jsonl"
        if trace:
            open(trace_path, "w").close()  # drop warmup dispatches
        request_start_ms = time.time() * 1000.0
        result = request_paste5k(pid)
        result["request_start_ms"] = request_start_ms
        result["pid"] = pid
        result["label"] = label
        with open(f"{EVIDENCE}/{label}-result.json", "w") as out:
            json.dump(result, out, indent=2)
        print("E1_RESULT " + json.dumps({k: v for k, v in result.items() if k != "text"}, sort_keys=True), flush=True)
    finally:
        R.stop(server)

if __name__ == "__main__":
    trace = sys.argv[1] == "trace"
    run(sys.argv[2], trace)
