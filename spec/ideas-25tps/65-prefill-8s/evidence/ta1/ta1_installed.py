#!/usr/bin/env python3
import ctypes
import csv
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request

# T-A1 on the INSTALLED build (splash-chat launcher config, ~/.kaplumba/bin/stack/splash, 2026-11-19 18:03).
OUT = os.path.dirname(os.path.abspath(__file__)) + "/runs"
PORT = 19654
SUFFIX = "\n\nSummarize in three sentences what these excerpts are about."

sys.path.insert(0, "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/evidence/p2-r9b/model")
import run as R

R.PORT = PORT
ROOT = R.sc.ROOT
BIN = R.sc.BIN
assert BIN.endswith("/.kaplumba/bin/stack/splash"), BIN

libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
proc_pid_rusage = libproc.proc_pid_rusage
proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
proc_pid_rusage.restype = ctypes.c_int


def disk_read_bytes(pid):
    info = ctypes.create_string_buffer(512)
    if proc_pid_rusage(pid, 4, info) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage failed")
    return ctypes.c_uint64.from_buffer(info, 144).value


def engine_pid():
    out = subprocess.run(["pgrep", "-f", "^[^ ]*/splash serve-native"], capture_output=True, text=True)
    pids = [int(x) for x in out.stdout.split()]
    if len(pids) != 1:
        raise RuntimeError("expected one serve-native PID, found %r" % pids)
    return pids[0]


def swap_mib():
    line = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True).stdout
    used = line.split("used =", 1)[1].split("M", 1)[0].strip()
    return float(used)


def memory_note():
    top = subprocess.run(["top", "-l", "1", "-n", "0"], capture_output=True, text=True).stdout
    phys = next((line for line in top.splitlines() if "PhysMem:" in line), "")
    ps = subprocess.run(["ps", "-axo", "pid,etime,command"], capture_output=True, text=True).stdout
    jobs = [line for line in ps.splitlines() if ("gpujob" in line or "serve-native" in line or "/splash " in line)]
    return phys, jobs


def sum_prefill(log_path, input_tokens=None):
    sums = {"prefill_chunk_gpu_compute": 0.0,
            "prefill_chunk_wall": 0.0,
            "prefill_chunk_expert_wait": 0.0}
    counts = {key: 0 for key in sums}
    started = False
    with open(log_path, "r", errors="replace") as f:
        for line in f:
            if "Started · input" in line:
                started = True
                continue
            if "Done · input" in line:
                started = False
            if started:
                for key in sums:
                    if "phase=" + key in line:
                        parts = dict(x.split("=", 1) for x in line.strip().split() if "=" in x)
                        sums[key] += float(parts.get("ms", 0))
                        counts[key] += 1
    return sums, counts


def parse_op_trace(log_path):
    result = {}
    if not os.path.exists(log_path):
        return result
    text = open(log_path, "r", errors="replace").read()
    for line in text.splitlines():
        low = line.lower()
        if "op_trace" not in low and "op trace" not in low:
            continue
        if "attention" in low:
            result["attention_line"] = line
        elif "dense" in low:
            result["dense_line"] = line
        elif "expert" in low:
            result["expert_line"] = line
        elif "repack" in low:
            result["repack_line"] = line
    return result


def launch(label, bin_path, op_trace=False, extra_env=None):
    used = swap_mib()
    if used > 3072:
        raise RuntimeError("swap used %.2f MiB exceeds 3072 MiB stop threshold" % used)
    phys, jobs = memory_note()
    swap_log = OUT + "/swap-load.txt"
    with open(swap_log, "a") as f:
        f.write("label=%s swap_used_MiB=%.2f phys=%s jobs=%s\n" % (label, used, phys, " | ".join(jobs)))

    wrapper = OUT + "/time-wrapper.sh"
    time_log = OUT + "/%s.time.txt" % label
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("SPLASH_"):
            del env[key]
    env.update(extra_env or {})
    env["PYTHONPATH"] = ROOT
    env["SPLASH_T1_SERVER_LOG"] = OUT + "/%s-server.log" % label
    env["TA1_REAL_BIN"] = bin_path
    env["TA1_TIME_LOG"] = time_log

    env.update(R.sc.ENGINE_ENV)
    env["SPLASH_TYPEAHEAD"] = "1"          # as splash-chat start_server (typeahead default on)
    env["SPLASH_SPLIT_INVARIANT"] = "1"
    if op_trace:
        env["SPLASH_OP_TRACE"] = "1"

    args = [R.sc.PY, "-m", "server.server", R.sc.MODEL_DIR, "--model", R.sc.MODEL_ID,
            "--port", str(PORT), "--binary", wrapper,
            "--expert-memory", "6000M", "--ple-memory", "25165824",
            "--max-context", "16384", "--kv-format", "int8",
            "--state-format", "fp32", "--verify-rows", "auto"]
    R.modellock.acquire(who="ta1-" + label)
    server_log = OUT + "/%s-server.log" % label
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
                raise RuntimeError("server exited rc=%s: %s" % (server.returncode, open(server_log, errors="replace").read()[-1200:]))
            time.sleep(2)
        raise TimeoutError("server load exceeded 900s")
    except BaseException:
        R.modellock.release()
        raise


def request(prompt, pid):
    body = {"model": R.sc.MODEL_ID,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 48, "seed": 1, "stream": True,
            "stream_options": {"include_usage": True},
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
            **R.sc.PRESETS["greedy"]}
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT,
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.monotonic_ns()
    before = disk_read_bytes(pid)
    first = None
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
                if first is None:
                    first = time.monotonic_ns()
                    at_first = disk_read_bytes(pid)
                delta = choice.get("delta") or {}
                token = delta.get("content") or delta.get("reasoning_content") or ""
                if token:
                    pieces.append(token)
    after = disk_read_bytes(pid)
    if first is None:
        first = time.monotonic_ns()
        at_first = after
    text = "".join(pieces)
    return {
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "completion_tokens": (usage or {}).get("completion_tokens"),
        "text": text,
        "text_md5": hashlib.md5(text.encode("utf-8")).hexdigest(),
        "ttft_ms": (first - start) / 1e6,
        "prefill_disk_read_bytes": at_first - before,
        "request_disk_read_bytes": after - before,
    }


def run_one(label, bin_path, prompt, op_trace=False):
    server = launch(label, bin_path, op_trace)
    try:
        pid = engine_pid()
        result = request(prompt, pid)
        result["pid"] = pid
        result["label"] = label
    finally:
        R.stop(server)
    sums, counts = sum_prefill(OUT + "/%s-server.log" % label)
    result.update({
        "gpu_compute_ms": sums["prefill_chunk_gpu_compute"],
        "wall_ms": sums["prefill_chunk_wall"],
        "expert_wait_ms": sums["prefill_chunk_expert_wait"],
        "gpu_compute_chunks": counts["prefill_chunk_gpu_compute"],
        "wall_chunks": counts["prefill_chunk_wall"],
        "expert_wait_chunks": counts["prefill_chunk_expert_wait"],
    })
    if op_trace:
        result["op_trace"] = parse_op_trace(OUT + "/%s-server.log" % label)
    with open(OUT + "/%s-result.json" % label, "w") as f:
        json.dump(result, f, indent=2)
    print("DONE %s input=%s ttft=%.2f ms md5=%s" %
          (label, result["prompt_tokens"], result["ttft_ms"], result["text_md5"]), flush=True)
    return result


def make_wrapper():
    os.makedirs(OUT, exist_ok=True)
    wrapper = OUT + "/time-wrapper.sh"
    with open(wrapper, "w") as f:
        f.write("#!/bin/sh\nexec /usr/bin/time -l -o \"$TA1_TIME_LOG\" \"$TA1_REAL_BIN\" \"$@\"\n")
    os.chmod(wrapper, 0o755)


def probe_16k():
    N = 16700
    prompt = R.paste(N, 41) + SUFFIX
    label = "probe16k"
    result = run_one(label, BIN, prompt)
    if result["prompt_tokens"] is None or result["prompt_tokens"] + 48 > 16384:
        raise RuntimeError("16k probe rejected or too large: prompt_tokens=%s" % result["prompt_tokens"])
    print("16k ACCEPTED N=%d prompt_tokens=%d" % (N, result["prompt_tokens"]), flush=True)
    return N


def main():
    make_wrapper()
    N16 = int(os.environ.get("TA1_N16", "0")) or probe_16k()
    prompts = {
        "2k": R.paste(2100, 41) + SUFFIX,
        "paste5k": R.paste(5000, 41) + SUFFIX,
        "8k": R.paste(8400, 41) + SUFFIX,
        "12k": R.paste(12500, 41) + SUFFIX,
        "16k": R.paste(N16, 41) + SUFFIX,
    }
    schedules = [
        ["2k", "paste5k", "8k", "12k", "16k"],
        ["8k", "16k", "2k", "12k", "paste5k"],
        ["12k", "paste5k", "16k", "2k", "8k"],
    ]
    all_results = []
    for round_no, names in enumerate(schedules, 1):
        for name in names:
            all_results.append(run_one("inst-r%d-%s" % (round_no, name),
                                       BIN, prompts[name]))
            time.sleep(2)

    for name in ("8k", "16k"):
        all_results.append(run_one("inst-optrace-%s" % name,
                                   BIN, prompts[name], op_trace=True))
        time.sleep(2)

    csv_path = OUT + "/results.csv"
    fields = ["label", "prompt_tokens", "completion_tokens", "ttft_ms",
              "text_md5", "gpu_compute_ms", "wall_ms", "expert_wait_ms",
              "prefill_disk_read_bytes", "request_disk_read_bytes",
              "gpu_compute_chunks", "wall_chunks", "expert_wait_chunks"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for result in all_results:
            writer.writerow({key: result.get(key) for key in fields})


if __name__ == "__main__":
    main()
