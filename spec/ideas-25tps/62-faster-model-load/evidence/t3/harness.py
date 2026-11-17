#!/usr/bin/env python3
"""One launcher-equivalent deterministic answer for spec 62 T3."""
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import sys
import time
import urllib.request

ROOT = "/Users/zayaantaha/.kaplumba/dev/wt-62"
LAUNCHER = os.path.expanduser("~/.kaplumba/bin/splash-chat")
EVIDENCE = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/62-faster-model-load/evidence/t3"
T2_HARNESS = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/62-faster-model-load/evidence/t2/harness.py"
PASTE_RUN = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/bench/run.py"

tag, scenario = sys.argv[1:3]
port = 18870
start_ns = time.monotonic_ns()
loader = importlib.machinery.SourceFileLoader("splash_chat_launcher", LAUNCHER)
spec = importlib.util.spec_from_loader(loader.name, loader)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
launcher.ROOT = ROOT
time_engine = tag.endswith("-time")
launcher.BIN = (f"{EVIDENCE}/time-splash.sh" if time_engine else os.path.join(ROOT, "build-62", "splash"))
launcher.ENGINE_ENV["SPLASH_LOAD_TRACE"] = "1"
launcher.LOG = f"{EVIDENCE}/{tag}.server.log"
print("T3_ENGINE_BINARY", launcher.BIN, flush=True)
if time_engine:
    import signal
    import subprocess
    def stop_server_time(srv):
        if not srv or srv.poll() is not None:
            return
        children = subprocess.run(["pgrep", "-P", str(srv.pid)], capture_output=True, text=True).stdout.split()
        print("T3_TIME_STOP", srv.pid, children, flush=True)
        if children:
            os.kill(int(children[-1]), signal.SIGTERM)
            try:
                srv.wait(timeout=90)
                return
            except subprocess.TimeoutExpired:
                pass
        os.killpg(srv.pid, signal.SIGTERM)
        try:
            srv.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(srv.pid, signal.SIGKILL)
            srv.wait(timeout=30)
    launcher.stop_server = stop_server_time

if scenario in ("paste5k", "paste8k"):
    sys.path.insert(0, os.path.dirname(PASTE_RUN))
    import run as paste_harness
    tokens, salt = (5000, 101) if scenario == "paste5k" else (8000, 201)
    prompt = paste_harness.paste(tokens, salt)
    max_tokens, seed = 2, 4 if scenario == "paste5k" else 5
else:
    prompt = ("In about forty words, explain why the sky appears blue during the day "
              "and red near sunset. Use plain language and one simple analogy.")
    max_tokens, seed = 64, 1

srv = None
try:
    srv = launcher.start_server(port, 16384)
    ready_ns = time.monotonic_ns()
    body = {
        "model": launcher.MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        **launcher.PRESETS["greedy"],
        "reasoning_effort": "none",
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    answer = []
    first_token_ns = None
    ttft_ns = None
    with urllib.request.urlopen(request, timeout=3600) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                value = delta.get("reasoning_content") or delta.get("content")
                if value:
                    if first_token_ns is None:
                        first_token_ns = time.monotonic_ns()
                        ttft_ns = first_token_ns - ready_ns
                    answer.append(value)
    if first_token_ns is None:
        raise RuntimeError("stream ended without visible token")
    full_answer = "".join(answer)
    result = {
        "tag": tag,
        "scenario": scenario,
        "launch_to_first_token_ms": (first_token_ns - start_ns) / 1e6,
        "ready_to_first_token_ms": ttft_ns / 1e6,
        "first_answer_md5": hashlib.md5(full_answer.encode()).hexdigest(),
        "answer_chars": len(full_answer),
    }
    path = f"{EVIDENCE}/{tag}.result.json"
    with open(path, "w") as out:
        json.dump(result, out, indent=2)
    with open(f"{EVIDENCE}/{tag}.md5", "w") as out:
        out.write(result["first_answer_md5"] + "  " + tag + "\n")
    print("T3_RESULT " + json.dumps(result, sort_keys=True), flush=True)
finally:
    if os.environ.get("SPLASH_WARMUP_DEFERRED") == "1":
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            try:
                log_text = open(launcher.LOG, errors="replace").read()
                if ("warmup_maximum_prefill_deferred_elapsed" in log_text or
                        "deferred maximum prefill warmup failed:" in log_text):
                    break
            except OSError:
                pass
            time.sleep(0.2)
    launcher.stop_server(srv)
    try:
        log = open(launcher.LOG, errors="replace").read()
        lines = [line for line in log.splitlines() if "peak memory footprint" in line or "maximum resident set size" in line]
        with open(f"{EVIDENCE}/{tag}.footprint.txt", "w") as out:
            out.write("\n".join(lines) + "\n")
    except OSError:
        pass
