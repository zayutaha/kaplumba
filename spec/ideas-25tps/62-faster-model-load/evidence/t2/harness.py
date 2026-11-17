#!/usr/bin/env python3
"""Measure one launcher-equivalent deterministic streaming answer and startup."""

import importlib.machinery
import importlib.util
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = "/Users/zayaantaha/.kaplumba/dev/wt-62"
LAUNCHER = os.path.expanduser("~/.kaplumba/bin/splash-chat")
PORT = int(os.environ.get("SPLASH_T2_PORT", "18862"))
start_ns = time.monotonic_ns()
marks = {"harness_start": start_ns}
poll_intervals = []
ready_polls = []

loader = importlib.machinery.SourceFileLoader("splash_chat_launcher", LAUNCHER)
spec = importlib.util.spec_from_loader(loader.name, loader)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
launcher.ROOT = ROOT
launcher.BIN = os.path.join(ROOT, "build-62", "splash")
tag = os.environ.get("SPLASH_T2_TAG", "run")
evidence = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/62-faster-model-load/evidence/t2"
launcher.LOG = f"{evidence}/{tag}.server.log"

real_popen = subprocess.Popen
real_ready = launcher.ready
real_sleep = launcher.time.sleep
watch_stop = threading.Event()

def timed_popen(*args, **kwargs):
    marks["spawn_call"] = time.monotonic_ns()
    proc = real_popen(*args, **kwargs)
    marks["spawn_return"] = time.monotonic_ns()
    marks["server_pid"] = proc.pid
    return proc

def timed_ready(port):
    now = time.monotonic_ns()
    if "first_ready_poll" not in marks:
        marks["first_ready_poll"] = now
    result = real_ready(port)
    end = time.monotonic_ns()
    marks["last_ready_poll"] = end
    ready_polls.append({"duration_ms": (end - now) / 1e6, "ready": result})
    try:
        with open(launcher.LOG, "r") as log:
            line = log.readline()
        if line and "first_server_line" not in marks:
            marks["first_server_line"] = time.monotonic_ns()
            marks["first_server_line_value"] = line.rstrip("\n")
    except OSError:
        pass
    return result

def timed_sleep(seconds):
    before = time.monotonic_ns()
    real_sleep(seconds)
    after = time.monotonic_ns()
    poll_intervals.append((after - before) / 1e6)

subprocess.Popen = timed_popen
launcher.ready = timed_ready
launcher.time.sleep = timed_sleep
srv = None
def watch_first_server_line():
    while not watch_stop.is_set():
        try:
            with open(launcher.LOG, "r") as log:
                line = log.readline()
            if line:
                marks["first_server_line"] = time.monotonic_ns()
                marks["first_server_line_value"] = line.rstrip("\n")
                return
        except OSError:
            pass
        real_sleep(0.005)

watcher = threading.Thread(target=watch_first_server_line, daemon=True)
watcher.start()
try:
    srv = launcher.start_server(PORT, 16384)
    marks["ready"] = time.monotonic_ns()
    watch_stop.set()
    watcher.join(timeout=1)
    # First log output approximates interpreter/server entry; poll the launcher's
    # own log without changing its readiness polling cadence.
    first_line = marks.get("first_server_line_value", "")

    prompt = (
        "In about forty words, explain why the sky appears blue during the day "
        "and red near sunset. Use plain language and one simple analogy."
    )
    body = {
        "model": launcher.MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 64,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        **launcher.PRESETS["greedy"],
        "reasoning_effort": "none",
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    answer = []
    first_token_ns = None
    with urllib.request.urlopen(request, timeout=3600) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                token_text = delta.get("reasoning_content") or delta.get("content")
                if token_text:
                    if first_token_ns is None:
                        first_token_ns = time.monotonic_ns()
                    answer.append(token_text)
    if first_token_ns is None:
        raise RuntimeError("stream ended without a visible token")
    full_answer = "".join(answer)
    digest = hashlib.md5(full_answer.encode("utf-8")).hexdigest()
    with open(f"{evidence}/{tag}.md5", "w") as out:
        out.write(digest + "  " + tag + "\n")
    elapsed = lambda key: (marks[key] - start_ns) / 1e6 if key in marks else None
    print("SPLASH_T2_RESULT " + json.dumps({
        "tag": tag,
        "launch_to_ready_ms": elapsed("ready"),
        "launch_to_first_token_ms": (first_token_ns - start_ns) / 1e6,
        "ready_to_first_token_ms": (first_token_ns - marks["ready"]) / 1e6,
        "server_spawn_call_ms": elapsed("spawn_call"),
        "spawn_call_to_return_ms": (marks["spawn_return"] - marks["spawn_call"]) / 1e6,
        "spawn_to_first_ready_poll_ms": (marks["first_ready_poll"] - marks["spawn_return"]) / 1e6,
        "spawn_to_first_server_line_ms": (marks["first_server_line"] - marks["spawn_return"]) / 1e6 if "first_server_line" in marks else None,
        "port_wait_after_first_poll_ms": (marks["ready"] - marks["first_ready_poll"]) / 1e6,
        "poll_intervals_ms": poll_intervals,
        "ready_poll_calls": ready_polls,
        "first_server_line_observed_ms": elapsed("first_server_line"),
        "first_server_line": first_line.rstrip("\\n"),
        "first_answer_md5": digest,
        "answer_chars": len(full_answer),
    }, sort_keys=True), flush=True)
finally:
    watch_stop.set()
    watcher.join(timeout=1)
    subprocess.Popen = real_popen
    launcher.ready = real_ready
    launcher.time.sleep = real_sleep
    launcher.stop_server(srv)
