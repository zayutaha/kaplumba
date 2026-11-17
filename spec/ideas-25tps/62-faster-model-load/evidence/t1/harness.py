#!/usr/bin/env python3
"""One splash-chat-equivalent streaming request, with startup timing."""

import importlib.util
import importlib.machinery
import json
import os
import sys
import time
import urllib.request

ROOT = "/Users/zayaantaha/.kaplumba/dev/wt-62"
LAUNCHER = os.path.expanduser("~/.kaplumba/bin/splash-chat")
BUILD = os.path.join(ROOT, "build-62")
PORT = int(os.environ.get("SPLASH_T1_PORT", "18862"))

start_ns = time.monotonic_ns()


def trace_phase(name, duration_ms=0.0):
    if os.environ.get("SPLASH_LOAD_TRACE") == "1":
        elapsed = (time.monotonic_ns() - start_ns) / 1e6
        sys.stderr.write(
            f"SPLASH_LOAD_TRACE phase={name} ts_ms={elapsed:.3f} ms={duration_ms:.3f}\n"
        )
        sys.stderr.flush()


loader = importlib.machinery.SourceFileLoader("splash_chat_launcher", LAUNCHER)
spec = importlib.util.spec_from_loader(loader.name, loader)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
launcher.ROOT = ROOT
launcher.BIN = os.path.join(BUILD, "splash")
launcher.LOG = os.environ.get(
    "SPLASH_T1_SERVER_LOG",
    "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/62-faster-model-load/evidence/t1/server.log",
)
srv = None
try:
    trace_phase("process_exec", (time.monotonic_ns() - start_ns) / 1e6)
    srv = launcher.start_server(PORT, 16384)
    ready_ns = time.monotonic_ns()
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
        **launcher.PRESETS["nothink"],
        "reasoning_effort": "none",
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    first_token_ns = None
    first_text = None
    request_start_ns = time.monotonic_ns()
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
                    first_token_ns = time.monotonic_ns()
                    first_text = token_text
                    break
            if first_token_ns is not None:
                break
    if first_token_ns is None:
        raise RuntimeError("stream ended without a visible token")
    trace_phase("first_prefill", (first_token_ns - request_start_ns) / 1e6)
    print(
        "SPLASH_T1_RESULT "
        + json.dumps(
            {
                "launch_to_ready_ms": (ready_ns - start_ns) / 1e6,
                "launch_to_first_token_ms": (first_token_ns - start_ns) / 1e6,
                "ready_to_first_token_ms": (first_token_ns - ready_ns) / 1e6,
                "request_to_first_token_ms": (first_token_ns - request_start_ns) / 1e6,
                "first_text": first_text,
            },
            sort_keys=True,
        ),
        flush=True,
    )
finally:
    launcher.stop_server(srv)
