#!/usr/bin/env python3
"""Spec 62 T9 installed-launcher E2E timing harness."""
import hashlib, importlib.machinery, importlib.util, json, os, sys, time, urllib.request

LAUNCHER = os.path.expanduser("~/.kaplumba/bin/splash-chat")
PORT = int(os.environ.get("SPLASH_T9_PORT", "18962"))
OUT = os.environ["SPLASH_T9_OUT"]
TAG = os.environ["SPLASH_T9_TAG"]
start_ns = time.monotonic_ns()
loader = importlib.machinery.SourceFileLoader("splash_chat_launcher", LAUNCHER)
spec = importlib.util.spec_from_loader(loader.name, loader)
launcher = importlib.util.module_from_spec(spec)
loader.exec_module(launcher)
print("LAUNCHER_CONFIG " + json.dumps({"ROOT": launcher.ROOT, "BIN": launcher.BIN,
    "poll_interval_seconds": 0.1, "ENGINE_ENV": launcher.ENGINE_ENV}, sort_keys=True), flush=True)
launcher.LOG = os.path.join(OUT, TAG + ".server.log")
srv = None
try:
    srv = launcher.start_server(PORT, 16384)
    ready_ns = time.monotonic_ns()
    prompt = ("In about forty words, explain why the sky appears blue during the day "
              "and red near sunset. Use plain language and one simple analogy.")
    body = {"model": launcher.MODEL_ID, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 64, "stream": True, "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False}, **launcher.PRESETS["nothink"],
        "reasoning_effort": "none"}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    answer = []; first_ns = None
    with urllib.request.urlopen(req, timeout=3600) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            event = json.loads(line[5:])
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                token = delta.get("reasoning_content") or delta.get("content")
                if token:
                    if first_ns is None: first_ns = time.monotonic_ns()
                    answer.append(token)
    if first_ns is None: raise RuntimeError("stream ended without visible token")
    text = "".join(answer)
    result = {"tag": TAG, "launch_to_ready_ms": (ready_ns-start_ns)/1e6,
        "launch_to_first_token_ms": (first_ns-start_ns)/1e6,
        "ready_to_first_token_ms": (first_ns-ready_ns)/1e6,
        "first_answer_md5": hashlib.md5(text.encode()).hexdigest(), "answer_chars": len(text)}
    with open(os.path.join(OUT, TAG + ".result.json"), "w") as f: json.dump(result, f, indent=2)
    print("T9E2E_RESULT " + json.dumps(result, sort_keys=True), flush=True)
finally:
    launcher.stop_server(srv)
