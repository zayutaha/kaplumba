#!/usr/bin/env python3
"""One fresh splash-chat server for spec 62 T6 measurements."""
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import random
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = "/Users/zayaantaha/.kaplumba/dev/wt-62"
EVIDENCE = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/62-faster-model-load/evidence/t8"
RUN_BENCH = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/bench/run.py"
TAG, MODE = sys.argv[1:3]
PORT = 18876
start_ns = time.monotonic_ns()

loader = importlib.machinery.SourceFileLoader("splash_chat_launcher", os.path.expanduser("~/.kaplumba/bin/splash-chat"))
spec = importlib.util.spec_from_loader(loader.name, loader)
launcher = importlib.util.module_from_spec(spec)
loader.exec_module(launcher)
launcher.ROOT = ROOT
launcher.BIN = EVIDENCE + "/time-splash.sh"
launcher.LOG = EVIDENCE + "/" + TAG + ".server.log"

def stop_time_server(srv):
    if not srv or srv.poll() is not None:
        return
    # The launcher starts lockf -> server. Signal that server process so it
    # shuts down its engine wrapper cleanly and /usr/bin/time writes its report.
    children = subprocess.run(["pgrep", "-P", str(srv.pid)], capture_output=True, text=True).stdout.split()
    if children:
        os.kill(int(children[-1]), signal.SIGTERM)
        try:
            srv.wait(timeout=90)
            return
        except subprocess.TimeoutExpired:
            pass
    # Keep shutdown bounded to this launcher-owned process group.
    os.killpg(srv.pid, signal.SIGTERM)
    try:
        srv.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(srv.pid, signal.SIGKILL)
        srv.wait(timeout=30)

launcher.stop_server = stop_time_server
sys.path.insert(0, os.path.dirname(RUN_BENCH))
import run as bench

def stream(srv, messages, seed, max_tokens):
    body = {
        "model": launcher.MODEL_ID,
        "messages": messages,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        **launcher.PRESETS["greedy"],
        "reasoning_effort": "none",
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    req_start = time.monotonic_ns()
    first = None
    answer = []
    usage = None
    with urllib.request.urlopen(req, timeout=3600) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            try:
                event = json.loads(line[5:])
            except ValueError:
                continue
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                value = delta.get("content") or delta.get("reasoning_content")
                if value:
                    if first is None:
                        first = time.monotonic_ns()
                    answer.append(value)
    if first is None:
        raise RuntimeError("stream ended without visible token")
    text = "".join(answer)
    return {
        "ttft_ms": (first - req_start) / 1e6,
        "first_token_ns": first,
        "answer_done_ns": time.monotonic_ns(),
        "text": text,
        "md5": hashlib.md5(text.encode("utf-8")).hexdigest(),
        "chars": len(text),
        "completion_tokens": (usage or {}).get("completion_tokens"),
    }

def prompt_short():
    return "Name the planets of the solar system in order."

def prompt_mid():
    return bench.paste(600, 31) + "\n\nDescribe in detail, as a numbered list, what each of these excerpts does."

def prompt_paste(tokens, salt):
    return bench.paste(tokens, salt) + "\n\nSummarize in three sentences what these excerpts are about."

CHAT = [
    "Write a one-paragraph explanation of how a log-structured merge tree works.",
    "Compare it with a B-tree in two sentences.",
    "Give a tiny Rust struct for a key-value store API.",
    "List three failure modes to test.",
]
FOLLOW = [
    "Thanks. In two sentences, which of those points matters most for a single-user desktop app, and why?",
    "Good. Now give one concrete example with real numbers, and mention what could go wrong with it in practice.",
]

srv = None
try:
    srv = launcher.start_server(PORT, 16384)
    ready_ns = time.monotonic_ns()
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/status", timeout=5) as response:
        warmup_status = json.loads(response.read())
    rows = []
    first_token_ns = None
    def one(name, messages, seed, n):
        global first_token_ns
        result = stream(srv, messages, seed, n)
        if first_token_ns is None:
            first_token_ns = result["first_token_ns"]
        rows.append({"name": name, **{k: v for k, v in result.items() if k != "text"}})
        return result

    if MODE == "short":
        one("short", [{"role": "user", "content": prompt_short()}], 1, 48)
    elif MODE in ("paste5k_first", "paste8k_first", "paste5k_full_first", "paste8k_full_first"):
        tokens, salt, seed = (5000, 101, 4) if MODE in ("paste5k_first", "paste5k_full_first") else (8000, 201, 5)
        content = bench.paste(tokens, salt)
        if MODE.endswith("_full_first"):
            tokens, salt = (5000, 41) if MODE == "paste5k_full_first" else (8000, 42)
            content = prompt_paste(tokens, salt)
        one(MODE, [{"role": "user", "content": content}], seed, 48)
    elif MODE == "followup":
        follow_messages = [{"role": "user", "content": bench.paste(420, 7001) + "\n\nSummarize in three bullet points."}]
        ans = one("followup_turn1", follow_messages, 1, 48)
        follow_messages.append({"role": "assistant", "content": ans["text"]})
        follow_messages.append({"role": "user", "content": FOLLOW[0]})
        ans = one("followup_turn2", follow_messages, 2, 24)
        follow_messages.append({"role": "assistant", "content": ans["text"]})
        follow_messages.append({"role": "user", "content": FOLLOW[1]})
        one("followup_turn3", follow_messages, 3, 24)
    elif MODE == "identity":
        one("short", [{"role": "user", "content": prompt_short()}], 1, 48)
        chat_messages, chat_answers = [], []
        for i, user_text in enumerate(CHAT, 1):
            chat_messages.append({"role": "user", "content": user_text})
            ans = one(f"chat4_turn{i}", chat_messages, 1, 48)
            chat_answers.append(ans["text"])
            chat_messages.append({"role": "assistant", "content": ans["text"]})
        rows.append({"name": "chat4_combined", "md5": hashlib.md5(json.dumps(chat_answers).encode()).hexdigest(),
                     "chars": sum(map(len, chat_answers)), "turns": 4})
        one("mid", [{"role": "user", "content": prompt_mid()}], 1, 48)
        one("paste5k", [{"role": "user", "content": prompt_paste(5000, 41)}], 4, 48)
        one("paste8k", [{"role": "user", "content": prompt_paste(8000, 42)}], 5, 48)
        follow_messages = [{"role": "user", "content": bench.paste(420, 7001) + "\n\nSummarize in three bullet points."}]
        ans = one("followup_turn1", follow_messages, 1, 48)
        follow_messages.append({"role": "assistant", "content": ans["text"]})
        follow_messages.append({"role": "user", "content": FOLLOW[0]})
        ans = one("followup_turn2", follow_messages, 2, 24)
        follow_messages.append({"role": "assistant", "content": ans["text"]})
        follow_messages.append({"role": "user", "content": FOLLOW[1]})
        one("followup_turn3", follow_messages, 3, 24)
    else:
        raise ValueError("unknown mode " + MODE)
    result = {
        "tag": TAG,
        "mode": MODE,
        "launch_to_ready_ms": (ready_ns - start_ns) / 1e6,
        "launch_to_first_token_ms": (first_token_ns - start_ns) / 1e6,
        "launch_to_answer_done_ms": (rows[-1]["answer_done_ns"] - start_ns) / 1e6,
        "rows": rows,
        "warmup_status": warmup_status.get("warmup"),
        "engine_flags": {k: os.environ.get(k) for k in ("SPLASH_WARMUP_ALLOC_ONLY", "SPLASH_WARMUP_ONE_CHUNK", "SPLASH_SKIP_COMPOSITE_WARMUP", "SPLASH_WARMUP_DEFERRED", "SPLASH_LOAD_TRACE")},
    }
    with open(f"{EVIDENCE}/{TAG}.result.json", "w") as out:
        json.dump(result, out, indent=2)
    with open(f"{EVIDENCE}/{TAG}.md5", "w") as out:
        for row in rows:
            if row.get("md5"):
                out.write(f"{row['md5']}  {row['name']} chars={row.get('chars')}\n")
    print("T6_RESULT " + json.dumps(result, sort_keys=True), flush=True)
finally:
    launcher.stop_server(srv)
    try:
        lines = [line for line in open(launcher.LOG, errors="replace")
                 if "peak memory footprint" in line or "maximum resident set size" in line]
        with open(f"{EVIDENCE}/{TAG}.footprint.txt", "w") as out:
            out.writelines(lines)
    except OSError:
        pass
