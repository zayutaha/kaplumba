#!/usr/bin/env python3
"""Dataset collector for Task T1 of draft-proofreader (spec 68).

Runs the Splash engine with the draft dump hook enabled, streaming
requests sequentially through it using the shipping sampled preset.
"""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

PYTHON = os.path.expanduser("~/.kaplumba/splash-runtime/.venv/bin/python")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) # wt-68
MODEL_DIR = "/Users/zayaantaha/Library/Application Support/Splash/models/.selections/67b829a2f5d4acfe96c1a0de207fee7f56b1906c5ddd3c9ea6105e585c9808d3"
MODEL_ID = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S"
DEFAULT_BIN = os.path.join(ROOT, "build-wt-68", "splash")
DEFAULT_DUMP_DIR = os.path.expanduser("~/.kaplumba/data/draft-proofreader")
PORT = 19068

BASE_ENV = {
    "SPLASH_FORCE_LOAD": "1",
    "SPLASH_EXPERT_EXECUTION": "overlap",
    "SPLASH_WEIGHT_NOCACHE": "1",
    "SPLASH_MOE_TILE": "staged",
    "SPLASH_EXPERT_STAGING_LANES": "1",
    "SPLASH_EXPERT_ISOLATE_BLOCKS": "1",
    "SPLASH_EXPERT_PACKED": "/Users/zayaantaha/.kaplumba/models/splash-iq3-packed/experts",
    "SPLASH_EXPERT_EARLY_AHEAD": "1",
    "SPLASH_EXPERT_PREFETCH_LIMIT": "10",
    "SPLASH_SSD_READERS": "8",
    "SPLASH_AHEAD_READERS": "4",
    "SPLASH_EXPERT_DEFER_AHEAD_WAIT": "1",
    "SPLASH_EXPERT_CACHE_POLICY": "lrfu",
    "SPLASH_DRAFT_MATCH_SAMPLER": "1",
    "SPLASH_VERIFY_ADAPTIVE_SAMPLED": "1",
    "SPLASH_KEEP_LANE": "1",
    "SPLASH_IDLE_REPLAY": "1",
    "SPLASH_EXPERT_READ_AHEAD": "baseline",
    "SPLASH_EXPERT_SERVICE_TIMING": "1",
}

def get_status(port=PORT):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=5) as r:
            return json.loads(r.read())
    except Exception:
        return {}

def wait_ready(port=PORT, timeout=300):
    deadline = time.monotonic() + timeout
    last_err = None
    while time.monotonic() < deadline:
        try:
            s = get_status(port)
            if s.get("ready"):
                return s
        except Exception as e:
            last_err = e
        time.sleep(2)
    raise RuntimeError(f"Server on port {port} not ready after {timeout}s: {last_err}")

def send_chat_completion(messages, max_tokens=512, seed=42, port=PORT):
    body = {
        "model": MODEL_ID,
        "messages": messages,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none"
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    t0 = time.monotonic()
    first_token_time = None
    chunks = []
    usage = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line_raw in r:
            line = line_raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            if "usage" in event and event["usage"]:
                usage = event["usage"]
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                content = delta.get("content")
                if content:
                    if first_token_time is None:
                        first_token_time = time.monotonic()
                    chunks.append(content)
    t1 = time.monotonic()
    reply = "".join(chunks)
    ttft_s = (first_token_time - t0) if first_token_time else (t1 - t0)
    gen_time_s = (t1 - first_token_time) if first_token_time else 0.0
    completion_tokens = (usage or {}).get("completion_tokens", 0)
    if completion_tokens == 0 and chunks:
        completion_tokens = len(chunks)
    return reply, ttft_s, gen_time_s, completion_tokens

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", default="out/prompts.jsonl")
    parser.add_argument("--dump-dir", default=DEFAULT_DUMP_DIR)
    parser.add_argument("--binary", default=DEFAULT_BIN)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--server-log", default="out/server.log")
    parser.add_argument("--target-tokens", type=int, default=6000)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--sabotage", action="store_true")
    args = parser.parse_args()

    print(f"=== Draft Proofreader Collection (T1) ===")
    print(f"Binary: {args.binary}")
    print(f"Dump Dir: {args.dump_dir}")
    print(f"Port: {args.port}")
    print(f"Target decode tokens: {args.target_tokens}")
    print(f"Sabotage mode: {args.sabotage}")

    os.makedirs(args.dump_dir, exist_ok=True)
    os.makedirs("out", exist_ok=True)

    # Clean dump dir before run
    for f in os.listdir(args.dump_dir):
        fp = os.path.join(args.dump_dir, f)
        if os.path.isfile(fp):
            os.remove(fp)

    server_env = dict(os.environ)
    server_env.update(BASE_ENV)
    server_env["SPLASH_DRAFT_DUMP"] = args.dump_dir
    server_env["SPLASH_DRAFT_DUMP_TOPK"] = "32"
    server_env["SPLASH_DRAFT_DUMP_DRAFT"] = "1"
    server_env["SPLASH_DRAFT_DUMP_LIMIT_BYTES"] = "1000000000"
    server_env["PYTHONPATH"] = ROOT

    if args.sabotage:
        server_env["SPLASH_DRAFT_DUMP_VERIFY"] = "1"
        server_env["SPLASH_DRAFT_DUMP_SABOTAGE"] = "1"
        print("SABOTAGE flags set: SPLASH_DRAFT_DUMP_VERIFY=1, SPLASH_DRAFT_DUMP_SABOTAGE=1")

    server_args = [
        PYTHON, "-m", "server.server", MODEL_DIR,
        "--model", MODEL_ID,
        "--port", str(args.port),
        "--binary", args.binary,
        "--expert-memory", "9200M",
        "--ple-memory", "25165824",
        "--max-context", "8192",
        "--kv-format", "int8",
        "--state-format", "fp32",
        "--verify-rows", "auto"
    ]

    print(f"Launching server on port {args.port}...")
    log_file = open(args.server_log, "w", encoding="utf-8")
    srv = subprocess.Popen(
        server_args,
        cwd=ROOT,
        env=server_env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True
    )

    try:
        print("Waiting for server ready...")
        st = wait_ready(args.port, timeout=300)
        print(f"Server is ready! (model={st.get('model')})")

        with open(args.prompts, "r", encoding="utf-8") as f:
            prompts = [json.loads(line) for line in f]

        total_tokens = 0
        prompt_results = []

        for p_idx, p in enumerate(prompts, 1):
            pid = p["id"]
            domain = p["domain"]
            user_msgs = p["user_messages"]
            print(f"\n--- [{p_idx}/{len(prompts)}] Prompt {pid} ({domain}, {len(user_msgs)} turns) ---")
            
            history = []
            prompt_tokens = 0
            t_prompt_start = time.monotonic()

            for t_idx, u_msg in enumerate(user_msgs, 1):
                history.append({"role": "user", "content": u_msg})
                seed = 42 + p_idx * 100 + t_idx
                t0 = time.monotonic()
                try:
                    reply, ttft_s, gen_time_s, comp_toks = send_chat_completion(
                        messages=history,
                        max_tokens=args.max_tokens,
                        seed=seed,
                        port=args.port
                    )
                except Exception as e:
                    print(f"Request failed on prompt {pid} turn {t_idx}: {e}")
                    if args.sabotage:
                        print("Sabotage exception caught as expected!")
                        return
                    raise

                wall_s = time.monotonic() - t0
                prompt_tokens += comp_toks
                tgs = comp_toks / max(1e-4, gen_time_s)
                print(f"  Turn {t_idx}/{len(user_msgs)}: {comp_toks} tokens in {wall_s:.1f}s (TTFT {ttft_s:.2f}s, {tgs:.1f} tok/s)")
                history.append({"role": "assistant", "content": reply})

            total_tokens += prompt_tokens
            prompt_wall = time.monotonic() - t_prompt_start
            prompt_results.append({
                "id": pid,
                "domain": domain,
                "turns": len(user_msgs),
                "tokens": prompt_tokens,
                "wall_s": prompt_wall
            })
            print(f"Prompt {pid} complete: {prompt_tokens} tokens (cumulative total: {total_tokens}/{args.target_tokens})")

            if total_tokens >= args.target_tokens:
                print(f"\nTarget tokens reached ({total_tokens} >= {args.target_tokens}). Stopping collection.")
                break

    finally:
        print("\nShutting down engine server...")
        try:
            os.killpg(srv.pid, signal.SIGTERM)
        except Exception:
            pass
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            print("Force-killing server...")
            os.killpg(srv.pid, signal.SIGKILL)
            srv.wait(timeout=5)
        log_file.close()

    print("Server shut down cleanly.")
    if not args.sabotage:
        print(f"\nTotal decode tokens collected: {total_tokens}")
        # Run verify_dump
        from verify_dump import verify_dump
        ok = verify_dump(args.dump_dir)
        if not ok:
            print("VERIFICATION FAILED")
            sys.exit(1)
        print("VERIFICATION SUCCEEDED")

if __name__ == "__main__":
    main()
