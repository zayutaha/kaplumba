#!/Users/zayaantaha/.kaplumba/splash-runtime/.venv/bin/python
"""Benchmark driver for engine-per-layer-slots.
A = uniform (baseline, SPLASH_EXPERT_SLOTS_BY_LAYER unset)
B = optimal per-layer allocation (SPLASH_EXPERT_SLOTS_BY_LAYER=optimal)
"""
import os, sys, time, json, subprocess, urllib.request

HOME = os.path.expanduser("~")
ROOT = f"{HOME}/.kaplumba/dev/wt-stack"
PY = f"{HOME}/.kaplumba/splash-runtime/.venv/bin/python"
BIN = f"{HOME}/.kaplumba/bin/stack/splash"
MODEL_DIR = f"{HOME}/Library/Application Support/Splash/models/.selections/67b829a2f5d4acfe96c1a0de207fee7f56b1906c5ddd3c9ea6105e585c9808d3"
MODEL_ID = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S"
LOCK = "/private/tmp/claude-501/kaplumba-disk.lock"
PORT = 18835
LOG = "/tmp/splash-slots-bench.log"

BASE_ENV = {
    "SPLASH_FORCE_LOAD": "1", "SPLASH_EXPERT_EXECUTION": "overlap", "SPLASH_WEIGHT_NOCACHE": "1",
    "SPLASH_MOE_TILE": "staged", "SPLASH_EXPERT_STAGING_LANES": "1",
    "SPLASH_EXPERT_ISOLATE_BLOCKS": "1", "SPLASH_EXPERT_READ_AHEAD": "baseline",
    "SPLASH_EXPERT_PACKED": f"{HOME}/.kaplumba/models/splash-iq3-packed/experts",
    "SPLASH_EXPERT_EARLY_AHEAD": "1", "SPLASH_EXPERT_PREFETCH_LIMIT": "10",
    "SPLASH_SSD_READERS": "8", "SPLASH_AHEAD_READERS": "4",
    "SPLASH_EXPERT_DEFER_AHEAD_WAIT": "1", "SPLASH_EXPERT_CACHE_POLICY": "lrfu",
    "SPLASH_DRAFT_MATCH_SAMPLER": "1", "SPLASH_VERIFY_ADAPTIVE_SAMPLED": "1", "SPLASH_KEEP_LANE": "1", "SPLASH_IDLE_REPLAY": "1",
    "SPLASH_LOOKAHEAD_PARTIAL": "1", "SPLASH_LOOKAHEAD_REUSE_DOWN": "1",
}

def ready():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/status", timeout=2) as r:
            return bool(json.loads(r.read()).get("ready"))
    except Exception:
        return False

def start(extra_env=None):
    env = dict(os.environ, PYTHONPATH=ROOT, **BASE_ENV)
    if extra_env:
        env.update(extra_env)
    args = ["/usr/bin/lockf", "-k", "-t", "0", LOCK, PY, "-m", "server.server", MODEL_DIR,
            "--model", MODEL_ID, "--port", str(PORT), "--binary", BIN, "--expert-memory", "9200M",
            "--ple-memory", "25165824", "--max-context", "8192", "--kv-format", "int8",
            "--state-format", "fp32", "--verify-rows", "auto"]
    srv = subprocess.Popen(args, cwd=ROOT, env=env, stdout=open(LOG, "w"), stderr=subprocess.STDOUT,
                           start_new_session=True)
    t0 = time.time()
    while not ready():
        if srv.poll() is not None:
            sys.exit(f"server failed to start ({srv.returncode}). Log tail:\n" + "".join(open(LOG).readlines()[-10:]))
        time.sleep(1)
    print(f"loaded in {time.time()-t0:.1f}s", flush=True)
    return srv

def stop(srv):
    if srv and srv.poll() is None:
        os.killpg(srv.pid, 15)
        try: srv.wait(timeout=30)
        except Exception: os.killpg(srv.pid, 9)

def query(prompt, max_tokens=1000, greedy=False):
    sampling = {"temperature": 0.0, "top_p": 1.0} if greedy else {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5, "repetition_penalty": 1.0}
    body = {"model": MODEL_ID, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none", **sampling}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0, first, usage, text = time.time(), None, None, []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                c = (ch.get("delta") or {}).get("content")
                if c:
                    if first is None: first = time.time()
                    text.append(c)
    t_end = time.time()
    n = (usage or {}).get("completion_tokens") or len(text)
    tgs = (n - 1) / (t_end - first) if first and n > 1 else 0
    ttft = first - t0 if first else 0
    return "".join(text), n, ttft, tgs

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "bench"
    if mode == "exactness":
        prompt = "Write a comprehensive history of the steam engine in 500 words."
        print("=== Exactness Test: Arm A (Uniform 93) ===")
        srv_a = start()
        text_a, na, ttfta, tgsa = query(prompt, max_tokens=400, greedy=True)
        stop(srv_a)
        time.sleep(2)

        print("=== Exactness Test: Arm B (Per-Layer Slots) ===")
        srv_b = start({"SPLASH_EXPERT_SLOTS_BY_LAYER": "optimal"})
        text_b, nb, ttftb, tgsb = query(prompt, max_tokens=400, greedy=True)
        stop(srv_b)

        print(f"Arm A: {na} tokens, {tgsa:.2f} tok/s")
        print(f"Arm B: {nb} tokens, {tgsb:.2f} tok/s")
        match = (text_a == text_b)
        print(f"Bit-identical match: {match}")
        if not match:
            print("ERROR: text mismatch between Arm A and Arm B!")
            sys.exit(1)
        print("PASS: Exactness confirmed bit-identical!")
    elif mode == "abab":
        prompt = ("Write a long, detailed essay on how the printing press changed European society "
                  "between 1450 and 1600. Cover religion, science, law, education and everyday life.")
        results = []
        for rep in range(1, 4):
            # Arm A
            print(f"\n--- Rep {rep}: Arm A (Uniform 93) ---")
            srv_a = start()
            _, na, ttfta, tgsa = query(prompt, max_tokens=1000, greedy=False)
            stop(srv_a)
            results.append({"rep": rep, "arm": "A_uniform", "tokens": na, "ttft": ttfta, "tgs": tgsa})
            print(f"Result A{rep}: {tgsa:.2f} tok/s (TTFT {ttfta:.2f}s, {na} tok)")
            time.sleep(2)

            # Arm B
            print(f"\n--- Rep {rep}: Arm B (Per-Layer Slots) ---")
            srv_b = start({"SPLASH_EXPERT_SLOTS_BY_LAYER": "optimal"})
            _, nb, ttftb, tgsb = query(prompt, max_tokens=1000, greedy=False)
            stop(srv_b)
            results.append({"rep": rep, "arm": "B_perlayer", "tokens": nb, "ttft": ttftb, "tgs": tgsb})
            print(f"Result B{rep}: {tgsb:.2f} tok/s (TTFT {ttftb:.2f}s, {nb} tok)")
            time.sleep(2)

        print("\n=== Final ABAB Results ===")
        print(json.dumps(results, indent=2))
