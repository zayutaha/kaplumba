#!/usr/bin/env python3
"""One instrumented Splash run: service timing on, iostat in background, full /status dumps."""
import json, os, signal, subprocess, sys, time
sys.path.insert(0, "/Users/zayaantaha/.kaplumba/scratch/harness/t1")
import five_theories as ft, urllib.request
PRESETS = {
    "nothink": dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0),
    "think": dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0),
    "greedy": dict(temperature=0.0, top_p=1.0),
}
def sampled_request(prompt, n, preset, seed):
    body = {"model": ft.MODEL_ID, "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "seed": seed,
            "stream": True, "stream_options": {"include_usage": True}, **PRESETS[preset],
            "chat_template_kwargs": {"enable_thinking": preset == "think"}}
    if preset != "think": body["reasoning_effort"] = "none"
    req = urllib.request.Request(f"http://127.0.0.1:{ft.PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.monotonic()
    with urllib.request.urlopen(req, timeout=3600) as r: payload = r.read()
    return time.monotonic() - t, payload
ft.PYTHON = os.path.expanduser("~/.kaplumba/splash-runtime/.venv/bin/python")

OUT = sys.argv[1]; N = int(sys.argv[2]); EXTRA = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}; PROMPT = EXTRA.pop("_PROMPT", None); PLE = EXTRA.pop("_PLE", "25165824"); EXPM = EXTRA.pop("_EXPM", "9200M"); BIN = EXTRA.pop("_BIN", os.path.expanduser("~/.kaplumba/bin/splash-engine")); PRESET = EXTRA.pop("_SAMPLING", "nothink"); SEED = int(EXTRA.pop("_SEED", "42"))
os.makedirs(OUT, exist_ok=True)
LIVE = "/Users/zayaantaha/coding/kaplumba/spec/splash-ssd-read-ceiling/bench/live_ab"
SHARDS = [os.path.expanduser("~/.kaplumba/models/splash-iq3/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000%d-of-00002.gguf" % i) for i in (1, 2)] + [os.path.expanduser("~/.kaplumba/models/splash-iq3-packed/experts.bin")]
print("evict:", subprocess.run([LIVE + "/evict"] + SHARDS, capture_output=True, text=True).stdout.strip())
env = dict(os.environ); env.update(ft.BASE_ENV); env["SPLASH_EXPERT_READ_AHEAD"] = "off"
env["SPLASH_EXPERT_SERVICE_TIMING"] = "1"; env["PYTHONPATH"] = ft.ROOT; env.update(EXTRA)
args = [ft.PYTHON, "-m", "server.server", ft.MODEL_DIR, "--model", ft.MODEL_ID, "--port", str(ft.PORT),
        "--binary", BIN, "--expert-memory", EXPM, "--ple-memory", PLE, "--max-context", "8192",
        "--kv-format", "int8", "--state-format", "fp32", ]
if "SPLASH_VERIFY_ROWS" not in EXTRA: args += ["--verify-rows", "auto"]
srv = subprocess.Popen(args, cwd=ft.ROOT, env=env, stdout=open(OUT + "/server.log", "w"),
                       stderr=subprocess.STDOUT, start_new_session=True)
io = None
try:
    before = ft.wait_ready()
    json.dump(before, open(OUT + "/status-before.json", "w"), indent=1)
    io = subprocess.Popen(["iostat", "-d", "-w", "1", "disk0"], stdout=open(OUT + "/iostat.txt", "w"))
    t0 = time.time()
    elapsed, payload = sampled_request(PROMPT or ft.PROSE, N, PRESET, SEED)
    t1 = time.time()
    after = ft.status()
    json.dump(after, open(OUT + "/status-after.json", "w"), indent=1)
    open(OUT + "/out.sse", "wb").write(payload)
    eng = subprocess.run(["pgrep", "-f", "^" + ft.BINARY + " "], capture_output=True, text=True).stdout.split()
    if eng:
        pass
    print("request wall s:", round(t1 - t0, 2), "elapsed:", round(elapsed, 2))
    print("done line:", ft.last_done(OUT + "/server.log"))
finally:
    if io: io.terminate()
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(timeout=60)
    except Exception:
        os.killpg(srv.pid, signal.SIGKILL)
