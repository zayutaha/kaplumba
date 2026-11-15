# usage: rc30_run.py <label> <port> <verify_rows: auto|all|fixed1|fixed2|fixed3> [KEY=VAL ...]
# Spec 30 driver. Reuses rc29-harness/splash_rc29 (ENGINE_ENV, PRESETS, chat plumbing, LOG) but
# (a) passes a configurable --verify-rows, (b) adds extra env (arm settings), (c) retries the engine
# lock (exit 75 / lockf busy) instead of failing, (d) exports the rc29 trace flags.
# Writes runs/<label>-client.tsv, runs/<label>-server.log, and prints one RUN line.
import sys, os, time, json, shutil, subprocess, urllib.request
sys.path.insert(0, os.path.expanduser("~/.kaplumba/dev/rc29-harness")); R42_ROOT = os.path.expanduser("~/.kaplumba/scratch/r42-verify/srv")
import splash_rc29 as sc
sc.ROOT = R42_ROOT; sc.BIN = os.path.expanduser("~/.kaplumba/dev/wt-rc29/build/splash")

label, port, rows = sys.argv[1], int(sys.argv[2]), sys.argv[3]
extra = dict(kv.split("=", 1) for kv in sys.argv[4:])
max_tokens = 1024
OUT = os.path.expanduser("~/.kaplumba/scratch/r42-verify/runs")
os.makedirs(OUT, exist_ok=True)
os.environ.update({"SPLASH_TAIL_TRACE": "1", "SPLASH_BLOCK_TRACE": "1", "SPLASH_READ_TRACE": "1"})
os.environ.update(extra)
PROMPT = ("Write a long, detailed essay on how the printing press changed European society "
          "between 1450 and 1600. Cover religion, science, law, education and everyday life, "
          "with concrete examples and names throughout.")


def start(port, ctx):
    env = dict(os.environ, PYTHONPATH=sc.ROOT, **sc.ENGINE_ENV)
    args = ["/usr/bin/lockf", "-k", "-t", "0", sc.LOCK, sc.PY, "-m", "server.server", sc.MODEL_DIR,
            "--model", sc.MODEL_ID, "--port", str(port), "--binary", sc.BIN, "--expert-memory", "9200M",
            "--ple-memory", "25165824", "--max-context", str(ctx), "--kv-format", "int8",
            "--state-format", "fp32", "--verify-rows", rows]
    srv = subprocess.Popen(args, cwd=sc.ROOT, env=env, stdout=open(sc.LOG, "w"), stderr=subprocess.STDOUT,
                           start_new_session=True)
    t0 = time.time()
    while not sc.ready(port):
        if srv.poll() is not None:
            return None, srv.returncode
        if time.time() - t0 > 900:
            sc.stop_server(srv)
            raise SystemExit("load timeout")
        time.sleep(2)
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    return srv, 0


def run_request():
    body = {"model": sc.MODEL_ID, "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none", "seed": 42,
            **sc.PRESETS["nothink"]}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    chunks, usage = [], None
    t_send = time.monotonic_ns()
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if "error" in ev:
                raise SystemExit(f"error event: {ev['error']}")
            usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                c_txt = (ch.get("delta") or {}).get("content") or ""
                if c_txt:
                    chunks.append((time.monotonic_ns(), len(c_txt)))
    return t_send, time.monotonic_ns(), chunks, usage


attempt = 0
while True:
    srv, code = start(port, 8192)
    if srv:
        break
    attempt += 1
    if code != 75 or attempt > 60:
        raise SystemExit(f"server exited ({code}); tail:\n" + "".join(open(sc.LOG).readlines()[-8:]))
    print(f"lock busy (exit 75), retry {attempt}", flush=True)
    time.sleep(30)
try:
    t_send, t_end, chunks, usage = run_request()
finally:
    sc.stop_server(srv)
n = (usage or {}).get("completion_tokens")
with open(f"{OUT}/{label}-client.tsv", "w") as f:
    f.write(f"# label={label} rows={rows} extra={extra} t_send_ns={t_send} t_end_ns={t_end} "
            f"completion_tokens={n} max_tokens={max_tokens}\n")
    f.write("idx\tt_ns\tchars\n")
    for i, (t, c) in enumerate(chunks):
        f.write(f"{i}\t{t}\t{c}\n")
shutil.copy(sc.LOG, f"{OUT}/{label}-server.log")
wall = (t_end - t_send) / 1e9
print(f"RUN {label} rows={rows} extra={extra} completion_tokens={n} client_wall_s={wall:.2f} "
      f"client_tok_s={(n or 0) / wall:.2f}", flush=True)
