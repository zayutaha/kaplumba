#!/usr/bin/env python3
"""TTFT probe on the production launcher config. usage: ttft.py <outdir> <port> <sizes e.g. 60,130,500> <reps> [K=V ...] [--bin PATH] [--sample]
One fresh server; per size x reps requests (distinct text each, so no prefix reuse); records TTFT, prompt_tokens, vm/swap deltas.
Server started exactly like ~/.kaplumba/bin/splash-chat start_server (lockf -t 0, retried if busy)."""
import os, sys, json, time, subprocess, signal, urllib.request, re
sys.path.insert(0, os.path.expanduser("~/.kaplumba/bin"))
import importlib.machinery, importlib.util
ldr = importlib.machinery.SourceFileLoader("sc", os.path.expanduser("~/.kaplumba/bin/splash-chat"))
spec = importlib.util.spec_from_loader("sc", ldr); sc = importlib.util.module_from_spec(spec); ldr.exec_module(sc)
out, port, sizes, reps = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4])
extra, binp, do_sample = {}, sc.BIN, False
a = sys.argv[5:]
while a:
    x = a.pop(0)
    if x == "--bin": binp = a.pop(0)
    elif x == "--sample": do_sample = True
    else: k, v = x.split("=", 1); extra[k] = v
os.makedirs(out, exist_ok=True)
env = dict(os.environ, PYTHONPATH=sc.ROOT, **sc.ENGINE_ENV); env.update(extra)
log = f"{out}/server.log"
args = ["/usr/bin/lockf", "-k", "-t", "7200", sc.LOCK, sc.PY, "-m", "server.server", sc.MODEL_DIR, "--model", sc.MODEL_ID,
        "--port", str(port), "--binary", binp, "--expert-memory", "9200M", "--ple-memory", "25165824",
        "--max-context", "16384", "--kv-format", "int8", "--state-format", "fp32", "--verify-rows", "auto"]
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
def vm(): return sh("vm_stat | egrep 'Pageins|Pageouts|Swapins|Swapouts|Compressions' | tr -s ' ' | tr '\\n' ';'") + sh("sysctl -n vm.swapusage")
def get(p): 
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{p}", timeout=5) as r: return json.loads(r.read())
while True:
    srv = subprocess.Popen(args, cwd=sc.ROOT, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(3)
    if srv.poll() is None: break
    print("busy, retry in 30s", flush=True); time.sleep(30)
t0 = time.time()
while True:
    try:
        if get("/status").get("ready"): break
    except Exception: pass
    if srv.poll() is not None: sys.exit("server died: " + open(log).read()[-500:])
    time.sleep(2)
print(f"ready in {time.time()-t0:.0f}s", flush=True)
def prompt(n, salt):
    words = ["alpha","river","stone","quantum","garden","signal","harbor","violet","engine","paper","lantern","orbit"]
    s = f"Case {salt}. Summarize briefly: " + " ".join(words[(i*7+salt)%12] + str((i*13+salt)%97) for i in range(int(n*0.6)))
    return s
res = []
try:
    for rep in range(reps):
        for n in sizes:
            body = {"model": sc.MODEL_ID, "messages": [{"role": "user", "content": prompt(n, rep*100+n)}], "max_tokens": 48, "stream": True,
                    "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none", **sc.PRESETS["nothink"]}
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            v0 = vm(); st = get("/status").get("metrics", {}); tstart = time.time(); first = None; usage = None; samp = None
            if do_sample:
                samp = subprocess.Popen(["/bin/sh", "-c", f"sleep 4; sample $(pgrep -f 'serve-native' | head -1) 3 -file {out}/sample_{rep}_{n}.txt >/dev/null 2>&1"])
            with urllib.request.urlopen(req, timeout=600) as r:
                for raw in r:
                    l = raw.decode().strip()
                    if not l.startswith("data:") or l.endswith("[DONE]"): continue
                    ev = json.loads(l[5:]); usage = ev.get("usage") or usage
                    for ch in ev.get("choices") or []:
                        d = ch.get("delta") or {}
                        if (d.get("content") or d.get("reasoning_content")) and first is None: first = time.time()
            end = time.time(); st2 = get("/status").get("metrics", {})
            row = dict(rep=rep, target=n, prompt_tokens=(usage or {}).get("prompt_tokens"), ttft=round((first or end)-tstart, 2), total=round(end-tstart, 2),
                       comp=(usage or {}).get("completion_tokens"), vm0=v0, vm1=vm(), t_start=tstart, t_first=first)
            res.append(row); print(json.dumps({k: row[k] for k in ("rep","target","prompt_tokens","ttft","total","comp")}), flush=True)
            if samp: samp.wait()

    # tail: tg/s (sampled, 300 tok) and greedy identity (2 prompts x 40 tok)
    def ask(prompt, n, preset):
        body = {"model": sc.MODEL_ID, "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "stream": True, "seed": 7,
                "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none", **preset}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0 = time.time(); first = None; usage = None; txt = []
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                l = raw.decode().strip()
                if not l.startswith("data:") or l.endswith("[DONE]"): continue
                ev = json.loads(l[5:]); usage = ev.get("usage") or usage
                for ch in ev.get("choices") or []:
                    c = (ch.get("delta") or {}).get("content")
                    if c:
                        txt.append(c); first = first or time.time()
        return t0, first, time.time(), usage, "".join(txt)
    if os.environ.get("TAIL", "1") == "1":
        t0, f, e, u, _ = ask("Write a long detailed essay about the history of tea trade.", 300, sc.PRESETS["nothink"])
        res.append(dict(kind="tg", tgs=round((u["completion_tokens"]-1)/(e-f), 2), tok=u["completion_tokens"])); print(res[-1], flush=True)
        for i, q in enumerate(["Name the planets of the solar system in order.", "List the first ten prime numbers and explain what a prime is."]):
            t0, f, e, u, txt = ask(q, 40, sc.PRESETS["greedy"])
            res.append(dict(kind="greedy", i=i, text=txt, ttft=round(f-t0, 2))); print(res[-1], flush=True)
finally:
    json.dump(res, open(f"{out}/res.json", "w"), indent=1)
    for s in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, s); srv.wait(timeout=60); break
        except Exception: pass
