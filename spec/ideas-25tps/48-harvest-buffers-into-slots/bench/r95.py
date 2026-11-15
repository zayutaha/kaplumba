#!/usr/bin/env python3
"""Spec 45 multi-turn harness on the PRODUCTION launcher env (imports ~/.kaplumba/bin/splash-chat ENGINE_ENV).
usage: carry.py <outdir> <reps> [--bin PATH] [--greedy] [--turns N] [--ntok N] NAME:K=V;K=V [NAME2:...]
One fresh server per arm-rep (interleaved A B A B). 4 turns, same server, chat history carried. Port 18999.
Server death is detected (pid poll) and aborts that run; nothing waits forever."""
import os, sys, json, time, statistics, subprocess, signal, threading, urllib.request, re
import importlib.machinery, importlib.util
ldr = importlib.machinery.SourceFileLoader("sc", os.path.expanduser("~/.kaplumba/bin/splash-chat"))
sp = importlib.util.spec_from_loader("sc", ldr); sc = importlib.util.module_from_spec(sp); ldr.exec_module(sc)
PORT = 19021
BIN95 = os.path.expanduser("~/.kaplumba/dev/wt-harvest/build/splash")
TURNS = [
 "Write a detailed explanation of how a log-structured merge tree works, including compaction, bloom filters and write amplification.",
 "Now compare it with a B-tree for a read-heavy workload and say when you would choose each. Use concrete numbers.",
 "Given that, design a small key-value store API in Rust for a single-user app. Show the main structs and function signatures with short comments.",
 "Finally, write a test plan for that store: list the failure modes (crashes, torn writes, full disk) and how each test would check them.",
]
def get(p, t=5):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{p}", timeout=t) as r: return json.loads(r.read())
def start(d, binp, extra):
    env = dict(os.environ, PYTHONPATH=sc.ROOT, **sc.ENGINE_ENV); extra = dict(extra); xargs = extra.pop("R95_ARGS", "").split(); env.update(extra); pyroot = env.pop("R95_PYROOT", sc.ROOT); env["PYTHONPATH"] = pyroot
    args = [sc.PY, "-m", "server.server", sc.MODEL_DIR, "--model", sc.MODEL_ID, "--port", str(PORT), "--binary", binp,
            "--expert-memory", "9200M", "--ple-memory", "25165824", "--max-context", "16384", "--kv-format", "int8",
            "--state-format", "fp32", "--verify-rows", env.pop("R95_VERIFY", "auto")] + xargs 
    while True:
        # No lockf (coordinator directive): one model process at a time by checking for any other serve-native.
        # Require ~30 s of continuous absence plus random jitter so racing agents do not all start at once.
        import random
        busy = lambda: subprocess.run(["pgrep", "-f", "^[^ ]*/build/splash serve-native"], capture_output=True).returncode == 0
        if busy(): time.sleep(10); continue
        time.sleep(30 + random.random() * 30)
        if busy(): continue
        srv = subprocess.Popen(args, cwd=pyroot, env=env, stdout=open(d + "/server.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
        time.sleep(4)
        if srv.poll() is None: break
        tail = open(d + "/server.log").read()[-300:]
        if srv.returncode == 75 or "free memory" in tail or "lock" in tail.lower():
            print("engine lock busy, retry in 60s", flush=True); time.sleep(60); continue
        raise RuntimeError("server exited early rc=%s: %s" % (srv.returncode, tail))
    t0 = time.time()
    while True:
        try:
            if get("/status").get("ready"): break
        except Exception: pass
        if srv.poll() is not None: raise RuntimeError("server died during load rc=%s" % srv.returncode)
        if "not enough free memory" in open(d + "/server.log", errors="replace").read()[-3000:]:
            print("memory pressure from another process; backing off 90s", flush=True); stop(srv); time.sleep(90); return start(d, binp, extra)
        if time.time() - t0 > 1800: raise TimeoutError("load > 30 min")
        time.sleep(2)
    return srv
def stop(srv):
    if srv.poll() is None:
        os.killpg(srv.pid, signal.SIGTERM)
        try: srv.wait(timeout=60)
        except subprocess.TimeoutExpired: os.killpg(srv.pid, signal.SIGKILL)
def stream(srv, messages, seed, ntok, greedy):
    preset = sc.PRESETS["greedy" if greedy else "nothink"]
    body = {"model": sc.MODEL_ID, "messages": messages, "max_tokens": ntok, "seed": seed, "stream": True,
            "stream_options": {"include_usage": True}, "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}, **preset}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.monotonic(); chunks = []; text = ""; usage = None
    def watchdog():
        while not done.is_set():
            if srv.poll() is not None:
                try: resp.close()
                except Exception: pass
                return
            done.wait(2)
    done = threading.Event(); resp = None
    threading.Thread(target=watchdog, daemon=True).start()
    try:
        resp = urllib.request.urlopen(req, timeout=1800)
        for line in resp:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"): continue
            try: j = json.loads(line[5:])
            except Exception: continue
            usage = j.get("usage") or usage
            for c in j.get("choices", []):
                t = c.get("delta", {}).get("content")
                if t: text += t; chunks.append((time.monotonic() - t0, len(text)))
    finally: done.set()
    if srv.poll() is not None: raise RuntimeError("server died mid-request")
    return text, chunks, usage, time.monotonic() - t0
def fp(binp):
    best = cur = 0
    for p in subprocess.run(["pgrep", "-f", binp + " serve-native"], capture_output=True, text=True).stdout.split():
        o = subprocess.run(["footprint", "-p", p, "-f", "bytes", "--noCategories"], capture_output=True, text=True).stdout
        for l in o.splitlines():
            l = l.strip()
            if l.startswith("phys_footprint_peak:"): best = max(best, int(l.split(":")[1].split()[0]))
            elif l.startswith("phys_footprint:"): cur = max(cur, int(l.split(":")[1].split()[0]))
    return best, cur
def parse_stats(path):
    """-> {turn: {'prefill': (routed, miss), 'cycles': [(routed, miss), ...]}}"""
    out = {}
    for l in open(path, errors="replace"):
        m = re.search(r"\[turn-stats\] turn=(\d+) (prefill )?(?:cycle=(\d+) )?routed=(\d+) miss=(\d+)", l)
        if not m: continue
        t = int(m.group(1)); e = out.setdefault(t, {"prefill": (0, 0), "cycles": []})
        if m.group(2): e["prefill"] = (int(m.group(4)), int(m.group(5)))
        else: e["cycles"].append((int(m.group(4)), int(m.group(5))))
    return out
def bucket_hit(cycles, ntok, lo, hi):
    """kept-hit over decode tokens [lo,hi) assuming tokens spread evenly over cycles."""
    n = len(cycles)
    if not n or not ntok: return None
    a = int(lo * n / ntok); b = max(a + 1, int(round(hi * n / ntok))) if hi < ntok else n
    r = sum(c[0] for c in cycles[a:b]); m = sum(c[1] for c in cycles[a:b])
    return round(1 - m / r, 4) if r else None
def tg_window(chunks, ntok, nchars, lo, hi):
    if not chunks or ntok < 2: return None
    pts = [(t, c * ntok / max(1, nchars)) for t, c in chunks]
    def at(tok):
        for t, k in pts:
            if k >= tok: return t
        return pts[-1][0]
    t0, t1 = at(lo), at(min(hi, ntok))
    return round((min(hi, ntok) - lo) / (t1 - t0), 2) if t1 > t0 else None
def run(d, binp, extra, ntok, greedy, nturns):
    srv = start(d, binp, extra); curs = []; peak = [0]; stop_ev = threading.Event()
    def poll():
        while not stop_ev.is_set():
            pk, cu = fp(binp); peak[0] = max(peak[0], pk, cu)
            if cu: curs.append(cu)
            stop_ev.wait(5)
    threading.Thread(target=poll, daemon=True).start()
    try:
        msgs = []; per = []; prev = get("/status")["metrics"]; texts = []; pc = get("/status")["streamed_experts"]["decode"]
        for i, u in enumerate(TURNS[:nturns]):
            msgs.append({"role": "user", "content": u})
            text, chunks, usage, tot = stream(srv, msgs, 42 + i, ntok, greedy)
            msgs.append({"role": "assistant", "content": text}); texts.append(text)
            st = get("/status"); cur = st["metrics"]; k = lambda x: cur.get(x, 0) - prev.get(x, 0); prev = cur
            ce = st["streamed_experts"]["decode"]; dc = {x: ce.get(x, 0) - pc.get(x, 0) for x in ("routed", "read", "resident_hits", "source_ready_hits", "correct_but_late_predictions", "read_bytes", "prefetch_read_bytes", "unused_prefetch_bytes")}; pc = ce
            rt = max(1, dc["routed"])
            n = (usage or {}).get("completion_tokens") or k("decode_output_tokens")
            wall = k("decode_wall_ms")
            per.append(dict(turn=i + 1, tok=n, ttft_s=round(chunks[0][0], 2) if chunks else None, total_s=round(tot, 1),
                            tgs=round(k("decode_output_tokens") / wall * 1000, 2) if wall else 0, prompt_tokens=(usage or {}).get("prompt_tokens"),
                            first64=tg_window(chunks, n, len(text), 1, 65), t17_64=tg_window(chunks, n, len(text), 16, 64), t65=tg_window(chunks, n, len(text), 64, n),
                            first16=tg_window(chunks, n, len(text), 1, 17), chars=len(text), ctr=dc, kept=round(dc["resident_hits"] / rt, 4), ready=round((dc["resident_hits"] + dc["source_ready_hits"]) / rt, 4), mb_tok=round(dc["read_bytes"] / max(1, k("decode_output_tokens")) / 1e6, 1)))
        time.sleep(1)
    finally: stop_ev.set()
    stats = parse_stats(d + "/server.log")
    for p in per:
        e = stats.get(p["turn"] - 1) or stats.get(p["turn"]) or {"cycles": [], "prefill": (0, 0)}
        p["cycles"] = len(e["cycles"]); p["prefill_hit"] = round(1 - e["prefill"][1] / e["prefill"][0], 4) if e["prefill"][0] else None
        p["hit_1_16"] = bucket_hit(e["cycles"], p["tok"], 0, 16); p["hit_17_64"] = bucket_hit(e["cycles"], p["tok"], 16, 64)
        p["hit_65p"] = bucket_hit(e["cycles"], p["tok"], 64, p["tok"])
        p["hit_all"] = bucket_hit(e["cycles"], p["tok"], 0, p["tok"])
    stop(srv)
    tok = sum(p["tok"] for p in per)
    kept = statistics.mean(p["kept"] for p in per); ready = statistics.mean(p["ready"] for p in per)
    r = dict(kept=round(kept, 4), ready=round(ready, 4), per_turn=per, tok=tok, tgs=round(statistics.mean(p["tgs"] for p in per), 2), texts=texts,
             fp_peak=peak[0], fp_steady=statistics.median(curs[-6:]) if curs else 0)
    return r
if __name__ == "__main__":
    a = sys.argv[1:]; out = os.path.abspath(a.pop(0)); reps = int(a.pop(0)); binp = BIN95; greedy = False; nturns = 4; ntok = 384
    arms = []
    while a:
        x = a.pop(0)
        if x == "--bin": binp = a.pop(0)
        elif x == "--greedy": greedy = True
        elif x == "--turns": nturns = int(a.pop(0))
        elif x == "--ntok": ntok = int(a.pop(0))
        else:
            n, _, kv = x.partition(":"); arms.append((n, dict(y.split("=", 1) for y in kv.split(";") if y)))
    res = {n: [] for n, _ in arms}
    for rep in range(1, reps + 1):
        for name, extra in arms:
            d = os.path.join(out, f"{name}_{rep}"); os.makedirs(d, exist_ok=True)
            try: r = run(d, binp, extra, ntok, greedy, nturns)
            except Exception as e:
                print("RUN FAILED", name, rep, repr(e), flush=True); open(d + "/FAILED", "w").write(repr(e)); subprocess.run(["pkill", "-f", f"server.server .*--port {PORT} "]); continue
            json.dump(r, open(d + "/result.json", "w"), indent=1); res[name].append(r)
            print("RUN", name, rep, "tgs", r["tgs"], "ready", r["ready"], "kept", r["kept"], "per_turn_tgs", [p["tgs"] for p in r["per_turn"]], "ttft", [p["ttft_s"] for p in r["per_turn"]],
                  "first64", [p["first64"] for p in r["per_turn"]], "hit1-16", [p["hit_1_16"] for p in r["per_turn"]],
                  "hit17-64", [p["hit_17_64"] for p in r["per_turn"]], "hit65+", [p["hit_65p"] for p in r["per_turn"]],
                  "fp_steady", r["fp_steady"], "fp_peak", r["fp_peak"], flush=True)
    print("SUMMARY")
    for n, _ in arms:
        v = [r["tgs"] for r in res[n]]
        if v: print(f"{n}: median {statistics.median(v):.2f} min {min(v):.2f} max {max(v):.2f} runs {v} ready {[r['ready'] for r in res[n]]} kept {[r['kept'] for r in res[n]]} fp_steady {[r['fp_steady'] for r in res[n]]} fp_peak {[r['fp_peak'] for r in res[n]]}")
