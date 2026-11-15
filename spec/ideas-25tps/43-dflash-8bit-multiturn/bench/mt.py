#!/usr/bin/env python3
"""Multi-turn sampled benchmark (spec 43). usage: mt.py <outdir> <pairs> NAME:K=V;K=V [NAME2:...]
One fresh server per arm rep (stack_ab.serve, which holds the disk lock itself), same server across 4 turns."""
import os, sys, json, time, statistics, subprocess, threading, urllib.request
sys.path.insert(0, os.path.expanduser("~/.kaplumba/dev/wt-stack/spec/splash-stack-wins/bench"))
import stack_ab as S
WT = os.path.expanduser("~/.kaplumba/dev/wt-dflash8")
S.ROOT = WT; S.BINARY = WT + "/build/splash"; S.PORT = int(os.environ.get("MT_PORT", "18995"))
S.BASE_ENV.update({"SPLASH_KEEP_LANE": "1", "SPLASH_IDLE_REPLAY": "1", "SPLASH_LOOKAHEAD_REUSE_DOWN": "1",
                   "SPLASH_EXPERT_SLOTS_BY_LAYER": "optimal"})
TURNS = [
 "Write a detailed explanation of how a log-structured merge tree works, including compaction, bloom filters and write amplification.",
 "Now compare it with a B-tree for a read-heavy workload and say when you would choose each. Use concrete numbers.",
 "Given that, design a small key-value store API in Rust for a single-user app. Show the main structs and function signatures with short comments.",
 "Finally, write a test plan for that store: list the failure modes (crashes, torn writes, full disk) and how each test would check them.",
]
_orig_wait = S.wait_ready
def _alive():
    return subprocess.run(["pgrep", "-f", f"server.server .*--port {S.PORT} "], capture_output=True).returncode == 0
def wait_ready_watch(timeout=7200):
    deadline = time.monotonic() + timeout; seen = False; t = 0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{S.PORT}/status", timeout=5) as r:
                j = json.loads(r.read())
                if j.get("ready") is True or j.get("status") == "ready": return j
        except Exception: pass
        if time.monotonic() - t > 5:
            t = time.monotonic(); a = _alive()
            if a: seen = True
            elif seen: raise RuntimeError("server process died before ready (see server.log)")
        time.sleep(0.5)
    raise TimeoutError("Server did not become ready")
S.wait_ready = wait_ready_watch
NTOK = int(os.environ.get("MT_NTOK", "384"))
def stream(messages, seed):
    body = {"model": S.MODEL_ID, "messages": messages, "max_tokens": NTOK, "seed": seed, "stream": True,
            "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0}
    req = urllib.request.Request(f"http://127.0.0.1:{S.PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic(); first = None; text = ""
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            try: j = json.loads(line[5:])
            except Exception: continue
            for c in j.get("choices", []):
                t = c.get("delta", {}).get("content")
                if t:
                    if first is None: first = time.monotonic() - t0
                    text += t
    return text, (first or 0.0), time.monotonic() - t0
def sdiff(a, b):
    ma, mb = a["metrics"], b["metrics"]; k = lambda x: mb.get(x, 0) - ma.get(x, 0)
    ea, eb = a["streamed_experts"]["decode"], b["streamed_experts"]["decode"]
    tok = k("decode_output_tokens"); wall = k("decode_wall_ms")
    routed = eb["routed"] - ea["routed"]; read = eb["read"] - ea["read"]
    cyc = k("drafted_tokens")
    return dict(tok=tok, wall_ms=round(wall, 1), tgs=round(tok / wall * 1000, 2) if wall else 0, drafted=cyc,
                accepted=k("accepted_draft_tokens"), mb_tok=round((eb["read_bytes"] - ea["read_bytes"]) / max(tok, 1) / 1e6, 1),
                hit=round(1 - read / max(1, routed), 3), prefill_tokens=k("prefill_input_tokens"))
def run_conv(rep, d, extra, ops=False):
    def work(before):
        msgs = []; per = []; prev = before
        for i, u in enumerate(TURNS):
            msgs.append({"role": "user", "content": u})
            text, ttft, tot = stream(msgs, 42 + i)
            msgs.append({"role": "assistant", "content": text})
            cur = S.status(); r = sdiff(prev, cur); r.update(turn=i + 1, ttft_s=round(ttft, 2), total_s=round(tot, 1), chars=len(text))
            per.append(r); prev = cur
        json.dump(S.status(), open(d + "/status-final.json", "w"))
        tok = sum(p["tok"] for p in per); wall = sum(p["wall_ms"] for p in per)
        dr = sum(p["drafted"] for p in per); ac = sum(p["accepted"] for p in per)
        return dict(per_turn=per, tgs=round(tok / wall * 1000, 2), tok=tok, drafted=dr, accepted=ac,
                    tau=round(tok / max(1, tok - ac), 3), mb_tok=round(statistics.mean(p["mb_tok"] for p in per), 1),
                    hit=round(statistics.mean(p["hit"] for p in per), 3))
    return S.serve("c", d, extra, work)
def sample_fp():
    best = cur = 0
    try:
        for p in subprocess.run(["pgrep", "-f", S.BINARY + " serve-native"], capture_output=True, text=True).stdout.split():
            o = subprocess.run(["footprint", "-p", p, "-f", "bytes", "--noCategories"], capture_output=True, text=True).stdout
            for line in o.splitlines():
                line = line.strip()
                if line.startswith("phys_footprint_peak:"): best = max(best, int(line.split(":")[1].split()[0]))
                elif line.startswith("phys_footprint:"): cur = max(cur, int(line.split(":")[1].split()[0]))
    except Exception as e: print("fp err", e)
    return best, cur
if __name__ == "__main__":
    out, pairs = os.path.abspath(sys.argv[1]), int(sys.argv[2])
    arms = []
    for a in sys.argv[3:]:
        n, _, kv = a.partition(":"); arms.append((n, dict(x.split("=", 1) for x in kv.split(";") if x)))
    res = {n: [] for n, _ in arms}
    for rep in range(1, pairs + 1):
        for name, extra in arms:
            d = os.path.join(out, f"{name}_{rep}"); os.makedirs(d, exist_ok=True)
            curs = []; peak = [0]; stop = threading.Event()
            def poll():
                time.sleep(20)
                while not stop.is_set():
                    pk, cu = sample_fp(); peak[0] = max(peak[0], pk, cu)
                    if cu > 0: curs.append(cu)
                    stop.wait(5)
            th = threading.Thread(target=poll, daemon=True); th.start()
            try: r = run_conv(rep, d, extra)
            finally: stop.set()
            r["fp_steady"] = statistics.median(curs[-6:]) if curs else 0; r["fp_peak"] = peak[0]
            json.dump(r, open(d + "/result.json", "w"), indent=1)
            res[name].append(r)
            print("RUN", name, rep, "tgs", r["tgs"], "turns", [p["tgs"] for p in r["per_turn"]], "ttft", [p["ttft_s"] for p in r["per_turn"]],
                  "tau", r["tau"], "mb_tok", r["mb_tok"], "hit", r["hit"], "fp_steady", r["fp_steady"], "fp_peak", r["fp_peak"], flush=True)
    print("SUMMARY")
    for n, _ in arms:
        v = [r["tgs"] for r in res[n]]
        print(f"{n}: median {statistics.median(v):.2f} min {min(v):.2f} max {max(v):.2f} runs {v} tau {[r['tau'] for r in res[n]]} fp_steady {[r['fp_steady'] for r in res[n]]}")
