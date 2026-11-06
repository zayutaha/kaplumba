#!/usr/bin/env python3
"""Multi-turn sampled chat benchmark: one engine, N turns, per-turn TTFT / tg/s / cached tokens / expert bytes.
Usage: mt_probe.py OUTDIR '<extra json>'   (extra keys as probe3: _BIN, _SAMPLING, _SEED, _MAXTOK, SPLASH_* env)"""
import json, os, re, signal, subprocess, sys, time, urllib.request
sys.path.insert(0, "/Users/zayaantaha/.kaplumba/scratch/harness/t1")
import five_theories as ft
ft.PYTHON = os.path.expanduser("~/.kaplumba/splash-runtime/.venv/bin/python")
PRESETS = {
    "nothink": dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0),
    "think": dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0),
    "greedy": dict(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0),
}
TURNS = [
    "Hey! Can you help me plan a weekend trip to Kyoto?",
    "I mostly like temples and food. What should I do on Saturday?",
    "Nice. Any good ramen spots near there?",
    "Write me a short packing list for late autumn.",
    "What's the best way to get from Kyoto Station to Arashiyama?",
    "Thanks! Summarize the whole plan in one paragraph.",
]
OUT = sys.argv[1]; EXTRA = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
BIN = EXTRA.pop("_BIN", os.path.expanduser("~/.kaplumba/bin/best/splash-engine"))
PRESET = EXTRA.pop("_SAMPLING", "nothink"); SEED = int(EXTRA.pop("_SEED", "42")); MAXTOK = int(EXTRA.pop("_MAXTOK", "400"))
VR = EXTRA.pop("_VERIFY_ROWS", "auto")
ROOT = EXTRA.pop("_ROOT", ft.ROOT); THINK = float(EXTRA.pop("_THINK", "0"))
os.makedirs(OUT, exist_ok=True)
env = dict(os.environ); env.update(ft.BASE_ENV); env["PYTHONPATH"] = ROOT; env.update(EXTRA)
args = [ft.PYTHON, "-m", "server.server", ft.MODEL_DIR, "--model", ft.MODEL_ID, "--port", str(ft.PORT), "--binary", BIN,
        "--expert-memory", "9200M", "--ple-memory", "25165824", "--max-context", "8192", "--kv-format", "int8",
        "--state-format", "fp32", "--verify-rows", VR]
srv = subprocess.Popen(args, cwd=ROOT, env=env, stdout=open(OUT + "/server.log", "w"), stderr=subprocess.STDOUT,
                       start_new_session=True)


def turn(messages):
    body = {"model": ft.MODEL_ID, "messages": messages, "max_tokens": MAXTOK, "seed": SEED, "stream": True,
            "stream_options": {"include_usage": True}, **PRESETS[PRESET],
            "chat_template_kwargs": {"enable_thinking": PRESET == "think"}}
    if PRESET != "think":
        body["reasoning_effort"] = "none"
    req = urllib.request.Request(f"http://127.0.0.1:{ft.PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic(); first = None; text = []; usage = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:]); usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                c = (ch.get("delta") or {}).get("content")
                if c:
                    if first is None:
                        first = time.monotonic()
                    text.append(c)
    end = time.monotonic()
    return "".join(text), (first - t0) if first else None, end - (first or t0), (usage or {}).get("completion_tokens", 0)


def pf(st):
    p = st["streamed_experts"]["prefill"]; d = st["streamed_experts"]["decode"]; m = st["metrics"]
    return dict(pread=p["read"], pbytes=p["read_bytes"], prouted=p["routed"], dread=d["read"], dbytes=d["read_bytes"],
                drouted=d["routed"], dtok=m["decode_output_tokens"], dwall=m["decode_wall_ms"],
                pwall=m.get("prefill_wall_ms", 0), ptok=m.get("prefill_input_tokens", 0))


def wait_done(log_path, n, timeout=30):
    """Return the n-th 'Done ·' line of server.log parsed (turn n). Polls briefly: the log line may flush late."""
    end = time.monotonic() + timeout
    while True:
        lines = [ln for ln in open(log_path, errors="replace").read().splitlines() if "Done ·" in ln]
        if len(lines) >= n or time.monotonic() > end:
            break
        time.sleep(0.5)
    if len(lines) < n:
        return {}
    ln = lines[n - 1]
    out = {}
    m = re.search(r"output ([\d,]+)", ln); out["output"] = int(m.group(1).replace(",", "")) if m else None
    m = re.search(r"TTFT ([\d.]+)s", ln); out["ttft_ms"] = round(float(m.group(1)) * 1000) if m else None
    m = re.search(r"([\d.]+) tok/s", ln); out["tgs"] = float(m.group(1)) if m else None
    return out


rows = []
try:
    st = ft.wait_ready(); json.dump(st, open(OUT + "/status-0.json", "w"))
    messages = []
    for i, u in enumerate(TURNS, 1):
        if i > 1 and THINK: time.sleep(THINK)
        messages.append({"role": "user", "content": u})
        b = pf(ft.status())
        reply, ttft, gen, n = turn(messages)
        done = wait_done(OUT + "/server.log", i)
        st = ft.status(); json.dump(st, open(OUT + f"/status-{i}.json", "w")); a = pf(st)
        messages.append({"role": "assistant", "content": reply})
        log = open(OUT + "/server.log", errors="replace").read()
        started = re.findall(r"Started · input ([\d,]+) · cached ([\d,]+)", log)[-1]
        dt = a["dtok"] - b["dtok"]; dw = a["dwall"] - b["dwall"]
        # Authoritative per-turn numbers come from the i-th "Done ·" line in server.log.
        # Status-counter deltas (prefill_*, dec_*) lag into the next turn's snapshot: APPROXIMATE.
        row = dict(turn=i, input=int(started[0].replace(",", "")), cached=int(started[1].replace(",", "")),
                   ttft_ms=done.get("ttft_ms"), client_ttft_ms=round(ttft * 1000) if ttft else None,
                   prefill_ms=round(a["pwall"] - b["pwall"]), prefill_GB=round((a["pbytes"] - b["pbytes"]) / 1e9, 2),
                   prefill_hit_approx=round(1 - (a["pread"] - b["pread"]) / max(1, a["prouted"] - b["prouted"]), 3),
                   out=done.get("output"), tgs=done.get("tgs"),
                   dec_hit_approx=round(1 - (a["dread"] - b["dread"]) / max(1, a["drouted"] - b["drouted"]), 3),
                   dec_MBtok_approx=round((a["dbytes"] - b["dbytes"]) / max(dt, 1) / 1e6),
                   status_out=dt, status_tgs=round(dt / dw * 1000, 2) if dw else None)
        rows.append(row); print(json.dumps(row), flush=True)
    json.dump(rows, open(OUT + "/turns.json", "w"), indent=1)
    open(OUT + "/transcript.json", "w").write(json.dumps(messages, indent=1, ensure_ascii=False))
    tg = [r["tgs"] for r in rows if r["tgs"]]; tt = [r["ttft_ms"] for r in rows if r["ttft_ms"]]
    tw = sum(r["out"] for r in rows if r["tgs"]) / max(1e-9, sum(r["out"] / r["tgs"] for r in rows if r["tgs"]))
    print(f"SUMMARY tg/s per-turn {tg} | token-weighted {tw:.2f} | TTFT ms {tt}", flush=True)
finally:
    try:
        os.killpg(srv.pid, signal.SIGTERM); srv.wait(timeout=60)
    except Exception:
        os.killpg(srv.pid, signal.SIGKILL)
