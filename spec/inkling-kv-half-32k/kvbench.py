#!/usr/bin/env python3
"""32k active-KV A/B for inkling-kv-half-32k (coordinator tooling, not engine code).
usage: kvbench.py <outdir> <reps> <arm>[,<arm>...]
Scenario: KVBENCH_SCEN=multi adds two warm-up turns (~4k, ~8k tokens) before r1.
Arms (see ARMS): each rep runs every arm once, interleaved (A B A B).
Per run: fresh server on PORT under the engine lock; 3 greedy streamed requests:
  r1  ~32.5k-token prompt + question            (cold prefill, 32k decode)
  r2  follow-up turn on r1                       (TTFT of a cached follow-up)
  r3  branch back: same long prefix, new question (restore of an older checkpoint)
A sampler polls /status every 0.2 s: max kv.active_bytes / kv.allocated_bytes /
phys_footprint while a request is decoding. Only the server this script started
(its own process group) is stopped."""
import hashlib, json, os, signal, statistics, subprocess, sys, threading, time, urllib.request

ROOT = "/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26"
PY = f"{ROOT}/python/bin/python3"
PROD_BIN = f"{ROOT}/engine/splash"
MODEL = "/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-models/.resolved/d73ee533f066c279fc7893a6ba628547eb501f6472571da1516ca93903c6a057"
LOCK = "/private/tmp/claude-501/kaplumba-disk.lock"
PORT = 19321
ARMS = {
    "base2": {"bin": PROD_BIN, "lanes": 2, "env": {}},
    "base1": {"bin": PROD_BIN, "lanes": 1, "env": {}},
    "det2": {"bin": PROD_BIN, "lanes": 2, "env": {}, "verify": "all"},
    "det1": {"bin": PROD_BIN, "lanes": 1, "env": {}, "verify": "all"},
}
extra = os.environ.get("KVBENCH_ARMS")  # JSON {"name": {"bin":..., "lanes":..., "env":{...}}}
if extra:
    ARMS.update(json.loads(extra))


def long_prompt(chars=108000):
    lines, i = [], 0
    while sum(len(l) for l in lines) < chars:
        i += 1
        lines.append(f"Entry {i}: the ledger records {i*7919 % 100003} units moved on day {i % 365}; no action is needed.\n")
    return "".join(lines)


P = long_prompt()
Q1 = "\nIn one sentence, what does the ledger's last entry say?"
Q3 = "\nIn one sentence, how many units does entry 17 record?"


def get(path, timeout=10):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=timeout) as r:
        return json.loads(r.read())


def stream(messages, max_tokens=256):
    body = {"model": "local/inkling-2-mini", "temperature": 0, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "messages": messages}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; text = []; usage = None; chunks = 0
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("reasoning_content") or d.get("reasoning") or "") + (d.get("content") or "")
                if piece:
                    if first is None:
                        first = time.time()
                    chunks += 1
                    text.append(piece)
    end = time.time()
    gen = (usage or {}).get("completion_tokens") or chunks
    return {"ttft_s": round((first or end) - t0, 3), "total_s": round(end - t0, 3),
            "decode_tps": round((gen - 1) / (end - first), 2) if first and end > first and gen > 1 else None,
            "usage": usage, "text": "".join(text)}


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True); self.stop = False; self.reset()

    def reset(self):
        self.mx = {"active": 0, "allocated": 0, "footprint": 0, "full": 0, "slim": 0, "samples": 0}

    def run(self):
        while not self.stop:
            try:
                s = get("/status", timeout=3)
                decoding = any((r.get("phase") == "decode") for r in (s.get("active_requests") or []) if isinstance(r, dict))
                if decoding:
                    kv = s["kv"]; m = self.mx; m["samples"] += 1
                    m["active"] = max(m["active"], kv.get("active_bytes", 0))
                    m["allocated"] = max(m["allocated"], kv.get("allocated_bytes", 0))
                    m["full"] = max(m["full"], kv.get("window", {}).get("full_pages", 0))
                    m["slim"] = max(m["slim"], kv.get("window", {}).get("slim_pages", 0))
                    fp = s.get("memory_governor", {}).get("host_telemetry", {}).get("phys_footprint_bytes", 0)
                    m["footprint"] = max(m["footprint"], fp)
            except Exception:
                pass
            time.sleep(0.2)


def run(arm, cfg, outdir):
    log = open(f"{outdir}/server.log", "w")
    env = dict(os.environ, PYTHONPATH=ROOT, **cfg.get("env", {}))
    args = ["/usr/bin/lockf", "-k", "-t", "0", LOCK, PY, "-m", "server.server", MODEL, "--model", "local/inkling-2-mini",
            "--port", str(PORT), "--binary", cfg["bin"], "--max-memory", "17G", "--max-context", "65536",
            "--kv-format", "bf16", "--verify-rows", cfg.get("verify", "auto"), "--max-cache-disk", "4G", "--expert-memory", "8G",
            "--max-concurrent-requests", str(cfg["lanes"])]
    srv = subprocess.Popen(args, cwd=os.path.expanduser("~"), env=env, stdout=log, stderr=subprocess.STDOUT,
                           start_new_session=True)
    sampler = Sampler()
    try:
        t0 = time.time()
        while True:
            if srv.poll() is not None:
                raise RuntimeError(f"server exited rc={srv.returncode} (75 = engine lock busy); see {outdir}/server.log")
            try:
                if get("/status", timeout=3).get("ready"):
                    break
            except Exception:
                pass
            if time.time() - t0 > 900:
                raise RuntimeError("server never became ready")
            time.sleep(2)
        res = {"arm": arm, "cfg": cfg, "load_s": round(time.time() - t0, 1)}
        sampler.start()
        if os.environ.get("KVBENCH_SCEN") == "multi":
            # Grow the chat first (~4k then ~8k tokens) so earlier turns leave cached states,
            # as in the inkling-active-kv-lossless decode-samples.json workload.
            warm = []
            for cut in (13300, 26600):
                warm.append(stream([{"role": "user", "content": P[:cut] + Q1}], max_tokens=32))
            res["warm"] = [{"ttft_s": w["ttft_s"], "usage": w["usage"]} for w in warm]
            sampler.reset()
        r1 = stream([{"role": "user", "content": P + Q1}]); r1["kv"] = dict(sampler.mx); sampler.reset()
        ans = r1["text"].split("</think>")[-1]
        r2 = stream([{"role": "user", "content": P + Q1}, {"role": "assistant", "content": ans},
                     {"role": "user", "content": "Which day was that entry on?"}]); r2["kv"] = dict(sampler.mx); sampler.reset()
        r3 = stream([{"role": "user", "content": P + Q3}]); r3["kv"] = dict(sampler.mx)
        res.update({"r1": r1, "r2": r2, "r3": r3})
        json.dump(res, open(f"{outdir}/result.json", "w"), indent=1)
        return res
    finally:
        sampler.stop = True
        try:
            os.killpg(srv.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            srv.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(srv.pid, signal.SIGKILL); srv.wait()
        time.sleep(3)


def MiB(b):
    return round(b / 2**20)


if __name__ == "__main__":
    out, reps, arms = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(",")
    os.makedirs(out, exist_ok=True)
    rows = []
    for rep in range(reps):
        for arm in arms:
            d = f"{out}/{arm}-{rep+1}"; os.makedirs(d, exist_ok=True)
            r = run(arm, ARMS[arm], d)
            k = r["r1"]["kv"]
            row = {"arm": arm, "rep": rep + 1, "prompt_tokens": (r["r1"]["usage"] or {}).get("prompt_tokens"),
                   "kv_active_MiB": MiB(k["active"]), "kv_alloc_MiB": MiB(k["allocated"]), "full": k["full"], "slim": k["slim"],
                   "footprint_MiB": MiB(k["footprint"]), "r1_ttft": r["r1"]["ttft_s"], "r1_tps": r["r1"]["decode_tps"],
                   "r2_ttft": r["r2"]["ttft_s"], "r2_tps": r["r2"]["decode_tps"], "r3_ttft": r["r3"]["ttft_s"],
                   "r3_tps": r["r3"]["decode_tps"], "samples": k["samples"],
                   "text_hash": hashlib.sha256("\x00".join(r[x]["text"] for x in ("r1", "r2", "r3")).encode()).hexdigest()[:12]}
            rows.append(row); print(json.dumps(row), flush=True)
    json.dump(rows, open(f"{out}/rows.json", "w"), indent=1)
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm]
        for key in ("kv_active_MiB", "kv_alloc_MiB", "footprint_MiB", "r1_ttft", "r1_tps", "r2_ttft", "r3_ttft"):
            vals = [r[key] for r in rs if r[key] is not None]
            if vals:
                print(f"{arm:8s} {key:14s} median {statistics.median(vals)}  range {min(vals)}..{max(vals)}")
