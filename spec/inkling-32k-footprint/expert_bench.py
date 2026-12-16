#!/usr/bin/env python3
"""Matched 32k footprint A/B on the Inkling Splash diagnostic build.
usage: bench.py <outdir> <reps>
Arms: base (lanes 2, as Studio ran) and one (lanes 1). Interleaved A B A B.
Each run: fresh server under the engine lock, one ~32k-token greedy request,
footprint of the server tree via /usr/bin/footprint, then the server is stopped.
Only the server this script starts is ever stopped."""
import json, os, re, subprocess, sys, time, urllib.request, statistics

ROOT = "/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26"
PY = f"{ROOT}/python/bin/python3"
BIN = f"{ROOT}/engine/splash"
MODEL = "/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-models/.resolved/d73ee533f066c279fc7893a6ba628547eb501f6472571da1516ca93903c6a057"
LOCK = "/private/tmp/claude-501/kaplumba-disk.lock"
PORT = 19321
ARMS = {"base": 2, "one": 1}

def prompt(target_chars=100000):
    lines, i = [], 0
    while sum(len(l) for l in lines) < target_chars:
        i += 1
        lines.append(f"Entry {i}: the ledger records {i*7919 % 100003} units moved on day {i % 365}; no action is needed.\n")
    return "".join(lines) + "\nIn one sentence, what does the ledger's last entry say?"

def footprints():
    pids = subprocess.run(["pgrep", "-f", "engine/splash serve-native|server.server .*--port " + str(PORT)],
                          capture_output=True, text=True).stdout.split()
    out = {}
    for p in pids:
        cmd = subprocess.run(["ps", "-o", "command=", "-p", p], capture_output=True, text=True).stdout
        if "lockf" in cmd or "pgrep" in cmd:
            continue
        js = f"/tmp/fp-{p}.json" if False else os.path.join(os.environ.get("TMPDIR", "/tmp"), f"fp-{p}.json")
        subprocess.run(["footprint", "-p", p, "-j", js], capture_output=True, text=True)
        try:
            pr = json.load(open(js))["processes"][0]["auxiliary"]
            cur, peak = int(pr["phys_footprint"]), int(pr["phys_footprint_peak"])
        except Exception:
            cur = peak = 0
        out[p] = {"cmd": cmd.strip()[:60], "now": cur, "peak": peak}
    return out

def get(path, body=None, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"} if body else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def run(arm, lanes, outdir, ctx=32768):
    log = open(f"{outdir}/server.log", "w")
    env = dict(os.environ, PYTHONPATH=ROOT)
    args = ["/usr/bin/lockf", "-k", "-t", "0", LOCK, PY, "-m", "server.server", MODEL, "--model", "local/inkling-2-mini",
            "--port", str(PORT), "--binary", BIN, "--max-memory", "17G", "--max-context", str(ctx),
            "--expert-memory", os.environ.get("EXPERT_MEM", "8589934592"), "--kv-format", "bf16", "--max-concurrent-requests", str(lanes), "--verify-rows", "auto", "--max-cache-disk", "4G"]
    srv = subprocess.Popen(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        t0 = time.time()
        while True:
            if srv.poll() is not None:
                raise RuntimeError(f"server exited rc={srv.returncode}; see {outdir}/server.log")
            try:
                get("/v1/models", timeout=3); break
            except Exception:
                if time.time() - t0 > 900: raise RuntimeError("server never became ready")
                time.sleep(2)
        load_s = time.time() - t0
        base = footprints()
        t1 = time.time()
        r = get("/v1/chat/completions", {"model": "local/inkling-2-mini", "temperature": 0, "max_tokens": 256,
                                          "messages": [{"role": "user", "content": prompt()}]})
        wall = time.time() - t1
        after = footprints()
        msg = r["choices"][0]["message"]; text = (msg.get("reasoning_content") or msg.get("reasoning") or "") + "\n||\n" + (msg.get("content") or "")
        res = {"arm": arm, "lanes": lanes, "load_s": round(load_s, 1), "request_s": round(wall, 2),
               "usage": r.get("usage"), "message": msg, "text": text, "footprint_before_request": base, "footprint_after_request": after}
        json.dump(res, open(f"{outdir}/result.json", "w"), indent=1)
        return res
    finally:
        subprocess.run(["pkill", "-TERM", "-f", f"server.server {MODEL}"], capture_output=True)
        time.sleep(5)

if __name__ == "__main__":
    out, reps = sys.argv[1], int(sys.argv[2])
    os.makedirs(out, exist_ok=True)
    for rep in range(reps):
        for arm, lanes in ARMS.items():
            d = f"{out}/{arm}-{rep+1}"; os.makedirs(d, exist_ok=True)
            res = run(arm, lanes, d)
            tot = sum(v["peak"] for v in res["footprint_after_request"].values())
            print(f"{arm} rep{rep+1}: prompt_tokens={res['usage'] and res['usage'].get('prompt_tokens')} "
                  f"tree_peak_MiB={tot/2**20:.0f} answer={(res['message'].get('content') or '')[:60]!r}", flush=True)
