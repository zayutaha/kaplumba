#!/usr/bin/env python3
"""T20 ledger/experiment runner. One fresh server per run, under the disk lockf.
usage: ledger.py OUTDIR N ARMS   ARMS = "label|K=V,K=V;label2|K=V"  (order = run order, repeat labels to interleave)
Base = ra-off arm of the durable harness. Extra env per arm overrides. Saves full /status before/after,
iostat drive-level 1 s samples during the request, engine traces if SPLASH_DECODE_TRACE etc. are in arm env
(the literal token {OUT} in a value is replaced by the run's file prefix). Evicts shards before each run."""
import json, os, re, signal, subprocess, sys, time
RT = os.path.expanduser("~/.kaplumba/splash-runtime")
sys.path.insert(0, RT + "/harness")
import five_theories as ft
ft.ROOT = RT + "/server-src-9513de3"; ft.PYTHON = RT + "/.venv/bin/python"; ft.BINARY = RT + "/bin/splash"
SP = "/Users/zayaantaha/coding/kaplumba/spec/splash-ssd-read-ceiling/bench/live_ab"
OUT = sys.argv[1]; N = int(sys.argv[2])
ARMS = [(a.split("|")[0], dict(kv.split("=", 1) for kv in a.split("|")[1].split(",") if kv) if "|" in a else {}) for a in sys.argv[3].split(";")]
EXTRA_ARGS = os.environ.get("LEDGER_EXTRA_ARGS", "").split()
VERIFY = os.environ.get("LEDGER_VERIFY", "auto")
LOCK = "/private/tmp/claude-501/kaplumba-disk.lock"
SHARDS = [os.path.expanduser("~/.kaplumba/models/splash-iq3/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000%d-of-00002.gguf" % i) for i in (1, 2)]
MODEL_DIR = ft.MODEL_DIR

def run(label, extra, idx):
    name = f"{idx:02d}-{label}"; pre = os.path.join(OUT, name)
    subprocess.run([SP + "/evict"] + SHARDS, capture_output=True, text=True)
    env = dict(os.environ); env.update(ft.BASE_ENV); env["SPLASH_EXPERT_READ_AHEAD"] = "off"; env["PYTHONPATH"] = ft.ROOT
    for k, v in extra.items(): env[k] = v.replace("{OUT}", pre)
    args = [ft.PYTHON, "-m", "server.server", MODEL_DIR, "--model", ft.MODEL_ID, "--port", str(ft.PORT),
            "--binary", ft.BINARY, "--expert-memory", "9200M", "--ple-memory", "25165824", "--max-context", "8192",
            "--kv-format", "int8", "--state-format", "fp32", "--verify-rows", VERIFY] + EXTRA_ARGS
    logp = pre + ".server.log"
    cmd = ["/usr/bin/lockf", "-k", LOCK] + args
    srv = subprocess.Popen(cmd, cwd=ft.ROOT, env=env, stdout=open(logp, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    rec = {"run": name, "label": label, "env": extra, "n": N}
    io = None
    try:
        before = ft.wait_ready()
        ioc0 = subprocess.run(["iostat", "-I", "-d", "disk0"], capture_output=True, text=True).stdout.split("\n")[-2].split()
        io = subprocess.Popen(["iostat", "-d", "-w", "1", "disk0"], stdout=open(pre + ".iostat.txt", "w"))
        json.dump(before, open(pre + ".status0.json", "w"))
        t0 = time.time(); elapsed, payload = ft.request(ft.PROSE, N); t1 = time.time()
        after = ft.status()
        ioc1 = subprocess.run(["iostat", "-I", "-d", "disk0"], capture_output=True, text=True).stdout.split("\n")[-2].split()
        json.dump(after, open(pre + ".status1.json", "w"))
        rec["iostat_total_MB"] = float(ioc1[2]) - float(ioc0[2]); rec["iostat_xfrs"] = float(ioc1[1]) - float(ioc0[1])
        open(pre + ".sse", "wb").write(payload)
        text = payload.decode("utf-8", "replace")
        spec = ft.object_after(text, '"speculation"'); lat = ft.object_after(text, '"request_latency"'); usage = ft.object_after(text, '"usage"')
        s0, s1 = ft.decode_of(before), ft.decode_of(after)
        ntok = usage.get("completion_tokens") or N; ftd = lat.get("first_token_to_done_ms") or 1
        demand = round(ft.num(s1.get("demand_read_bytes")) - ft.num(s0.get("demand_read_bytes")))
        done = ft.parse_done(ft.last_done(logp))
        rec.update(tok_s=done.get("reported_tok_s"), tok_per_cycle=done.get("tokens_per_cycle"), ntok=ntok, ftd_ms=ftd,
                   cycles=spec.get("cycles"), demand_bytes=demand, mb_per_token=round(demand / ntok / 1e6, 1),
                   tok_s_calc=round(ntok / (ftd / 1000), 2), gbs=round(demand / 1e9 / (ftd / 1000), 2),
                   request_wall_s=round(elapsed, 2), t0=t0, t1=t1)
    except Exception as e:
        rec["error"] = repr(e)
    finally:
        if io: io.terminate()
        for pid in subprocess.run(["pgrep", "-f", "^" + ft.PYTHON + " -m server.server"], capture_output=True, text=True).stdout.split():
            if int(pid) != srv.pid:
                try: os.kill(int(pid), signal.SIGTERM)
                except Exception: pass
        try: srv.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(srv.pid, signal.SIGKILL); srv.wait()
    time.sleep(3)
    rec["resident_after"] = subprocess.run([SP + "/evict"] + SHARDS, capture_output=True, text=True).stdout.strip().replace("\n", " | ")
    return rec

os.makedirs(OUT, exist_ok=True)
for i, (label, extra) in enumerate(ARMS, 1):
    r = run(label, extra, i)
    open(os.path.join(OUT, "runs.jsonl"), "a").write(json.dumps(r) + "\n")
    print(json.dumps(r), flush=True)
