#!/usr/bin/env python3
"""Spec 60 T2: one traced decode run against one control, through the GPU runner.

Same command shape as spec 29's run B (reconcile.md): splash-chat's production env (`sc.ENGINE_ENV`), one
server per run, one streaming chat request, `nothink` sampling, ~300 output tokens. The traced arm adds
SPLASH_DECODE_SSD_TRACE=1; the control arm runs the same binary without it and must print no trace lines.

Measured per run: client decode tokens/s (first delta -> last delta), the server's own `Done · ... N tok/s`
line, per-cycle SSD numbers from the trace, and median tok/s over the run's steady cycles.

  python3 .../bench_common/gpujob.py fb60 --timeout 3600 -- python3 -u .../60-.../bench/t2_decode.py
"""
import argparse, json, os, random, re, signal, statistics, subprocess, sys, time, urllib.request
import importlib.machinery, importlib.util

BENCH_COMMON = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common"
sys.path.insert(0, BENCH_COMMON)
import modellock

_sc_path = os.path.expanduser("~/.kaplumba/bin/splash-chat")
_ldr = importlib.machinery.SourceFileLoader("splash_chat", _sc_path)
sc = importlib.util.module_from_spec(importlib.util.spec_from_loader("splash_chat", _ldr))
_ldr.exec_module(sc)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "evidence", "t2")
BIN = os.path.expanduser("~/.kaplumba/dev/wt-60-fb/build-60/splash")
PORT = 19060
CORPUS = os.path.expanduser("~/.kaplumba/dev/prefill-corpus")
SRC = sorted(__import__("glob").glob(CORPUS + "/runtime/**/*.cpp", recursive=True))
MAX_TOKENS = 320


def get(path, t=5):
    with urllib.request.urlopen("http://127.0.0.1:%d%s" % (PORT, path), timeout=t) as r:
        return json.loads(r.read())


def stop(srv):
    try:
        if srv.poll() is None:
            os.killpg(srv.pid, signal.SIGTERM)
            try:
                srv.wait(timeout=90)
            except subprocess.TimeoutExpired:
                os.killpg(srv.pid, signal.SIGKILL)
                srv.wait(timeout=30)
    finally:
        modellock.release()


def start(d, trace, extra=None):
    log = os.path.join(d, "server.log")
    env = os.environ.copy()
    env.update(sc.ENGINE_ENV)
    env.update(extra or {})
    env["PYTHONPATH"] = sc.ROOT
    env.pop("SPLASH_DECODE_SSD_TRACE", None)
    if trace:
        env["SPLASH_DECODE_SSD_TRACE"] = "1"
    args = ["/usr/bin/lockf", "-k", "-t", "0", sc.LOCK, sc.PY, "-m", "server.server", sc.MODEL_DIR,
            "--model", sc.MODEL_ID, "--port", str(PORT), "--binary", BIN,
            "--expert-memory", "9200M", "--ple-memory", "25165824", "--max-context", "16384",
            "--kv-format", "int8", "--state-format", "fp32", "--verify-rows", "auto"]
    modellock.acquire(who="fb60-t2")
    out = open(log, "w")
    srv = subprocess.Popen(["caffeinate", "-ims"] + args, cwd=sc.ROOT, env=env,
                           stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    print("  loading model (log %s)" % log, flush=True)
    try:
        while True:
            try:
                if get("/status").get("ready"):
                    break
            except Exception:
                pass
            if modellock.pressure_failed(log):
                stop(srv)
                raise RuntimeError("memory pressure at load")
            if srv.poll() is not None:
                raise RuntimeError("server died rc=%s: %s"
                                   % (srv.returncode, open(log, errors="replace").read()[-400:]))
            if time.time() - t0 > 900:
                stop(srv)
                raise TimeoutError("load > 15 min")
            time.sleep(2)
    except BaseException:
        modellock.release()
        raise
    print("  ready in %.0fs" % (time.time() - t0), flush=True)
    return srv


def prompt():
    rnd = random.Random("fb60-t2")
    text, n = [], 0
    while n < 700:
        f = SRC[rnd.randrange(len(SRC))]
        lines = open(f, errors="replace").read().splitlines()
        for line in lines[rnd.randrange(max(1, len(lines))):]:
            text.append(line)
            n += len(line) + 1
            if n >= 700:
                break
    return ("Read this code:\n\n" + "\n".join(text)[:700]
            + "\n\nExplain in detail how it works, step by step.")


def stream(max_tokens):
    body = {"model": sc.MODEL_ID, "messages": [{"role": "user", "content": prompt()}],
            "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none",
            **sc.PRESETS["nothink"]}
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT,
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    first = None
    stamps = []
    usage = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if "error" in ev:
                raise RuntimeError("server error: %r" % (ev["error"],))
            usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {}
                if (delta.get("content") or delta.get("reasoning_content")):
                    now = time.monotonic() - t0
                    stamps.append(now)
                    if first is None:
                        first = now
    return dict(ttft_ms=first * 1000.0, wall=time.monotonic() - t0, stamps=stamps, usage=usage or {})


def done_line(path):
    for line in open(path, errors="replace"):
        m = re.search(r"Done · .*?([0-9.]+) tok/s · ([0-9.]+) tok/cycle", line)
        if m:
            return float(m.group(1)), float(m.group(2))
    return None, None


CYC = re.compile(r"\[ssdtrace\] cycle (.*)$")


def trace_cycles(path):
    """Every `[ssdtrace] cycle ...` line as a dict of its k=v pairs."""
    out = []
    for line in open(path, errors="replace"):
        m = CYC.search(line)
        if not m:
            continue
        row = {}
        for tok in m.group(1).split():
            k, _, v = tok.partition("=")
            try:
                row[k] = float(v)
            except ValueError:
                row[k] = v
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--arms", default="off,on", help="which arms to run: off (flag off) and/or on (trace)")
    ap.add_argument("--env", default="", help="extra engine env, comma separated K=V, applied after splash-chat's")
    a = ap.parse_args()
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    extra = dict(kv.split("=", 1) for kv in (s.strip() for s in a.env.split(",")) if kv)
    os.makedirs(a.out, exist_ok=True)
    print("bin:", BIN)
    print("server root:", sc.ROOT, flush=True)
    runs = {}
    for arm, trace in (("off", False), ("on", True)):
        if arm not in arms:
            continue
        d = os.path.join(a.out, arm)
        os.makedirs(d, exist_ok=True)
        print("\n== arm %s (SPLASH_DECODE_SSD_TRACE=%s)" % (arm, "1" if trace else "off"), flush=True)
        if extra:
            print("  extra env:", extra, flush=True)
        srv = start(d, trace, extra)
        try:
            r = stream(MAX_TOKENS)
            time.sleep(1.5)
        finally:
            stop(srv)
        log = os.path.join(d, "server.log")
        cycles = trace_cycles(log)
        srv_tgs, tau = done_line(log)
        st = r["stamps"][1:]
        client_tgs = (len(st) - 1) / (st[-1] - st[0]) if len(st) > 1 else 0.0
        u = r["usage"]
        runs[arm] = dict(trace=cycles, ttft_ms=r["ttft_ms"], server_tgs=srv_tgs, server_tau=tau,
                         client_tgs=client_tgs, usage=u, deltas=len(r["stamps"]))
        print("  ttft %.1f ms  deltas %d  usage %s  client %.2f tok/s  server %s tok/s  trace cycles %d"
              % (r["ttft_ms"], len(r["stamps"]), {k: v for k, v in u.items() if k != "prompt_tokens_details"},
                 client_tgs, srv_tgs, len(cycles)), flush=True)
        if arm == "off" and cycles:
            print("  WARNING: the control arm printed trace lines", flush=True)

    # ---- per-cycle numbers (steady cycles only) ---------------------------------------------------
    out = {"runs": {}, "bin": BIN, "max_tokens": MAX_TOKENS}
    for arm, run in runs.items():
        cy = run["trace"]
        body = cy[1:] if len(cy) > 1 else cy                  # first cycle carries prefill
        # Cycles with no demand read are idle replay (SPLASH_IDLE_REPLAY=1), not decode work.
        body = [c for c in body if c.get("bytes", 0) > 0 and c.get("steps", 0) > 0 and c.get("cycle_ms", 0) > 0]
        if body:
            med = statistics.median([c.get("cycle_ms", 0) for c in body])
            body = [c for c in body if c.get("cycle_ms", 0) <= 2.0 * med]   # drop edge cycles
        comp = run["usage"].get("completion_tokens") or 0
        tau = (comp - 1) / len(body) if body else 0.0
        per_cycle = [tau * 1000.0 / c["cycle_ms"] for c in body if c.get("cycle_ms", 0) > 0]
        summary = dict(
            cycles=len(cy), steady_cycles=len(body), completion_tokens=comp,
            tau_derived=tau, ttft_ms=run["ttft_ms"], server_tgs=run["server_tgs"],
            server_tau=run["server_tau"], client_tgs=run["client_tgs"],
            median_cycle_ms=statistics.median([c["cycle_ms"] for c in body]) if body else None,
            median_cycle_tgs=statistics.median(per_cycle) if per_cycle else None,
            window_ms=statistics.mean([c["window_ms"] for c in body]) if body else None,
            busy_ms=statistics.mean([c["busy_ms"] for c in body]) if body else None,
            busy_frac=statistics.mean([c["busy_frac"] for c in body]) if body else None,
            gbs_busy=statistics.mean([c["gbs_busy"] for c in body]) if body else None,
            gbs_window=statistics.mean([c["gbs_window"] for c in body]) if body else None,
            queue_mean_ms=statistics.mean([c["queue_mean_ms"] for c in body]) if body else None,
            queue_max_ms=statistics.median([c["queue_max_ms"] for c in body]) if body else None,
            qdepth_max=statistics.median([c["qdepth_max"] for c in body]) if body else None,
            queued_max=statistics.median([c["queued_max"] for c in body]) if body else None,
            steps=statistics.mean([c["steps"] for c in body]) if body else None,
            bytes=statistics.mean([c["bytes"] for c in body]) if body else None,
        )
        out["runs"][arm] = summary
        print("\n== %s ==" % arm)
        for k, v in summary.items():
            print("  %-18s %s" % (k, ("%.2f" % v) if isinstance(v, float) else v))
    json.dump(out, open(os.path.join(a.out, "t2_summary.json"), "w"), indent=1)
    print("\nsummary:", os.path.join(a.out, "t2_summary.json"))


if __name__ == "__main__":
    main()
