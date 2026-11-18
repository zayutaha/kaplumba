#!/usr/bin/env python3
import json, os, signal, statistics, subprocess, sys, time, urllib.request
import importlib.machinery, importlib.util

BENCH_COMMON = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common"
sys.path.insert(0, BENCH_COMMON)
import modellock

_sc_path = os.path.expanduser("~/.kaplumba/bin/splash-chat")
_ldr = importlib.machinery.SourceFileLoader("splash_chat", _sc_path)
sc = importlib.util.module_from_spec(importlib.util.spec_from_loader("splash_chat", _ldr))
_ldr.exec_module(sc)

BIN = "/Users/zayaantaha/.kaplumba/dev/wt-59-t4i/build-wt-59-t4i/splash"
PORT = 19062
OUT = "/Users/zayaantaha/.kaplumba/dev/wt-59-t4i/out/decode_abab"
os.makedirs(OUT, exist_ok=True)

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

def start_server(d, flag_on=False):
    env = dict(os.environ, PYTHONPATH=sc.ROOT, **sc.ENGINE_ENV)
    if flag_on:
        env["SPLASH_SPLIT_INVARIANT"] = "1"
    else:
        env.pop("SPLASH_SPLIT_INVARIANT", None)
    
    args = [sc.PY, "-m", "server.server", sc.MODEL_DIR, "--model", sc.MODEL_ID,
            "--port", str(PORT), "--binary", BIN,
            "--expert-memory", "9200M", "--ple-memory", "25165824",
            "--max-context", "16384", "--kv-format", "int8",
            "--state-format", "fp32", "--verify-rows", "all"]
    modellock.acquire(who=d)
    log = os.path.join(d, "server.log")
    try:
        srv = subprocess.Popen(["caffeinate", "-ims"] + args, cwd=sc.ROOT, env=env,
                               stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        while True:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/status", timeout=5) as r:
                    if json.loads(r.read()).get("ready"):
                        break
            except Exception:
                pass
            if modellock.pressure_failed(log):
                stop(srv)
                raise RuntimeError("memory pressure at load")
            if srv.poll() is not None:
                raise RuntimeError("server died rc=%s: %s" % (srv.returncode, open(log, errors="replace").read()[-400:]))
            if time.time() - t0 > 900:
                stop(srv)
                raise TimeoutError("load > 15 min")
            time.sleep(2)
        return srv
    except BaseException:
        modellock.release()
        raise

def run_request(max_tokens=128):
    body = {
        "model": sc.MODEL_ID,
        "messages": [{"role": "user", "content": "Write a short essay on why the sky is blue and how Rayleigh scattering works."}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
        **sc.PRESETS["nothink"]
    }
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    first = None
    stamps = []
    usage = None
    with urllib.request.urlopen(req, timeout=300) as r:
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
                if delta.get("content") or delta.get("reasoning_content"):
                    now = time.monotonic() - t0
                    stamps.append(now)
                    if first is None:
                        first = now
    decode_time = stamps[-1] - stamps[0] if len(stamps) > 1 else 0
    decode_tokens = len(stamps) - 1
    tok_per_sec = decode_tokens / decode_time if decode_time > 0 else 0
    return {
        "ttft_ms": (first or 0) * 1000.0,
        "tokens": len(stamps),
        "decode_tokens": decode_tokens,
        "decode_s": decode_time,
        "tok_s": tok_per_sec,
        "usage": usage or {}
    }

def main():
    rounds = 5
    results = {"A_flagoff": [], "B_flagon": []}
    for rep in range(1, rounds + 1):
        for arm, flag in [("A_flagoff", False), ("B_flagon", True)]:
            d = os.path.join(OUT, f"rep{rep}_{arm}")
            os.makedirs(d, exist_ok=True)
            print(f"[{time.strftime('%X')}] Starting rep {rep} {arm} (flag={flag})...", flush=True)
            srv = start_server(d, flag_on=flag)
            try:
                # 1 warmup request
                run_request(max_tokens=32)
                # measured request
                res = run_request(max_tokens=128)
                # extract server log tok/s
                server_log = os.path.join(d, "server.log")
                server_tok_s = None
                with open(server_log, errors="replace") as f:
                    for line in f:
                        if "Done ·" in line and "tok/s" in line:
                            parts = line.strip().split("·")
                            for part in parts:
                                if "tok/s" in part:
                                    try:
                                        server_tok_s = float(part.replace("tok/s", "").strip())
                                    except ValueError:
                                        pass
                res["server_tok_s"] = server_tok_s
                results[arm].append(res)
                print(f"[{time.strftime('%X')}] {arm} rep {rep}: client {res['tok_s']:.2f} tok/s, server {server_tok_s} tok/s", flush=True)
            finally:
                stop(srv)

    a_toks = [r["tok_s"] for r in results["A_flagoff"]]
    b_toks = [r["tok_s"] for r in results["B_flagon"]]
    summary = {
        "A_flagoff": {
            "samples": a_toks,
            "median": statistics.median(a_toks),
            "min": min(a_toks),
            "max": max(a_toks),
            "mean": statistics.mean(a_toks)
        },
        "B_flagon": {
            "samples": b_toks,
            "median": statistics.median(b_toks),
            "min": min(b_toks),
            "max": max(b_toks),
            "mean": statistics.mean(b_toks)
        },
        "raw": results
    }
    with open(os.path.join(OUT, "decode_abab_results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSummary:")
    print(f"Flag OFF: median {summary['A_flagoff']['median']:.2f} [{summary['A_flagoff']['min']:.2f} .. {summary['A_flagoff']['max']:.2f}] tok/s")
    print(f"Flag ON:  median {summary['B_flagon']['median']:.2f} [{summary['B_flagon']['min']:.2f} .. {summary['B_flagon']['max']:.2f}] tok/s")

if __name__ == "__main__":
    main()
