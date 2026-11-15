#!/usr/bin/env python3
"""Exactness recheck runner. usage: exact_ab.py OUTDIR ARM[,ARM...]   arms: T,T2,auto,auto2,fixed2,fixed3,all
One server per arm; 4 prompts served sequentially; token ids from SPLASH_TOKEN_TRACE.
Does not edit the original harness; paths point at ~/.kaplumba/splash-runtime."""
import json, os, re, signal, subprocess, sys, time, urllib.request
RT = os.path.expanduser("~/.kaplumba/splash-runtime")
ROOT = RT + "/server-src-9513de3"; PYTHON = RT + "/.venv/bin/python"; BINARY = RT + "/bin/splash"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RT + "/harness")
import five_theories as ft  # PROSE, BASE_ENV, MODEL_DIR, MODEL_ID, helpers (main not invoked)
LOCK = "/private/tmp/claude-501/kaplumba-disk.lock"
PORT = ft.PORT

CODE = ("Write a complete Python module implementing a thread-safe LRU cache with per-entry TTL, "
        "type hints, docstrings, and a pytest test suite covering eviction order, expiry, and "
        "concurrent access. Show the full code, then explain the design briefly.")
REPEAT = ft.REPEAT
LONG = "Here is a ledger of shipments.\n" + "".join(
    f"Record {i}: vessel Kestrel-{(i*7)%97} carried {(i*131)%900+100} crates of {['salt','copper','barley','timber','wool','glass'][i%6]} from port {chr(65+i%26)}{i%13} to port {chr(65+(i*5)%26)}{(i*3)%11}.\n"
    for i in range(1, 66)) + "\nQuestion: which three records carried the most crates, and what is the total number of crates of copper? Explain step by step."
PROMPTS = [("prose", ft.PROSE, 1024), ("code", CODE, 512), ("repeat", REPEAT, 512), ("long", LONG, 512)]

ARMS = {  # name -> (extra env, binary)
    "T": ({"SPLASH_DECODE_MODE": "target-only-greedy"}, BINARY),
    "auto": ({}, BINARY),
    "fixed2": ({}, HERE + "/wrap-fixed2.sh"),
    "fixed3": ({}, HERE + "/wrap-fixed3.sh"),
    "all": ({}, BINARY),
}
ARMS["T2"] = ARMS["T"]; ARMS["auto2"] = ARMS["auto"]
swap = lambda: subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()

def req(prompt, n):
    body = json.dumps({"model": ft.MODEL_ID, "messages": [{"role": "user", "content": prompt}], "max_tokens": n,
                       "seed": 42, "temperature": 0, "top_p": 1.0, "stream": True,
                       "stream_options": {"include_usage": True}, "reasoning_effort": "none"}).encode()
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t = time.monotonic()
    with urllib.request.urlopen(r, timeout=3600) as f: data = f.read()
    return time.monotonic() - t, data.decode("utf-8", "replace")

def text_of(sse):
    out = ""
    for ln in sse.splitlines():
        if ln.startswith("data: ") and ln[6:].strip() != "[DONE]":
            try:
                for ch in json.loads(ln[6:]).get("choices", []): out += (ch.get("delta") or {}).get("content") or ""
            except Exception: pass
    return out

def run(arm, out):
    extra, binary = ARMS[arm]
    d = os.path.join(out, arm); os.makedirs(d, exist_ok=True)
    env = dict(os.environ); env.update(ft.BASE_ENV); env.update(extra)
    env.update(PYTHONPATH=ROOT, SPLASH_EXPERT_READ_AHEAD="off", SPLASH_TOKEN_TRACE=d + "/tokens.jsonl",
               SPLASH_DECODE_TRACE=d + "/cycles.jsonl", SPLASH_DECODE_TRACE_LIMIT_BYTES=str(256 << 20))
    for k in ("SPLASH_TOKEN_TRACE", "SPLASH_DECODE_TRACE"):
        try: os.remove(env[k])
        except OSError: pass
    args = [PYTHON, "-m", "server.server", ft.MODEL_DIR, "--model", ft.MODEL_ID, "--port", str(PORT), "--binary", binary,
            "--expert-memory", "9200M", "--ple-memory", "25165824", "--max-context", "8192",
            "--kv-format", "int8", "--state-format", "fp32", "--verify-rows", "all" if arm == "all" else "auto"]
    cmd = ["/usr/bin/lockf", "-k", LOCK, "/usr/bin/time", "-l", "-o", d + "/time.txt"] + args
    rec = {"arm": arm, "binary": binary, "swap_before": swap(), "prompts": {}}
    t0 = time.time()
    srv = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(d + "/server.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
    try:
        ft.wait_ready(); rec["load_s"] = round(time.time() - t0, 1)
        for name, prompt, n in PROMPTS:
            el, sse = req(prompt, n)
            open(f"{d}/{name}.sse", "w").write(sse); open(f"{d}/{name}.txt", "w").write(text_of(sse))
            u = ft.object_after(sse, '"usage"'); sp = ft.object_after(sse, '"speculation"')
            rec["prompts"][name] = {"elapsed_s": round(el, 1), "completion_tokens": u.get("completion_tokens"), "speculation": sp}
        eng = subprocess.run(["pgrep", "-f", "serve-native"], capture_output=True, text=True).stdout.split()
        rec["engine_pids"] = eng
        if eng:
            pf = subprocess.run([HERE + "/pfp", eng[0]], capture_output=True, text=True).stdout.split()
            rec["phys_footprint_peak"], rec["phys_footprint_now"] = int(pf[0]), int(pf[1])
    except Exception as e:
        rec["error"] = repr(e)
    finally:
        for pid in subprocess.run(["pgrep", "-f", "server.server"], capture_output=True, text=True).stdout.split():
            if int(pid) != srv.pid:
                try: os.kill(int(pid), signal.SIGTERM)
                except Exception: pass
        try: srv.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(srv.pid, signal.SIGKILL); srv.wait()
    time.sleep(3)
    try:
        t = open(d + "/time.txt").read()
        rec["python_footprint_peak"] = int(re.search(r"(\d+)\s+peak memory footprint", t).group(1))
    except Exception as e: rec["time_err"] = repr(e)
    rec["swap_after"] = swap()
    rec["leftover"] = subprocess.run(["pgrep", "-fl", "serve-native|server.server"], capture_output=True, text=True).stdout.strip()
    return rec

if __name__ == "__main__":
    out = os.path.abspath(sys.argv[1]); os.makedirs(out, exist_ok=True)
    for arm in sys.argv[2].split(","):
        r = run(arm, out)
        open(out + "/runs.jsonl", "a").write(json.dumps(r) + "\n"); print(json.dumps(r), flush=True)
