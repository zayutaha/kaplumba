#!/usr/bin/env python3
"""Run the T4g production prompt path and capture a cold layer-3 prefix/follow-up."""
import importlib.util, json, os, signal, subprocess, sys, time, urllib.request

SPEC = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/59-followup-ttft-300ms"
sys.path.insert(0, SPEC + "/bench")
import t4a2_dump as harness

ROOT = "/private/tmp/claude-501/t4h8/engine_dump"
BIN = os.path.expanduser("~/.kaplumba/dev/wt-59-fb/build-59/splash")
PORT = harness.PORT
sc = harness.sc

def get(path):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=5) as r:
        return json.loads(r.read())

def start(tag, dump):
    os.makedirs(ROOT, exist_ok=True)
    log = open(os.path.join(ROOT, tag + ".log"), "w")
    env = os.environ.copy()
    env.update(sc.ENGINE_ENV)
    env["PYTHONPATH"] = harness.SERVER_ROOT
    if dump:
        env["SPLASH_PREFILL_DUMP"] = ROOT
        env["SPLASH_PREFILL_DUMP_PROMPT_TOKENS"] = "*"
    else:
        env.pop("SPLASH_PREFILL_DUMP", None)
        env.pop("SPLASH_PREFILL_DUMP_PROMPT_TOKENS", None)
    argv = ["/usr/bin/lockf", "-k", "-t", "0", sc.LOCK, sc.PY, "-m", "server.server",
            sc.MODEL_DIR, "--model", sc.MODEL_ID, "--port", str(PORT), "--binary", BIN,
            "--expert-memory", "9200M", "--ple-memory", "25165824", "--max-context", "16384",
            "--kv-format", "int8", "--state-format", "fp32", "--verify-rows", "auto"]
    harness.modellock.acquire(who="fb59-t4h8")
    proc = subprocess.Popen(["caffeinate", "-ims"] + argv, cwd=harness.SERVER_ROOT,
                            env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    began = time.monotonic()
    while True:
        try:
            if get("/status").get("ready"):
                return proc, log
        except Exception:
            pass
        if proc.poll() is not None:
            raise RuntimeError("server exited: " + open(os.path.join(ROOT, tag + ".log")).read()[-1000:])
        if time.monotonic() - began > 900:
            raise TimeoutError("model load exceeded 15 minutes")
        time.sleep(2)

def stop(proc, log):
    try:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=90)
    finally:
        log.close()
        harness.modellock.release()

def main():
    user = harness.turn1_user()
    followup = harness.followup()
    proc, log = start("turn1", False)
    try:
        first = harness.request([{"role": "user", "content": user}], 96)
        if not first["text"]:
            raise RuntimeError("turn 1 returned no assistant text")
    finally:
        stop(proc, log)
    messages = [{"role": "user", "content": user},
                {"role": "assistant", "content": first["text"]},
                {"role": "user", "content": followup}]
    proc, log = start("prefix415_followup", True)
    try:
        result = harness.request(messages, 1)
        prompt_tokens = result["usage"].get("prompt_tokens")
        if prompt_tokens is None:
            raise RuntimeError("completion response omitted prompt_tokens")
        with open(os.path.join(ROOT, "prompt.meta"), "w") as f:
            f.write("prompt_tokens=%d\nprefix_tokens=415\nfollowup_rows=%d\n" %
                    (prompt_tokens, prompt_tokens - 415))
        print("prompt_tokens=%d prefix_tokens=415 followup_rows=%d" %
              (prompt_tokens, prompt_tokens - 415), flush=True)
        print("dump_root=" + ROOT, flush=True)
        print("layer3_request_ttft_ms=" + str(result["ttft_ms"]), flush=True)
    finally:
        stop(proc, log)

if __name__ == "__main__":
    main()
