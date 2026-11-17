#!/usr/bin/env python3
"""T3a type-ahead feasibility experiment; run only through gpujob fb59."""
import glob
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

BENCH_COMMON = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common"
sys.path.insert(0, BENCH_COMMON)
import modellock

_sc_path = os.path.expanduser("~/.kaplumba/bin/splash-chat")
_ldr = importlib.machinery.SourceFileLoader("splash_chat", _sc_path)
sc = importlib.util.module_from_spec(importlib.util.spec_from_loader("splash_chat", _ldr))
_ldr.exec_module(sc)

PORT = 19059
REFBIN = os.path.expanduser("~/.kaplumba/dev/wt-58-int/build-t6/splash")
SPEC = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/59-followup-ttft-300ms"
OUT = os.path.join(SPEC, "evidence", "t3a")
CORPUS = os.path.expanduser("~/.kaplumba/dev/prefill-corpus")
SRC = sorted(glob.glob(CORPUS + "/runtime/**/*.cpp", recursive=True)
             + glob.glob(CORPUS + "/runtime/**/*.hpp", recursive=True)
             + glob.glob(CORPUS + "/runtime/**/*.metal", recursive=True))
PRESET = "greedy"
SERVER_ROOT = os.environ.get("SPLASH_SERVER_ROOT") or sc.ROOT


def get(path, timeout=5):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=timeout) as r:
        return json.loads(r.read())


def start(case_dir):
    log_path = os.path.join(case_dir, "server.log")
    env = os.environ.copy()
    env.update(sc.ENGINE_ENV)
    env["PYTHONPATH"] = SERVER_ROOT
    if os.environ.get("SPLASH_TTFT_TRACE") == "1":
        env["SPLASH_TTFT_TRACE"] = "1"
    argv = ["/usr/bin/lockf", "-k", "-t", "0", sc.LOCK, sc.PY, "-m", "server.server",
            sc.MODEL_DIR, "--model", sc.MODEL_ID, "--port", str(PORT), "--binary", REFBIN,
            "--expert-memory", "9200M", "--ple-memory", "25165824", "--max-context", "16384",
            "--kv-format", "int8", "--state-format", "fp32", "--verify-rows", "auto"]
    modellock.acquire(who="fb59-t3a")
    log = open(log_path, "w")
    srv = subprocess.Popen(["caffeinate", "-ims"] + argv, cwd=SERVER_ROOT, env=env,
                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    started = time.monotonic()
    print(f"starting fresh server: {case_dir}", flush=True)
    try:
        while True:
            try:
                if get("/status").get("ready"):
                    break
            except Exception:
                pass
            if modellock.pressure_failed(log_path):
                raise RuntimeError("memory pressure at load")
            if srv.poll() is not None:
                raise RuntimeError("server died rc=%s: %s" %
                                   (srv.returncode, open(log_path, errors="replace").read()[-500:]))
            if time.monotonic() - started > 900:
                raise TimeoutError("model load > 15 min")
            time.sleep(2)
    except BaseException:
        stop(srv, log)
        raise
    print("server ready %.1fs" % (time.monotonic() - started), flush=True)
    return srv, log


def stop(srv, log):
    try:
        if srv.poll() is None:
            os.killpg(srv.pid, signal.SIGTERM)
            try:
                srv.wait(timeout=90)
            except subprocess.TimeoutExpired:
                os.killpg(srv.pid, signal.SIGKILL)
                srv.wait(timeout=30)
    finally:
        log.close()
        modellock.release()


def request(messages, max_tokens, allow_empty=False):
    body = {"model": sc.MODEL_ID, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}, **sc.PRESETS[PRESET]}
    body["reasoning_effort"] = "none"
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    first = None
    pieces = []
    usage = None
    with urllib.request.urlopen(req, timeout=1800) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if "error" in ev:
                raise RuntimeError("server error: %r" % ev["error"])
            usage = ev.get("usage") or usage
            for choice in ev.get("choices") or []:
                delta = choice.get("delta") or {}
                text = delta.get("content") or delta.get("reasoning_content")
                if text:
                    if first is None:
                        first = time.monotonic() - t0
                    if delta.get("content"):
                        pieces.append(delta["content"])
    elapsed = time.monotonic() - t0
    if first is None and not allow_empty:
        raise RuntimeError("real request had no non-empty delta (usage=%r)" % usage)
    return {"ttft_ms": first * 1000 if first is not None else None,
            "wall_s": elapsed, "text": "".join(pieces), "usage": usage or {},
            "returned_any_content": bool(pieces)}


def corpus_words():
    words = []
    for path in SRC:
        try:
            words.extend(re.findall(r"\S+", open(path, errors="replace").read()))
        except OSError:
            pass
    if len(words) < 220:
        raise RuntimeError("corpus too small")
    return words


WORDS = corpus_words()


def turn1_user():
    # Match T1's code-excerpt turn-one shape/text construction with a fixed salt.
    import random
    rnd = random.Random("t3a-turn1")
    files = SRC[:]
    out, n, target = [], 0, int(415 * 3.4)
    while n < target:
        path = files[rnd.randrange(len(files))]
        lines = open(path, errors="replace").read().splitlines()
        for line in lines[rnd.randrange(max(1, len(lines))):]:
            out.append(line)
            n += len(line) + 1
            if n >= target:
                break
    return "\n".join(out)[:target] + "\n\nSummarize the following code excerpts in three bullet points."


def followup(size):
    return " ".join(WORDS[:size]) + "\n\nWhat would you change first?"


def usage_fields(result):
    usage = result["usage"]
    prompt = usage.get("prompt_tokens")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return prompt, cached, prompt - cached if prompt is not None else None


def one_real(messages):
    result = request(messages, 48)
    prompt, cached, new = usage_fields(result)
    result.update(prompt_tokens=prompt, cached_tokens=cached, new_tokens=new,
                  answer_md5=hashlib.md5(result["text"].encode()).hexdigest())
    return result


def case(rep, size, mode):
    case_dir = os.path.join(OUT, f"rep{rep}_{size}_{mode}")
    os.makedirs(case_dir, exist_ok=True)
    srv, log = start(case_dir)
    try:
        history = [{"role": "user", "content": turn1_user()}]
        turn1 = request(history, 96)
        history.append({"role": "assistant", "content": turn1["text"]})
        time.sleep(1.0)
        real_text = followup(size)
        hidden = None
        partial = None
        if mode != "base":
            partial = real_text.rsplit(None, 1)[0]
            if mode == "sabotage":
                pw = partial.split()
                # Replace a middle corpus word without changing rough length.
                ix = max(1, len(pw) // 2)
                original = pw[ix]
                pw[ix] = "x" * max(1, len(original))
                partial = " ".join(pw)
            hidden_messages = history + [{"role": "user", "content": partial}]
            try:
                hidden = request(hidden_messages, 0, allow_empty=True)
                hidden["max_tokens_used"] = 0
            except urllib.error.HTTPError as err:
                if err.code not in (400, 422):
                    raise
                hidden = request(hidden_messages, 1, allow_empty=True)
                hidden["max_tokens_used"] = 1
                hidden["zero_rejection"] = f"HTTP {err.code}"
            prompt, cached, new = usage_fields(hidden)
            hidden.update(prompt_tokens=prompt, cached_tokens=cached, new_tokens=new)
            time.sleep(1.0)
        real = one_real(history + [{"role": "user", "content": real_text}])
        time.sleep(1.0)
    finally:
        stop(srv, log)
    if hidden is not None:
        hidden.pop("text", None)  # never retain or display the hidden answer
    result = {"rep": rep, "size_words": size, "mode": mode, "preset": PRESET,
              "real_user_text": real_text, "partial_user_text": partial,
              "turn1_prompt_tokens": turn1.get("usage", {}).get("prompt_tokens"),
              "real": real, "hidden": hidden,
              "hidden_had_content": hidden["returned_any_content"] if hidden else None,
              "server_log": os.path.basename(case_dir) + "/server.log"}
    with open(os.path.join(case_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    print("rep%d size%d %-9s TTFT %7.1f ms new %3s cached %4s hidden %s" %
          (rep, size, mode, real["ttft_ms"], real["new_tokens"], real["cached_tokens"],
           "%.2fs" % hidden["wall_s"] if hidden else "—"), flush=True)
    return result


def prefill_rows(log_path):
    rows = {}
    for line in open(log_path, errors="replace"):
        if '"type":"ttft_prefill"' not in line:
            continue
        try:
            ev = json.loads(line[line.index("{"):])
            rows[ev["request"]] = rows.get(ev["request"], 0) + ev.get("rows", 0)
        except Exception:
            continue
    return rows


def done_lines(log_path):
    return [line.strip() for line in open(log_path, errors="replace") if "Done ·" in line]


def main():
    import argparse
    global OUT, REFBIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--bin", default=REFBIN)
    a = ap.parse_args()
    OUT, REFBIN = a.out, a.bin
    os.makedirs(OUT, exist_ok=True)
    # Self-test the exact comparison primitive before any identity report.
    original = "greedy answer"
    flipped = original[:-1] + ("x" if original[-1] != "x" else "y")
    assert hashlib.md5(original.encode()).hexdigest() != hashlib.md5(flipped.encode()).hexdigest()
    print("md5 sabotage self-test: PASS", flush=True)
    results = []
    for rep in (1, 2, 3):
        for size in (40, 200):
            for mode in ("base", "typeahead", "sabotage"):
                results.append(case(rep, size, mode))
    # Attach engine trace row totals to each result (request ids begin at one per fresh server).
    for result in results:
        folder = os.path.join(OUT, f"rep{result['rep']}_{result['size_words']}_{result['mode']}")
        traces = prefill_rows(os.path.join(folder, "server.log"))
        ids = sorted(traces)
        result["engine_prefill_rows_by_request"] = traces
        result["trace_prefill_records_present"] = bool(traces)
        result["done_lines"] = done_lines(os.path.join(folder, "server.log"))
        result["engine_prefill_rows_turn1"] = traces.get(ids[0]) if ids else None
        result["engine_prefill_rows_hidden"] = (traces.get(ids[1], 0)
                                                 if result["hidden"] and len(ids) > 1 else None)
        if not traces:
            result["engine_prefill_rows_hidden"] = None
        result["engine_prefill_rows_real"] = traces.get(ids[-1]) if ids else None
        with open(os.path.join(folder, "result.json"), "w") as f:
            json.dump(result, f, indent=1)
    with open(os.path.join(OUT, "raw_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("results:", os.path.join(OUT, "raw_results.json"), flush=True)


if __name__ == "__main__":
    main()
