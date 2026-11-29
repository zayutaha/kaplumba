#!/usr/bin/env python3
"""Spec 112 harness: keep the kept lane on cancel (SPLASH_KEEP_CANCELLED_LANE).

Arms (same server root, same splash-chat ENGINE_ENV as stack-s110):
  S110      ~/.kaplumba/bin/stack-s110/splash          (deployed)
  RECON     wt-rebuild/build-recon/splash              (reconstruction, unmodified)
  LANE_OFF  wt-rebuild/build-lane/splash, flag off
  LANE_ON   wt-rebuild/build-lane/splash, SPLASH_KEEP_CANCELLED_LANE=1

Phase 1  greedy identity: short, chat4, mid (~600 tok), paste5k (~5000 tok) -> MD5 per arm.
Phase 2  stop test (LANE_OFF vs LANE_ON): ~3k-token history, start a reply, drop the
         connection after ~40 tokens, then send the follow-up with the partial reply in history.
         Record cached/input/TTFT from the server log; compare the follow-up's greedy output with
         a cold computation of the same follow-up (lane released first). Sabotage: one character
         changed in the partial reply must change the output.
Run through: gpujob.py lane112 -- python3 -u run112.py [arms...]
"""
import hashlib, http.client, importlib.machinery, importlib.util, json, os, random, re, signal, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(os.path.dirname(HERE), "evidence"); os.makedirs(EVID, exist_ok=True)
sys.path.insert(0, "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common")
import modellock  # noqa: E402

_ldr = importlib.machinery.SourceFileLoader("splash_chat", os.path.expanduser("~/.kaplumba/bin/splash-chat"))
sc = importlib.util.module_from_spec(importlib.util.spec_from_loader("splash_chat", _ldr)); _ldr.exec_module(sc)

WT = os.path.expanduser("~/.kaplumba/dev/wt-rebuild")
ROOT = WT                       # server source for every arm (identical to stack-s93 apart from the flag-gated change)
PORT = 19112
BINS = {"S110": os.path.expanduser("~/.kaplumba/bin/stack-s110/splash"),
        "RECON": f"{WT}/build-recon/splash", "BASE": f"{WT}/build-base/splash", "LANE_OFF": f"{WT}/build-lane/splash", "LANE_ON": f"{WT}/build-lane/splash"}
FLAG = {"LANE_ON": {"SPLASH_KEEP_CANCELLED_LANE": "1"}}
CORPUS = WT   # the removed ~/.kaplumba/dev/prefill-corpus held the same runtime/ sources


def corpus_files():
    out = []
    for root, _, files in os.walk(os.path.join(CORPUS, "runtime")):
        out += [os.path.join(root, f) for f in files if f.endswith((".cpp", ".hpp", ".metal"))]
    return sorted(out)


SRC = corpus_files()


def paste(tokens, salt):
    rnd, out, n, target = random.Random(salt), [], 0, int(tokens * 3.4)
    while n < target:
        lines = open(SRC[rnd.randrange(len(SRC))], errors="replace").read().splitlines()
        a = rnd.randrange(max(1, len(lines) - 60)); chunk = "\n".join(lines[a:a + 60]); out.append(chunk); n += len(chunk)
    return f"Review the following code excerpts (case {salt}) and say in one word whether they compile.\n\n" + "\n\n".join(out)[:target]


def get(path, t=5):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=t) as r:
        return json.loads(r.read())


def footprint(pids):
    peak = 0
    for p in pids:
        o = subprocess.run(["footprint", "-p", p, "-f", "bytes", "--noCategories"], capture_output=True, text=True).stdout
        for line in o.splitlines():
            if line.strip().startswith("phys_footprint_peak:"):
                peak = max(peak, int(line.split(":")[1].split()[0]))
    return peak


def engine_pids():
    o = subprocess.run(["pgrep", "-f", "^[^ ]*/splash serve-native"], capture_output=True, text=True).stdout
    return [p.strip() for p in o.splitlines() if p.strip()]


def start(arm):
    d = os.path.join(EVID, arm); os.makedirs(d, exist_ok=True); log = os.path.join(d, "server.log")
    env = dict(os.environ, PYTHONPATH=ROOT, **sc.ENGINE_ENV, SPLASH_TYPEAHEAD="1", SPLASH_SPLIT_INVARIANT="1",
               SPLASH_EXPERT_PACKED=sc.PACKED_EXPERTS, SPLASH_VERIFY_SAMPLED_MAX_ROWS=str(sc.DEFAULT_GUESSES))
    env.pop("SPLASH_KEEP_CANCELLED_LANE", None); env.update(FLAG.get(arm, {}))
    args = [sc.PY, "-m", "server.server", sc.MODEL_DIR, "--model", sc.MODEL_ID, "--port", str(PORT), "--binary", BINS[arm],
            "--expert-memory", "4540M", "--ple-memory", "25165824", "--max-context", "16384",
            "--kv-format", "int8", "--state-format", "fp32", "--verify-rows", "auto"]
    modellock.acquire(who="spec112-" + arm)
    srv = subprocess.Popen(["caffeinate", "-ims"] + args, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                           stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while True:
        try:
            if get("/status").get("ready"):
                return srv, log
        except Exception:
            pass
        if srv.poll() is not None or time.time() - t0 > 900:
            stop(srv); raise RuntimeError(f"{arm}: server failed to load: " + open(log, errors="replace").read()[-800:])
        time.sleep(0.5)


def stop(srv):
    try:
        if srv.poll() is None:
            os.killpg(srv.pid, signal.SIGTERM)
            try:
                srv.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(srv.pid, signal.SIGKILL); srv.wait(timeout=10)
    finally:
        modellock.release()


def body(messages, n):
    return {"model": sc.MODEL_ID, "messages": messages, "max_tokens": n, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False},
            "reasoning_effort": "none", **sc.PRESETS["greedy"]}


def chat(messages, n, cut_after=None):
    """Greedy streamed reply. cut_after=k: drop the connection after k content chunks (the Stop button)."""
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=1800)
    c.request("POST", "/v1/chat/completions", json.dumps(body(messages, n)), {"Content-Type": "application/json"})
    r = c.getresponse(); text, chunks, t0, first = [], 0, time.monotonic(), None
    while True:
        line = r.fp.readline()
        if not line:
            break
        line = line.decode("utf-8", "replace").strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        ev = json.loads(line[5:])
        if "error" in ev:
            raise RuntimeError(ev["error"])
        for ch in ev.get("choices", []):
            t = (ch.get("delta") or {}).get("content")
            if t:
                first = first or time.monotonic() - t0; text.append(t); chunks += 1
        if cut_after and chunks >= cut_after:
            break
    c.close()
    return "".join(text), (first or 0) * 1000


def last_started(log):
    for line in reversed(open(log, errors="replace").read().splitlines()):
        m = re.search(r"Started · input ([\d,]+) · cached ([\d,]+)", line)
        if m:
            return int(m.group(1).replace(",", "")), int(m.group(2).replace(",", ""))
    return None


md5 = lambda s: hashlib.md5(s.encode()).hexdigest()


def identity(arm):
    srv, log = start(arm); out = {}
    try:
        out["short"] = md5(chat([{"role": "user", "content": "Explain Archimedes' principle in two clear sentences."}], 32)[0])
        msgs, acc = [], []
        for u in ["What is the speed of sound in air at 20C?", "How does temperature affect this speed?",
                  "What happens at the sound barrier?", "Name three aircraft that first broke it."]:
            msgs.append({"role": "user", "content": u}); t = chat(msgs, 32)[0]; acc.append(t); msgs.append({"role": "assistant", "content": t})
        out["chat4"] = md5("\n---\n".join(acc))
        out["mid"] = md5(chat([{"role": "user", "content": paste(600, 7)}], 32)[0])
        out["paste5k"] = md5(chat([{"role": "user", "content": paste(5000, 11)}], 32)[0])
        out["peak_fp_gib"] = round(footprint(engine_pids()) / 2**30, 3)
    finally:
        stop(srv)
    return out


def stop_test(arm):
    srv, log = start(arm); res = {}
    try:
        para = "Speculative decoding drafts several tokens with a small model and verifies them with the large one in one pass. "
        hist = []
        for i in range(8):
            hist += [{"role": "user", "content": f"Question {i}: tell me about inference, part {i}."}, {"role": "assistant", "content": para * 9}]
        ask = hist + [{"role": "user", "content": "Write a long, detailed essay on the history of the printing press."}]
        partial, _ = chat(ask, 600, cut_after=40)            # Stop after ~40 chunks
        time.sleep(2.0)
        follow = ask + [{"role": "assistant", "content": partial}, {"role": "user", "content": "Never mind. In one sentence, what is movable type?"}]
        text, ttft = chat(follow, 48)
        inp, cached = last_started(log)
        res["resume"] = {"partial_chars": len(partial), "input": inp, "cached": cached, "prefilled": inp - cached, "ttft_ms": round(ttft), "md5": md5(text)}
        # cold: release the lane with an unrelated prompt, then the same follow-up from the block cache
        chat([{"role": "user", "content": "Unrelated: name a prime number."}], 8)
        text2, ttft2 = chat(follow, 48)
        inp2, cached2 = last_started(log)
        res["cold"] = {"input": inp2, "cached": cached2, "prefilled": inp2 - cached2, "ttft_ms": round(ttft2), "md5": md5(text2)}
        # sabotage: one character changed in the partial reply must change the output
        bad = follow[:-2] + [{"role": "assistant", "content": partial[:-1] + ("X" if partial[-1:] != "X" else "Y")}, follow[-1]]
        res["sabotage_md5"] = md5(chat(bad, 48)[0])
        res["identical"] = res["resume"]["md5"] == res["cold"]["md5"]
        res["sabotage_caught"] = res["sabotage_md5"] != res["resume"]["md5"]
    finally:
        stop(srv)
    return res


if __name__ == "__main__":
    phase = sys.argv[1]; arms = sys.argv[2:]
    path = os.path.join(EVID, f"{phase}.json")
    results = json.load(open(path)) if os.path.exists(path) else {}
    for arm in arms:
        print(f"[{phase}] {arm} ...", flush=True)
        results[arm] = identity(arm) if phase == "identity" else stop_test(arm)
        print(f"[{phase}] {arm}: {json.dumps(results[arm])}", flush=True)
        json.dump(results, open(path, "w"), indent=1)
    if phase == "identity" and len(results) > 1:
        keys = ["short", "chat4", "mid", "paste5k"]
        ref = next(iter(results.values()))
        for arm, r in results.items():
            print(f"  {arm:9} " + " ".join(f"{k}={'MATCH' if r.get(k) == ref.get(k) else 'DIFF'}" for k in keys) + f"  peak_fp={r.get('peak_fp_gib')}")
