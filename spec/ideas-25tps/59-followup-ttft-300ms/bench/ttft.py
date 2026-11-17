#!/usr/bin/env python3
"""Spec 59 T1: follow-up TTFT harness for splash-chat (spec.md R1).

Reproduces splash-chat exactly: it imports ENGINE_ENV / ROOT / PY / MODEL_DIR / MODEL_ID / PRESETS from
~/.kaplumba/bin/splash-chat, starts the very same server argv (lockf + `python -m server.server`, same flags)
and sends the same OpenAI streaming request. Nothing under ~/.kaplumba/bin/ is modified.
TTFT = the moment the request is sent -> the first non-empty streamed delta (content or reasoning_content).

Per rep (one fresh server and therefore one cold model load per rep): one chat, as splash-chat runs it.
  turn 1  : ~430 prompt tokens, 96 output tokens
  then follow-up turns in the same conversation carrying ~40 / ~100 / ~200 *new* prompt tokens, sent
    warm  : 1.0 s after the previous reply's stream ends
    pause : after P minutes of idle (default P=10, spec Q1) -- the last follow-up
  Follow-up text is sized at 3.4 chars/token, the calibration of spec 58's harness; the actual new-token
  count (prompt_tokens - cached_tokens) is reported from the response usage.

Only runnable through the single GPU runner:
  python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py fb59 --timeout 3600 -- \
      python3 -u /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/59-followup-ttft-300ms/bench/ttft.py --reps 1

Sanity check (spec T1): the turn-1 client TTFT is compared with the server log's own `Done · ... TTFT X.Ys`
line. The log prints TTFT with 0.1 s resolution, so the window is reported together with the raw delta.
"""
import argparse, glob, json, os, random, re, signal, statistics, subprocess, sys, time, urllib.request
import importlib.machinery, importlib.util

BENCH_COMMON = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common"
sys.path.insert(0, BENCH_COMMON)
import modellock

# splash-chat, imported unmodified: this is the production environment.
_sc_path = os.path.expanduser("~/.kaplumba/bin/splash-chat")
_ldr = importlib.machinery.SourceFileLoader("splash_chat", _sc_path)
sc = importlib.util.module_from_spec(importlib.util.spec_from_loader("splash_chat", _ldr))
_ldr.exec_module(sc)

PORT = 19059
REFBIN = os.path.expanduser("~/.kaplumba/dev/wt-58-int/build-t6/splash")   # spec 58 reference build
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(os.path.dirname(HERE), "evidence", "t1")
# frozen corpus (git archive of 39b4c0e), same source of prompt text as spec 58's harness
CORPUS = os.path.expanduser("~/.kaplumba/dev/prefill-corpus")
SRC = sorted(glob.glob(CORPUS + "/runtime/**/*.cpp", recursive=True)
             + glob.glob(CORPUS + "/runtime/**/*.hpp", recursive=True)
             + glob.glob(CORPUS + "/runtime/**/*.metal", recursive=True))
MODES = ("nothink",)   # splash-chat's default mode
# --preset picks a key of splash-chat's PRESETS; "greedy" is for identity checks.
PRESET = "nothink"
# The server package splash-chat runs (its `sc.ROOT`, the installed stack). A build that
# changes server/ is served from its own worktree by setting SPLASH_SERVER_ROOT to it.
SERVER_ROOT = os.environ.get("SPLASH_SERVER_ROOT") or sc.ROOT


def get(path, t=5):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=t) as r:
        return json.loads(r.read())


def start(d, binp):
    """Same argv, env and working directory as splash-chat.start_server, but logging into the rep dir."""
    log = os.path.join(d, "server.log")
    # Preserve caller flags (including SPLASH_TTFT_TRACE) while applying the
    # same engine defaults as splash-chat. Keep this explicit: dict(..., **)
    # made the trace flag's provenance hard to audit in identity runs.
    env = os.environ.copy()
    env.update(sc.ENGINE_ENV)
    env["PYTHONPATH"] = SERVER_ROOT
    if os.environ.get("SPLASH_TTFT_TRACE") == "1":
        env["SPLASH_TTFT_TRACE"] = "1"
    args = ["/usr/bin/lockf", "-k", "-t", "0", sc.LOCK, sc.PY, "-m", "server.server", sc.MODEL_DIR,
            "--model", sc.MODEL_ID, "--port", str(PORT), "--binary", binp,
            "--expert-memory", "9200M", "--ple-memory", "25165824", "--max-context", "16384",
            "--kv-format", "int8", "--state-format", "fp32", "--verify-rows", "auto"]
    modellock.acquire(who="fb59-ttft")   # no-op inside a gpujob runner; refuses to run outside one
    out = open(log, "w")
    srv = subprocess.Popen(["caffeinate", "-ims"] + args, cwd=SERVER_ROOT, env=env,
                           stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    print(f"loading model (log {log})", flush=True)
    if SERVER_ROOT != sc.ROOT:
        print(f"server root: {SERVER_ROOT} (SPLASH_SERVER_ROOT)", flush=True)
    try:
        while True:
            try:
                if get("/status").get("ready"):
                    break
            except Exception:
                pass
            if modellock.pressure_failed(log):
                stop(srv)
                raise RuntimeError("memory pressure at load: server killed, no retry")
            if srv.poll() is not None:
                raise RuntimeError("server died during load rc=%s: %s"
                                   % (srv.returncode, open(log, errors="replace").read()[-400:]))
            if time.time() - t0 > 900:
                stop(srv)
                raise TimeoutError("model load > 15 min")
            time.sleep(2)
    except BaseException:
        modellock.release()
        raise
    print(f"ready in {time.time() - t0:.0f}s", flush=True)
    return srv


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


def stream(messages, max_tokens, mode="nothink", tmo=1800):
    """splash-chat.chat()'s request body, byte for byte, with the TTFT clock started at send time."""
    body = {"model": sc.MODEL_ID, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": mode == "think"}, **sc.PRESETS[mode]}
    if mode != "think":
        body["reasoning_effort"] = "none"
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic(); first = None; text = []; usage = None
    with urllib.request.urlopen(req, timeout=tmo) as r:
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
                r_txt, c_txt = delta.get("reasoning_content"), delta.get("content")
                if (r_txt or c_txt) and first is None:
                    first = time.monotonic() - t0
                if c_txt:
                    text.append(c_txt)
    if first is None:
        raise RuntimeError("no non-empty delta arrived: %r" % (usage,))
    return dict(ttft=first, ttft_ms=first * 1000.0, wall=time.monotonic() - t0,
                text="".join(text), usage=usage or {})


def excerpt(tokens, salt):
    """Distinct code text of roughly `tokens` prompt tokens (~3.4 chars/token, as spec 58's harness)."""
    target = max(1, int(tokens * 3.4))
    rnd = random.Random(salt); out = []; n = 0
    while n < target:
        f = SRC[rnd.randrange(len(SRC))]
        lines = open(f, errors="replace").read().splitlines()
        for line in lines[rnd.randrange(max(1, len(lines))):]:
            out.append(line); n += len(line) + 1
            if n >= target:
                break
    return "\n".join(out)[:target]


def turn1_user(salt):
    return (excerpt(415, str(salt) + "-turn1")
            + "\n\nSummarize the following code excerpts in three bullet points.")


def followup_user(tokens, salt):
    """A user message of about `tokens` tokens in total (lead + excerpts + question)."""
    lead = f"More context (case {salt}):\n\n"
    tail = "\n\nWhat would you change first?"
    budget_chars = max(40, int(tokens * 3.4) - len(lead) - len(tail))
    return lead + excerpt(budget_chars / 3.4, str(salt) + "-fu") + tail


SCEN = (("warm40", 40, 1.0), ("warm100", 100, 1.0), ("warm200", 200, 1.0), ("pause200", 200, None))


def run_rep(d, binp, pause_min, scens):
    os.makedirs(d, exist_ok=True)
    srv = start(d, binp)
    reqs = []

    def one(name, messages, ntok):
        r = stream(messages, ntok, PRESET)
        u = r["usage"]
        prompt = u.get("prompt_tokens")
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        r.update(name=name, prompt_tokens=prompt, cached_tokens=cached,
                 new_tokens=(prompt - cached) if prompt is not None else None)
        reqs.append(r)
        print("  %-10s prompt %5s cached %5s new %4s  TTFT %7.1f ms  wall %6.2f s"
              % (name, prompt, cached, r["new_tokens"], r["ttft_ms"], r["wall"]), flush=True)
        return r

    try:
        salt = os.path.basename(d)
        m = [{"role": "user", "content": turn1_user(salt)}]
        a = one("turn1", m, 96)
        m.append({"role": "assistant", "content": a["text"]})
        for name, newtok, wait in SCEN:
            if name not in scens:
                continue
            m.append({"role": "user", "content": followup_user(newtok, salt + "-" + name)})
            time.sleep(pause_min * 60.0 if wait is None else wait)
            r = one(name, m, 48)
            m.append({"role": "assistant", "content": r["text"]})
        time.sleep(1.0)   # let the last Done line reach the log
    finally:
        stop(srv)
    return reqs


def log_ttfts(path):
    """TTFT as the server itself printed it on each `Done · ... TTFT X.Ys` line, in request order."""
    out = []
    for line in open(path, errors="replace"):
        m = re.search(r"\b(?:Done|Cancelled) · .*?TTFT ([0-9.]+)s", line)
        if m:
            out.append(float(m.group(1)) * 1000.0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--pause-min", type=float, default=10.0)
    ap.add_argument("--bin", default=REFBIN)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--preset", default="nothink", help="splash-chat PRESETS key; greedy for identity runs")
    ap.add_argument("--keep-text", action="store_true", help="keep each reply's text in result.json")
    ap.add_argument("--scen", default=",".join(s[0] for s in SCEN),
                    help="comma list of warm40,warm100,warm200,pause200")
    a = ap.parse_args()
    global PRESET
    PRESET = a.preset
    scens = [s.strip() for s in a.scen.split(",") if s.strip()]
    if not SRC:
        sys.exit("no corpus source under %s" % CORPUS)
    os.makedirs(a.out, exist_ok=True)
    print("bin      :", a.bin)
    print("server   :", sc.ROOT)
    print("reps     :", a.reps, " pause P:", a.pause_min, "min  scenarios:", scens, flush=True)

    all_reps = []
    for rep in range(1, a.reps + 1):
        d = os.path.join(a.out, "rep%d" % rep)
        print("\n== rep %d/%d" % (rep, a.reps), flush=True)
        try:
            reqs = run_rep(d, a.bin, a.pause_min, scens)
        except Exception as e:
            print("RUN FAILED rep %d: %r" % (rep, e), flush=True)
            subprocess.run("pkill -f 'server.server .*--port %d '" % PORT, shell=True)
            time.sleep(5)
            continue
        if not a.keep_text:
            for r in reqs:
                r.pop("text", None)   # replies are large and not needed here
        lg = log_ttfts(os.path.join(d, "server.log"))
        if len(lg) != len(reqs):
            print("WARNING: %d Done lines for %d requests" % (len(lg), len(reqs)), flush=True)
        for r, l in zip(reqs, lg):
            r["server_log_ttft_ms"] = l
            r["delta_ms"] = r["ttft_ms"] - l
        json.dump(reqs, open(os.path.join(d, "result.json"), "w"), indent=1)
        all_reps.append(reqs)

    # ---- table -------------------------------------------------------------------------------------
    print("\n=== spec 59 T1 baseline: follow-up TTFT (splash-chat env, %s) ===" % os.path.basename(a.bin))
    print("%-9s %10s %12s %12s %10s" % ("scenario", "new tok", "median ms", "max/rep ms", "ratio vs turn1"))
    turn1 = {r["name"]: r for reps in all_reps for r in reps if r["name"].startswith("turn1")}
    for name, _, _ in SCEN:
        if name not in scens:
            continue
        rows = [r for reps in all_reps for r in reps if r["name"] == name]
        if not rows:
            continue
        t = [r["ttft_ms"] for r in rows]
        newtok = rows[0]["new_tokens"]
        print("%-9s %10s %12.1f %12s %10s"
              % (name, newtok, statistics.median(t),
                 " ".join("%.0f" % x for x in t),
                 ("%.2fx" % (statistics.median(t) / statistics.median(
                     [r["ttft_ms"] for r in turn1.values()]))) if turn1 else "-"))
    print("\nraw per-rep:")
    for i, reps in enumerate(all_reps, 1):
        print(" rep%d: %s" % (i, "  ".join("%s=%.1fms(new %s)" % (r["name"], r["ttft_ms"], r["new_tokens"])
                                           for r in reps)))
    # The reference is the server's own `Done · ... TTFT X.Ys` line: it prints 0.1 s, i.e. the server value is
    # only known to +/-50 ms, and the client adds the local HTTP round trip (a few ms). So the spec's 50 ms
    # agreement is checked as: client - log in [-50, +100] ms, and the raw delta is printed for the record.
    print("\n=== sanity: client TTFT vs server log TTFT (log prints 0.1 s = +/-50 ms resolution) ===")
    ok = True
    for reps in all_reps:
        for r in reps:
            good = -50.0 <= r["delta_ms"] <= 100.0
            ok = ok and good
            print(" %-14s client %8.1f ms  log %8.1f ms  delta %+7.1f ms  -> %s"
                  % (r["name"], r["ttft_ms"], r["server_log_ttft_ms"], r["delta_ms"],
                     "PASS" if good else "FAIL"))
    print("sanity:", "PASS" if ok else "FAIL",
          "(turn-1 deltas are the ones spec T1 asks for; follow-up rows are extra)")
    json.dump(all_reps, open(os.path.join(a.out, "result_all.json"), "w"), indent=1)
    print("results:", os.path.join(a.out, "result_all.json"))


if __name__ == "__main__":
    main()
