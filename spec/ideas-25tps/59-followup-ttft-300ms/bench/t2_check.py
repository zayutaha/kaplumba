#!/usr/bin/env python3
"""Spec 59 T2 evidence: one gpujob run that (a) checks SPLASH_TTFT_TRACE changes no
output, and (b) records the traced TTFT run.

(a) Greedy identity, the same prompt and the same greedy preset on all three arms:
    REF = the reference build on the installed stack (splash-chat's own server package),
    OFF = build-59 served from its worktree's server/, flag unset,
    ON  = the same, SPLASH_TTFT_TRACE=1.
    All three must produce identical reply text and completion tokens, OFF's server log
    must carry no TTFT_TRACE line, and ON's must carry the server and engine lines.
(b) The T1 harness against build-59 (worktree server, trace on), scenarios
    warm40,warm200,pause200, P = 10 min, 1 rep, into evidence/t2/run.

Usage: t2_check.py [identity|traced ...]   (default: both, in that order)
"""
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = os.path.dirname(HERE)
T2 = os.path.join(SPEC, "evidence", "t2")
TTFT = os.path.join(HERE, "ttft.py")
REF = "/Users/zayaantaha/.kaplumba/dev/wt-58-int/build-t6/splash"
NEW = "/Users/zayaantaha/.kaplumba/dev/wt-59-fb/build-59/splash"
ROOT = "/Users/zayaantaha/.kaplumba/dev/wt-59-fb"


def sh(argv, **kw):
    print("$", " ".join(argv), flush=True)
    return subprocess.run(argv, check=True, **kw)


def harness(out, binp, extra, preset="greedy", scen="turn1"):
    env = dict(os.environ, **extra)
    sh([sys.executable, "-u", TTFT, "--bin", binp, "--scen", scen, "--reps", "1",
        "--pause-min", "1", "--out", out, "--preset", preset, "--keep-text"], env=env)


def records(path):
    """Flatten result_all.json, whose outer list is one list per rep."""
    value = json.load(open(path))
    if value and isinstance(value[0], list):
        return [row for rep in value for row in rep]
    return value


def reply_text(row):
    value = row.get("text", "")
    return "".join(value) if isinstance(value, list) else value


def identity():
    arms = {"REF": (REF, {}), "OFF": (NEW, {"SPLASH_SERVER_ROOT": ROOT}),
            "ON": (NEW, {"SPLASH_SERVER_ROOT": ROOT, "SPLASH_TTFT_TRACE": "1"})}
    summary, texts = {}, {}
    for arm, (binp, extra) in arms.items():
        out = os.path.join(T2, "identity", arm)
        subprocess.run(["rm", "-rf", out], check=True)
        print(f"\n== identity arm {arm} ==", flush=True)
        harness(out, binp, extra)
        reps = records(os.path.join(out, "result_all.json"))
        joined = "\x00".join(reply_text(r) for r in reps)
        texts[arm] = joined
        log = open(os.path.join(out, "rep1", "server.log"), errors="replace").read()
        summary[arm] = {
            "steps": [[r["name"], r["prompt_tokens"], (r.get("usage") or {}).get("completion_tokens"),
                       len(reply_text(r))] for r in reps],
            "md5": hashlib.md5(joined.encode()).hexdigest(),
            "trace_lines": log.count("TTFT_TRACE"),
            "prefill_lines": log.count('"type":"ttft_prefill"'),
            "server_lines": log.count('"type":"ttft_server"'),
        }
    same = texts["REF"] == texts["OFF"] == texts["ON"]
    quiet = summary["OFF"]["trace_lines"] == 0
    loud = summary["ON"]["server_lines"] > 0 and summary["ON"]["prefill_lines"] > 0
    summary.update(identical_output=same, flag_off_silent=quiet, flag_on_traced=loud)
    print("\n== identity ==")
    for arm in arms:
        s = summary[arm]
        print(f" {arm:4s} md5 {s['md5']}  [name, prompt, completion, chars] {s['steps']}  "
              f"trace {s['trace_lines']} (server {s['server_lines']}, prefill {s['prefill_lines']})")
    print(f" identical output REF==OFF==ON: {same}   flag off silent: {quiet}   "
          f"flag on traced: {loud}")
    json.dump(summary, open(os.path.join(T2, "identity_summary.json"), "w"), indent=1)
    if not (same and quiet and loud):
        sys.exit("identity check FAILED")
    time.sleep(15)


def traced():
    out = os.path.join(T2, "run")
    subprocess.run(["rm", "-rf", out], check=True)
    env = dict(os.environ, SPLASH_SERVER_ROOT=ROOT, SPLASH_TTFT_TRACE="1")
    sh([sys.executable, "-u", TTFT, "--bin", NEW, "--scen", "warm40,warm200,pause200",
        "--reps", "1", "--pause-min", "10", "--out", out], env=env)


if __name__ == "__main__":
    steps = sys.argv[1:] or ["identity", "traced"]
    os.makedirs(T2, exist_ok=True)
    for step in steps:
        {"identity": identity, "traced": traced}[step]()
