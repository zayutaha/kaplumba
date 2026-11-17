#!/usr/bin/env python3
"""Spec 60 T4: arm A (production) vs arm C (state cache off, 48 tableC58 slots), one binary.

One fresh server per run, production env from ~/.kaplumba/bin/splash-chat; arm C adds the tableC58 slot list and
`--max-cache-disk 0`. Each run, in one server:

  chat 1 turn 1   sampled (nothink), 320 tokens   -> decode tok/s (server Done line + client after token 32)
  chat 1 turn 2   +40 new prompt tokens, 48 tok   -> same-chat follow-up TTFT   (gate 4)
  chat 2 turn 1   different chat, 96 tok          -> pushes chat 1's lane out
  chat 1 turn 3   returning to the older chat     -> cross-chat TTFT            (accepted cost, reported)

`ident` mode sends one greedy request per arm and compares the output text (gate 1).
Footprint: `footprint -p <pid> -f bytes` every 5 s; steady = median of the samples taken during chat 1 turn 1,
peak = max phys_footprint_peak.

  python3 .../gpujob.py fb60 --timeout 3600 -- python3 -u .../t4_arms.py abab --pairs 5
"""
import argparse, json, os, random, re, signal, statistics, subprocess, sys, threading, time, urllib.request
import importlib.machinery, importlib.util

ldr = importlib.machinery.SourceFileLoader("sc", os.path.expanduser("~/.kaplumba/bin/splash-chat"))
sc = importlib.util.module_from_spec(importlib.util.spec_from_loader("sc", ldr))
ldr.exec_module(sc)

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = os.path.dirname(HERE)
OUT = os.path.join(SPEC, "evidence", "t4")
BIN = os.path.expanduser("~/.kaplumba/dev/wt-60-fb/build-60/splash")
PORT = 19061
TABLE_C58 = ("148,146,136,88,90,106,130,116,102,70,100,80,146,112,76,58,58,64,110,96,86,114,122,60,80,58,94,64,114,80,"
             "70,58,66,78,112,60,90,96,128,58,58,62,96,68,70,64,84,74")
ARMS = {
    "A": dict(env={"SPLASH_EXPERT_SLOTS_BY_LAYER": "optimal"}, args=[]),
    "C": dict(env={"SPLASH_EXPERT_SLOTS_BY_LAYER": TABLE_C58}, args=["--max-cache-disk", "0"]),
}
CORPUS = os.path.expanduser("~/.kaplumba/dev/prefill-corpus")
SRC = sorted(__import__("glob").glob(CORPUS + "/runtime/**/*.cpp", recursive=True))


def get(p, t=5):
    with urllib.request.urlopen("http://127.0.0.1:%d%s" % (PORT, p), timeout=t) as r:
        return json.loads(r.read())


def stop(srv):
    try:
        if srv.poll() is None:
            os.killpg(srv.pid, signal.SIGTERM)
            try:
                srv.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(srv.pid, signal.SIGKILL)
                srv.wait(timeout=30)
    finally:
        sys.path.insert(0, "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common")
        import modellock
        modellock.release()


def start(d, arm):
    arm = ARMS[arm]
    log = os.path.join(d, "server.log")
    env = os.environ.copy()
    env.update(sc.ENGINE_ENV)
    env.update(arm["env"])
    env["PYTHONPATH"] = sc.ROOT
    args = ["/usr/bin/lockf", "-k", "-t", "0", sc.LOCK, sc.PY, "-m", "server.server", sc.MODEL_DIR,
            "--model", sc.MODEL_ID, "--port", str(PORT), "--binary", BIN,
            "--expert-memory", "9200M", "--ple-memory", "25165824", "--max-context", "16384",
            "--kv-format", "int8", "--state-format", "fp32", "--verify-rows", "auto"] + arm["args"]
    sys.path.insert(0, "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common")
    import modellock
    modellock.acquire(who="fb60-t4")
    srv = subprocess.Popen(["caffeinate", "-ims"] + args, cwd=sc.ROOT, env=env,
                           stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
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
                raise RuntimeError("server died rc=%s: %s" % (srv.returncode, open(log, errors="replace").read()[-500:]))
            if time.time() - t0 > 900:
                stop(srv)
                raise TimeoutError("load > 15 min")
            time.sleep(2)
    except BaseException:
        modellock.release()
        raise
    return srv


def footprint(pid):
    o = subprocess.run(["footprint", "-p", str(pid), "-f", "bytes", "--noCategories"],
                       capture_output=True, text=True).stdout
    cur = peak = 0
    for line in o.splitlines():
        line = line.strip()
        if line.startswith("phys_footprint_peak:"):
            peak = max(peak, int(line.split(":")[1].split()[0]))
        elif line.startswith("phys_footprint:"):
            cur = max(cur, int(line.split(":")[1].split()[0]))
    return cur, peak


def engine_pid(srv):
    out = subprocess.run(["pgrep", "-f", BIN + " serve-native"], capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else None


def stream(messages, ntok, greedy=False, seed=42, tmo=1800):
    body = {"model": sc.MODEL_ID, "messages": messages, "max_tokens": ntok, "stream": True, "seed": seed,
            "stream_options": {"include_usage": True}, "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
            **sc.PRESETS["greedy" if greedy else "nothink"]}
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT,
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    first, stamps, text, usage = None, [], [], None
    with urllib.request.urlopen(req, timeout=tmo) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                t = (ch.get("delta") or {}).get("content")
                if t:
                    now = time.monotonic() - t0
                    stamps.append(now)
                    text.append(t)
                    if first is None:
                        first = now
    text = "".join(text)
    late = stamps[32:] if len(stamps) > 33 else stamps
    tgs = (len(late) - 1) / (late[-1] - late[0]) if len(late) > 1 else 0.0
    return dict(ttft_ms=(first or 0) * 1000.0, text=text, deltas=len(stamps), client_tgs=tgs,
                usage=usage or {}, wall=time.monotonic() - t0)


def done_lines(path):
    out = []
    for line in open(path, errors="replace"):
        m = re.search(r"Done · .*?([0-9.]+) tok/s", line)
        if m:
            out.append(float(m.group(1)))
    return out


def user(tokens, salt):
    rnd = random.Random(salt)
    chars, n = [], 0
    while n < int(tokens * 3.4):
        f = SRC[rnd.randrange(len(SRC))]
        for line in open(f, errors="replace").read().splitlines()[rnd.randrange(0, 50):]:
            chars.append(line)
            n += len(line) + 1
            if n >= int(tokens * 3.4):
                break
    return "Read this code:\n" + "\n".join(chars)[:int(tokens * 3.4)] + "\n\nExplain it briefly, then list risks."


def run(d, arm, mode):
    os.makedirs(d, exist_ok=True)
    srv = start(d, arm)
    pid = engine_pid(srv)
    samples, peak = [], [0]
    stop_ev = threading.Event()

    def poll():
        while not stop_ev.is_set():
            if pid:
                cur, pk = footprint(pid)
                peak[0] = max(peak[0], pk, cur)
                if cur:
                    samples.append(cur)
            stop_ev.wait(5)

    threading.Thread(target=poll, daemon=True).start()
    r = {"arm": arm, "mode": mode}
    try:
        u1 = user(200, "chat1-turn1")
        if mode == "ident":
            res = stream([{"role": "user", "content": u1}], 96, greedy=True)
            r.update(text=res["text"], deltas=res["deltas"])
        else:
            t1 = stream([{"role": "user", "content": u1}], 320)
            marks = len(samples)
            a1 = t1["text"]
            u2 = user(40, "chat1-turn2")
            t2 = stream([{"role": "user", "content": u1}, {"role": "assistant", "content": a1},
                         {"role": "user", "content": u2}], 48)
            a2 = t2["text"]
            u3 = user(120, "chat2-turn1")
            o1 = stream([{"role": "user", "content": u3}], 96)
            u4 = user(30, "chat1-turn3")
            t3 = stream([{"role": "user", "content": u1}, {"role": "assistant", "content": a1},
                         {"role": "user", "content": u2}, {"role": "assistant", "content": a2},
                         {"role": "user", "content": u4}], 48)
            time.sleep(1)
            dg = done_lines(os.path.join(d, "server.log"))
            r.update(tgs_server=dg[0] if dg else None, tgs_client=t1["client_tgs"], tokens=t1["deltas"],
                     ttft1_ms=t1["ttft_ms"], ttft_turn2_ms=t2["ttft_ms"],
                     ttft_crosschat_ms=t3["ttft_ms"], ttft_otherchat_ms=o1["ttft_ms"],
                     done=dg, turn2_prompt=t2["usage"].get("prompt_tokens"),
                     turn2_cached=(t2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"),
                     cross_prompt=t3["usage"].get("prompt_tokens"),
                     cross_cached=(t3["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"))
            r["fp_steady"] = statistics.median(samples[:marks] if marks else samples) if samples else 0
    finally:
        stop_ev.set()
        time.sleep(0.5)
        stop(srv)
    r["fp_peak"] = peak[0]
    json.dump(r, open(os.path.join(d, "result.json"), "w"), indent=1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ident", "abab"])
    ap.add_argument("--pairs", type=int, default=5)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print("bin:", BIN, flush=True)
    res = {"A": [], "C": []}
    if a.mode == "ident":
        for rep in range(1, a.pairs + 1):
            for arm in ("A", "C"):
                r = run(os.path.join(a.out, "ident", "%s_%d" % (arm, rep)), arm, "ident")
                res[arm].append(r)
                print("IDENT %s %d deltas %d text %r" % (arm, rep, r["deltas"], r["text"][:60]), flush=True)
        same = [x["text"] == y["text"] for x, y in zip(res["A"], res["C"])]
        print("\nidentity passes:", sum(same), "of", len(same), same, flush=True)
        json.dump({"same": same, "runs": res}, open(os.path.join(a.out, "ident_summary.json"), "w"), indent=1)
        print("IDENT", "PASS" if all(same) and len(same) == a.pairs else "FAIL")
        return
    for rep in range(1, a.pairs + 1):
        for arm in ("A", "C"):
            r = run(os.path.join(a.out, "abab", "%s_%d" % (arm, rep)), arm, "abab")
            res[arm].append(r)
            print("RUN %s %d server_tgs %s client_tgs %.2f ttft1 %.0f turn2 %.0f cross %.0f fp_steady %s fp_peak %s"
                  % (arm, rep, r.get("tgs_server"), r.get("tgs_client", 0), r.get("ttft1_ms", 0),
                     r.get("ttft_turn2_ms", 0), r.get("ttft_crosschat_ms", 0),
                     r.get("fp_steady"), r.get("fp_peak")), flush=True)

    def col(k):
        return {arm: [x[k] for x in res[arm] if x.get(k) is not None] for arm in ("A", "C")}

    print("\nSUMMARY")
    for key, label in (("tgs_server", "server tok/s"), ("tgs_client", "client tok/s"),
                       ("ttft_turn2_ms", "turn-2 TTFT ms"), ("ttft_crosschat_ms", "cross-chat TTFT ms"),
                       ("ttft_otherchat_ms", "other-chat TTFT ms"), ("fp_steady", "footprint steady B"),
                       ("fp_peak", "footprint peak B")):
        c = col(key)
        out = {}
        for arm in ("A", "C"):
            v = c[arm]
            out[arm] = (round(statistics.median(v), 3), round(min(v), 3), round(max(v), 3)) if v else None
        print("%-20s A %s  C %s" % (label, out["A"], out["C"]), flush=True)
    a_tgs = col("tgs_server")["A"]
    c_tgs = col("tgs_server")["C"]
    if a_tgs and c_tgs:
        print("C/A median ratio %.3f; C median above A range: %s"
              % (statistics.median(c_tgs) / statistics.median(a_tgs), statistics.median(c_tgs) > max(a_tgs)))
    json.dump(res, open(os.path.join(a.out, "abab_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
