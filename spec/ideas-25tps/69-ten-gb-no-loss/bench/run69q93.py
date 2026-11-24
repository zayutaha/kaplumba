#!/usr/bin/env python3
"""Spec 69 harness: one fresh server per run, production launcher env, footprint + page-cache accounting.

usage: run69.py OUTDIR REPS [--bin PATH] [--expert-memory SIZE] [--keep-slots] [--scen followup,tg4,paste5k]
                  [--greedy] NAME[:K=V;K=V]

Differences from spec 58's run.py, all of them for this spec:
  * --expert-memory sets the arena; unless --keep-slots (or an arm sets SPLASH_EXPERT_SLOTS_BY_LAYER)
    the production per-layer slot table is dropped so the engine derives slots from the budget. The
    table is a *fixed* 2,730 slots, so leaving it in would make every --expert-memory a no-op.
  * every sample records phys_footprint (gate A1) AND system file-backed pages (gate A2: the per-app
    number excludes clean file-backed pages, so a run can look smaller by moving bytes into the cache).
  * swap growth is sampled, not inferred.

Server death is detected by pid poll; one model process at a time is enforced by modellock.
"""
import importlib.machinery
import importlib.util
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, '/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common')
import modellock

ldr = importlib.machinery.SourceFileLoader("sc", os.path.expanduser("~/.kaplumba/bin/splash-chat-s93"))
sp = importlib.util.spec_from_loader("sc", ldr)
sc = importlib.util.module_from_spec(sp)
ldr.exec_module(sc)

PORT = 19069
PROD_BIN = os.path.expanduser("~/.kaplumba/bin/stack/splash")
PAGE = 16384


def get(p, t=5):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{p}", timeout=t) as r:
        return json.loads(r.read())


def busy():
    return subprocess.run("pgrep -f '^[^ ]*/splash serve-native' >/dev/null", shell=True).returncode == 0


def waitfree(limit=2700):
    t0 = time.time()
    while busy():
        if time.time() - t0 > limit:
            raise RuntimeError("busy: another serve-native for > %d s" % limit)
        print("another serve-native running; waiting 20s", flush=True)
        time.sleep(20)
        if not busy():
            time.sleep(15)


def engine_pids():
    out = subprocess.run(["pgrep", "-f", "^[^ ]*/splash serve-native"], capture_output=True, text=True).stdout
    return [p for p in out.split() if p]


def fp(binp=None):
    """(phys_footprint_peak, phys_footprint) summed over the engine process, in bytes."""
    best = cur = 0
    for p in engine_pids():
        o = subprocess.run(["footprint", "-p", p, "-f", "bytes", "--noCategories"],
                           capture_output=True, text=True).stdout
        for l in o.splitlines():
            l = l.strip()
            if l.startswith("phys_footprint_peak:"):
                best = max(best, int(l.split(":")[1].split()[0]))
            elif l.startswith("phys_footprint:"):
                cur = max(cur, int(l.split(":")[1].split()[0]))
    return best, cur


def sysmem():
    """System-wide signals A2 needs: file-backed pages (page cache) and swap."""
    out = {}
    try:
        for line in subprocess.run(["vm_stat"], capture_output=True, text=True).stdout.splitlines():
            m = re.match(r"(.+?):\s+(\d+)\.", line)
            if m:
                out[m.group(1).strip()] = int(m.group(2))
    except Exception:
        pass
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
    used = re.search(r"used = ([\d.]+)M", swap)
    return {
        "file_backed_bytes": out.get("File-backed pages", 0) * PAGE,
        "anonymous_bytes": out.get("Anonymous pages", 0) * PAGE,
        # vm_stat's label is "Pages wired down" (the old "Wired down" lookup
        # silently reported 0 and hid the mlock failure of 2026-11-20).
        "wired_bytes": out.get("Pages wired down", 0) * PAGE,
        "swap_used_mb": float(used.group(1)) if used else None,
    }


def start(d, binp, extra, expm):
    verify = extra.pop("VERIFY_ROWS", "auto")
    env = dict(os.environ, PYTHONPATH=sc.ROOT, **sc.ENGINE_ENV)
    if not extra.get("KEEP_SLOTS"):
        env.pop("SPLASH_EXPERT_SLOTS_BY_LAYER", None)
    env.pop("KEEP_SLOTS", None)
    env.update(extra)
    args = [sc.PY, "-m", "server.server", sc.MODEL_DIR, "--model", sc.MODEL_ID, "--port", str(PORT),
            "--binary", binp, "--expert-memory", expm, "--ple-memory", "25165824",
            "--max-context", "16384", "--kv-format", "int8", "--state-format", "fp32",
            "--verify-rows", verify]
    modellock.acquire(who=os.path.basename(d))
    try:
        return _launch(d, args, env)
    except BaseException:
        modellock.release()
        raise


def _launch(d, args, env):
    srv = subprocess.Popen(["caffeinate", "-ims"] + args, cwd=sc.ROOT, env=env,
                           stdin=subprocess.DEVNULL,
                           stdout=open(d + "/server.log", "w"), stderr=subprocess.STDOUT,
                           start_new_session=True)
    t0 = time.time()
    while True:
        try:
            if get("/status").get("ready"):
                break
        except Exception:
            pass
        if modellock.pressure_failed(d + "/server.log"):
            stop(srv)
            raise RuntimeError("memory pressure at load: server killed, no retry")
        if srv.poll() is not None:
            raise RuntimeError("server died during load rc=%s: %s" % (srv.returncode,
                              open(d + "/server.log", errors="replace").read()[-600:]))
        if time.time() - t0 > 900:
            stop(srv)
            raise TimeoutError("load > 15 min")
        time.sleep(2)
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


def stream(srv, messages, seed, ntok, greedy, tmo=1800):
    preset = sc.PRESETS["greedy" if greedy else "nothink"]
    body = {"model": sc.MODEL_ID, "messages": messages, "max_tokens": ntok, "seed": seed, "stream": True,
            "stream_options": {"include_usage": True}, "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False}, **preset}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    first = None
    text = ""
    usage = None
    done = threading.Event()
    holder = {}

    def watchdog():
        while not done.is_set():
            if srv.poll() is not None:
                try:
                    holder["r"].close()
                except Exception:
                    pass
                return
            done.wait(2)

    threading.Thread(target=watchdog, daemon=True).start()
    try:
        holder["r"] = urllib.request.urlopen(req, timeout=tmo)
        for line in holder["r"]:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            try:
                j = json.loads(line[5:])
            except Exception:
                continue
            usage = j.get("usage") or usage
            for c in j.get("choices", []):
                t = c.get("delta", {}).get("content") or c.get("delta", {}).get("reasoning_content")
                if t:
                    if first is None:
                        first = time.monotonic() - t0
                    text += t
                    holder.setdefault("st", []).append(round(time.monotonic() - t0, 4))
    finally:
        done.set()
    if srv.poll() is not None:
        raise RuntimeError("server died mid-request")
    return dict(text=text, ttft=first, wall=time.monotonic() - t0, usage=usage, stamps=holder.get("st", []))


def numeric(d, pre=""):
    o = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            o.update(numeric(v, pre + k + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            o[pre + k] = v
    return o


def delta(a, b):
    return {k: b[k] - a.get(k, 0) for k in b if b[k] != a.get(k, 0)}


FOLLOW = ["Thanks. In two sentences, which of those points matters most for a single-user desktop app, and why?",
          "Good. Now give one concrete example with real numbers, and mention what could go wrong with it in practice."]
TG = ["Write a detailed explanation of how a log-structured merge tree works, including compaction, bloom filters and write amplification.",
      "Now compare it with a B-tree for a read-heavy workload and say when you would choose each. Use concrete numbers.",
      "Given that, design a small key-value store API in Rust for a single-user app. Show the main structs and function signatures with short comments.",
      "Finally, write a test plan for that store: list the failure modes (crashes, torn writes, full disk) and how each test would check them."]
PROMPT420 = ("You are reviewing a desktop application's design notes. The notes cover storage layout, caching, "
             "eviction policy and single-user assumptions. Reply with a three bullet summary of the trade-offs "
             "you find, then state which one you would change first and why. Keep it under 120 words.")


def run(d, binp, extra, scens, greedy, rep, expm):
    srv = start(d, binp, extra, expm)
    curs = []
    timeline = []
    peak = [0]
    stop_ev = threading.Event()
    res = {"expert_memory": expm, "bin": binp, "scens": scens}

    def poll():
        while not stop_ev.is_set():
            pk, cu = fp(binp)
            peak[0] = max(peak[0], pk, cu)
            if cu:
                curs.append(cu)
                timeline.append((time.time(), cu, pk))
            stop_ev.wait(0.1)

    def syspoll():
        while not stop_ev.is_set():
            m = sysmem()
            res.setdefault("sysm", []).append(m)
            stop_ev.wait(2.0)

    threading.Thread(target=poll, daemon=True).start()
    threading.Thread(target=syspoll, daemon=True).start()
    try:
        idle = fp(binp)
        res["fp_idle"] = idle[1]
        res["sys_idle"] = sysmem()
        res["status_idle"] = numeric(get("/status"))
        for p in engine_pids():
            o = subprocess.run(["footprint", "-p", p, "-f", "bytes"], capture_output=True, text=True).stdout
            open(d + "/footprint-idle.txt", "w").write(o)

        def snap():
            return numeric(get("/status"))

        def one(name, msgs, ntok, seed):
            s0 = snap()
            tb = time.time()
            r = stream(srv, msgs, seed, ntok, greedy)
            r["t0"] = tb
            r["t1"] = time.time()
            s1 = snap()
            r["status_delta"] = delta(s0, s1)
            r["name"] = name
            return r

        steps = []
        if "followup" in scens:
            base = PROMPT420
            m = [{"role": "user", "content": base}]
            a = one("fu_turn1", m, 48, 1)
            steps.append(a)
            m.append({"role": "assistant", "content": a["text"]})
            m.append({"role": "user", "content": FOLLOW[0]})
            steps.append(one("fu_turn2", m, 24, 2))
            m.append({"role": "assistant", "content": steps[-1]["text"]})
            m.append({"role": "user", "content": FOLLOW[1]})
            steps.append(one("fu_turn3", m, 24, 3))
        if "tg4" in scens:
            m = []
            for i, u in enumerate(TG[:int(os.environ.get("Q_TURNS","2"))]):
                m.append({"role": "user", "content": u})
                r = one("tg_turn%d" % (i + 1), m, int(os.environ.get("Q_TOKENS","192")), 42 + i)
                m.append({"role": "assistant", "content": r["text"]})
                n = (r["usage"] or {}).get("completion_tokens") or 0
                r["tgs"] = round((n - 1) / max(1e-6, r["wall"] - (r["ttft"] or 0)), 2) if n else None
                steps.append(r)
        res["steps"] = steps
        time.sleep(1)
    finally:
        stop_ev.set()
    res["timeline"] = timeline
    res["fp_peak"] = peak[0]
    res["fp_steady"] = statistics.median(curs[-6:]) if curs else 0
    logs = open(d + "/server.log", errors="replace").read()
    res["done_lines"] = re.findall(r"Done · .*", logs)
    res["started_lines"] = re.findall(r"Started · .*", logs)
    stop(srv)
    return res


def summarize(res):
    st = res.get("steps") or []
    tgs = [s["tgs"] for s in st if s.get("tgs")]
    ttfts = [round((s.get("ttft") or 0) * 1000) for s in st if s.get("ttft")]
    sysm = res.get("sysm") or []
    return {
        "tgs_median": round(statistics.median(tgs), 2) if tgs else None,
        "tgs": tgs,
        "ttft_ms": ttfts,
        "fp_peak_gb": round(res.get("fp_peak", 0) / 1e9, 2),
        "fp_steady_gb": round(res.get("fp_steady", 0) / 1e9, 2),
        "fp_idle_gb": round(res.get("fp_idle", 0) / 1e9, 2),
        "filecache_gb": round(statistics.median([m["file_backed_bytes"] for m in sysm]) / 1e9, 2) if sysm else None,
        "swap_mb": [m["swap_used_mb"] for m in sysm][:1] + [m["swap_used_mb"] for m in sysm][-1:],
    }


if __name__ == "__main__":
    a = sys.argv[1:]
    out = os.path.abspath(a.pop(0))
    reps = int(a.pop(0))
    binp = PROD_BIN
    greedy = False
    scens = ["tg4"]
    expm = "6000M"
    arms = []
    while a:
        x = a.pop(0)
        if x == "--bin":
            binp = a.pop(0)
        elif x == "--greedy":
            greedy = True
        elif x == "--scen":
            scens = a.pop(0).split(",")
        elif x == "--expert-memory":
            expm = a.pop(0)
        else:
            n, _, kv = x.partition(":")
            arms.append((n, dict(y.split("=", 1) for y in kv.split(";") if y)))
    if not arms:
        arms = [("A", {})]
    for rep in range(1, reps + 1):
        for name, extra in arms:
            extra = dict(extra)
            b = extra.pop("BIN", binp)
            e = extra.pop("EXPM", expm)
            d = os.path.join(out, f"{name}_{rep}")
            os.makedirs(d, exist_ok=True)
            try:
                waitfree()
                r = run(d, b, extra, scens, greedy, rep, e)
            except Exception as ex:
                print("RUN FAILED", name, rep, repr(ex), flush=True)
                open(d + "/FAILED", "w").write(repr(ex))
                subprocess.run("pkill -f 'server.server .*--port %d '" % PORT, shell=True)
                time.sleep(5)
                continue
            json.dump(r, open(d + "/result.json", "w"), indent=1)
            s = summarize(r)
            print("RUN", name, rep, json.dumps(s), flush=True)
