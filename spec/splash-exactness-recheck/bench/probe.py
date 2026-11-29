#!/usr/bin/env python3
"""Cache/concurrency probe. usage: probe.py OUTDIR ARM [noenv]  -- one server, sequential then concurrent identical requests.
Hard timeout; always kills server group."""
import json, os, signal, subprocess, sys, threading, time
sys.argv_saved = sys.argv
import exact_ab as ea
ft = ea.ft
out = os.path.abspath(sys.argv[1]); arm = sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 40
os.makedirs(out, exist_ok=True)
extra, binary = ea.ARMS[arm]
env = dict(os.environ); env.update(ft.BASE_ENV); env.update(extra)
if os.environ.get("PROBE_DEFAULT_ENV"):
    for k in list(ft.BASE_ENV):
        if k != "SPLASH_FORCE_LOAD": env.pop(k, None)
env.update(PYTHONPATH=ea.ROOT, SPLASH_EXPERT_READ_AHEAD="off", SPLASH_TOKEN_TRACE=out + "/tokens.jsonl")
try: os.remove(out + "/tokens.jsonl")
except OSError: pass
args = [ea.PYTHON, "-m", "server.server", ft.MODEL_DIR, "--model", ft.MODEL_ID, "--port", str(ea.PORT), "--binary", binary,
        "--expert-memory", "9200M", "--ple-memory", "25165824", "--max-context", "8192",
        "--kv-format", "int8", "--state-format", "fp32", "--verify-rows", "auto"]
cmd = ["/usr/bin/lockf", "-k", ea.LOCK, "/usr/bin/time", "-l", "-o", out + "/time.txt"] + args
srv = subprocess.Popen(cmd, cwd=ea.ROOT, env=env, stdout=open(out + "/server.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
log = open(out + "/probe.log", "w")
def P(*a):
    s = " ".join(map(str, a)); print(s, flush=True); log.write(s + "\n"); log.flush()
try:
    ft.wait_ready(timeout=300)
    def one(tag, prompt, res):
        el, sse = ea.req(prompt, n); res[tag] = ea.text_of(sse)[:120]
    res = {}
    if not os.environ.get("PROBE_SKIP_SEQ"): one("seq1", ea.CODE, res); one("seq2_cached", ea.CODE, res)
    ths = [threading.Thread(target=one, args=(t, ft.PROSE, res)) for t in ("conc1", "conc2")]
    ths[0].start(); time.sleep(float(os.environ.get("PROBE_STAGGER", "0"))); ths[1].start(); [t.join(timeout=600) for t in ths]
    for k, v in res.items(): P(k, repr(v))
except Exception as e:
    P("error", repr(e))
finally:
    for pid in subprocess.run(["pgrep", "-f", "server.server|serve-native"], capture_output=True, text=True).stdout.split():
        try: os.kill(int(pid), signal.SIGTERM)
        except Exception: pass
    try: os.killpg(srv.pid, signal.SIGTERM)
    except Exception: pass
    try: srv.wait(timeout=90)
    except subprocess.TimeoutExpired:
        os.killpg(srv.pid, signal.SIGKILL); srv.wait()
