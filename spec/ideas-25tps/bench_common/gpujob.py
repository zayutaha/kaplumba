#!/usr/bin/env python3
"""Submit a model run or GPU job to the single GPU runner (gpurunner.py) and wait for it. This is the ONLY way to load
the model or use the GPU on this Mac. The job's output is printed when it ends; the exit code is the job's.
usage: python3 gpujob.py <who> [--timeout SEC] -- <command ...>
Examples: gpujob.py t19 -- ./bitwise-test ;  gpujob.py t20 -- python3 -u bench/run.py <ev> 1 --scen paste5k "REF:BIN=..." "NEW:BIN=..."
Never run serve-native directly; the harness (run.py/ident.py) starts it inside a runner job."""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); Q = os.path.expanduser("~/.kaplumba/gpujobs")
a = sys.argv[1:]
if len(a) < 3 or "--" not in a: sys.exit("usage: gpujob.py <who> [--timeout SEC] -- <command ...>")
i = a.index("--"); who = a[0]; cmd = a[i + 1:]; timeout = 4 * 3600
if "--timeout" in a[:i]: timeout = int(a[a.index("--timeout") + 1])
if any("serve-native" in x or "server.server" in x for x in cmd): sys.exit("gpujob: run the model through bench/run.py or ident.py, not directly")
if os.environ.get("GPURUNNER_JOB") == "1": sys.exit("gpujob: already inside a runner job; run the command directly")
for sub in ("queue", "done", "logs"): os.makedirs(os.path.join(Q, sub), exist_ok=True)
name = "%d-%d-%s" % (time.time() * 1000, os.getpid(), "".join(c if c.isalnum() else "_" for c in who)[:30])
logp = os.path.join(Q, "logs", name + ".log")
tmp = os.path.join(Q, "queue", name + ".tmp")
json.dump({"who": who, "cmd": cmd, "cwd": os.getcwd(), "log": logp, "timeout": timeout}, open(tmp, "w")); os.rename(tmp, tmp[:-4] + ".json")
subprocess.Popen([sys.executable, os.path.join(HERE, "gpurunner.py")], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
done = os.path.join(Q, "done", name + ".json"); said = False
while not os.path.exists(done):
    if not said:
        ahead = len([f for f in os.listdir(os.path.join(Q, "queue")) if f.endswith(".json") and f < name + ".json"])
        print("gpujob: queued (%d ahead); waiting for the GPU runner" % ahead, flush=True); said = True
    time.sleep(3)
time.sleep(0.5); r = json.load(open(done))
try: sys.stdout.write(open(logp, errors="replace").read())
except OSError: pass
if r.get("why"): print("gpujob: job ended: %s" % r["why"])
sys.exit(r.get("rc", 1))
