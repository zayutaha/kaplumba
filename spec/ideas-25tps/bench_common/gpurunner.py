#!/usr/bin/env python3
"""The ONE process on this Mac that runs model loads and GPU jobs (user directive 2026-11-17, after the second
memory freeze). Agents submit jobs with gpujob.py; this runner executes them strictly one at a time.
Per job: waits for normal memory pressure (kern.memorystatus_vm_pressure_level == 1) and no stray serve-native, holds
the model lock, runs the job in its own process group with GPURUNNER_JOB=1, and KILLS the whole group (plus any
serve-native) if pressure reaches critical (level 4) for 3 s or the job exceeds its timeout. Single instance (flock).
usage: gpurunner.py            (normally started on demand by gpujob.py)"""
import fcntl, json, os, signal, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modellock
Q = os.path.expanduser("~/.kaplumba/gpujobs")
for sub in ("queue", "done"): os.makedirs(os.path.join(Q, sub), exist_ok=True)
def log(msg):
    with open(os.path.join(Q, "runner.log"), "a") as f: f.write(time.strftime("%H:%M:%S ") + msg + "\n")
def pressure():
    try: return int(subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True, text=True).stdout.strip())
    except Exception: return 0
def serve_native(): return subprocess.run("pgrep -f '^[^ ]*/splash serve-native' >/dev/null", shell=True).returncode == 0
def kill_group(p):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(p.pid, sig)
        except ProcessLookupError: pass
        subprocess.run("pkill -%d -f '^[^ ]*/splash serve-native'" % sig, shell=True)
        try: p.wait(timeout=30); break
        except subprocess.TimeoutExpired: pass
def settle():
    t0 = time.time()
    while serve_native() and time.time() - t0 < 300: time.sleep(5)
    time.sleep(10)   # let the last process return its memory
def run(job_path):
    job = json.load(open(job_path)); name = os.path.basename(job_path)[:-5]
    done = os.path.join(Q, "done", name + ".json")
    t0 = time.time()
    while pressure() != 1 or serve_native():
        if time.time() - t0 > 1800: log("%s: pressure/stray never cleared, skipped" % name); json.dump({"rc": 75, "why": "pressure"}, open(done, "w")); return
        time.sleep(10)
    modellock.acquire(who="gpurunner " + job.get("who", "?"), runner=True)
    env = dict(os.environ, GPURUNNER_JOB="1")
    out = open(job["log"], "w")
    log("%s: start %s" % (name, job["cmd"][:3]))
    p = subprocess.Popen(job["cmd"], cwd=job.get("cwd") or None, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    crit = 0; why = None; limit = job.get("timeout", 4 * 3600)
    while p.poll() is None:
        time.sleep(1)
        crit = crit + 1 if pressure() >= 4 else 0
        if crit >= 3: why = "memory pressure critical"; break
        if time.time() - t0 > limit: why = "timeout"; break
    if why:
        log("%s: KILLED (%s)" % (name, why)); out.write("\n[gpurunner] job killed: %s\n" % why); out.flush(); kill_group(p)
    rc = p.returncode if p.returncode is not None else 137
    out.close(); settle(); modellock.release(runner=True)
    json.dump({"rc": rc, "why": why}, open(done, "w")); log("%s: done rc=%s" % (name, rc))
def main():
    me = os.open(os.path.join(Q, "runner.lock"), os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    try: fcntl.flock(me, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: return   # another runner is active
    log("runner up pid %d" % os.getpid()); idle = 0
    while True:
        jobs = sorted(os.path.join(Q, "queue", f) for f in os.listdir(os.path.join(Q, "queue")) if f.endswith(".json"))
        if not jobs:
            idle += 1
            if idle > 600: log("idle 10 min, exiting"); return
            time.sleep(1); continue
        idle = 0; j = jobs[0]
        try: run(j)
        except Exception as e:
            log("%s: runner error %r" % (j, e))
            name = os.path.basename(j)[:-5]; json.dump({"rc": 70, "why": repr(e)}, open(os.path.join(Q, "done", name + ".json"), "w"))
            modellock.release(runner=True)
        finally:
            try: os.remove(j)
            except OSError: pass
if __name__ == "__main__": main()
