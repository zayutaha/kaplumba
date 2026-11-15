#!/usr/bin/env python3
"""Interleaved A/B/C... sampled 1024-token runs (stack config c), one server per run.
usage: abab.py <outdir> <pairs> NAME:K=V,K=V [NAME2:...]   ('base:' = no extra env)
Prints tg/s per run, per-arm median/min/max, and phys footprint (macOS `footprint`) near end of each run."""
import os, sys, json, time, statistics, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ssd_run
out, pairs = sys.argv[1], int(sys.argv[2])
arms = []
for a in sys.argv[3:]:
    name, _, kv = a.partition(":")
    arms.append((name, dict(x.split("=", 1) for x in kv.split(",") if x)))
res = {n: [] for n, _ in arms}
fp = {n: [] for n, _ in arms}
def sample_fp():
    try:
        pid = subprocess.run(["pgrep", "-f", "gpu-diet/build/splash"], capture_output=True, text=True).stdout.split()
        best = 0
        for p in pid:
            o = subprocess.run(["footprint", "-p", p, "--noCategories"], capture_output=True, text=True).stdout
            for line in o.splitlines():
                line = line.strip()
                if line.startswith("phys_footprint_peak:"):
                    v, u = line.split(":")[1].split()[:2]
                    best = max(best, float(v) * {"MB": 1, "GB": 1024, "KB": 1 / 1024}.get(u, 1))
        return best
    except Exception as e:
        return -1
for rep in range(1, pairs + 1):
    for name, extra in arms:
        d = os.path.join(out, name)
        os.makedirs(d, exist_ok=True)
        import threading
        peak = [0]
        stop = threading.Event()
        def poll():
            time.sleep(30)
            while not stop.is_set():
                peak[0] = max(peak[0], sample_fp()); stop.wait(10)
        th = threading.Thread(target=poll, daemon=True); th.start()
        try:
            r = ssd_run.run("c", rep, d, extra)
        finally:
            stop.set()
        res[name].append(r["tgs"]); fp[name].append(peak[0])
        print("RUN", name, rep, r["tgs"], "footprint_MB_peak_sampled", round(peak[0]), flush=True)
print("SUMMARY")
for n, _ in arms:
    v = res[n]
    print(f"{n}: median {statistics.median(v):.2f} min {min(v):.2f} max {max(v):.2f} runs {v} footprint_MB {fp[n]}")
