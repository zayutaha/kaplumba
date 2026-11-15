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
    arms.append((name, dict(x.split("=", 1) for x in kv.split(";") if x)))
res = {n: [] for n, _ in arms}
fp = {n: [] for n, _ in arms}
cur_fp = {}
LAST_DUMP = [""]
def sample_fp():
    """phys_footprint_peak and current phys_footprint of OUR binary, in BYTES (footprint -f bytes)."""
    best = 0; cur = 0
    try:
        global LAST_DUMP
        binp = ssd_run.S.BINARY
        for p in subprocess.run(["pgrep", "-f", binp + " serve-native"], capture_output=True, text=True).stdout.split():
            o = subprocess.run(["footprint", "-p", p, "-f", "bytes"], capture_output=True, text=True).stdout
            LAST_DUMP[0] = o
            for line in o.splitlines():
                line = line.strip()
                if line.startswith("phys_footprint_peak:"):
                    best = max(best, int(line.split(":")[1].split()[0]))
                elif line.startswith("phys_footprint:"):
                    cur = max(cur, int(line.split(":")[1].split()[0]))
    except Exception as e:
        print("fp err", e)
    return best, cur
for rep in range(1, pairs + 1):
    for name, extra in arms:
        d = os.path.join(out, name)
        os.makedirs(d, exist_ok=True)
        import threading
        peak = [0]; curs = []; LAST_DUMP[0] = ""
        stop = threading.Event()
        def poll():
            time.sleep(20)
            while not stop.is_set():
                pk, cu = sample_fp(); peak[0] = max(peak[0], pk, cu); (curs.append(cu) if cu > 0 else None); stop.wait(5)
        th = threading.Thread(target=poll, daemon=True); th.start()
        try:
            r = ssd_run.run("c", rep, d, extra)
        finally:
            stop.set()
        open(os.path.join(d, f"footprint-{rep}.txt"), "w").write(LAST_DUMP[0])
        steady = statistics.median(curs[-6:]) if curs else 0
        cur_fp.setdefault(name, []).append(steady)
        res[name].append(r["tgs"]); fp[name].append(peak[0])
        print("RUN", name, rep, r["tgs"], "footprint_peak_bytes", peak[0], "footprint_steady_bytes", steady, flush=True)
print("SUMMARY")
for n, _ in arms:
    v = res[n]
    print(f"{n}: median {statistics.median(v):.2f} min {min(v):.2f} max {max(v):.2f} runs {v} footprint_peak_bytes {fp[n]} steady_bytes {cur_fp.get(n)}")
