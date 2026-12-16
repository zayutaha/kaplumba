#!/usr/bin/env python3
"""One 32k one-lane run that dumps the engine's memory categories after the request (footprint + vmmap summary)."""
import os, subprocess, sys, time, json
sys.path.insert(0, os.path.dirname(__file__))
import bench
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
orig = bench.footprints
def dump_after():
    pids = subprocess.run(["pgrep", "-f", "engine/splash serve-native"], capture_output=True, text=True).stdout.split()
    for p in pids:
        subprocess.run(["footprint", "-p", p, "-f", "bytes"], stdout=open(f"{out}/footprint-{p}.txt", "w"), stderr=subprocess.STDOUT)
        subprocess.run(["vmmap", "-summary", p], stdout=open(f"{out}/vmmap-{p}.txt", "w"), stderr=subprocess.STDOUT)
    return orig()
bench.footprints = dump_after
res = bench.run("breakdown", 1, out)
print("done", res["usage"], flush=True)
