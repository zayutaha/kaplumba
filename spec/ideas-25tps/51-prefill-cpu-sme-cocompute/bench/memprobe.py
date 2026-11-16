#!/usr/bin/env python3
"""spec 51: footprint by category at ready, after a 5k paste + 5 s, for an arm. usage memprobe.py <outdir> <label> K=V ..."""
import sys, os, time, subprocess
sys.path.insert(0, "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500/bench")
import run as R
out, label = sys.argv[1], sys.argv[2]; extra = dict(a.split("=", 1) for a in sys.argv[3:])
binp = extra.pop("BIN"); d = os.path.join(out, label); os.makedirs(d, exist_ok=True)
def cats(tag):
    p = subprocess.run(["pgrep", "-f", "[s]plash serve-native"], capture_output=True, text=True).stdout.split()[0]
    o = subprocess.run(["footprint", "-p", p], capture_output=True, text=True).stdout
    open(os.path.join(d, tag + ".txt"), "w").write(o)
srv = R.start(d, binp, extra)
try:
    time.sleep(3); cats("ready")
    r = R.stream(srv, [{"role": "user", "content": R.paste(5000, 300)}], 4, 2, False); print(label, "ttft", r["ttft"], flush=True)
    time.sleep(5); cats("after")
finally: R.stop(srv)
