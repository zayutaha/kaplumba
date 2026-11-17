#!/usr/bin/env python3
"""T6 gate-3 full-answer paste probes, submitted serially through gpujob."""
import os
import pathlib
import subprocess
import sys

EVIDENCE = pathlib.Path(__file__).resolve().parent
GPUJOB = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py"
HARNESS = str(EVIDENCE / "harness.py")
ROOT = "/Users/zayaantaha/.kaplumba/dev/wt-62"
LOGDIR = pathlib.Path.home() / ".kaplumba/gpujobs/logs"

def run(tag, mode, on):
    env = os.environ.copy()
    for key in ("SPLASH_WARMUP_ALLOC_ONLY", "SPLASH_SKIP_COMPOSITE_WARMUP", "SPLASH_WARMUP_DEFERRED"):
        env.pop(key, None)
    if on:
        env["SPLASH_WARMUP_ALLOC_ONLY"] = "1"
        env["SPLASH_SKIP_COMPOSITE_WARMUP"] = "1"
    before = set(p.name for p in LOGDIR.glob("*-l62.log"))
    cmd = [sys.executable, GPUJOB, "l62", "--timeout", "3600", "--", sys.executable, HARNESS, tag, mode]
    print(f"SUBMIT {tag} flags={'BOTH_ON' if on else 'OFF'} mode={mode}", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (EVIDENCE / f"{tag}.gpujob.log").write_text(proc.stdout)
    after = sorted((p for p in LOGDIR.glob("*-l62.log") if p.name not in before), key=lambda p: p.stat().st_mtime_ns)
    if after:
        (EVIDENCE / f"{tag}.gpujob-path.txt").write_text(str(after[-1]) + "\n")
    print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n", flush=True)
    if proc.returncode:
        raise SystemExit(f"gpujob failed for {tag}, rc={proc.returncode}")

for scenario in ("paste5k_full_first", "paste8k_full_first"):
    for rep in range(1, 4):
        run(f"{scenario}-off-{rep}", scenario, False)
        run(f"{scenario}-on-{rep}", scenario, True)
