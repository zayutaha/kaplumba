#!/usr/bin/env python3
"""Submit T6 model/server runs serially via gpujob and retain each runner log."""
import os
import pathlib
import subprocess
import sys
import time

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
    env["SPLASH_T6_TAG"] = tag
    env["SPLASH_LOAD_TRACE"] = "0"
    before = set(p.name for p in LOGDIR.glob("*-l62.log"))
    cmd = [sys.executable, GPUJOB, "l62", "--timeout", "3600", "--", sys.executable, HARNESS, tag, mode]
    print(f"SUBMIT {tag} flags={'BOTH_ON' if on else 'OFF'} mode={mode}", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    output = proc.stdout
    (EVIDENCE / f"{tag}.gpujob.log").write_text(output)
    time.sleep(0.1)
    after = sorted((p for p in LOGDIR.glob("*-l62.log") if p.name not in before), key=lambda p: p.stat().st_mtime_ns)
    if after:
        source = after[-1]
        (EVIDENCE / f"{tag}.gpujob-path.txt").write_text(str(source) + "\n")
    print(output, end="" if output.endswith("\n") else "\n", flush=True)
    if proc.returncode:
        raise SystemExit(f"gpujob failed for {tag}, rc={proc.returncode}")

def main():
    # Identity and follow-up timing/footprint: three full passes per arm,
    # interleaved so each pass starts a fresh server.
    for rep in range(1, 4):
        run(f"identity-off-{rep}", "identity", False)
        run(f"identity-on-{rep}", "identity", True)
    # Launch -> first token, warm ABAB x3.
    for rep in range(1, 4):
        run(f"launch-off-{rep}", "short", False)
        run(f"launch-on-{rep}", "short", True)
    # First-request pastes, each first request after a fresh server launch.
    for scenario in ("paste5k_first", "paste8k_first"):
        for rep in range(1, 4):
            run(f"{scenario}-off-{rep}", scenario, False)
            run(f"{scenario}-on-{rep}", scenario, True)

if __name__ == "__main__":
    main()
