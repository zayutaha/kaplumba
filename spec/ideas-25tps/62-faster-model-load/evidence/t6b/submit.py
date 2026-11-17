#!/usr/bin/env python3
"""Submit one isolated T6b run through gpujob; all arm flags are in its command."""
import pathlib
import subprocess
import sys
import time

EVIDENCE = pathlib.Path(__file__).resolve().parent
GPUJOB = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py"
HARNESS = str(EVIDENCE / "harness.py")
ROOT = "/Users/zayaantaha/.kaplumba/dev/wt-62"
LOGDIR = pathlib.Path.home() / ".kaplumba/gpujobs/logs"

def run(tag, mode, arm, trace=False):
    before = {p.name for p in LOGDIR.glob("*-l62.log")}
    cmd = [sys.executable, GPUJOB, "l62", "--timeout", "3600", "--", "env"]
    if arm == "off":
        cmd += ["-u", "SPLASH_WARMUP_ALLOC_ONLY", "-u", "SPLASH_SKIP_COMPOSITE_WARMUP", "-u", "SPLASH_WARMUP_DEFERRED"]
    elif arm == "on":
        cmd += ["SPLASH_WARMUP_ALLOC_ONLY=1", "SPLASH_SKIP_COMPOSITE_WARMUP=1"]
    else:
        raise ValueError("arm must be off or on")
    cmd += ["SPLASH_LOAD_TRACE=" + ("1" if trace else "0"), sys.executable, HARNESS, tag, mode]
    print(f"SUBMIT {tag} arm={arm.upper()} trace={int(trace)} cmd={' '.join(cmd[cmd.index('--')+1:])}", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    output = proc.stdout
    (EVIDENCE / f"{tag}.gpujob.log").write_text(output)
    time.sleep(0.1)
    after = sorted((p for p in LOGDIR.glob("*-l62.log") if p.name not in before), key=lambda p: p.stat().st_mtime_ns)
    if after:
        (EVIDENCE / f"{tag}.gpujob-path.txt").write_text(str(after[-1]) + "\n")
    print(output, end="" if output.endswith("\n") else "\n", flush=True)
    if proc.returncode:
        raise SystemExit(f"gpujob failed for {tag}, rc={proc.returncode}")

if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        raise SystemExit("usage: submit.py TAG MODE off|on [trace]")
    run(sys.argv[1], sys.argv[2], sys.argv[3], len(sys.argv) == 5 and sys.argv[4] == "trace")
