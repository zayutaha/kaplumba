#!/usr/bin/env python3
"""Submit one fresh-server T7 sample through gpujob."""
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
GPUJOB = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py"
HARNESS = str(HERE / "harness.py")
ROOT = "/Users/zayaantaha/.kaplumba/dev/wt-62"

tag, mode, arm, trace = sys.argv[1:5]
logdir = pathlib.Path.home() / ".kaplumba/gpujobs/logs"
before = {p.name for p in logdir.glob("*-l62.log")}
cmd = [sys.executable, GPUJOB, "l62", "--timeout", "3600", "--", "env",
       "-u", "SPLASH_WARMUP_ALLOC_ONLY", "-u", "SPLASH_SKIP_COMPOSITE_WARMUP",
       "-u", "SPLASH_WARMUP_PRETOUCH", "-u", "SPLASH_WARMUP_DEFERRED"]
if arm in ("on", "pretouch"):
    cmd += ["SPLASH_WARMUP_ALLOC_ONLY=1", "SPLASH_SKIP_COMPOSITE_WARMUP=1"]
if arm == "pretouch":
    cmd += ["SPLASH_WARMUP_PRETOUCH=1"]
if trace == "trace":
    cmd += ["SPLASH_LOAD_TRACE=1", "SPLASH_EXPERT_GROW_LOG=1"]
cmd += [sys.executable, HARNESS, tag, mode]
result = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True)
(HERE / f"{tag}.gpujob.log").write_text(result.stdout)
after = sorted((p for p in logdir.glob("*-l62.log") if p.name not in before),
               key=lambda p: p.stat().st_mtime_ns)
if after:
    (HERE / f"{tag}.gpujob-path.txt").write_text(str(after[-1]) + "\n")
print(result.stdout, end="" if result.stdout.endswith("\n") else "\n", flush=True)
if result.returncode:
    raise SystemExit(result.returncode)
