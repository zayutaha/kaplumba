#!/usr/bin/env python3
"""Submit exactly one T8 splash-chat measurement through gpujob."""
import pathlib, subprocess, sys, time
EVIDENCE = pathlib.Path(__file__).resolve().parent
GPUJOB = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py"
HARNESS = str(EVIDENCE / "harness.py")
ROOT = "/Users/zayaantaha/.kaplumba/dev/wt-62"
LOGDIR = pathlib.Path.home() / ".kaplumba/gpujobs/logs"

tag, mode, arm, trace = sys.argv[1:5]
cmd = [sys.executable, GPUJOB, "l62", "--timeout", "3600", "--", "env",
       "-u", "SPLASH_WARMUP_ALLOC_ONLY", "-u", "SPLASH_WARMUP_ONE_CHUNK",
       "-u", "SPLASH_SKIP_COMPOSITE_WARMUP", "-u", "SPLASH_WARMUP_DEFERRED"]
if arm == "alloc":
    cmd += ["SPLASH_WARMUP_ALLOC_ONLY=1"]
elif arm == "onechunk":
    cmd += ["SPLASH_WARMUP_ONE_CHUNK=1"]
elif arm != "off":
    raise ValueError("arm must be off, alloc, or onechunk")
if trace == "trace":
    cmd += ["SPLASH_LOAD_TRACE=1"]
cmd += [sys.executable, HARNESS, tag, mode]
before = {p.name for p in LOGDIR.glob("*-l62.log")}
print(f"SUBMIT {tag} arm={arm} trace={trace} mode={mode}", flush=True)
r = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
(EVIDENCE / f"{tag}.gpujob.log").write_text(r.stdout)
time.sleep(.1)
after = sorted((p for p in LOGDIR.glob("*-l62.log") if p.name not in before), key=lambda p: p.stat().st_mtime_ns)
if after:
    (EVIDENCE / f"{tag}.gpujob-path.txt").write_text(str(after[-1]) + "\n")
print(f"GPUJOB completed {tag} rc={r.returncode}; raw output saved to {EVIDENCE / (tag + '.gpujob.log')}", flush=True)
if r.returncode:
    raise SystemExit(r.returncode)
