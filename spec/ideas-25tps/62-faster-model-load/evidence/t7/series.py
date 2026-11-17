#!/usr/bin/env python3
"""Run an interleaved ABABx3 gate series, one gpujob at a time."""
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
gate = sys.argv[1]
mode = {"launch": "short", "paste5k": "paste5k_first",
        "paste8k": "paste8k_first"}[gate]
for rep in range(1, 4):
    for arm in ("off", "pretouch"):
        tag = f"gate-{gate}-{arm}-{rep}"
        print(f"\n=== {tag} ===", flush=True)
        subprocess.run([sys.executable, str(HERE / "submit.py"), tag,
                        mode, arm, "none"], check=True)
