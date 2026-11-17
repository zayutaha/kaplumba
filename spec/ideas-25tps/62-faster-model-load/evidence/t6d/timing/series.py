#!/usr/bin/env python3
"""Serial ABABx3 T6d gate runner; each sample is a fresh gpujob/server."""
import pathlib, subprocess, sys
D = pathlib.Path(__file__).resolve().parent
NAME = sys.argv[1]
MODES = {"launch": "short", "paste5k": "paste5k_first", "paste8k": "paste8k_first", "followup": "followup"}
mode = MODES[NAME]
for rep in range(1, 4):
    for arm in ("off", "on"):
        tag = f"{NAME}-{arm}-{rep}"
        print(f"\n=== {tag} ===", flush=True)
        subprocess.run([sys.executable, str(D / "submit.py"), tag, mode, arm, "none"], check=True)
