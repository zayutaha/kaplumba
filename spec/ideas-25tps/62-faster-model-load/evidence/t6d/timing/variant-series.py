#!/usr/bin/env python3
"""Three fresh deferred-maximum-prefill variants per affected paste prompt."""
import pathlib, subprocess, sys
D = pathlib.Path(__file__).resolve().parent
scenario = sys.argv[1]
mode = {"paste5k": "paste5k_first", "paste8k": "paste8k_first"}[scenario]
for rep in range(1, 4):
    tag = f"{scenario}-deferred-{rep}"
    print(f"\n=== {tag} ===", flush=True)
    subprocess.run([sys.executable, str(D / "submit.py"), tag, mode, "defer", "none"], check=True)
