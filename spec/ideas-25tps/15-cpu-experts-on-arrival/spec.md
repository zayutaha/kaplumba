# 15 cpu-experts-on-arrival — let the 12 idle CPU cores finish the layer
## Goal
Per token, one expert's work is tiny (a few MB read from RAM, ~tens of µs on a CPU core); the GPU's cost is mostly
launching and syncing per layer. Today a layer waits for its last straggling expert from the SSD, then launches
GPU work for it. Instead, compute stragglers on CPU threads the moment each read lands (unified memory: no copy),
so the layer finishes when the last byte arrives, not after another GPU round-trip. Target: −10–15 ms/step.
## Restrictions
Exact: fixed summation order so results are bit-identical to GPU-only (tested); no memory increase; flag-gated;
no Python.
## Requirements
R1 Measurements: GPU MoE kernel vs overhead per layer; CPU per-expert matvec cost. R2 Gate ≤0.5 ms/expert/token.
R3 Straggler path on CPU with deterministic accumulation. R4 Bit-identity test + ABAB x3.
## Acceptance
≥+8% tg/s, bit-identical output, committed default off; else kill with the two measurements.
