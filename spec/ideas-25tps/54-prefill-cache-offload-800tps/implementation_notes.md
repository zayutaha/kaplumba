# Implementation Notes — spec/ideas-25tps/54

## 2026-11-16 Setup & Baseline

- Baseline engine state: `agent/gpufloor` commit `7671542` (carried read-ahead, staging places 320, live-last optimization).
- Measured performance on 4.7k-token paste: 14.1 s (335 tok/s).
- Evidence from spec 52 T7 (`evidence/t7/run.out`): `SPLASH_RESIZE_GPU_COPY=1` achieves 12.5 s (375 tok/s) with 4/4 exact md5 match and 15.1 GiB peak memory.
- Quality test from spec 53 (`evidence/q1`, `evidence/q2`): Dropping experts during prefill causes non-exact answers on 3–6 of 8 prompts. Expert dropping is eliminated; all optimizations focus on cache management and kernel memory bandwidth reduction.
