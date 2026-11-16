# Implementation Notes — spec/ideas-25tps/54

## 2026-11-16 Setup & Baseline

- Baseline engine state: `agent/gpufloor` commit `7671542` (carried read-ahead, staging places 320, live-last optimization).
- Measured performance on 4.7k-token paste: 14.1 s (335 tok/s).
- Evidence from spec 52 T7 (`evidence/t7/run.out`): `SPLASH_RESIZE_GPU_COPY=1` achieves 12.5 s (375 tok/s) with 4/4 exact md5 match and 15.1 GiB peak memory.
- Quality test from spec 53 (`evidence/q1`, `evidence/q2`): Dropping experts during prefill causes non-exact answers on 3–6 of 8 prompts. Expert dropping is eliminated; all optimizations focus on cache management and kernel memory bandwidth reduction.

## T1 & T2 Verification (2026-11-16 17:30)

- Integrated `MetalBackend::copyBuffers` and `SPLASH_RESIZE_GPU_COPY=1` into `wt-gpufloor`.
- Clean compilation: `make build/splash build/splash.metallib` succeeded with zero errors.
- Clean identity run (`t1_gpucopy.json`): 4/4 exact matches:
  - short: `6da908628e8e94c681eeb7d13b395863`
  - chat4: `c351f25aec70024bfccf3b8a4b4fe762`
  - mid: `f9ffc9b414f9eae148f9dff3ea6fa8a1`
  - paste5k: `47452f3071195907d4b76af5ab70ec7e` (TTFT 12.92 s cold)
- Sabotage run (`t1_sabotage.json`): dropped copy in `copyBuffers`:
  - short: `9e26ba6b88d1e86577575111d1377dcd` (DIFF)
  - chat4: `9887efdf0459ce683a5ce108755d81d1` (DIFF)
  - mid: `0cab765be5735eb1e8d399254f5ebce8` (DIFF)
  - paste5k: `d983da6d002ae52f61123be1c14920a5` (DIFF)
  Sabotage detected cleanly on all 4 prompts. Reverted to clean build.
