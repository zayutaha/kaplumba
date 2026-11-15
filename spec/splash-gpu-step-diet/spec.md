# splash-gpu-step-diet — cut GPU + host time per decode cycle

## Goal
After spec/splash-ssd-fill-gaps (killed, a933a496): a decode cycle is ~110 ms, of which only ~33 ms is
blocked on SSD; the disk is at its ceiling during those waits. The remaining ~77 ms is GPU kernels plus
host setup/sync, and is now the larger lever. Raise sampled chat tg/s by shrinking it.
Metric targeted: tg/s (sampled, recommended sampling); secondary ms/cycle per bucket.

## Known facts (verify before relying on them; some predate the current stack)
- ideas-25tps/20 (older stack, 100 ms cycle): kernels 38.3, SSD wait 50.0, signal idle 3.5, encode 1.3,
  other host 7.5 ms/cycle. Today non-SSD time is ~77 ms, so this split is stale — re-measure (R1).
- ideas-25tps/19: isolated q8_0 kernel already 182-240 GB/s; per-op profiler GB/s is contention-inflated
  and NOT a headroom signal. ~168 small q8_0 dispatches/cycle; launch/ramp/tail per dispatch is the cost.
  Prefetch-distance-2 tile variant gave 0%.
- ideas-25tps/01: MoE expert kernels ~18 ms/cycle, efficiency never measured.
- ideas-25tps/29: per-cycle stamp closure exists (CYC/SPIN/TAIL markers; rc29 harness outside repo).

## Non-goals / restrictions
- Exact: greedy token-identical vs baseline (>=256 tokens, 2 prompts), with a sabotage check.
- No memory increase (measure phys_footprint_peak properly; the ssd-fill abab.py footprint bug is fixed there).
- No KV quantization changes; no weight/format changes; no speculative-decoding policy changes.
- No reader-count / SSD scheduling work (killed in ssd-fill-gaps).
- One model process at a time; own worktree + build dir.

## Requirements
R1 Fresh per-cycle breakdown on the current stack (BASE_ENV of stack_ab): GPU kernel time by category
   (dense attn/proj, MoE routed, shared expert, router, drafter, copy/staging, other), dispatch count per
   cycle, host encode, signal/wait idle, CPU work between commands. Must sum to cycle wall within 5%.
   Also split host expert-staging/planning time (ExpertStore.cpp ~1866-1886) into before-first-read vs
   after-reads (amended 2026-11-15 from spec/splash-overlap-expert-wait D1: if before-read >= 6.2 ms/cycle,
   moving it under the reads is a candidate (d) in R2).
R2 Rank the buckets; pick the top 1-2 by estimated ms saved. Candidates (in order unless R1 says otherwise):
   (a) fuse small dense dispatches (e.g. q/k/v or gate/up into one dispatch, or batch per-layer small ops)
       to cut dispatch count; (b) remove host round-trips/sync points between command buffers
       (GPU-side waits/events, encoding ahead); (c) MoE kernel efficiency if R1 shows it far below bandwidth.
R3 Implement behind env flags, default off until accepted.
R4 Greedy token-identity per flag (R-exact above).
R5 ABAB >=3 interleaved pairs, 1024 sampled tokens, seed 42, medians + min-max.

## Acceptance
Keep a change if median tg/s >= +5% vs base with non-overlapping ranges, identity passes, footprint not up.
Several smaller wins may be stacked and judged together. Otherwise write a kill with numbers.

## Open questions
None blocking.
