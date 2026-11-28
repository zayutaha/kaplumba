# Plan

## Architecture and data flow

Use the already running Studio/Splash configuration as the source of truth. A worker audits or changes only an isolated Splash worktree and uses the source-matched direct profile without loading a second model. The coordinator owns all live model measurements and any deployment decision.

```text
profile: M32 gate/up + down = 55.6% of 8K prefill GPU time
       -> isolated schedule-only candidate
       -> sabotaged exactness test + direct attribution profile
       -> coordinator-only interleaved Studio A/B + footprint check
       -> retain or discard
```

## File/module touchpoints

- `runtime/metal/kernels/common/moe_gguf_expert_tile.h`: shared projection implementation; candidate changes only if reduction order remains identical.
- `runtime/metal/kernels/shared/moe_gguf.metal`: shape/format instantiations and dispatch configuration.
- Existing Splash kernel reference tests: add focused coverage for exactly the touched path.
- `spec/inkling-sampled-profile/evidence/direct-harness-profile-2026-11-29.md`: profile baseline and source/build identity.
- `spec/inkling-performance-100tps/evidence/`: coordinator-owned Studio A/B and footprint evidence.

## Interfaces and formats

No public API, model format, cache format, or serving setting changes. Inputs and outputs retain existing tensor types, dimensions, and precision. Any candidate dispatch configuration must be fixed at build time or use existing parameters; it may not allocate context-scaled scratch.

## Sequencing

1. T1: audit exact source/build and propose one schedule-only candidate; if exact reduction-order preservation is not clear, stop with a no-go report.
2. T2: implement that single candidate in an isolated Splash worktree; add sabotage-backed exactness tests and run relevant non-model tests.
3. T3: profile the candidate with the source-matched harness; reject it if improvement is within noise or footprint rises.
4. T4: coordinator performs one-process interleaved Studio A/B and UI smoke checks; deploy only if all gates pass.

## Risks and fallbacks

- Different threadgroup schedules may change reduction order even when source expressions are unchanged. Require exact reference checks; revert if output differs.
- The measured 56% attribution leaves a theoretical ceiling below 2.3x before other work, and profiling time is not end-to-end throughput. A single candidate may not approach the 1,000 tok/s target.
- Metal toolchain or direct harness may not match current production. Build identity and profile distortion must be recorded; no model run from worker.
- If no occupancy change preserves math or improves past noise, keep baseline and pick a different profiled bottleneck in a new focused spec.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| 1 source and shape audit | T1 |
| 2 exact math | T1, T2 |
| 3 sabotage-backed tests | T2 |
| 4 direct profile and scratch/memory | T3 |
| 5 Studio A/B | T4 |
| 6 reject regressions | T2–T4 |
| 7 do not alter service early | T4 |
