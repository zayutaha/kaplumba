# Tasks

- [x] **T1 — Prototype forced-only small-M K4 native MMA**
  - Files: `crates/kernels/src/linear_prefill_k4.metal`, `crates/kernels/src/linear.rs`, tests.
  - Intent: preserve native MMA and exact arithmetic while assigning disjoint output fragments to SIMD groups for short query batches.
  - Verify: pipeline compiles; selector is off by default, shape/Q-gated, and falls back outside the tested domain. Record resource usage and do not add a model-sized buffer.
  - Result: added forced-only variant 22, K4/MCG-gated and limited to Q≤32
    with N divisible by 32. Pipeline construction and the existing K4 decode
    exactness test passed (1/1); no buffer was added. Commit: pending.
- [x] **T2 — Prove exactness, bounds, and actual dispatch**
  - Files: `crates/kernels/tests/tile_mma_variants.rs`, candidate kernel if corrections are needed.
  - Intent: validate all eight checkpoint projection shapes, query tile boundaries, packed offsets, guards, output bounds, raw/final bits, and production dispatch.
  - Verify: run fail-first mutation and clean test suite through `scripts/gpuq try --`; record the diagnosable failure and restored pass.
  - Result: raw FP32 and finalized FP16 bits matched across all eight checkpoint
    shapes at Q=1,7,8,9,14,16,24,25,31,32 with packed offset 32 and canary
    guards; Q33 fell back. Fail-first selector mutation failed with observed
    variant 1, expected 22. Full tile suite: 19 passed, 12 ignored. Evidence:
    `evidence/fail-first.log`, `evidence/exactness.log`.
  - Commit: pending.
- [ ] **T3 — Measure weighted short-query performance**
  - Files: `crates/kernels/tests/tile_mma_variants.rs`, evidence, task notes.
  - Intent: compare with 32x64/4SG over Q=14,16,24,26,28,29,32 using two independent weighted rotating-buffer A/B/A runs.
  - Verify: report medians/range/MAD, actual rows, weighted totals and A/A spread; remove candidate unless both runs pass the gate at every Q.
- [ ] **T4 — End-to-end warm-chat qualification if synthetic gate passes**
  - Files: evidence and implementation notes; production routing only after separate approval/spec qualification.
  - Intent: test whether this candidate advances the absolute <300 ms first-visible target.
  - Verify: only run under healthy `gpuq status` and normal admission; exact outputs, frozen rendered fixtures, 10 runs per parent-spec bucket, median <300 ms and max <350 ms. Do not change default routing in this task.
