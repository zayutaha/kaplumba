# Tasks

- [x] **T1 — Add a forced-only one-word K4 decode clone**
  - Files: `crates/kernels/src/linear_prefill_k4.metal`, `crates/kernels/src/linear.rs`.
  - Intent: replace two lane-local packed-word loads with one load plus a wrap-safe SIMD shuffle.
  - Verify: Metal pipeline compiles; K4/MCG and shape/query gates restrict the candidate; production route remains unchanged.
  - Result: added forced-only variant 23, gated to K4/MCG, Q≤32 and N%64=0. Pipeline construction passed through the focused Metal test; no default route or buffer changed. Commit: pending.
- [ ] **T2 — Prove output bits and dispatch**
  - Files: `crates/kernels/tests/tile_mma_variants.rs`, evidence.
  - Intent: compare raw/final outputs on all eight model shapes and query boundaries with packed offsets/guards.
  - Verify: fail-first mutation fails at candidate dispatch identity, clean candidate test passes, full focused tile suite passes.
- [ ] **T3 — Run two weighted A/B/A speed trials**
  - Files: ignored timing probe, evidence and notes; remove candidate source if gate fails.
  - Intent: compare with 32x64/4SG at Q=14,16,24,26,28,29,32.
  - Verify: report per-shape medians/range/MAD, weighted totals and A/A spread; every Q must clear `max(5%, A/A)` in both runs.
- [ ] **T4 — End-to-end test if T3 passes and memory is healthy**
  - Files: evidence and notes; no default-route change.
  - Intent: measure whether the exact kernel advances the parent TTFT goal.
  - Verify: normal admission only, exact output IDs, at least 10 runs per applicable frozen fixture, full TTFT reporting; do not claim completion from synthetic timing.
