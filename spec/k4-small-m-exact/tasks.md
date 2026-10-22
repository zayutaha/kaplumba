# Tasks

- [x] **T1 — Prototype forced-only small-M K4 native MMA**
  - Files: K4 Metal kernel and `crates/kernels/src/linear.rs`.
  - Intent: preserve native MMA/exact arithmetic while assigning disjoint output fragments to SIMD groups for short queries.
  - Verify/result: forced-only variant 22, gated to K4/MCG, Q≤32 and N%32=0. Pipeline constructed on Metal; no buffer or default route added.
  - Commit: `67a89608`.

- [x] **T2 — Prove exactness, bounds, and actual dispatch**
  - Files: `crates/kernels/tests/tile_mma_variants.rs`, evidence.
  - Intent: validate all eight checkpoint projection shapes, query boundaries, packed offsets, guards, raw/final bits, and production dispatch.
  - Verify/result: raw FP32 and finalized FP16 bits matched at Q=1,7,8,9,14,16,24,25,31,32; Q33 fell back. Fail-first mutation failed with observed variant 1, expected 22. Full tile suite: 19 passed, 12 ignored.
  - Evidence: `evidence/fail-first.log`, `evidence/exactness.log`.
  - Commit: `349e85a7`.

- [x] **T3 — Measure weighted short-query performance**
  - Files: evidence and implementation notes; candidate kernel, pipeline, selector, correctness probe, and timing probe removed after the gate failed.
  - Intent: compare with 32x64/4SG over Q=14,16,24,26,28,29,32 using two independent weighted rotating-buffer A/B/A runs.
  - Verify/result: Q14/Q16 improved 13.9–18.0%; Q24 lost 10.3–12.8%; Q26–32 lost 30.0–44.9%. Q24–32 losses exceeded A/A spread, so the candidate cannot advance for typical rendered chat batches. Cleaned suite: 18 passed, 12 ignored.
  - Evidence: `evidence/results.md`, `evidence/run1.log`, `evidence/run2.log`, `evidence/cleanup-suite.log`.
  - Commit: `e1852e12`.

- [x] **T4 — End-to-end warm-chat qualification if synthetic gate passes**
  - Result: not applicable; T3 failed at Q24–32. No model was loaded, default route changed, or full-model claim made. Current memory state remains unsafe for model testing.
