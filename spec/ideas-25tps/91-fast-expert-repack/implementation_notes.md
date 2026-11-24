# implementation notes

- 2026-11-24 agy (cxjob OK): T1–T6 done (worker-notes.md; patch t3-fast-kernel.patch + new test file saved here).
  Design A (closed-form IQ3_S sign permutation, uint4 store, no threadgroup memory); B (threadgroup staging) 4x slower;
  C (block-major) 0.92x at 6 jobs. Bitwise test 64/64 configs; sabotage caught ("MISMATCH ... old=0x5C fast=0x0E").
- MEASURED microbench (IQ3_S real shapes, 25 reps, median): old 0.0182 / 0.1267 / 0.2844 ms for 1 / 6 / 12 experts;
  fast 0.0141 / 0.1114 / 0.2596 ⇒ 1.10–1.29x. **The op-trace 520 µs/block was ~4x inflated (SPLASH_OP_TRACE
  serializes); real repack ≈ 0.13 ms/block ≈ 6 ms/cycle ≈ 3%.** Fast kernel saves ≈ 0.8 ms/cycle ⇒ NOT WORTH
  DEPLOYING. Spec 91 CLOSED (no gain); patch kept for reference. Lesson: do not rank kernels by SPLASH_OP_TRACE
  absolutes.
