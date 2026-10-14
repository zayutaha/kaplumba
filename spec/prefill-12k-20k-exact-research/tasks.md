# Tasks

- [x] R0 — Read current dispatch/layout/cache flow and reference histories; record source pin and actual eligibility. Verified against source and checkpoint metadata. Commit `1efcda0`.
- [x] R1 — Profile fresh 12,021-token production chat on isolated unchanged build. TTFT 155,107 ms, 77.500 tok/s, attention 40,435.108 ms, seven linear phases 112,541.803 ms. No per-process swaps/global swap growth. One profiled sample, not acceptance/A-B evidence. Commit `5229a4e`.
- [x] R2 — Qualify colmajor REGPIPE with temporary shipping-source probe and deliberate next-tile corruption. Preserve source/evidence. Attention remains conditional on further edge checks, not blanket-qualified. Commit recorded in next ledger update.
- [x] R3 — Interleave three production-shaped GEMMs across 16 ABBA pairs and attention across 10 ABBA pairs, with A/A controls. Preserve medians/spread and isolated limits. Commit recorded in next ledger update.
- [ ] R4 — Finalize implementation specification and commit documentation only. Files: this folder. Verification: requirements mapped, measurements distinguished from predictions, future tasks pending.

## Implementation — subsequently authorized by user

- [ ] I1 — Extend existing production-dispatch tests to colmajor REGPIPE; assert exact raw FP32, finalized FP16 bits, selected variant, canaries and other-family/rate fallback. Files: `crates/kernels/tests/tile_mma_variants.rs`. Verify intentional routing and shader failures.
- [ ] I2 — Admit colmajor REGPIPE only at integer-3/MCG; preserve other research fallbacks and explicit baseline override. Files: `crates/kernels/src/linear.rs`. Verify I1 and existing linear suites; commit the cohesive selection/test step.
- [ ] I3 — Verify real-weight raw outputs and greedy/fixed-seed tokens across mask, chunk, pass, and cache boundaries. Files: relevant tests and notes. Require bit equality.
- [ ] I4 — Measure fresh 12k/16k/20k end-to-end prefill with interleaved A/B and A/A controls. Record TTFT, pp/s, GPU attribution and actual memory/paging. Keep only a reproducible benefit.
- [ ] I5 — Check short prompts, decode, scratch lifetime and fallback families; update task status/notes and commit each passing step.
