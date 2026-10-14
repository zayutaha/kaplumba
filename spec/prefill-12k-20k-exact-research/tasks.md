# Tasks

- [x] R0 — Read current dispatch/layout/cache flow and reference histories; record source pin and actual eligibility. Verified against source and checkpoint metadata. Commit `1efcda0`.
- [x] R1 — Profile fresh 12,021-token production chat on isolated unchanged build. TTFT 155,107 ms, 77.500 tok/s, attention 40,435.108 ms, seven linear phases 112,541.803 ms. No per-process swaps/global swap growth. One profiled sample, not acceptance/A-B evidence. Commit `5229a4e`.
- [x] R2 — Qualify colmajor REGPIPE with temporary shipping-source probe and deliberate next-tile corruption. Preserve source/evidence. Whole-tile attention pruning subsequently REJECTED by signed-zero edge test. Commit `bccd196` plus subsequent edge evidence.
- [x] R3 — Interleave three production-shaped GEMMs across 16 ABBA pairs and attention across 10 ABBA pairs, with A/A controls. Preserve medians/spread and isolated limits. Commit `bccd196`.
- [ ] R4 — Finalize implementation specification and commit documentation only. Files: this folder. Verification: requirements mapped, measurements distinguished from predictions, future tasks pending.

## Implementation — subsequently authorized by user

- [x] I1 — Extended production-dispatch tests to colmajor REGPIPE: exact raw FP32, finalized FP16 bits, selected variant, canaries, research-family/rate fallbacks. Deliberate old-routing failure and production-shader prefetch corruption both observed. Commit `11d47fa`.
- [x] I2 — Admit colmajor REGPIPE only at integer-3/MCG; preserve other research fallbacks and explicit baseline override. Kernel variant suite 5 passed/1 subprocess probe ignored; engine GEMM variant suite 3 passed; engine linear suite 9 passed. Commit `11d47fa`.
- [x] P1 — Move full-flash BQ2 crossover to 8192. Production routing/FP16 test and exact raw FP32 pass-state comparisons pass; old-policy and actual BQ2 shader mutations fail. Affected attention suites pass (4+17+4+4 tests). Commit `5d11c66`. Real-model R/B subsequently verifies ~0.63% isolated 12k benefit.
- [x] P2 — Repair legacy native-rate example and add mutation-sensitive source audit. Actual 24/32 calls, unique per-chain/per-SG stores, typed half input, output canaries, finite/computed output check, correct metadata units; remove unsupported ceiling forecasts. Source audit and actual GPU missing-chain sabotage fail diagnostically; restoration passes. Commit recorded next ledger update.
- [ ] I3 — Verify real-weight raw outputs and greedy/fixed-seed tokens across mask, chunk, pass, and cache boundaries. Files: relevant tests and notes. Require bit equality.
- [ ] I4 — Measure fresh 12k/16k/20k end-to-end prefill with interleaved A/B and A/A controls. Record TTFT, pp/s, GPU attribution and actual memory/paging. Keep only a reproducible benefit.
- [ ] I5 — Check short prompts, decode, scratch lifetime and fallback families; update task status/notes and commit each passing step.
