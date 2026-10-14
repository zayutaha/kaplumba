# Tasks

- [x] R0 — Read current dispatch/layout/cache flow and reference histories; record source pin and actual eligibility. Verified against source and checkpoint metadata. Commit `1efcda0`.
- [x] R1 — Profile fresh 12,021-token production chat on isolated unchanged build. TTFT 155,107 ms, 77.500 tok/s, attention 40,435.108 ms, seven linear phases 112,541.803 ms. No per-process swaps/global swap growth. One profiled sample, not acceptance/A-B evidence. Commit recorded in next ledger update.
- [ ] R2 — Qualify candidate with temporary shipping-source probes and deliberate corruptions. Files: probe source preserved as Markdown; no project code. Verification: exact raw FP32 state/FP16 comparison, mask/block/tail/pass cases, observed mutation failure.
- [ ] R3 — Interleave candidate/control kernel timings and A/A controls. Files: evidence/notes. Verification: medians, spread, actual shapes, limits of attribution.
- [ ] R4 — Finalize implementation specification and commit documentation only. Files: this folder. Verification: requirements mapped, measurements distinguished from predictions, future tasks pending.

## Implementation — subsequently authorized by user

- [ ] I1 — Add production-path test/dispatch observability and candidate corruption gate. Files: relevant kernel/engine tests. Verify intentional failure before trusting coverage.
- [ ] I2 — Implement one qualified kernel change behind an explicit fallback. Files: `attention.metal` or separately qualified linear kernel family. Verify isolated exactness and selected-kernel identity.
- [ ] I3 — Verify real-weight raw outputs and greedy/fixed-seed tokens across mask, chunk, pass, and cache boundaries. Files: relevant tests and notes. Require bit equality.
- [ ] I4 — Measure fresh 12k/16k/20k end-to-end prefill with interleaved A/B and A/A controls. Record TTFT, pp/s, GPU attribution and actual memory/paging. Keep only a reproducible benefit.
- [ ] I5 — Check short prompts, decode, scratch lifetime and fallback families; update task status/notes and commit each passing step.
