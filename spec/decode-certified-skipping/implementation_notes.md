# Handover

## 2026-10-15 — D1: specification only

- User approved researching mathematically certified weight skipping at 16k with identical outputs after rejecting speculation, drafters, and token reuse. User requested spec only and concise communication. No engine/kernel code changed, model loaded, or tests run.
- Research hypothesis, not a demonstrated speedup. No evidence currently establishes useful omission rates or 22 tok/s feasibility. Prior full-read rooflines do not rule out provably omitted reads; they still constrain fallback execution.
- Sources inspected: `spec/decode-20tok-crux/crux.md` §1–3 (historical traffic/bandwidth), `spec/decode-20tok-crux3/HANDOVER.md` §3–5 (closed routes and misleading microbenchmarks), `spec/decode-ceiling/findings/ROUND1-2-SUMMARY.md` (near-incompressible trellis).
- Current code anchors: `crates/kernels/src/elements.metal:56` implements tanh GELU with clamped argument; `crates/kernels/src/elements.metal:383` stores gated output as half. `crates/engine/src/model.rs:2410` onward selects fused gate/up transforms; `crates/engine/src/model.rs:2708` starts input-transform encoding. `crates/kernels/src/exl3.metal:13` documents overlapping trellis reconstruction. These invalidate assumptions that individual packed fields are independent weights or that pre-transform zeros imply skipped downstream blocks.
- No reference implementation was adopted. Novelty is relative to inspected repository work, not a claim of publication priority.
- Exactness means the baseline floating-point program, not correctly rounding an ideal real dot product. A mathematical norm bound alone cannot establish baseline bit equality. Metal math approximation/flush behavior and fused transforms require explicit treatment or fallback.
- 5 ms overhead and 245 GB/s are planning inputs, not a prediction. Budget: 9.911 GB allowed; 4.328 GB net saved at 16k. This is stricter than skipping all down-projection weights.
- Future model commands must use `scripts/gpuq status` and `scripts/gpuq try -- <command>`. Measure `/usr/bin/time -l` physical footprint, not `ru_maxrss`; use a separate `CARGO_TARGET_DIR` in any worktree. Freeze concrete commands and flags in T1 evidence before experiments.
- Existing unrelated changes in `spec/prefill-12k-20k-exact-research/` and untracked `spec/decode-repetition-regression/` were present at start; exclude them from commits.
- D1 committed as `ce21c56`. Documentation check: `git diff --cached --check` passed. Independent `awk` arithmetic returned 9.91136 GB allowed, 4.32764 GB saved, 30.3928% total traffic reduction. No runtime coverage is asserted.
