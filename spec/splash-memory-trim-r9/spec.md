# splash-memory-trim-r9 — cut Splash decode memory with exact output

## Goal
Lower Splash's resident memory at decode, and at prefill peak, with output unchanged. Every saving is first measured
with an exact per-image breakdown rather than estimated from the GGUF. Freed memory is banked as a reduction
(standing rule `memory-must-decrease`); spending it on expert cache needs a separate user decision.

## Baseline (2026-11-08, ~/.kaplumba/bin/splash-engine, status-before.json in ~/.kaplumba/scratch/bogus0/memshot-20261108)
- memory_actual current 14.88e9 B, peak 16.99e9 B.
- Plan: target_weights 13.556e9 (expert arena 9.375e9 + non-expert ~4.18e9), draft 0.523e9, lane_state 0.276e9,
  shared_decode 0.293e9, state_staging 0.119e9, KV 0.109e9, PLE row cache 0.025e9. Peak adds shared_prefill 1.988e9.

## Non-goals / restrictions
- Target-model output must stay identical: same greedy hash and the same exact sampled distribution. No lossy
  re-quantization of any TARGET tensor.
- No KV/state quantization. No Python in engine code (offline analysis scripts in scratch are fine).
- Single user. No new hot-path sync. tok/s sampled must not regress beyond noise (interleaved A/B, medians).
- One heavy job (build or model run) on the machine at a time. Only one model process.

## Requirements
- R1 A per-image/per-section resident byte breakdown (name, source type, resident type, bytes), printed at load
  behind an env flag or in status JSON. Its sum matches memory_actual within 1%.
- R2 Draft selector codebooks (predecessor/successor, [248320,256] BF16, 254 MB, DraftCheckpoint.cpp:90-91) are
  stored quantized (af8g64, then af4g64 if gated). Target output stays exact, because the draft only proposes.
  Offline acceptance must stay ≥ −1% vs baseline.
- R3 Confirm token_embd streaming (SPLASH_STREAM_TOKEN_EMBD, default-on since edb0407) is active in the binary
  under test. If not, port it. Report its resident bytes.
- R4 Shrink state write staging (113 MiB) by chunking SSD state writes. Exact; state save/restore round-trip tests.
- R5 Using R1, list every remaining resident tensor that is widened (BF16→F32) or duplicated. Fix each one that is
  exact and saves ≥ 20 MB.
- R6 Measure the prefill peak (shared_prefill 1.988e9) against the prefill chunk size: peak and pp/s at 2–3 chunk
  sizes. Report only; the user decides any trade.

## Acceptance
- Decode memory_actual lower than baseline, with each saving attributed by R1; prefill peak not higher.
- Greedy hash identical to the baseline binary on the standard 1024-token prose prompt; sampled seeded hash identical
  where the draft is unchanged. For R2, a greedy hash identical (verification exact) and sampled tok/s ≥ −2% (3+3
  interleaved).
- Each test is shown to fail on sabotage (AGENTS.md §3.4).

## Open questions
- Bank vs spend freed memory: default bank, pending the user.
- R6 trade (lower peak vs slower prompt reading): user decides after the numbers.
