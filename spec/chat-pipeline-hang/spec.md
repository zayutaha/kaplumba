# Repeated-turn chat pipeline hang

Status: implementation in progress. Baseline: `260c589`. T1–T3 have model-free evidence; model-backed exactness and performance gates remain open.

## Goal

Make ordinary pipelined chat continue reliably across repeated turns on Gxma-repacked/M4 Pro, including the two reported conversations that stop progressing on the sixth request. Preserve full-vocabulary numerical behavior, greedy and same-seed sampled token IDs, streaming, and decode throughput. Identify the blocking operation before calling the incident fixed.

## Non-goals / restrictions

- Keep this fix confined to Metal object lifetime; do not change the model, quantization, sampling, or decode math.
- Keep prefill optimizations, checkpoint files, tokenizer, quantization, KV format, sampling parameters, and `spec/decode-five-paths/` unchanged.
- No vocabulary restriction, arithmetic/reduction changes, output-budget reduction, hidden session reset, context truncation, or permanent disabling of pipelining.
- Never execute abandoned lookahead work merely to release command buffers: it may read an unstaged sparse embedding row and mutate KV/RNG state.
- Do not increase queue capacity or dispatch batch size as the fix for an accumulating lifetime defect.
- Leave memory management to the user as requested. Future model runs must still use the engine's single-model lock via `scripts/gpuq try --`; exit 75 means busy. Do not terminate the user's process.

## Requirements

1. **R1 — Locate the stall.** Record whether a reproduction blocks allocating a command buffer, encoding, staging an embedding row, committing, or waiting for completion. The first visible token is produced from prefill and does not establish that a decode step completed. Treat the sixth turn as an observed symptom, not a hard-coded boundary.
2. **R2 — Bound command-object lifetime.** Audit autoreleased Metal command buffers/encoders, owned Rust retains, deferred buffers, and abandoned EOS lookahead. Repeated abandon/drop must return queue allocation capacity without submitting abandoned work. Prove safety when retained submitted handles outlive a pool scope.
3. **R3 — Preserve pipeline ordering.** Encode the next step while the preceding step executes; wait before reading its token; handle EOS before staging/submitting the lookahead; stage the correct sparse row before submitting any dependent buffer. Preserve slot ownership, KV cursors, and RNG state.
4. **R4 — Surface execution errors.** Audit status checks for every buffer retired by the affected decode path, including rolled buffers. If a real error is found, propagate it before reading a staged token. An error-reporting improvement alone does not satisfy R1/R2 or fix a wait that never returns.
5. **R5 — Preserve state on all exits.** EOS, token-budget stops, reset, output failure, staging failure, partial encoding failure, and GPU failure must release or safely retire resources. Retract only unexecuted cache work. After execution failure with uncertain cache contents, require a clean reset/reload rather than continuing from corrupted state.
6. **R6 — Exactness.** For identical inputs, compare the corrected pipeline with the pinned full-vocabulary reference and non-pipelined control: raw FP32/FP16 values at affected boundaries, committed KV values/positions, generated IDs, and RNG state/consumption must match. Account explicitly for host/device sampler state transfer across turns.
7. **R7 — Regression sensitivity.** A bounded child-process test must detect the actual old lifetime failure. Deliberately remove the eventual reclamation fix and observe a diagnosable timeout/failure; restore it and rerun. A source-string assertion or mocked capacity counter is insufficient.
8. **R8 — Performance.** Measure normal decode with diagnostics disabled. Compare at least five interleaved A/B and five A/A pairs after warmup with identical settings; report throughput, TTFT, CPU encode time, allocation time, and spread. No regression beyond A/A variation; otherwise revise pool granularity or retain the reference while investigating.

## Acceptance criteria

- A deterministic real-Metal model-free reproduction explains queue exhaustion at command-buffer allocation. The original model incident remains unconfirmed until its exact session is reproduced; distinguish these outcomes.
- A real Metal queue test completes at least 256 repeated abandon cycles under an external test-process timeout; the sabotaged implementation fails. Include a small explicitly bounded queue where the API supports it, plus the production queue configuration. Freeze timeout values before comparison and report hardware/device skips as skips.
- Both incident scripts complete for at least 32 turns per session by repeating their six-turn prompt sequences, with pipelined and non-pipelined greedy and fixed-seed sampled controls. Use seeds 1, 42, and 1234 for sampled checks; normal settings are temperature 1, top-k 64, top-p 0.95, max-new-tokens 128. Add a 64-token greedy configuration and a longer-reply fixture so success does not depend on early EOS.
- Cover first-token EOS, later EOS in both slot parities, maximum-token stops, reset after several turns, cache-growth boundaries, and injected failure cleanup. Assert actual token IDs and cache cursors, not just rendered text or turn counters.
- Exactness and R8 performance gates pass. Report all measurements; the user's roughly 14.5 tok/s observation is context, not a portable test threshold.
- Product changes are committed separately by task. Model-backed token/state exactness and timing remain required before declaring the full spec complete.

## Open questions

No unresolved product decisions. The model-free probe established the blocking operation and reproduced abandoned-buffer queue exhaustion. Remaining technical questions are whether this was the cause of the user's original chat stall, whether another independent GPU execution fault exists, and whether the ownership-scope change preserves model-backed raw values and throughput. The original runs have no fixed seed, per-token trace, or blocked-process stack, so their precise token streams cannot be reconstructed from prose alone.
