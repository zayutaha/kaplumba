# Inkling 2 Mini performance and chat integration

## Goal

Run the user's Inkling 2 Mini checkpoint through the existing local Studio chat flow on the M4 Pro. Reach at least 60 generated tokens per second in every sampled decode run and at least 1,000 prompt tokens per second at 1K, 2K, 8K, and 16K input sizes. Keep model weights and KV values exact, reduce measured physical memory as far as the performance gates allow, and measure CPU-memory and SSD expert offload. Streaming, cancellation, and multi-turn chat must continue to work in the existing web UI.

## Non-goals / restrictions

- No answer-quality loss, weight replacement, weight quantization change, KV quantization, or approximation of sampling probabilities.
- No change to the single-user, single-model design, and no added or external hardware.
- No Python in product or engine code. Existing external runtimes may be measured as reference candidates, but any shipped integration must satisfy this repository rule.
- No materialized quadratic attention scores, context-sized retained scratch graphs, or hidden transient buffer pools. Context attention must have an O(L) working set and use explicitly owned scratch.
- Do not modify `reference/` or the user's existing dirty files. Work in clean, separate worktrees; each worker owns disjoint files and a separate `CARGO_TARGET_DIR`.
- Keep the original Inkling GGUF and DSpark files in `~/Downloads`; do not copy model weights into the repository. Splash's compatible original DFlash2 drafter may be used as a separate exact-value checkpoint; pin its origin, path, size, and SHA-256. Do not convert it with rounding or use quantized KV.
- The project's no-KV-quantization rule remains in force. Context-memory improvements must preserve exact KV values.
- Do not call a target reached from one warm run. Decode acceptance is per sample; prefill uses three repeats per input size. Record medians, spread, prompt length, and physical-footprint peak.

## Requirements

1. Identify and pin the exact user-provided target and DSpark drafter by path, size, and SHA-256 before benchmarking. For Splash, also pin its compatible original DFlash2 draft by path, size, and SHA-256. Never modify or requantize these files; the user-provided target remains the quality baseline.
2. Measure the current end-to-end baseline for sampled prose, code, and an 8K multi-turn follow-up using temperature 0.7, top-p 0.95, top-k 20, Splash reasoning effort `none`, 256 generated tokens, and seeds 1234, 31415, and 27182. Report every run. All runs must be at least 60 tok/s for this requirement to pass.
3. Measure prefill at exact 1K, 2K, 8K, and 16K token prompt lengths after model load, three repeats at each length. Report each rate. Every repeat must be at least 1,000 prompt tokens/s. Also report time to first token separately.
4. Compare exact-weight CPU-memory offload and exact-weight internal-SSD expert streaming. Preserve routing and computation. Report speed and operating-system physical footprint for each viable setting. Retain only settings that meet Requirements 2 and 3 without changing outputs' distribution.
5. Reduce context-related memory at 1K, 2K, 8K, and 16K while preserving all context tokens and exact KV values. Report peak `phys_footprint` from `/usr/bin/time -l`; `ru_maxrss` alone does not satisfy the memory measurement. Prefill scratch must be explicitly owned, bounded independently of context length, and included in measured peak memory.
6. Exercise the existing Studio browser flow with the selected runtime: first-turn streaming, stop/cancellation, and a follow-up that reuses prior context. Repeat with a prompt up to 16K. Verify that text rendered in the browser matches the server's completed response and that stopping cancels generation.
7. Each optimization is a small separately verifiable task with its own tests, implementation notes, task-status update, and commit. Rejected and neutral experiments are recorded with measurements. Continue adding one optimization task at a time until the performance requirements pass or all remaining useful hypotheses have been tested and reported.
8. Final acceptance includes an end-to-end run of the selected model and server through Studio, sampled decode at all three prompt categories and seeds, prefill at all four lengths, exact-quality checks, and physical-footprint measurements. No model process may overlap another model process.

## Acceptance criteria

- Every seeded 256-token sampled decode result for prose, code, and the 8K follow-up is at least 60 tok/s.
- All three prefill repeats at 1K, 2K, 8K, and 16K are at least 1,000 prompt tokens/s, measured after model load. TTFT is reported separately.
- The target bytes match the pinned Downloads file, all draft checkpoint bytes match their pinned original checkpoints, and KV remains exact. Candidate sampling is distribution-exact against the target; tests must exercise rejection and non-full acceptance paths where speculation is used.
- At least one measured exact-weight expert-offload setting is documented. The final setting reports the lowest physical footprint found among settings that meet both speed gates.
- The existing Studio browser flow passes first-turn, cancellation, multi-turn, and 16K-context checks.
- Studio's Splash backend uses reasoning effort `none`, as in the accepted Splash benchmark path; the visible conversation content is streamed and persisted without hidden-reasoning tokens exhausting the output limit.
- Every test and performance claim has been exercised against its failing branch where the repository's coverage rule applies. All tasks and notes are complete and committed.

## Open questions

None. The user confirmed the thresholds, input sizes, exact weights/KV, CPU and SSD offload experiments, memory goal, and existing Studio chat acceptance flow on 2026-11-28.
