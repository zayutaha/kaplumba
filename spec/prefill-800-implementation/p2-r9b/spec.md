# P2 R9b: merge expert tiles across existing prefill chunks

## Goal

Determine whether one prefill command can group routed expert work across its existing chunks to reduce padded expert rows, while retaining every current chunk boundary, state/cache result, exact output, and peak physical footprint. First prove the proposed grouping on GPU with per-route intermediate equality; integrate only if the exact kernel comparison and memory design pass their gates. The old ~0.47 s estimate is a simulation for R9b's all-chunk tiling, not a measured saving.

## Confirmed scope and restrictions

User authorized the reviewed 800 tok/s plan on the same M4 Pro, unchanged answers and follow-ups, no higher peak footprint, no external hardware. P0's frozen prompt produced 4,713 input tokens with cached_tokens=0; use the exact fixed prompt/model and recorded chunk vector, not the earlier approximate 4,788-token count. Source is Splash Qwen/MoE at the reviewed P0/T11 baseline, not Rust/Gemma.

- Keep prompt chunks and per-chunk GDN/KV/cache commits unchanged. Do not repeat T10's whole-command single-chunk change; it failed identity.
- No cross-layer look-ahead, approximation, skipped experts, weight/KV format change, full unquantized weight copy, or larger row budget.
- Do not raise peak footprint. Group-level buffers must alias/reuse proven dead ranges or replace existing per-chunk scratch.
- Direct engine commands only. No `gpuq`, `gpujob.py`, `modellock.py`, FIFO queue, or parent-owned lock. Preserve T0 engine lock (canonical `~/.kaplumba/gpu.lock`, nonblocking exit 75) and live 18 GiB guard. Force-load may not disable the guard.
- Do not load a model until a GPU-only exact per-route comparison passes and the coordinator grants the single model/GPU lease.

## Requirements

1. Recompute chunk lengths, expert route counts, live/padded rows and tile counts from committed P0 baseline evidence, after T11. Recalculate T9's −0.47 s estimate with these routes; label all simulations and do not double-count T11.
2. Document route ordering and scratch live ranges for current per-chunk execution and candidate group-level execution. Calculate page-rounded group scratch and prove it fits current peak before product edits.
3. Reuse the existing T10b A/B per-route probe where possible. Precompile only required Metal pipelines to avoid the known 120 s first-submit timeout. Candidate input must span the exact P0 chunk vector, while preserving each token's chunk-local input/output, cache updates and combine ordering.
4. Compare per-route down outputs (and any changed gather intermediates) bitwise in one process against current chunked execution. Sabotage the actual source-chunk selector/gather and require a diagnostic mismatch. A compiler timeout or missing output is unresolved, never an exactness pass/fail.
5. Only after requirements 1–4 pass, implement the smallest grouped tile/gather change in MoE-owned files. Keep P1 CPU files untouched. Re-run the per-route proof and then measure the isolated GPU kernel with at least five interleaved paired runs; require ≥3% median improvement and at least 4/5 faster.
6. Only after the kernel gate passes, request a model lease. Run identity, sabotage, paired ABAB, follow-up, paste8k, and high-resolution `phys_footprint`. Accept only if the model gate in the coordinator PLAN.md passes and memory is not higher.

## Acceptance criteria

- Actual route/padding ledger and page-rounded scratch/lifetime table are recorded.
- GPU per-route bitwise comparison passes; sabotage of the exercised gather is detected.
- Any product change is limited to MoE files, preserves chunk semantics, has a separate commit, passes the paired kernel gate, and has no higher footprint.
- Model work is done only after the kernel gate and explicit coordinator lease. If no measurable padding/speed gain or no safe memory alias exists, stop and record a no-go; do not claim 800 progress from the old estimate.

## Open questions

No user-intent questions remain. Actual route distribution, exact chunk vector in the P0 run, reusable scratch ranges, and achievable time savings are evidence to collect in this task.
