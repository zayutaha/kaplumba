# Tasks — splash-memory-trim-r9
Implementer: agy (Gemini). Haiku verifies each step. One heavy job at a time. Update this file after every task.

- [ ] T0 Worktree wt-memtrim9 (agent/memtrim9 from 6c90fc3), build, baseline run ×1 (memory_actual, greedy hash, sampled tok/s).
- [ ] T1 SPLASH_MEMORY_BREAKDOWN per-section resident bytes; sum within 1% of memory_actual. Test: unit test of the summing; sabotage (drop one section) must fail.
- [ ] T2 OFFLINE gate: draft acceptance with codebooks fake-quantized af8g64 and af4g64 vs bf16 on the eval split. GATE: ≥ −1% tok/cycle.
- [ ] T3 Engine SPLASH_DRAFT_CODEBOOK_FORMAT (only if T2 passes). Tests: round-trip RMSE, selector kernel vs CPU reference, sabotage. Greedy hash identical; sampled A/B 3+3; memory delta.
- [ ] T4 Confirm token_embd streaming in the binary via T1 output; record bytes.
- [ ] T5 Chunked state write staging. Tests: save/restore round trip byte-identical, multi-turn TTFT, memory delta.
- [ ] T6 From T1: fix widened/duplicated tensors saving ≥ 20 MB each, exactly.
- [ ] T7 Prefill peak vs chunk size (report only).
- [ ] T8 Final interleaved A/B vs baseline: memory, greedy hash, sampled tok/s; update notes.
