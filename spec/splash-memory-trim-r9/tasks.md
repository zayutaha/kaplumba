# Tasks — splash-memory-trim-r9
Implementer: agy (Gemini). Haiku verifies each step. One heavy job at a time. Update this file after every task.

- [x] T0 (baselines in implementation_notes.md; greedy c49a9d692434 14.8 tok/s, allocated 14465010072, peak 14986723328) Worktree wt-memtrim9 (agent/memtrim9 from 6c90fc3), build, baseline run ×1 (memory_actual, greedy hash, sampled tok/s).
- [x] T1 (engine aa89a9a; flag-on and flag-off hash c49a9d692434, sum == allocated_bytes exactly in status, 0.82% under at load log) SPLASH_MEMORY_BREAKDOWN per-section resident bytes; sum within 1% of memory_actual. Test: unit test of the summing; sabotage (drop one section) must fail.
- [x] T2 OFFLINE gate PASSED (2026-11-08): af4g64 codebooks −0.047% (seed 0) and −0.054% (seed 1) tok/cycle vs bf16; af8 +0.010/−0.024%; af6 −0.033/−0.074%. Sabotage: shuffle −11.8/−12.0%, zeros −1.6/−1.9%. n=4815 eval samples (stream ended before 6,284; see notes). Script ~/.kaplumba/scratch/memtrim9/t2_gate.py, log t2_full.log.
- [ ] T3 Engine SPLASH_DRAFT_CODEBOOK_FORMAT (only if T2 passes). Tests: round-trip RMSE, selector kernel vs CPU reference, sabotage. Greedy hash identical; sampled A/B 3+3; memory delta.
- [ ] T4 Confirm token_embd streaming in the binary via T1 output; record bytes.
- [ ] T5 Chunked state write staging. Tests: save/restore round trip byte-identical, multi-turn TTFT, memory delta.
- [ ] T6 From T1: fix widened/duplicated tensors saving ≥ 20 MB each, exactly.
- [ ] T7 Prefill peak vs chunk size (report only).
- [ ] T8 Final interleaved A/B vs baseline: memory, greedy hash, sampled tok/s; update notes.
