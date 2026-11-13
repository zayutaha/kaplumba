# tasks — 17 cache-policy-simulator

- [x] T1 routing log: reused existing `~/.kaplumba/scratch/deep-oracle/trace-b0/routes.jsonl` (no model run, no engine flag). Done in this commit.
- [x] T2 simulator (`tools/sim17.rb`): LRU, LFU, layer-aware, hot-pin 23/46, Belady at 93 slots/layer, both scopes. Sabotage check passed (Belady inverted -> 0.03% hit).
- [x] T3 report: `evidence/results-93.tsv`, `evidence/sensitivity-and-sabotage.txt`. Verdicts in the final report and implementation_notes.md. Belady ceiling 87.6% (layer) / 89.0% (global) vs LRU 75.0% / 76.2%. Kill 07 (layer-aware = LRU, -0.4 global). Kill 14 for hit-rate (hot pins lose 7.5 pts; prefetch not measurable here). Kill 16 (+3 slots/layer gives +0.9 pt only).
- [x] T4 commit (see git log for `spec/ideas-25tps/17-cache-policy-simulator`).
