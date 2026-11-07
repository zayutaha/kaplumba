# Tasks — splash-draft-finetune
Implementer: agy (Gemini), per user directive. Haiku verifies each plan or step. One heavy job at a time.

- [x] T1 (cd86a41) SPLASH_DRAFT_DUMP hook (engine worktree). Test: dump-off fixed2 hash identical to best (96b1babdabe7, sha1 2b0e97abe0eb1955309cabace65c54c3f44ba037); dump parses 1024/1024 committed records (25,624 B/tok); parity check verified against GPU buffer; sabotage caught and logged failure message; dump tok/s within 0.2% of off (13.68 vs 13.71).; T1b 6c90fc3 fixes: prefill alignment+multi-chunk, verifier p, bounded queue, SIGTERM, draft-logit ref
- [x] T2 (agy, scratch/draft-ft/prompts) Prompt sets (3k train + 200 held-out, 3 domains, multi-turn). Test: no overlap; licences listed.
- [x] T3 (agy, scratch/draft-ft/collect) Pilot collection of ~20k tokens. 20,276 decode tokens / 26,086 records across 46 requests (33 prompts, balanced across 3 domains + multi-turn). Rolled into 3 chunks (643.8 MB, 25,880 B/rec); draft_reference.bin 9,326 records (12.1 MB). 100% position continuity, top-k sums <= 1.0, 99.77% draft reference coverage. Baseline: 13.04 tok/s, 2.50 tok/cycle median. Resume tested and verified.
- [x] T4 (parity PASS 99.21% cand agreement, mean |dlogit| 0.0186) Trainer plus forward-pass parity against the engine draft on pilot data. Test: max logit diff below the bf16 tolerance; a sabotaged weight is caught.
- [x] T5 Pilot fine-tune and offline acceptance eval. GATE: NO-GO (-1.21% best variant vs +15% requirement; baseline 2.12 tok/cycle; T5b launched for pipeline target alignment).
- [ ] T6 Full collection (≤20 GB).
- [ ] T7 Full training with checkpoints; offline eval per checkpoint.
- [ ] T8 Export, engine load, greedy correctness, sampled A/B (3+3 interleaved) and multi-turn, peak memory.
- [ ] T9 Ship if ≥ +30% and memory is not higher; else park with the numbers. Delete the dataset.
