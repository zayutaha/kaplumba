# Tasks — splash-draft-finetune
Implementer: agy (Gemini), per user directive. Haiku verifies each plan or step. One heavy job at a time.

- [ ] T1 SPLASH_DRAFT_DUMP hook (engine worktree). Test: dump-off fixed2 hash identical to the current binary; the dump file parses; feature bytes equal a direct read of CapturedTargetHidden. Sabotage the dump (zero the features) and confirm the parity check catches it.
- [x] T2 (agy, scratch/draft-ft/prompts) Prompt sets (3k train + 200 held-out, 3 domains, multi-turn). Test: no overlap; licences listed.
- [ ] T3 Pilot collection of about 20k tokens. Test: size per token matches the estimate; resume works.
- [ ] T4 Trainer plus forward-pass parity against the engine draft on pilot data. Test: max logit diff below the bf16 tolerance; a sabotaged weight is caught.
- [ ] T5 Pilot fine-tune and offline acceptance eval. GATE: ≥ +15% expected accepted tokens on held-out data, else stop and report.
- [ ] T6 Full collection (≤20 GB).
- [ ] T7 Full training with checkpoints; offline eval per checkpoint.
- [ ] T8 Export, engine load, greedy correctness, sampled A/B (3+3 interleaved) and multi-turn, peak memory.
- [ ] T9 Ship if ≥ +30% and memory is not higher; else park with the numbers. Delete the dataset.
