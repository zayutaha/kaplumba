# splash-drafter-postmortem — research spec
## Goal
Find out why the two DFlash drafter fine-tunes (T5, T5b; NO-GO, commit 1330130f) failed, and decide whether a third attempt can raise sampled prose acceptance (tau 1.75 → ≥3 tokens/cycle, ~23–26 tg/s) without changing output (exact speculative decoding).
## Sources
- ~/coding/kaplumba/spec/splash-draft-finetune/ (spec, tasks, notes)
- ~/.kaplumba/scratch/draft-ft/ (T*-brief/result/review.md, Q1-training-code.md, T5b-result.md, logs, data, checkpoints)
- ledger ~/.kaplumba/scratch/research/agy/tried-ledger.md (drafter entries)
## Questions (each answered with evidence: file:line or numbers)
Q1 What data was used (source text, size in tokens, sampled vs greedy, chat template/nothink, target hidden states captured right layers)?
Q2 Training setup: what was trained (full/LoRA), loss (KL to target vs CE), steps, lr, block size; did loss go down; overfit sanity results.
Q3 Offline vs online acceptance: offline evaluator numbers vs real engine tau; was there a mismatch (e.g. evaluator bug, train/serve mismatch in positions, tokenizer, sampling)?
Q4 Root cause ranking: data too small/wrong distribution, objective mismatch with sampled acceptance, bug, capacity limit, or ceiling (prose entropy at temp 0.7).
Q5 Ceiling estimate: theoretical max tau for prose at the recommended sampling given target entropy (use existing dumps if any).
## Restrictions
Research only. No model loads unless one ≤5 min run is essential (use shared lock). No training.
## Deliverable
evidence/postmortem.md: plain-language verdict first (fixable mistake vs dead end), then Q1–Q5, then if fixable: a concrete 3rd-attempt recipe (data size/source, objective, compute estimate on this Mac vs rented GPU, kill gate).
