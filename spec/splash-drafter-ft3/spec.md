# splash-drafter-ft3 — drafter fine-tune attempt #3 (phase 2)
## Goal
Fine-tune the DFlash drafter on the 200k-token dump so sampled prose acceptance (tau) rises ≥15% on held-out prompts, with output unchanged (exact speculative decoding). Expect failure is likely; the run must leave a clean, reusable starting point for attempt #4 (more prompts).
## Inputs
- Data: ~/.kaplumba/scratch/draft-ft/data200k/dump (200,398 decode tokens, 210 prompts); held-out prompts_heldout10.jsonl (60, never trained on). Evidence: spec/splash-drafter-data-200k/evidence/collect.md.
- Recipe + pitfalls: spec/splash-drafter-postmortem/evidence/postmortem.md (KL with T^2 + CE, exclude prefill records, LoRA r=32 baseline, early stop on held-out).
- Prior training code: ~/.kaplumba/scratch/draft-ft/ (Q1-training-code.md, T*-brief/result.md, sanity scripts); original drafter ~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2.
## Requirements
R1 Before anything: make a verified backup copy of the ORIGINAL drafter (sha256 match) at ~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2.orig — never modify the original files in place.
R2 Split the dump 90/10 by prompt for a training-time validation set (separate from the 60 held-out engine-test prompts).
R3 Train (LoRA first; full fine-tune only if LoRA plateaus) with KL(T^2)+CE, prefill records excluded. Save a checkpoint every N steps and keep: best-by-validation, last, and step-0 (=original). Log train/val loss.
R4 Early stop when val loss rises for 3 consecutive evals while train falls (memorisation).
R5 Evaluate best checkpoint offline (replay tau R=4, the reconciled evaluator) on validation, then online in the engine on the 60 held-out prompts: ABAB×3 original vs fine-tuned, sampled nothink, tau + tg/s medians/spread. Greedy identity sanity: output must be identical (drafter cannot change output) — check one prompt.
R6 Go: held-out tau ≥ +15% vs original. Otherwise NO-GO; keep checkpoints + logs for attempt #4, which will add the remaining ~330 prompts and resume from step-0 (or best, if it showed partial gain).
## Restrictions
One model process at a time (engine lock); training itself must not run while an engine benchmark runs. Memory guard applies. Kill only own PIDs. Do not change splash-chat's drafter unless GO and the user approves.
## Acceptance
evidence/result.md: GO/NO-GO, loss curves summary, offline + online tau, tg/s, checkpoint paths, recommended next step.
