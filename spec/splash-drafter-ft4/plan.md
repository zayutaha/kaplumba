# plan (ft4)
Data: scratch/draft-ft/ft4/. Collection script ft4/collect_ft4.sh wraps data200k/collect200k.py (engine lock via lockf + port-clean).
- heldout_prompts.jsonl: 35 unused train.jsonl conversations (3-4 user turns, seed 4), max 512 tok/turn -> heldout_dump (111 requests). Never trained on.
- train_prompts.jsonl: 60 other unused conversations, max 1024 tok/turn, target 100k decode tokens -> train_dump.
- Excluded from both: all 270 prompts used in data200k and the 60 heldout10 online prompts.
Eval: offline tau(R=4) via ft3_train.py evaluate() on heldout_dump (SE via per-request bootstrap). Baseline = original drafter (ORIG).
Objective (T3): acceptance surrogate on positions 1-3, q at T=0.7 top-k 20 top-p 0.8, top-16 support, chained alpha weights detached, + 0.1 KL.
Training: LoRA r=32, lr 3e-5 cosine, eval every 250 steps, stop at 2000.
Online: splash-chat engine, ABAB x3 on heldout10 prompts (only if offline gate passes).
Requirement map: R1 -> T1; R2 -> T2; R3 -> T3; R4 -> T4; R5 -> T4/T5 gates; R6 -> T5.
Risks: collection time (~3-5 h, contention with splash-chat); disk >=10 GB.
