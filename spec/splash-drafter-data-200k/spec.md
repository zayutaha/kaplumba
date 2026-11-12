# splash-drafter-data-200k — data collection spec (phase 1 of drafter fine-tune #3)
## Goal
Collect ≥200k decode tokens of target-model training data for the DFlash drafter fine-tune, from ≥500 diverse prose prompts, with the same format the pilot used (~/.kaplumba/scratch/draft-ft/collect/collect.py, collect.sh, verify_dump.py; pilot = 20,276 tokens / 656 MB). Postmortem: spec/splash-drafter-postmortem/evidence/postmortem.md.
## Requirements
R1 Prompts: ≥500 distinct, mostly prose chat (explanations, essays, stories, advice, summaries, emails), some lists/code (≤20%); nothink chat template; recommended sampling (temp 0.7, top_p 0.8, top_k 20, presence 1.5); ~400–1024 tokens per reply. Hold out 10% of prompts (separate file) for evaluation — never train on them.
R2 Use the current splash-chat engine config (~/.kaplumba/bin/splash-chat ENGINE_ENV, binary ~/.kaplumba/bin/stack/splash) unless the pilot's dump flags require the pilot binary; record which.
R3 Resumable: done_prompts tracking so a crash/restart continues; output to ~/.kaplumba/scratch/draft-ft/data200k/.
R4 Validate with verify_dump.py on a sample (first 5 prompts) before the long run; stop if it fails.
R5 Disk: ~6.5 GB expected (41 GB free); abort if free space < 10 GB.
## Restrictions
One model process (engine lock). Kill only own PIDs. Don't change splash-chat. Do NOT train (phase 2 gets its own spec).
## Acceptance
evidence/collect.md: tokens collected (train/held-out), prompt count, size on disk, verify result, wall time.
