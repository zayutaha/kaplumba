# splash-drafter-refine — iterative (reveal-and-refine) block drafting

## Goal
DFlash drafts all block positions in parallel, each blind to the others' guesses: acceptance 90/61/35% by position
(offline heldout: 72/53/40). Train the drafter to also accept a *revealed prefix* of its own block (token embeddings
for positions 1..k, masks for k+1..7) and predict the rest; at inference run 2–3 cheap rounds, revealing the prior
round's guesses. Goal: conditional acceptance ≥85% at positions 2–5 given revealed prefix → tau ≥4.5 (R=7),
chat ≥25 tg/s. Phase 1 (this spec): trainer fix + reveal training + offline measurement. Engine loop is a follow-up.

## Restrictions
Exact output (verify-gated, unchanged). Same drafter size (no memory increase; the fine-tuned weights replace the
original file only after user approval). Original drafter backup ~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2.orig
must stay intact. No model runs needed in phase 1 except, optionally, one tau(R=4) online sanity run at the end.
Do not repeat ft3/ft4 recipes as-is.

## Data
~/.kaplumba/scratch/draft-ft/data200k/dump (200k tokens, 210 prompts), ft4/train_dump (~104k), ft4/heldout_dump
(35 convs, 111 requests; held out, never trained on). Loaders/evaluator: ~/.kaplumba/scratch/draft-ft/ft4/*.py,
spec/splash-drafter-ft3, ft4, ideas-25tps/21 tools.

## Requirements
R1 Trainer audit (spec/splash-drafter-ft4 run/history.json: train loss rose 0.66→1.50): find the cause (LR,
   batch 1, loss bug, data labelling) and fix; prove on a 2k-token slice that train loss falls monotonically and a
   held-out CE/acc improves. Record steps×batch = tokens actually seen.
R2 Reveal objective: for each block sample, draw k∈{0..5} (weighted toward 1–3); input = context hidden states +
   embeddings of ground-truth tokens 1..k (no target hidden states for them) + mask tokens k+1..7; loss = CE (and the
   ft4 acceptance surrogate if it is sound) on positions k+1..7. k=0 keeps today's behaviour so single-shot
   acceptance must not regress (measure).
R3 Train with batch ≥16, LR sweep (3 values) on a slice, then full run with early stopping on held-out
   conditional acceptance; log tokens seen. Checkpoints under ~/.kaplumba/scratch/draft-ft/refine/.
R4 Offline metrics on heldout_dump, bootstrap SE: (a) acceptance per position single-shot (k=0) vs original;
   (b) conditional acceptance at position k+1..k+3 given revealed k=1,2,4 using *ground-truth* reveal (upper bound)
   and using *the drafter's own round-1 guesses* (realistic); (c) simulated tau for 2 and 3 rounds with R=7 under the
   chat sampler (presence 1.5, temp 0.7, top_p 0.8, top_k 20), reusing the tau(R=4) evaluator extended to rounds.
R5 Gates: GO to engine spec if realistic conditional acceptance at pos 3 ≥65% AND simulated tau(3 rounds) ≥3.5
   (≥+30% over 2.7). KILL otherwise, with the numbers.

## Acceptance
report.md with R1 proof, R4 tables, GO/KILL; checkpoints saved; nothing switched in the engine or splash-chat.
