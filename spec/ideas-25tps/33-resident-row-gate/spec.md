# 33 resident-row-gate — verify extra draft rows only when their experts are already resident (agy r42 turn2 #4)
Source: ~/.kaplumba/scratch/research/agy/r42/turn2-full.md §4. Coordinator critique: agy's "45% of cycles resident" and
"+2.5 ms per resident row" are GUESS; 30-verify-rows-sweep measured 'all' rows = 2.0x cycle for +0.45 tau. Prior ledger
(tried-ledger.md:66) killed row truncation by LAYER-0 residency only (layer 0 does not predict layers 1-47).
## Goal
Offline, decide whether a pre-encode rule "admit draft row K only if its predicted experts for layers 0..L are resident"
raises tau at ~zero extra demand bytes. Exact by construction (row count choice does not change accepted distribution) —
confirm that claim against the verify code.
## Restrictions
Offline only: existing traces, no model runs, no engine edits.
## Requirements
R1 Confirm in code (wt-stack VerifyBudget.cpp, Runtime.cpp ~2587-2620) how rows are chosen today and that choosing rows
   from residency keeps the output distribution exact.
R2 Which predicted-expert signal is available BEFORE encode for row K (lookahead/predictor), and its recall vs actual routing.
R3 Replay on an existing paired trace (e.g. splash-iq3-expert-prefetch-50tps t5a2-paired-128, ideas-25tps/29 cycles tsv):
   fraction of cycles where row K would be admitted, tau change, demand bytes change, extra GPU ms per admitted row
   (measured per-row cost, cite).
R4 Projected tg/s with arithmetic; go only if >= +5%.
## Acceptance
implementation_notes.md with R1-R4 numbers + go/kill. Kill is valid.
