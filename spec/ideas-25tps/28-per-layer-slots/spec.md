# 28 Offline sim: per-layer slot reallocation (same total memory)
## Goal
Today every MoE layer gets 93 cache slots. Test whether giving layers different slot counts (same total 93*48) raises hit rate / cuts MB per cycle. Source: Gemini r40 c-cacheadmission #1.
## Restrictions
Offline only; no model load, no engine build (drafter training running). Ruby. Do not modify spec 17 or spec 27 files; copy spec 17's sim17.rb into tools/sim28.rb.
## Requirements
R1 Per-layer LRU miss curves (slots 40..160) from ~/.kaplumba/scratch/deep-oracle/trace-b0/routes.jsonl (decode scored, prefill warms).
R2 Greedy marginal-gain allocation with total fixed = 93*48; train on first half of decode cycles, evaluate on second half (no overfit). Also report in-sample.
R3 Baseline uniform 93 LRU reproducing 75.0% layer-scope.
R4 Sabotage: inverted allocation (give slots to worst marginal) must score below uniform.
R5 tg/s estimate: cycle = 50 ms*(MB ratio) + 50 ms; base 17.7.
## Acceptance
evidence/results.tsv, implementation_notes.md with commands and verdict (gate >= +5% est tg/s held-out).
## Open questions
none
