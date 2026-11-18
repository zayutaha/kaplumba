# 68 Draft proofreader (user idea, 2026-11-18)

## Goal
Raise emitted tokens per decode cycle from ~1.9 toward **5-8** (user target) by adding a small learned "proofreader"
between the DFlash2 drafter and the target. It reads the drafter's whole block (the drafter fills all block positions
in parallel, each blind to the others' choices) and repairs it into a more self-consistent draft. The target then
verifies as today. First deliverable: offline bounds that say whether this can work, before training anything.

## Why it can be exact
Speculative sampling stays distribution-exact for ANY proposal distribution q, if verification uses the q actually
used. The proofreader's output defines q (a deterministic correction = a point-mass q, or a corrected distribution).
Greedy stays token-identical. No change to the target, the sampler or quantisation.

## Restrictions
- Bitwise/greedy-identical output, sampling distribution unchanged.
- Decode memory not higher: proofreader weights + scratch must fit inside what is freed or already reserved. State
  its size; ≤ ~100 MB is the working assumption until measured.
- No new hardware. Engine code C++/ObjC++/Metal only. Python is allowed for OFFLINE data analysis and training only.
- All model runs via spec/ideas-25tps/bench_common/gpujob.py.
- The earlier drafter fine-tune was flat (spec/splash-draft-finetune: held-out τ(R=3) 2.381→2.375). Don't repeat it.

## Data facts
- Drafter: incoai/Qwen3.8-Flash-Next-DFlash2, block 8 (7 proposals + anchor), 5 layers, hidden 2560.
- Collection code: engine branch `agent/draft-dump` (runtime/model/DraftDump.cpp; SPLASH_DRAFT_DUMP*, incl.
  SPLASH_DRAFT_DUMP_DRAFT=1 → draft_reference.bin with 7x16 drafter candidates, raw logits and q per cycle).
  Record formats: spec/splash-draft-finetune/implementation_notes.md (T1b/T3).
- The old 20k-token dataset and its collect scripts were DELETED in the 2026-11-18 disk cleanup, so re-collect.
- Today: τ(R=3) ≈ 2.12-2.38 offline, α1≈0.74-0.82, α2≈0.54-0.61, α3≈0.40. Live auto-width ~2.16 verified rows,
  1.88 emitted/cycle, 123 ms cycle, 15.2 tok/s (spec 67 discussion/00).

## Requirements
- R1 Re-collect a small dataset (~5-10k decode tokens, shipping sampled preset, multi-turn, 3 domains) with features,
  target top-k and the draft reference.
- R2 Failure anatomy: per block position k=1..7, the acceptance rate given all earlier positions were accepted; and
  when position k is rejected, how often the committed token is within the drafter's top-1/2/4/8/16 at k.
- R3 Oracle proofreader bounds (no training): emitted tokens/cycle at verify widths 2, 3, 5 and 8 for
  (a) the drafter as-is;
  (b) an oracle that may pick any of the drafter's top-k (k=2,4,8,16) at each position;
  (c) the full-oracle ceiling.
  Use exact acceptance probabilities from the target top-k where available, and say exactly how sampled acceptance
  is computed.
- R4 A cost model: ms/cycle vs verify width from existing evidence (spec 30 verify-rows sweep: auto 179.8 MB/1.93 tok,
  all rows 616 MB/2.38 tok, 112→237 ms), so R3 yields can be converted to tok/s.
- R5 GO/NO-GO: GO for training only if bound (b) at k≤8 reaches ≥ 4 emitted tokens/cycle at a width whose R4
  cost still gives ≥ +50% tok/s.

## Acceptance
report.md with R2-R5 (numbers labelled MEASURED/DERIVED/GUESS) and the dataset location.

## Open questions
- Proofreader architecture and inputs (draft tokens + drafter logits + target features?): decided after R5.
