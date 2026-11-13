# 21 drafter-sampler-alignment: report

Data: ft4 heldout dump (`~/.kaplumba/scratch/draft-ft/ft4/heldout_dump`, 44,289 decode records,
21,276 draft cycles, 20,962 valid cycles after the 7-position target check). Script: `tools/analyze.py`,
output: `tools/results.json`. Offline only; no model run.

## Recommendation: KILL (the tau +10% target is not reachable with these three levers)

| arm | a1 | a2 | a3 | tau(R=4) |
|---|---|---|---|---|
| today (stored q) | 0.7219 ± 0.0025 | 0.5292 ± 0.0030 | 0.3968 ± 0.0031 | 2.4697 ± 0.0074 |
| aligned q (presence 1.5 on output tokens) | 0.7277 ± 0.0025 | 0.5332 ± 0.0031 | 0.3976 ± 0.0031 | 2.4841 ± 0.0075 |
| paired delta | +0.0058 | +0.0040 | +0.0008 | +0.0143 ± 0.0011 (+0.6%) |

SE = bootstrap over cycles (2,000 resamples). Target was tau 3.0 (+10%). Measured +0.6%.
Note: the ft3 notes quote tau 2.68 on a different eval set; on this held-out dump today's tau is 2.47.

## (a) Sampler alignment: small and already partly in the engine
- Stored q already has temperature 0.7, top-k 20 and top-p 0.8 applied (`sampling.metal` distribution_end,
  ~L586-650 and ~L1455-1490 in the wt-stack runtime). The only missing transform is presence 1.5.
- Presence is already implemented behind `SPLASH_DRAFT_MATCH_PENALTIES` (`ops/DraftSelector.cpp:34-50`;
  mode 2 also penalises candidate selection, `sampling.metal:1277-1284`). The shipping preset leaves it unset.
- Online A/B already exists (`spec/splash-sampled-tgs/implementation_notes.md` ~L209, cand6, Fixed3, 1,024 tok):
  penalties off acc ratio 0.550, on 0.508. Penalising the draft lowered acceptance online. This offline +0.6%
  does not overturn that result.
- Caveat: stored q is not reproducible from the dump. The engine's score is unary raw logit + an edge term from
  the previously chosen candidate (`sampling.metal:1355-1400`); the edge table is not dumped. Aligned q is
  therefore approximated in log space from stored q (shift -1.5/0.7 on output-token candidates, renormalise over
  the stored support). Identity check with empty context: max diff 8e-8.

## (b) Theta sweep, dynamic block length (decision on aligned top-1 prob, cap 3 proposals)
| theta | tau(R=4) | mean rows |
|---|---|---|
| 0.0 (fixed R=4) | 2.4841 ± 0.0074 | 4.00 |
| 0.3 | 2.4827 | 3.98 |
| 0.5 | 2.4579 | 3.75 |
| 0.7 | 2.3486 | 3.18 |
Tau falls monotonically as theta rises: truncating a block can only remove accepted tokens. The engine verify
shape is fixed (`metal/abi/ExecutionGeometry.h:5-7`, 8 rows), so dropping rows saves no compute. Dynamic block
length is KILLED for this box.

## (c) Bonus-token seeding estimate
- 20,851 consecutive cycle pairs per request (accepted_i = next a_pos - a_pos - 1). 36.8% of cycles follow a
  full rejection (accepted = 0).
- Position-1 acceptance after rejection: 0.685 ± 0.004; after acceptance: 0.751 ± 0.003.
- Seeding the cold cycles to the warm a1 level: tau 2.4808 -> 2.4834 (+0.0026, +0.1%). Upper bound on the gain.
- Not verified in the engine code path (I did not trace the next-cycle seed in wt-stack).

## Engine facts (R4)
- Candidates: top-16 per proposal position by unary logit (`metal/abi/ExecutionGeometry.h:46`).
- q: `draft_select_dflash` (`metal/kernels/decode/sampling.metal:1355-1400`) scores unary + chain edge;
  temperature / top-k / top-p then applied on the candidate set.
- Presence on the draft: exists, off by default, measured negative online.
- Repo note: wt-stack lives at `~/.kaplumba/dev/wt-stack`; the drafter source is not in this repo's tracked crates.

## Open limits
- Aligned q ignores tokens that top-p would newly admit once penalised tokens drop, and cannot use edge terms.
- Context window for penalties = 2,000 tokens before the cycle (the dump has no per-request context boundary).
