# Drafter fine-tune postmortem (T5 / T5b)

## Verdict (plain language)

**Mostly a dead end for the recipe we tried, not a proven one.** Two things are true at once:

1. **The T5 collapse (0.068 tok/cycle, -97%) was a real, fixable bug.** It came from a loss that was not scaled (missing T^2) and from prefill records with zeroed probabilities being trained on. Both are confirmed in the data and in the notes. This bug is not what made T5b fail.
2. **The T5b NO-GO is real.** After the fix, the CE fine-tune gained nothing on held-out requests (-0.26%). The training loss went down, but held-out loss went up (CE 3.067 -> 3.122). That is the signature of overfitting on a very small dataset: about 20k decode tokens from 33 prompts.

The drafter has room to improve on paper. On the pilot data the target is very peaked: the top token has mean probability 0.906, and 74% of decode positions have top-1 above 0.9. The shortfall is at positions 2 and 3 (acceptance 0.61 and 0.35 offline), where a parallel block drafter cannot see the tokens it has just drafted. Fine-tuning on 20k tokens does not close that gap. A third attempt is only worth doing with roughly 10x more data and the gate below.

```text
acceptance per draft position (offline, R=4 engine metric)

position:  1        2        3
measured:  0.74-0.82  0.54-0.62  0.30-0.40
ceiling:   0.906 (target top-1 mean, realized prefix)
needed:    ~0.81 at every position for tau = 3.0
```

## Q1 Data

- Sources (prompts only): UltraChat 200k (MIT), GSM8K (MIT), AI2 ARC (CC-BY-SA 4.0), MMLU (MIT), WritingPrompts (MIT). Plan: 3,000 train prompts and 200 held-out, 20% multi-turn. Source: `scratch/draft-ft/T2-result.md`.
- Pilot actually run: 33 prompts (11 writing, 11 chat, 11 science), 46 requests with multi-turn follow-ups. Source: `scratch/draft-ft/T3-result.md`.
- Pilot output: 20,276 decode tokens, 26,086 records (20,289 decode and 5,797 prefill), 25,880 bytes per record. Source: `scratch/draft-ft/T3-result.md`.
- Targets are the engine's own output under the recommended sampler: temperature 0.7, top_p 0.8, top_k 20, presence penalty 1.5, nothink. Source: `scratch/draft-ft/T3-brief.md:18-19`.
- Features: 5 target layers (5, 15, 25, 35, 45) x 2560 hidden, stream-averaged, stored as bf16, 12,800 values per token. Source: `scratch/draft-ft/T1-review.md` section 1 (PASS for decode).
- Prefill records: T1 review found an off-by-one and a wrong buffer for multi-chunk prompts. Fixed in T1b (commit 6c90fc3 in `~/.kaplumba/dev/wt-draftdump`).
- Measured by `evidence/decode_topk_stats.py` on the pilot chunks: all 5,797 prefill records have zeroed top-k probabilities. Decode records have top-k mass 1.0 and top-1 mean 0.906.
- Open: T5b notes say the T5 run included prefill records. The notes do not say whether the final T5b run excluded them. Check before any third attempt.

## Q2 Training setup

- Model: 603M-parameter DFlash2 draft (81 tensors). LoRA rank 32, 8.68M trainable parameters. Full fine-tuning was costed at ~12 GB peak and not run. Source: `scratch/draft-ft/T4a-result.md`, `T1-result.md`.
- Loss: per-position cross-entropy on the realized tokens at block positions 1..7. Also a top-k KL term in T5, which was the buggy one. Source: `scratch/draft-ft/T4a-result.md`.
- T5 (buggy): KL on full vocab, no T^2 scaling, initial KL 11.67 vs CE 9.59. lr 2e-4 blew up the adapters. Collapse to 0.068. Source: `spec/splash-draft-finetune/implementation_notes.md:109`.
- T5b (final): CE only, lr 5e-5, rank 32. Train CE 4.61 -> 3.58. Source: `implementation_notes.md:110`.
- Overfit test (one batch, 50 steps): loss 9.60 -> 0.00, batch tau 1.46 -> 2.29. This passes, so the training targets are aligned with the metric.
- Not recorded in the notes: steps, batch size, epoch count, wall-clock time for the real run.

## Q3 Offline vs online

- Mismatch found and explained. The offline evaluator scored R=3 (1 anchor + 2 drafts, tau 2.12). The engine runs adaptive verification up to R=4, median 2.50 tok/cycle online. Offline replay on the same pilot dump gives alpha1 0.738, alpha2 0.538, alpha3 0.396, and tau(R=4) = 2.497. That matches online, so the evaluator is consistent with the engine once the R is fixed. Source: `spec/splash-draft-finetune/implementation_notes.md:102-103`.
- Gate was still judged at R=3, not at the engine's R=4 metric. The notes give the gate as "threshold 2.40" in one place and "+15%" in another. 2.40 is only +0.8% over the 2.38 baseline. The +15% figure is the one in the spec. The verdict is NO-GO under either, so this does not change the result, but the next gate must be written down once.
- Baseline numbers do not agree across files: 2.058 (T5b brief), 2.12 (T5 / R=3 offline), 2.38 (held-out R=3, 200 samples), 2.50 (online R=4 median), 2.90 ("zero-step identity" ladder, labelled the same baseline). The 2.90 vs 2.38 gap is not explained in the notes. Open question.
- The spec's "tau 1.75" starting point does not appear in any source read here. Open question.

## Q4 Root cause ranking

1. **Pipeline bug (T5 collapse).** Real, fixed, explains T5 only. Not the cause of T5b.
2. **Dataset too small (most likely cause of T5b NO-GO).** 20k tokens from 33 prompts. Train CE fell while held-out CE rose. Evidence: `implementation_notes.md:110-113`.
3. **Objective mismatch (untested).** Sampled acceptance is sum(min(p, q)), and CE on realized tokens is only an estimate of that. KL to the top-32 target distribution, with T^2 scaling and decode records only, is the better objective. It was never run cleanly after the fix.
4. **Capacity (untested, unlikely).** The overfit test shows the model can fit one batch. The problem is generalization, not capacity.
5. **Ceiling (structural, see Q5).** A parallel block drafter cannot see its own drafted tokens. Positions 2 and 3 are limited by that, not by the data alone.

## Q5 Ceiling

Method: `evidence/decode_topk_stats.py` on `~/.kaplumba/scratch/draft-ft/data/pilot/` chunks (decode records only, stage 1, n = 20,289).

- Mean top-1 probability under the recommended sampler: 0.906. Median: 1.000. Share above 0.9: 74%.
- Mean probability of the realized (sampled) token: 0.878.
- Upper bound if the drafter always proposed the target mode (point-mass draft, accept with probability p(draft)): per-position acceptance 0.906. Under an i.i.d. approximation, tau(R=4) = 1 + a + a^2 + a^3 = 3.47 at a = 0.906. tau = 3.0 needs a of about 0.815 at each position.
- Caveat: these are realized-prefix conditionals. A parallel drafter that does not see its drafted prefix has a lower true ceiling. Computing that needs marginals over prefixes, which these dumps do not contain. So the 3.47 figure is an upper bound, not a forecast.
- Conclusion: entropy is not the wall at position 1 (measured 0.74 to 0.82 against 0.906). Position 2 and 3 are far below the bound, and a 3.0 target is inside the bound.

## Recommendation for a third attempt (conditional)

Only proceed if the user agrees to the costs below. Otherwise park the drafter track and keep the 603M draft unchanged (zero extra memory).

- **Data:** at least 200k decode tokens (10x pilot), from at least 500 distinct prompts across writing, chat and science, 20% multi-turn. Decode records only (stage 1). Hold out at least 20 requests. Size: 200k x 25,880 B = about 5.2 GB.
- **Collection cost on this Mac:** the target runs only on this Metal engine. Pilot decode ran at 13.04 tok/s, so 200k tokens is about 4.3 hours of wall time. 1M tokens would be about 21 hours, so do not start there. A rented GPU cannot run this target without a re-implementation and parity check, so keep collection on the Mac.
- **Training compute:** not measured. Measure first on 1k steps and record the time. Keep LoRA r=32.
- **Objective:** KL to the top-32 target distribution with T^2 scaling, decode records only, plus CE on realized tokens as a minor term. Learning rate 2e-5 to 5e-5. Early stopping on held-out acceptance, not training loss.
- **Metric:** the engine's adaptive R=4 metric on the same held-out requests as the baseline. Report held-out CE next to it.
- **Kill gate:**
  - GO if held-out tau(R=4) improves at least +15% over the same-run baseline, and held-out CE also falls.
  - KILL if held-out CE rises while train CE falls at the best checkpoint (the T5b failure mode).
  - KILL if the gain is under +5% after the full 200k-token run.
  - The 3.0 target itself needs about +20% over the measured online median of 2.50, so +15% is a waypoint, not the goal.
- **Memory:** merge the LoRA into the weights before export. Inference memory stays unchanged (T5b confirmed the same).

## Open questions

1. Did the final T5b run exclude prefill records?
2. Steps, batch size and train time of the real T5 and T5b runs.
3. Where do 2.058, 2.90 and 2.38 come from, and are they the same metric?
4. Where does the spec's "tau 1.75" starting point come from?
5. Which gate applies: +15% or the 2.40 threshold? Recommend +15% and record it once.
