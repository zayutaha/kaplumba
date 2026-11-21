# L38 (engine archaeology) / stance: literature

## Archaeology result: literature-grounded off-by-default flags are already triaged

Shipped flags (`~/.kaplumba/bin/splash-chat:25-48`): `EXPERT_EXECUTION=overlap`, `MOE_TILE=staged`,
`EXPERT_READ_AHEAD=baseline`, `EARLY_AHEAD=1`, `DEFER_AHEAD_WAIT=1`, `EXPERT_CACHE_POLICY=lrfu`,
`VERIFY_ADAPTIVE_SAMPLED=1`, `LOOKAHEAD_PARTIAL=1`, `LOOKAHEAD_REUSE_DOWN=1`, `EXPERT_ISOLATE_BLOCKS=0`.

| off/default flag | literature method | status at 10.7 GB (with numbers) |
|---|---|---|
| `EXPERT_COLD_SCORE_CHECKPOINT`, `PREDICTOR_SHADOW_*` | learned expert prefetch / Pre-gated MoE | KILL: unused prefetch 1.89→3.73 GB, hit 70.0 vs 70.6%, 9.4 vs 9.8 tok/s, 24.3% recall / 64.6% precision (`work/w0/w0-F8e-a.md:5`, `w0-F8e-b.md:14`; `ColdScorePredictor.hpp:11-17`) |
| `EXPERT_CACHE_POLICY=arc` | ARC adaptive replacement | KILL: no policy beats LRU live (`w0-F8e-b.md:11`) |
| `EXPERT_READ_AHEAD` variants, `PREFETCH_LIMIT` | bounded/cost-aware prefetch | KILL: 90.4% of prefetched unused; 14.71/14.47/14.68 tok/s inside noise (`w0-F8e-b.md:13,23`) |
| `LOOKAHEAD_DEPTH>1`, `DEEP_*` | deeper pre-gating chain | KILL: +25 ms/cycle before REUSE_DOWN (`w0-F8e-b.md:33`) |
| `PACKED_MERGE=spec` | packed expert merge | KILL: 10.63 vs 14.57 tok/s (−27%), +7% MB/tok (`w0-F8e-b.log:1231-1252`) |
| `ISOLATE_BLOCKS=1` + `SLOTS_BY_LAYER/LAYOUT` | per-layer / variable-size arena | KILL/PARTIAL: shared pool 53.0% vs per-block 48.2% (`FACTS.md:93`); per-layer slots +2.2% <5% gate (`ideas-25tps/README.md:40`) |
| `VERIFY_SAMPLED_MAX_ROWS>4`, rows 6/8/all | wider verify | KILL: medians 14.0/14.2/13.6 inside spread; all-8 +70% bytes for +0.4–0.6 tok/cycle (`w0-F8e-b.md:42-44`; `VerifyBudget.hpp:77`) |

**Conclusion:** L38 + literature yields no strong new lever. The one flag with a literature method that was
never cleanly isolated at 10.7 GB is the *row-selection rule*, not the row count. Recorded below with its
honest (small) ceiling. No other flag passes the dead-list check with a changed condition.

### IDEA sequential cost-aware verify (stopping-time verification)
- lens / stance: L38 / literature. Cost-aware sequential verification as a *stopping time* — the
  adaptive-draft-length / optimal-stopping family of speculative decoding (prefix verification under
  rejection sampling). Engine implements it at `SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1`
  (`VerifyBudget.cpp:99-100`, `VerifyBudget.cpp:126-140`, `Runtime.cpp:2722-2740`,
  `VerifyBudget.hpp:122-139`, `DraftSelector.hpp:48-53`); **off by default** and absent from shipped
  `ENGINE_ENV`. Every kExploreCycles-th cycle is forced to full rows (`VerifyBudget.hpp:31-34`), so the
  cost table the threshold uses stays identified.
- mechanism: Flip the one env flag. Instead of the shipped argmax over the whole block's confidences
  (which reads proposals *after* position i), each lane verifies proposal i only while the running
  product of model acceptance probabilities through i stays above a threshold set from the online
  fitted cost table — `sequentialThreshold = (cost(2 lanes) − cost(1 lane))/cost(1 lane)`
  (`VerifyBudget.cpp:136-140`), i.e. one more row is taken exactly while its survival value pays for
  its measured cost. Still capped at `kSampledMaxRows=4` and still a verified prefix
  (`Runtime.cpp:2753-2757`). Zero code, zero new buffers.
- exact because: verifying a prefix of the draft block is exact under rejection sampling — the engine's
  accepted row is `u·q < p` with residual resampling (`FACTS.md:77`, `sampling.metal:1649-1672`), and the
  prefix length is a function of the draft's own confidences and history-fitted costs, never of the
  target's outputs or this cycle's draws. The sequential rule is *stronger*: the choice at i reads only
  confidence[0..i] (`VerifyBudget.hpp:126-132`), so it is a proper stopping time and carries the
  literature exactness proof the argmax lacks. **Caveat, unresolved:** target numerics may depend on
  verify width and host-double vs kernel-float can disagree at a threshold boundary
  (`work/w0/w0-F8e-b.log:941-943`); the rule must still pass spec A4's unit test + same-seed regression
  (`spec.md:74-75`) before any claim.
- memory delta: **0 MB**, total stays at 10.7 GB. Only host-side row-count logic changes; no buffer,
  arena or page-cache change (unlike the killed prefetch/predictor flags).
- gain arithmetic: BASE 81.85 ms/token, 472.6 MB/token, τ=2.055, 168.2 ms/cycle, ≈2.3 verify rows/cycle
  (`FACTS.md:14-15`). Using the calibrated frame `wall_cycle = 32.73 + (MB/token·τ/1000)·(1−0.301)/4.84`
  (`FACTS.md:130-132`), BASE ≈173 ms/cycle ↔ 11.9 tok/s. τ sensitivity to rows is
  (2.38−1.93)/(7.97−2.28)=0.079 τ/row (`FACTS.md:28`, 15 GB point — transferring it to 10.7 GB is a
  GUESS). Mid case (GUESS): rows 2.3→1.8, expert-union bytes −12% → 416 MB/token, τ→2.02;
  B=0.840 GB/cycle → 121.3+32.7=154 ms/cycle → **13.1 tok/s (+0.9, +7%)**. Optimistic case: rows→1.5,
  bytes −20% → 378 MB/token, τ→1.99, B=0.752 GB → 141 ms/cycle → **14.1 tok/s (+1.9, +15%)**.
  So even the optimistic end is ~58% of 24.4: a small stackable, never a standalone path to 2x.
  All figures DERIVED/GUESS from FACTS numbers; none MEASURED here.
- dead-list check: closest kills are "Adaptive sampled verify (kSampledMaxRows=4) DONE — shipped"
  (`w0-F8e-b.md:44`), "Verify rows 6/8 KILL" (`:42`), "verify-rows auto (all rows) exactness KILL"
  (`:45`). Those kill *widths*; this changes the *selection rule* (stopping time vs whole-block argmax),
  which earlier harness configs used but which was **dropped during stack wiring with no isolated A/B**
  (`w0-F8e-b.log:1854` — "READ_AHEAD=baseline, VERIFY_ADAPTIVE_SAMPLED=1, SEQUENTIAL_SAMPLED dropped";
  the +15% win was for the whole bundle, `w0-F8e-b.md:75`). Changed condition: never measured at the
  10.7 GB config with `LOOKAHEAD_REUSE_DOWN=1` + page-cache L2. Upper bound is still the width economics
  above, so do not expect more than ~+15%.
- cheapest offline test: `draft-proofreader/draft_reference.bin` (4,302,120 B; 3,154 cycles × 7 positions
  × 16 candidates, logits+q — `FACTS.md:104-106`) replayed through `VerifyBudget.cpp:126-140` with the
  `kSampledPrior` (`VerifyBudget.hpp:92`) to compare per-cycle sequential rows vs adaptive argmax rows;
  join to `69…/t3/oracle/routes.jsonl` (`FACTS.md:101-103`) for expert-union read bytes per row set, then
  price with the frame above. Sabotage: permute confidence position order → sequential row distribution
  must change; freeze both row distributions equal → byte/tok delta must collapse to zero. No model load.
- confidence: **low**. Never isolated at 10.7 GB, unresolved exactness caveat, and even the optimistic
  arithmetic reaches only 14.1 tok/s; worth an offline proof only if the coordinator wants an
  exactness-safe fallback for argmax, not as a speed stage.
