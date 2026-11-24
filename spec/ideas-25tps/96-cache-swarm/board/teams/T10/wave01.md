# T10 wave 01 — ENGINE FEASIBILITY (5 agents, all full official runs)

## Best score this wave (from leaderboard.jsonl, MEASURED)
**69.42 primary cross_S40_T30, gain +0.86** — `T10-w01-s2`, full run at 12:44:03,
sha `b9eecf37a3`, policy `policies/T10-w01-s2-interarrival-tier-admit.py`.
Also cross T20 65.32 (+0.88), cross T40 72.80 (+0.81), so the gain transfers across tier sizes.
Gap to Belady bound 75.33 = 5.91 pts (DERIVED). No other T10 policy beat baseline.

| id | idea | primary | gain | verdict |
|---|---|---|---|---|
| s1 | frequency-gated tier admission (drop one-hit evictees) | 64.93 | -3.63 | DEAD |
| s2 | reuse-distance (EWMA gap − age <= 7) tier admission | 69.42 | +0.86 | KEEP |
| s3 | bucketed tier LRU (3-bit epoch, O(T) scan) | 68.35 | -0.21 | KEEP (feasibility/cost only) |
| s4 | redundancy-aware arena eviction (tier-resident bonus) | 68.56 | +0.00 | DEAD (unobservable) |
| s5 | routing-weight-informed eviction score (setScore-style) | 68.54 | -0.02 | DEAD |

All numbers above are MEASURED full official runs; gains DERIVED vs today-exclusive 68.56.

## What was learned (engine feasibility, DERIVED from read-only source unless marked)
1. **Tier membership is not free in the engine, but free in the metric.** Arena reads use
   `F_NOCACHE` (ExpertStore.hpp:29-34; ExpertStore.cpp:297-303), so an evicted expert is absent
   from the page cache; a tier hit requires a deliberate cached `pread`/`F_RDADVISE` of its bytes
   (the engine already issues `F_RDADVISE` for read-ahead candidates, ExpertStore.cpp ~2721/2743).
   score2t charges NO placement cost, so in-simulator any reduction of tier membership is a pure
   hit loss unless it improves tier *composition*. This directly explains s1's -3.63.
2. **Reuse-distance admission works if age is SUBTRACTED from the predicted gap, not compared
   multiplicatively.** The literal `age <= alpha*g` rule selects RARE experts (evictees are warm,
   age 1-8; low-frequency experts have big gaps) and drops to 58.23 at alpha=0.1. The corrected
   horizon `g - age <= 7` gains +0.86; H in 4..16 all positive, flat peak at 7. Cost: two flat
   arrays per layer, O(1) per eviction; `SlotRecycler::lastLoad_` already provides the recency
   signal. No oracle/future data used (`setNextUse` is diagnostic-only).
3. **A real engine can drop the tier's per-eviction sort/dict for ~0.2 pts.** Today's tier victim
   selection is an O(T log T) sort with a hash map of full-precision timestamps; a 3-bit epoch
   bucket per expert plus one linear scan keeps 68.35/68.56 = 99.7% of baseline. Tier entry times
   at eviction span only ~2 cycles median, so most of the LRU ordering signal survives 8 buckets.
   State: 1 byte/expert flat array; `claim()` still allocates nothing.
4. **The scorer's exclusivity invariant hides a whole idea class.** `score2t.run` maintains
   `arena ∩ tier = ∅` (`ti -= s; a |= s`, insertion only after `a.discard(e)`), so arena candidates
   can never be tier-resident: 0 of 140,485 candidate appearances were redundant (MEASURED offline
   replay by s4). The redundancy bonus is unmeasurable here, though a bitmap is cheap (64 B/layer)
   and `SlotRecycler::find` is the native O(1) membership pattern.
5. **Routing weights are free but the wrong eviction feature.** `stats[1]` equals the engine's
   `PartTiles::weights` buffer (ExpertStore.hpp:907-908), and a precomputed-score + flat-min victim
   pass matches `SlotRecycler::setScore`/`lowestLearned`. Yet every nonzero weight monotonically
   hurts (normalized-sum sweep: beta=0 -> 69.00, 0.1 -> 68.54, 0.4 -> 67.66). The +0.44 control is
   pure decayed-count tier ordering; weight destroys it. High routing weight is not predictive of
   reuse beyond pick count.

## Dead ends (do not repeat)
- **s1 admission gating by frequency**: -3.63, worse at every T (up to -5.32 at T40); evictee
  decayed count <= 1.0 by construction, so a `>=1.5` threshold would switch the tier off entirely.
- **s4 redundancy-aware arena eviction**: +0.00 exactly baseline; structurally unobservable under
  exclusive tiers — needs a separate (non-official) harness, not more scorer runs.
- **s5 routing-weight victim ordering**: -0.02, and all sweeps with weight > 0 are worse; do not
  ship a Learned `setScore` using routing weights.
- **s3 bucketed LRU as a hit-rate play**: -0.21, systematic; treat only as a cost/feasibility win.
- **Gate direction trap (s2)**: `age <= alpha*gap` loses up to -10.33; subtract age instead.

## Next ideas (prioritized; all past-only, O(1)/O(T), no model runs)
1. (s2, GUESS) Adaptive horizon: track arena evictions/cycle `k` online, set `H ≈ c*T/k`
   (c ~ 0.2-0.3) so selectivity tracks insertions an expert must survive; expect +0.2-0.5 at
   T20/T40 over fixed H=7. Reuse the same two arrays.
2. (s3, GUESS) Store the non-wrapping exact cycle in a `uint8` (t <= 140) with the same O(T) scan;
   expected to recover the 0.21 pts at 8 bits/expert, making the sort/dict saving free. Then map
   2/3/4/8-bit accuracy if time.
3. (s1 inverted / s5 control, GUESS) Keep ALL admissions (Today) and use decayed count to ORDER
   tier victims (evict low-frequency tier entries first). s5's beta=0 control scored 69.00
   (MEASURED-quick) on this signal — full-run verification is the obvious next experiment.
4. (s5, GUESS) Routing weight as a cross-expert prior on tier ADMISSION (not victim ordering),
   with slower decay 0.95; harm is concentrated in ordering.
5. (s4, feasibility item) Build a non-exclusive replay in a SEPARATE harness (drop `ti -= s`) and
   sweep the redundancy bonus; if it wins, hand the bitmap + page-cache residency hook to
   engineering, not the leaderboard. Note page-cache residency is not engine-owned today because
   of `F_NOCACHE`, so a loader-side hook would be required.
6. (cross-cutting) Offline (no model) accounting of the cached-pread/F_RDADVISE placement cost per
   eviction for s2's gate vs Today, so the +0.86 hit-rate gain can be weighed against real I/O.
