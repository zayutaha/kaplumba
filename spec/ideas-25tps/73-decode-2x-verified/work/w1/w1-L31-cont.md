# L31 (read size / alignment / merging adjacent reads) — stance: contrarian

Read mode. No model, no build, no file but this report touched. All numbers are tagged MEASURED (on-disk A/B),
DERIVED (my arithmetic from cited numbers) or GUESS.

## Verdict first

**Zero surviving ideas. Kill L31 and reallocate its slot.** The disqualifying result is not "merging was tried
and failed" (that is the archaeologist's case) but a structural one: **in the only regime where 24.4 tok/s is
reachable, the byte budget is 392 MB/token, and the largest byte cut L31 has EVER measured is −16.2%, which
lands at 396 MB/token — 4 MB/token short — and that cut LOST 7% tok/s in the live A/B.** L31 misses the target
even under the most favorable assumptions, before any exactness or memory argument is considered.

## §1 What must be true for L31 to contribute — and the arithmetic that denies it

The calibrated frame is `wall = (1−h)·G + x·τ·(1−f)/R`, `tps = 1000·τ/wall`, with G=32.73 ms, R=4.84→6.69 GB/s,
f=0.301, τ=2.055, x=472.6 MB/token (FACTS.md:128-133). L31's physical variables are **read size, alignment and
read count**. In that equation:

- **read count has no term at all** (FACTS.md:131-132). Perfect merging is worth 0 in the model.
- **R is not a read-size variable.** The actual expert read is ≈2 MB, and `rand2m` already measures 6.47–6.70 GB/s
  (FACTS.md:70,86). Effective R=4.84 is depressed by idle time (`o ≈ 0` today, FACTS.md:133), not by read
  granularity. So L31 cannot buy the 4.84→6.69 step — that belongs to L17/L24/L32.
- the only variable L31 can touch is **x**, and the largest L31 byte lever on disk is −16.2%
  (265→222 MB/token, `spec/splash-sampled-tgs/evidence/spec-pieces-ab.md:3-5`, MEASURED).

Byte budget for 24.4 tok/s, from FACTS.md:144-145 (DERIVED, rechecked against the equation):

| regime | max x for 24.4 | today x | L31's best measured cut → x | verdict |
|---|---|---|---|---|
| h=0, R4.84, f0.30 (today) | 174 MB/tok | 472.6 | 396 | needs ÷2.71; L31 delivers ÷1.19. Impossible. |
| h=1, R6.69, f0.30 | 392 MB/tok | 472.6 | 396 | **4 MB/tok short.** Impossible. |
| h=1, R6.69, f0.45 | 499 MB/tok | 472.6 | not needed | Target met with bytes UNCHANGED (+26 MB/tok headroom). L31 irrelevant. |

At h=0 the best L31 cut would predict 11.88→13.65 tok/s (DERIVED: x=397, B=xτ=816 MB/cycle,
wall=32.73+816·0.699/4.84=150.5 ms, tps=2.055·1000/150.5) — but the live A/B went the other way,
14.55→13.49 tok/s (MEASURED, `spec-pieces-ab.md:3-5`). **The frame over-predicts this lens's own byte cut by
2.8 tok/s and gets the sign wrong.** No L31 gain forecast built from this frame is admissible; the coordinator
must price L31 from the A/Bs, all of which are negative.

## §2 The single FACTS number that makes it impossible

`FACTS.md:144`: **x ≤ 174 MB/token at h=0**. L31's full measured range is −16% (piece split,
`spec-pieces-ab.md:5`) to +15% (5-iovec merge, 277→317 MB/tok, `merge-seq-ab.md:5-6`). The required −63% is
**4× the best L31 delta ever recorded, in a lens whose entire mechanism cannot change any other term in the
equation**. Corroborating kills at the target config: `SPLASH_PACKED_MERGE` 12.09–12.34 → 11.95/11.52 tok/s at
10.7 GB (69 `implementation_notes.md:330-339`); 5-iovec merged read 1,588 MB/s vs one contiguous `preadv`
3,270 MB/s (`70-sixteen-at-10gb/ideas/SHORTLIST.md:89-90`); `DEMAND_PIECE_BYTES` flat
(`demand-pieces-ab.md:42-45`); 16 KiB alignment padding waste 0.0224% (`SHORTLIST.md:96-99`). See also
`w1-L05-inte.md:20` and `w1-L31-arch.md:9-14`, which independently reach the same dead-list set.

## §3 Angles everyone missed

**3a. τ cancels entirely in the reachable regime — this kills more than L31.** With h=1 the equation becomes
`tps = 1000·R / (x·(1−f))` (DERIVED by substituting h=1 into FACTS.md:131-132). τ disappears: at fixed x, f, R,
raising commit tokens per cycle changes nothing. So in the only regime that can reach 24.4, the whole
"more committed tokens per byte" family (L10–L16) has **zero leverage**, and so does L31's read-count story.
Only x, f and R survive. The coordinator's stack forecast must not charge those levers twice.

**3b. The piece-split A/B is a live falsification of the frame's byte-only model — and a warning to other
lens forecasts.** FACTS.md:20-26 already records that the flags-OFF fit fails the flags-ON points and that D23
realised only half its predicted gain. `spec-pieces-ab.md:3-5` is the cleanest example: bytes fell 11–16% and
tok/s *fell* 5–7%. Read count/size therefore carries a real time cost the frame omits. Consequence: the
"−12.4% unused prefetch → 13.2 tok/s" lever (FACTS.md:142) is priced with the same byte-only rate and is
probably over-predicted too. That is a cross-lens correction, not an L32 rescue.

**3c. L31 may be actively destructive once h>0.** Merging makes individual reads larger and later; raising
h requires the SSD to be busy during a fixed-compute window and the read→compute dependency chain to be
restructured (w1-L33-inte.md:13-17). Longer, coalesced reads risk re-opening idle gaps, i.e. attacking h —
the one variable the frame says is worth 32.73 ms/cycle. Nobody has measured this interaction; the only
merge A/Bs were taken at h≈0, where the harm is invisible. If a future lens proposes merging again, require
an SSD-busy% trace *with* the overlap stack, not just an MB/token count.

**3d. There is no offline way to reprice L31 at 10.7 GB.** `routes.jsonl` carries routes/slots but no
read start/finish (FACTS.md:101-102); the `SPLASH_EXPERT_SLOT_TRACE` that does (FACTS.md:148-149) has saved
traces only at 15 GB (FACTS.md:109; `SHORTLIST.md:94` used a 107,040-read 15 GB trace). Generating a
10.7 GB per-read timing trace needs a live model run — forbidden at this stage. So the coordinator cannot
fit the missing read-count term offline; the negative live A/Bs are the entire evidence base.

## §4 Idea records

None. Per LENSES.md §Output, zero ideas is the valid answer here, for the reasons in §§1-3: every L31
mechanism at the target config is MEASURED-dead, the lens's only equation term (x) cannot close the required
gap in any regime, and in the regime where 24.4 is reachable x does not need to move at all. A "single
contiguous packed read" (w1-L31-arch.md IDEA 1) is the one steelman — its changed condition is 3,270 vs
1,588 MB/s — but even at neutral bytes it is worth +0.03% tok/s (read count has no model term), and its
observed byte penalty (−10% to −35% in the A/Bs) dominates. It is killed offline; do not schedule it.

## §5 Recommendation to the coordinator

Drop L31 from the stack forecast entirely (contribution 0, band [0,0]). Spend the saved slot on the h lever
and on measuring SSD busy% at 10.7 GB: FACTS.md:145-149 says that is where the missing 4.1 tok/s lives, whereas
L31's best case is 4 MB/token short even after h and R are granted. If L31 bytes ever enter a forecast, price
them with the measured A/B ratio (−16% bytes → −7% tok/s), **not** with the frame's 0.142 ms/MB rate.
