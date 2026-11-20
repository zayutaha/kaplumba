# Verified ideas shortlist — spec 70

Only ideas that PASSED a small CPU-only test appear here. Every entry has a MEASURED number, exact test,
and a sabotage that failed as expected. Nothing here has been built into the engine or run with a model.
Full agent reports: `LOG.md`.

---

## VERIFIED — host: generation stamp instead of sort+unique in `prepare()`

- **Source claim confirmed** at `MetalBackend.mm:1118-1137` (the idea agent cited stale lines 1193-1212,
  which are `encodeSpin`). `prepare()` builds `bound` (one pointer per buffer binding over all dispatches),
  sorts it, uniques it, then copies survivors into `retainedAllocations`, bumping atomic refcounts each time.
- **Change:** add a monotonically increasing command sequence and a `lastPreparedSequence` stamp on
  `MetalAllocation`; walk bindings once, push each allocation on first sight in this command. Same unique set,
  O(n) instead of O(n log n), no temp vector, no repeated refcount churn.
- **Test (CPU-only, verifier v9):** 16k synthetic pointers, ~200 distinct allocations across 1600 dispatches,
  5 runs × 1000 iterations, median:
  | method | ns/command | µs/step | ns/binding |
  |---|---:|---:|---:|
  | sort+unique+copy | 275,029 | 275.03 | 17.19 |
  | generation stamp | 5,074 | 5.07 | 0.32 |
  Saving **270 µs/command (98.2%)**, ~5.4× the 50 µs bar. Output sets identical (200 allocations, checksum 20100).
- **Sabotage:** forcing the generation counter to stall every 5th command collapsed the set from 200 to 0;
  assertion failed as expected. Implementation invariant: the generation must be monotonic, never reused —
  a stale-stamp collision silently drops allocations from `retainedAllocations`.
- **Caveat:** synthetic workload. The real `bound` size on a decode command is not yet measured; the gain must
  be re-confirmed on a real graph (GPU/model run) before shipping. No quality risk: output set is identical.
- **Verifier session:** `ses_e07321eb3ffeNOSN17LBSmicPQ`, report in verify70/v9/out/result.md.

---

## REJECTED after small test — released-prefill arena growth (memory-layout idea 1)

- Mechanism test PASSED arithmetically: with `configured == hardBudget`, current `decodeLimit` = 10,700,000,000
  (no growth) vs proposed 11,773,741,824 (H + 1 GiB, under the 18.75 GB cap); sabotage `released=0` collapsed
  both to H.
- **KILL for our config:** the neutralization only bites when the launcher passes an explicit
  `--max-memory <automatic`. The measured 10.7 GB baseline (spec 69 `t9/tenGB`) had
  `configured_memory_limit_bytes = 0`, so the patch changes nothing there. Peak-footprint/swap impact also
  unmeasured. Verifier: `ses_e0733620fffeTCzGp7V5riFY4p`, report in verify70/v3/out/result.md.

---

## REJECTED after small test — cost-min verify width per cycle (prior-negatives idea 2)

- Offline on all 3,154 spec-68 cycles with T(W) from spec 68 and τ from T7: cap-W=4 baseline 49.18 ms/token
  vs cost-min 48.42 ms/token = **1.55%**, below the 3% bar. Cost-min picks W=2 on ~20% and W=3 on ~80%,
  never W≥4; auto already runs ~2.28 rows/cycle, near the cost optimum. Bytes do not increase.
- Sabotage (force W=8) gave 63.85 ms/token (+31.9%), so the metric is live and the KILL is not vacuous.
- Verifier `ses_e07324fd7ffe6nQK5RrbXatoMw`, report in verify70/v10/out/result.md.

---

## CONDITIONAL — skip unused verify rows in dense projections (dense-kernels idea 2)

- **Distribution verified PASS (not the wall-clock win):** pooled 1,859 real `auto` decode cycles from three
  committed traces: `verifyRows` 1→513, 2→795, 3→315, 4→107, 5→42, 6→12, 7→13, 8→58; mean **2.32**;
  **96.88%** of cycles below 8. `rows_skipped/32` = 17.7% (2.66 ms of a 15 ms dense budget by arithmetic,
  ~17.7× the 1% gate). Sabotage (count only `verifyRows==8`) dropped headroom to exactly 0.0 — metric is live.
- **Why only CONDITIONAL:** the dense kernel is weight-bound and computes full tiles at fixed cost
  (`gguf_linear.metal` states padding rows are computed and discarded). The 17.7% is an upper bound on ALU
  work, not wall-clock. A DRAM-cold GPU A/B (with the L2-thrash methodology from reference-mining idea 4) is
  required before implementation; if tile cost is fixed, kill on that measurement.
- No memory or quality impact: kept rows are independent and summation order is unchanged.
- Verifier `ses_e0731f77affeYtgu9oNCW7oUKF`, report in verify70/v11/out/result.md.

---

## VERIFIED (correctness + relevance) — sample/accept only R verify rows (sampler idea 5)

- 1e6 synthetic draws (fixed seed), 8-row path vs R-bounded path for R∈{1,2,3,4,5,8}: **0 token mismatches**,
  bit-identical output distributions, including when `remaining < R`. Reason: `retained = min(accepted+1,
  remaining)` with `remaining ≤ R` means rows past `R-1` cannot be committed.
- Sabotage (bound to R-1) changed output in every case: 1,000,000 / 724,089 / 524,002 / 379,299 / 273,999 /
  103,966 mismatches for R=1/2/3/4/5/8 — the test is sensitive.
- Relevance: production launcher does NOT disable adaptive sampled rows (`splash-chat:37`, `--verify-rows auto`
  at :75); default cap 4 (`VerifyBudget.hpp:77`, `Runtime.cpp:2755-2757`), so R<8 in **100%** of sampled cycles
  (dataset histogram: {2:350, 3:1370, 4:1434}). Even with cap 8 it would be 89.44%.
- Speed gain NOT measured (CPU-only verifier). Needs a GPU A/B before shipping; no quality risk established.
- Verifier `ses_e07327f7dffejD769GX5ptGPmp`, report in verify70/v8/out/result.md.

---

## CONDITIONAL/REJECTED — packed expert-major file (file-cache idea 2)

- Mechanism VERIFIED: real index has 24,576 experts (73,728 projections); current layout has **0/24,576**
  merge-eligible (gate→up gap 276–452 MB), simulated expert-major has **24,576/24,576**. Sabotage mis-ordering
  collapses to 0. Microbench: 3 far preadvs 2,163 MB/s, 1 contiguous preadv 3,270 MB/s (1.51×).
- **But the implemented merged path uses 5 iovecs with padding gaps and measured 1,588 MB/s — 0.73×, SLOWER
  than today.** A repack alone is not a win; a new gather/deinterleave strategy must be designed and measured.
- Verifier `ses_e0733c853ffe1Q0oKDAN6UhC4k`, report in verify70/v1/out/result.md.

## REJECTED after small test — within-cycle read dedupe and slot alignment padding

- Dedupe: real `SPLASH_EXPERT_SLOT_TRACE` (107,040 reads). Naive trace `cycle=0` grouping shows 23.2%
  duplicates but it is a prefill artifact; correctly grouped, duplicates = **0.00%**. Perfect-dedupe ceiling
  0.48%, gate 10%. Sabotage live (23.21%→0 / 93.65%).
- One-alignment-per-slot: reproduced all 48 real pool sizes; current 16 KiB region padding waste
  1,943,552 B / 8.67 GB = **0.0224%** (gate 1%); best variant saves 0.0200%, slot-major would ADD 26.9 MB.
- Verifier `ses_e07333625ffdquPMZi3M6lZbtJ`, report in verify70/v4/out/result.md.

## REJECTED after small test — cycle-phase victim predictor (cache idea 1)

- Real trace `evidence/t3/oracle/routes.jsonl` (28,416 events); simulator reproduced LRU 53.0413% and
  Belady 74.1587%. Sweep P∈{24,48,53,96,144}: evict-MAX **10.74%**, evict-MIN **53.12%** — best 2.83pp
  below the 56% gate; no P has any effect.
- Reason: `lastLoad + P` adds a constant to every slot, so the ranking is unchanged — mathematically inert.
- Verifier `ses_e07330753ffea2NvrEjdbjBETo`, report in verify70/v5/out/result.md.

## REJECTED after small test — verification acceptance levers (verify-acceptance ideas 1/3/4)

- At W=8 baseline τ=3.1394: accepted-mass k_i best 3.139375 (uniform is optimal, 0.00%); value-a-row
  reward best 3.139375 at w=0 (w>0 is −0.03%); q^β best 3.139493 at β=0.6 (+0.0038%, flips sign with seed).
- Cause: level-1 acceptance and multi-candidate lift saturate by k=4 (draft support ≤9 tokens).
- Exactness self-test PASS; residual sabotage FAIL as expected. Verifier `ses_e0732df01ffeY8NtuHE76Yl78W`,
  report in verify70/v6/out/result.md.

## REJECTED after small test — SSD need-by deadlines / spec→demand promotion

- Real trace `36-late-read-trace/evidence/t3-trace.csv.gz` (848,116 rows). Spec bytes admitted with <1 ms
  life = 58.7% at issue but **0.0000% under the flat 100 ms deadline** (p1 life = 91 ms) — deadline never binds.
  Bytes cancelled then re-read as demand = **0**. Idea 1 saves 2/191,672 pieces (0 tok/s); idea 2 saves 0
  bytes. Oracle ceilings contradicted by spec 46/39.
- Sabotage live: invert need-by priority 48.39→120.58 MB/cycle; invert Demand>Speculative 33.20→66.01 ms/cycle.
- Verifier `ses_e0732ab9effeM4vWvoAnVMMtNK`, report in verify70/v7/out/result.md.

## REJECTED after small test — demand reads bypass page cache (file-cache idea 1)

- Predicate confirmed (`ExpertStore.cpp:1874`, `WeightSource.cpp:118-127,153-166`), but the engine's read-ahead
  is only 1 block ahead (`ExpertStore.cpp:3461,3513`), so warmed pages are consumed by the very next demand
  with no intervening demand step. Replay on real `routes.jsonl`: "warmed resident at demand" delta = **0**
  under both policies at every cache size; overall demand hit rate +0.118 pp at the measured cache cap but
  **−16.3 to −34.2 pp** at larger caps. C harness: F_NOCACHE on warm pages 0.052 ms vs cacheable 0.055 ms —
  no lost hits to protect. Gains only appear with hypothetical 2-block lookahead + oracle predictor.
- Sabotage flipped deltas as expected. Verifier `ses_e07338ba8ffeSX7naHM4BB25sg`, report verify70/v2.

## REJECTED after small test — idle refill (idle-refill idea 1, spec 70 I3)

- LRFU/recycler simulation with real `vote()/lowestScore()/touch()/claim()` and lend/shrink+restore formula:
  primary config (2,362 slots, N=64) gives **+0.012 pt** first-64 hit; 5-seed mean **−0.002 pt**; best anywhere
  (N=512, 8× byte budget) **+0.598 pt** — far below the 3 pt gate.
- Mechanism falsified: in the best regime the inverted-vote sabotage gives the SAME +0.598 pt as real refill,
  so the gain (such as it is) comes from re-populating free slots, not from `vote=true` scoring. Real R0 gap
  (−6.9 pt) is therefore NOT closed by this design.
- Verifier `ses_e0730056affeEpPF1EWMr3qqfn`, report verify70/v13/out/result.md.

## REJECTED after small test — zero-remainder type-ahead (prefill ideas #1 in two agents)

- CPU-only tokenizer test (real tokenizer files, no weights/GPU): for 6/6 strings `tok(partial + template suffix)`
  is NOT a prefix of `tok(final render)` — divergence exactly where the partial puts `<|im_end|>` but final puts
  the next content token. The kept lane would release on mismatch, which is why the server strips the suffix.
- `cut_before_last_word` never yields full text; measured remainder over 21 pause points: **min 10, max 11
  tokens, never 0** (last word + 9-token generation suffix). Zero remainder only in the degenerate
  prefetch==final case (not type-ahead). SPLASH_SPLIT_INVARIANT is a kernel flag, not a tokenizer gate.
- Sabotage (extra `<|im_end|>`) broke the degenerate equality — test is sensitive.
- Verifier `ses_e07258fd0ffeST2iMvWBe54D6Y`, report verify70/v14/out/result.md.

---

## VERIFIED (memory, not speed) — right-size prefill scratch to real command rows

- CPU arithmetic on current worktree code with production config (staged MoE tile, 4 group chunks, 2048 draft
  context): rows=128 → rows=5 reduces combined prefill scratch peak from 783,515,648 B to 241,451,008 B,
  i.e. **−542,064,640 B (516.95 MiB)**; all sizes remain 16 KiB-aligned; no kernel requires 128 rows
  (`gguf_linear.metal:331` uses `p.rows` and past-tile simdgroups skip).
- Model validated against real status: harness 747.22 MiB vs reported `shared_prefill_bytes` 788,807,680
  (752.3 MiB) — 0.67% gap (omitted constant linear scratch).
- Sabotage `rows=1` failed with `BOUNDS FAIL: Hidden0 ... needs >=25600 B for the 5-row command` — test is live.
- Caveat: no speed claim; earlier pre-spec-49 code yielded only ~245 MB. Resting/peak footprint reduction only.
- Verifier `ses_e0720bedeffeFSwiVlEmTtg6tc`, report verify70/v15/out/result.md.

## UNVERIFIED throughput (τ PASS only) — resident-expert self-drafter — possible KILL

- Offline on spec-68 data: τ(DFlash)=2.84 → τ(q_res)=**5.53 (1.94×)** at W=8, gate ≥1.3×. Full target
  distributions exist at all 7 depths (MEASURED); exactness self-test PASS (1.1e-13); T7 sabotage FAIL (0.17).
- q_res was MODELLED as (1−ε)·p + ε·DFlash with ε=0.79×(1−coverage), calibrated from prior MoE error;
  break-even calibration error κ≈1.8×. Random resident set collapses gain 1.94×→1.31× — gain comes from the
  frequency-skewed hot set (59.7% router mass vs 11.9% random at 2,362 slots).
- NOT settled: the 1.94× is τ (tokens/cycle) with a modelled q_res — NOT tok/s. The drafter's own step-time cost
  was never counted: ≥8 extra resident-only forwards at block 8, spec's KEEP gate is projected ≥22 tg/s and
  "can one forward be <15 ms?" is open (`splash-self-draft-resident/spec.md:28-31,41`, `plan.md:8`).
  Prior phase-2 KILL recorded at `ideas-25tps/README.md:9`. Treat as possible KILL until an engine probe exists.
- Verifier `ses_e0716092fffenzDdZJniJwGC3w`, report verify70/v16/out/result.md.

---

## VERIFIED (necessary condition) — type-ahead d≥33 tokenizer gate

- CPU-only tokenizer test with real `tokenizer.json` + `chat_template.jinja` (no weights/GPU): **4/6** realistic
  strings admit a cut with exact token-prefix equality AND remainder ≥33 (gate ≥4/6 → PASS); long prompts give
  37–54 token remainder; two short one-liners physically cannot reach 33. Sabotage (inject `<|im_end|>`) broke
  prefix equality 6/6 — test is live. Token IDs match v14's 9-token suffix byte-for-byte.
- This verifies only the NECESSARY tokenizer condition; the bitwise numerics and 8.2× TTFT are native-kernel
  results not re-measured here. Verifier `ses_e06f8928dffeREKJpUKEE7422g`, report verify70/v18/out/result.md.


## REJECTED after small test — IQ3_S scale de-duplication (Xdecode-04 idea 1)

- Scale copies ARE 100% identical (609,792/609,792 genuine IQ3_S groups), dequant unchanged by construction,
  sabotage (flip one nibble) detected 3,3,3,3 → 3,2,3,3. But whole-shard byte reduction is only **2.56%**
  (4.10% even with the proposed 16→12 B/group repack — which is bit-infeasible: 4 words hold 108 real bits,
  12 B = 96 bits; true ceiling ~13.5 B/group). Only 14.1% of the shard is IQ3_S (IQ4_NL 35.9%, IQ3_XXS 21.3%,
  IQ2_S 21.0%). On disk GGUF already stores one scale nibble/group → SSD read path sees 0% reduction.
- Verifier `ses_e06fead4cffev6VGIFCmdp2Z9P`, report verify70/v17/out/result.md.

