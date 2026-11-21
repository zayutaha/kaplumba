# L11 / archaeologist — expert-aware tree shaping: what is half-built in the engine, and what it would do at 10.7 GB

Scope: L11 = choose verify "tree nodes" (rows / proposal positions) by their marginal expert-miss cost.
Stance: archaeologist — find mechanisms that are half-built, flag-gated off, or tuned for 15/12 GB in
`/Users/zayaantaha/.kaplumba/dev/wt-59-t4i`, and price them at the shipped 10.7 GB config.

**Headline finding.** The engine's row selector is already a learned acceptance/cost optimiser, but its
cost side is *count-only*: `VerifyBudget::costs(lanes,constrained)` returns one vector `costs[R]` indexed by
**total rows**, fit online by weighted least squares on whole-cycle wall time
(`runtime/model/VerifyBudget.cpp:189-205`, `observe` `:218-241`). It cannot tell two equal-row-count row
sets apart, so it is not expert-aware. Two genuinely expert-aware, flag-gated-off mechanisms exist next
to it (`SPLASH_VERIFY_SEQUENTIAL_SAMPLED`, `SPLASH_EXPERT_PREDICTOR_ADMISSION` +
`ExpertCandidateSelector`), and one cost prior is tuned for the 12 GB config. None is set in the shipped
`ENGINE_ENV` (`~/.kaplumba/bin/splash-chat:25-45`). All are cheap to test offline; all have a small ceiling
because the shipped verify width is already only ~1.31 drafted rows/cycle (FACTS §Baseline).

**Own measurement (MEASURED, new — no model loaded).** Streamed all 28,416 `routes` events of
`spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` with stdlib python. `selected` holds
top_k=10 experts per row (plus sentinel 512). Per active row position, distinct experts NOT already
selected by an earlier row (= marginal union cost; the byte price of that tree node):

| row position r | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| mean NEW distinct experts/layer | 10.00 | 6.14 | 5.35 | 5.05 | 4.20 | 4.13 | 3.98 | 3.70 |
| of its 10 experts, reused by NEXT cycle's anchor (same block) | 3.02 | 2.62 | 2.35 | 2.07 | 2.14 | 1.98 | 2.06 | 2.16 |
| events with this row active | 28416 | 24576 | 13008 | 7200 | 4800 | 3024 | 1968 | 1296 |

Caveat: that trace's `inverse` field is a 2 GiB **oracle** arena (header `limit_bytes:2147483648`; 0
`kNoSlot` among active rows; 626 distinct slots), so it measures expert *union*, not live arena misses.
Misses are approximated below with the FACTS §Baseline aggregate hit 52.0% and read size 2.405 MB
(`source_read_bytes`/reads, FACTS §Model shapes). `verify_rows` mean in this trace is 2.97 rows/event
(vs 1.31 drafted rows/cycle in the t9 BASE run) — different capture, do not mix per-cycle counts.

---

### IDEA 1 — Turn on the dormant exact per-row stopping rule (`SPLASH_VERIFY_SEQUENTIAL_SAMPLED`)

- **lens / stance:** L11 / archaeologist (half-built, flag-gated off).
- **mechanism:** `VerifyBudget::sequentialRows` (`runtime/model/VerifyBudget.cpp:126-140`) and
  `sequentialThreshold` (`:142-148`) are fully implemented but off. Gate: `SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1`
  (read at `:99-100`); active only under `--verify-rows auto` (`Runtime.cpp:2722-2726`). It replaces the
  block-wide argmax with a per-lane stopping time: verify proposal i iff the running product of model
  acceptance probabilities from `confidence[0..i]` stays ≥ threshold = `(cost(2L)-cost(L))/cost(L)`, where
  `cost[]` is the online wall-time fit that **already includes this config's miss cost** (a cold expert
  makes the cycle slower and the fit learns it). Today's shipped config sets only
  `SPLASH_VERIFY_ADAPTIVE_SAMPLED=1` (`splash-chat:37`), which uses the count-based argmax. Change: one env
  line; no code, no new buffer.
- **exact because:** it is a stopping time of the draft's own information — never reads a later
  proposal, a target output, or this cycle's random draws (`VerifyBudget.hpp:125-139`); a prefix of the
  draft block is exact under rejection sampling (`VerifyBudget.hpp:44-46`, `Runtime.cpp:2752-2754`).
- **memory delta:** 0 MB (reuses `tables_[]`/`costs[]` and the `VerifyConfidence` buffer).
- **gain arithmetic:** one whole verify row's gross miss bytes (DERIVED, r1): `6.14 new experts/layer ×
  48 × 0.48 miss × 2.405 MB = 340.5 MB/cycle = 165.7 MB/token`; net of next-cycle reuse (2.62/10 of the
  row's experts come back) `×0.74 → 245 MB/cycle = 119 MB/token`, worth `119 × 0.142 = 16.9 ms/token`
  (FACTS §Baseline flags-ON marginal; 81.85 → 64.9 ms → ≈15.4 tok/s) — **hard ceiling** for deleting a
  row, and unattainable because deleting a row deletes an accepted token. Realistic: rejected rows are
  `1.31/cycle × (1−0.805) = 0.256/cycle` (FACTS); if the survival threshold trims half of them, saving
  ≈`0.128 × 245 = 31 MB/cycle = 15 MB/token = 2.2 ms/token` → **+0.3 tok/s** (DERIVED; trim fraction is a
  GUESS).
- **dead-list check:** closest = "verify-width sweep: more rows cost more than τ gains" (FACTS.md:119;
  spec-30 all-rows 9.02 vs prod 14.63 tok/s, FACTS §Speed relation) and "speculative admission isolation
  −3 to −13.5%, hit −7 to −11 pt, MB/cycle +9–44%" (`work/w0/w0-F8a-a.md:45`, README.md:36). Changed
  condition: those kills *add or isolate* rows; the sequential rule only shortens a prefix using the
  live cost table, and it has never been live-tested at 10.7 GB. Also note it is a different gate from
  the `adaptive sampled` flag that is on today.
- **cheapest offline test:** replay `~/.kaplumba/data/draft-proofreader/draft_reference.bin` (3,154 cycles
  × 7 positions × 16 candidates, raw logits + q) through `fit`+`sequentialRows` with `kPrior`, using a
  cycle cost table taken from the BASE log; count rows/cycle vs today's 1.31, then multiply by the
  MEASURED marginal-new-expert table above. No model.
- **confidence:** **med-low** — mechanism real, exact, zero memory, one flag; but the byte pool it can
  reach is only the ~0.26 rejected rows/cycle, so the gain is likely inside the ±0.2–1.0 tok/s spread.

### IDEA 2 — Price the verify rows with the dormant per-expert marginal-cost selector

- **lens / stance:** L11 / archaeologist (half-built, flag-gated off, and the only truly *expert-aware*
  cost machinery in the tree).
- **mechanism:** `VerifyRowsModel` carries one `costs[kCosts]` vector indexed by total rows
  (`runtime/ops/DraftSelector.hpp:44-55`; consumed by `addVerifyRows`, `Runtime.cpp:2758`). Replace/extend
  it with a per-position marginal-miss-byte table: MEASURED new-expert counts above, hit 52%, 2.405 MB/read.
  The engine already has the ranking primitive: `ExpertCandidateSelector::select`
  (`runtime/model/ExpertCandidateSelector.cpp:9-71`) merges per-row candidate lists, drops resident and
  in-flight experts, ranks by best rank then row count, and enforces a byte budget. It runs today only
  on two flag-gated paths: `SPLASH_EXPERT_PREDICTOR_ADMISSION`
  (`ExpertStore.cpp:3777, 2458-2486` — needs shadow checkpoints, `:3805-3807`) and the cold-score
  read-ahead path (`:2556-2577`). Change: feed the per-position marginal bytes into this selector and
  hand its ranking to `addVerifyRows` so it maximises E[accepted]/marginal-miss-bytes rather than
  E[accepted]/(a+b·R). The selector's "skip resident/in-flight" rule is exactly the live marginal-miss
  cost at 10.7 GB.
- **exact because:** any prefix/tree of verified rows is exact under rejection sampling (FACTS §Verify
  mechanics; L11 premise); the ranking uses only draft confidences plus the arena's resident/in-flight
  bitmap, both known before the target verify pass.
- **memory delta:** **+0 MB** if the table is derived from existing cost/route stats; **−256 MB arena**
  if the predictor-admission budget (`SPLASH_EXPERT_PREDICTOR_ADMISSION_BYTES` default 256 MB,
  `ExpertStore.cpp:3792`) is reused — that shrinks the arena from 4969 MB and must be counted against hit
  rate. Do not add both.
- **gain arithmetic:** re-pricing one row from position 1 (6.14 new experts) to position 3 (5.05) saves
  `1.09 × 48 × 0.48 × 2.405 = 60 MB/cycle = 29 MB/token = 4.2 ms/token` → **+0.5 tok/s** (DERIVED; the
  ability to swap positions without changing acceptance is a GUESS, and the prefix chain means positions
  cannot in fact be reordered — see notes). Hard ceiling is the wavefront-verify sim's 6.3% (`w0-F8a-a.md:19`)
  ≈ +0.8 tok/s.
- **dead-list check:** closest = D15 "sibling byte budget: union grows 2.09×"
  (`SIXTY_SHORTLIST.md:127`), "unconditional tree verify" and "free-rider branches +1–5%" (FACTS.md:116),
  wavefront verify (`:19`), and admission isolation (`w0-F8a-a.md:45`). Changed condition: all of those
  simulate a 15 GB / 93-slots-per-layer arena on a now-deleted trace (FACTS §Cache simulators:98); at
  10.7 GB the MEASURED curve shows later rows are 39–63% cheaper in new experts and only ~2.0–2.6 of
  their 10 experts return next cycle, so the byte price must be measured from the live arena, not the
  15 GB sim.
- **cheapest offline test:** use the MEASURED table above + `draft_reference.bin` acceptance to simulate,
  at 2362-slot LRFU replay over `routes.jsonl`, swapping which 1–4 positions are verified; count
  MB/cycle. KILL if <3% MB/cycle (i.e. <0.4 tok/s).
- **confidence:** **low** — strong mechanism, wrong shape: row choice happens in
  `DraftSelector::addVerifyRows` before routes are known and the verify chain is prefix-constrained;
  reuse erases ~20–26% of the saving; dead-list is heavy.

### IDEA 3 — Re-fit the verify cost seed / prior to 10.7 GB (tuned for 12 GB)

- **lens / stance:** L11 / archaeologist (tuned for a different config).
- **mechanism:** `kSeed` in `VerifyBudget.cpp:17-25` is documented as "the mean shape of Qwen3.8-Flash-Next's
  cycles (resident and **with 12 GB of experts**)" and Qwen3.6-35B-A3B's with 4 GB; the default prior
  (`VerifyBudget.hpp:86`) and the three `SPLASH_VERIFY_PRIOR=dflash|wide|fixed_high` presets
  (`VerifyBudget.cpp:85-96`, all off) set acceptance before any label. At 10.7 GB a row is more miss-heavy
  than the 12 GB seed assumes, so the cost term under-prices early rows for the first cycles. Change:
  regen `kSeed` from a 10.7 GB BASE cycle log; no env flag required.
- **exact because:** it changes only which exact prefix rows are verified; output distribution unchanged.
- **memory delta:** 0 MB.
- **gain arithmetic:** the seed is replaced by the online fit every `kRefitCycles=64` cycles
  (`VerifyBudget.hpp:63`, `VerifyBudget.cpp:266-267`), i.e. ~130 tokens out of 1377 in the 4-turn test.
  If mispriced rows in that window cost 10 MB/token, the whole-run gain is `10 × 130/1377 × 0.142 =
  0.13 ms/token` → **<+0.02 tok/s** (DERIVED, GUESS on the 10 MB). Negligible.
- **dead-list check:** no direct kill; adjacent "cost model" D28 is KILL (`SIXTY_SHORTLIST.md:132`), but
  that was a different cost model. Changed condition: none needed — this is a calibration, not a new idea.
- **cheapest offline test:** take BASE per-cycle wall times by row count, compare with `seed()` at
  `VerifyBudget.cpp:150-161`; if the residual is <5%, kill without any live run.
- **confidence:** **low** — correct archaeology, no practical gain; only worth bundling with IDEA 1.

---

## Archaeology notes (found, not promoted)

- `SPLASH_EXPERT_PREDICTOR_ADMISSION` (`ExpertStore.cpp:3777`, `:3789-3796`, `:3805-3822`) is a complete
  shadow-predictor admission path gated off, requiring `SPLASH_EXPERT_PREDICTOR_SHADOW_DIR` checkpoints
  and ≥256 MB of arena. It is about *which experts to admit*, not which tree node to verify, and the
  256 MB would have to come out of the 4969 MB arena (hit-rate loss). Not L11.
- `cold_score` read-ahead (`ExpertStore.cpp:2540-2577`) already calls `ExpertCandidateSelector` and
  "never removes the ones read ahead today" — it is active, and changes the resident set the verify
  rows see. It is L21, not L11, but it is the reason IDEA 2's "skip resident/in-flight" price is live.
- `SPLASH_LOOKAHEAD_CHAIN=router` is the default and was chosen at 15 GB (15.7 vs 14.6 tok/s) while
  costing "~20 MB/token more" from coarser routes (`ExpertLookahead.hpp:120-126`). At 10.7 GB those
  20 MB cost `20 × 0.142 = 2.8 ms/token` (DERIVED) — it could flip negative. L21/L40 territory, but it
  directly changes the marginal miss cost of every verify row, so the coordinator should price it.
- **Structural blocker for L11:** `addVerifyRows` runs on GPU from `VerifyConfidence` alone
  (`Runtime.cpp:2758`) and verify rows are a *prefix* of the draft chain (row i's attention context is
  draft tokens 1..i−1). Row order cannot be changed after drafting, and routes are not known at row-choice
  time. Any "expert-aware tree" therefore needs either a new predictor (costly, needs checkpoints) or a
  historical per-position price (IDEA 2) — which is why the realistic ceiling here is well under 1 tok/s.

Evidence commands used (read-only): `python3` stdlib streaming of `routes.jsonl` (28,416 events, 78 MB,
well under the 2 GB cap); `grep`/`read` of the files cited above. No model, build, git-mutating command,
or file outside this report directory was touched.
