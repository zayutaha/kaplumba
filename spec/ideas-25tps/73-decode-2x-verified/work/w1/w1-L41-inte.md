# L41 — sampling preset → acceptance / τ — integrator stance

Read: `FACTS.md`, `LENSES.md`, `WORKER-RULES.md`, `spec.md`, the four other L41 reports
(`w1-L41-{arch,lite,phys,cont}.md`), `w1-L15-inte.md`, `w1-L12-inte.md`, `w1-L17-inte.md`, `w1-L42-inte.md`.
Engine source read-only at `/Users/zayaantaha/.kaplumba/dev/wt-59-t4i` and `~/.kaplumba/bin/splash-chat`.
No model run, no build, no writes outside this report.

**Headline: L41 has no multiplicative contribution inside the planned overlap stack. Its only surviving
pairing is with byte cuts (positive cross-partial), and that is worth <+0.05 tok/s. Its pairing with the
overlap lever h is a *substitute* — implementing h=1 makes every L41 τ lever exactly worthless.**

## Integrator finding 1 — the frame decides which pairs multiply

`tok/s = 1000 / ( G(1−h)/τ + MB/token·(1−f)/R )`, G = 32.73 ms, f = 0.301, R = 4.84 GB/s
(`FACTS.md:128-131`). Written per token this is `1000/(term1 + term2)` with `term1 = G(1−h)/τ`
(GPU+host fixed work; **the only term τ can shrink**) and `term2 = MB/token·(1−f)/R`
(bytes; **the term L1–L9/L13/L30/L4 and f act on**). Using `τ = 2.055`, `MB/token = 472.6`
(`FACTS.md:14-15`), computed offline (python3, output shown in full):

| config | term1 ms/tok | term2 ms/tok | tok/s | with τ +0.6% (spec 21's only measured L41 gain) |
|---|---|---|---|---|
| BASE | 15.93 | 68.25 | 11.879 (measured 12.19, `FACTS.md:12`) | 11.893 (**+0.014**) |
| h = 1 | 0 | 68.25 | 14.651 | 14.651 (**+0.000**) |
| −12.4% bytes | 15.93 | 59.79 | 13.207 | 13.224 (**+0.017**) |
| Belady 254 MB/tok | 15.93 | 36.68 | 19.008 | 19.042 (**+0.034**) |
| h=1, R=6.69, −12.4% | 0 | 43.26 | 23.118 | 23.118 (**+0.000**) |

- **Complement (multiply): L41 τ × byte cuts.** `∂²(tok/s)/∂τ∂term2 > 0`: as bytes fall, term1 becomes a
  larger share of the remaining time, so the same τ gain grows (0.014 → 0.034 tok/s). Real, but negligible.
- **Substitute (cancel): L41 τ × overlap h.** `h→1` deletes term1, so τ has *zero* effect. `FACTS.md:138`
  already prices h=1 at 14.7 tok/s; a plan that includes h=1 must not also credit L41 in R6 (double-count).
- The byte requirement for 24.4 falls only from 174 MB/tok (τ=2.055) to 227 (τ=4 cap), computed from
  `1000/24.4 − G/τ`: −63% → −52% vs BASE. Both are **below** the oracle-replacement floor 254 MB/tok
  (`FACTS.md:37-38`), and at h=1/R6.69 the requirement is 392 MB/tok with τ irrelevant. So L41 can never
  be the path; it can only slightly relax the byte bar in a no-overlap fallback.

## Integrator finding 2 — what today's shipped stack does that blocks L41

1. **The preset is already baked into q.** `SPLASH_DRAFT_MATCH_SAMPLER=1` (`splash-chat:37`) makes the draft
   apply the same T=0.7 / top_p=0.8 (`sampling.metal:1450-1460`); top_k=20 is inert because there are only
   16 candidates (`w1-L41-arch.md:11`). "Align q to the preset" is shipped; the leftover +0.6% is killed
   (`w1-L41-phys.md:59`, `FACTS.md:115`).
2. **Presence 1.5 is a one-way tax.** `SPLASH_DRAFT_MATCH_PENALTIES` is absent from `splash-chat:25-48`;
   turning it on cut acceptance 0.550→0.508 (`w1-L41-phys.md:60`). The 4-turn metric therefore drifts p
   away from q and no exact fix changes p.
3. **Hard τ cap 4** (`VerifyBudget.hpp:77`, parsed at `VerifyBudget.cpp:115-124`) ⇒ perfect q still gives
   ≤23.8 tok/s (`w1-L41-lite.md:31`).
4. **The ON width chooser is labelled "(not exact)"** (`Runtime.cpp:2732`), and its confidence feature is
   T=1 over all 16 candidates *before* top_p and before penalties (`sampling.metal:1342-1351,1397-1398`).
   At this preset the acceptance model is therefore miscalibrated exactly where the preset is most active;
   the built exact alternative costs +4.9% rows offline (`w1-L15-arch.md:26`).
5. **"Re-fit the cost model at 10.7 GB" is NOT a changed condition.** `VerifyBudget::observe` fits a+b·rows
   from *measured wall milliseconds* (`VerifyBudget.cpp:218-241,189-205`); it already adapts. Only the
   acceptance *feature* (item 4) and per-row *union bytes* are unpriced. The seed table is from 12 GB/4 GB
   configs (`VerifyBudget.cpp:17-25`), not 10.7 GB — a seed, not the live fit.

---

### IDEA 1 — Preset-nucleus candidate mask for multi-candidate verify (L41 × L10)

- lens / stance: L41 / integrator. Pair the preset's *free* nucleus with user-decision-20 multi-candidate
  verify: L10 supplies the RRSw rule and the sibling-row byte accounting; L41 supplies which candidates
  are worth a row. This is the only surviving L41 pairing that can change τ at fixed row count.
- mechanism: The target sampling kernel already computes the admitted top-p/top-k nucleus per row
  (`sampling.metal:593-631`, `record.end` at `:541,590`). Persist the previous verified row's admitted
  ids (~20/lane, read-only ring, as in `w1-L41-lite.md:46-54`). At the next cycle's draft selection, build
  the multi-candidate verify set from the 16 ranked candidates (`ExecutionGeometry.h:46`) intersected with
  that nucleus proxy, and feed the set to the same accept path. Acceptance reads q by `sparse_lookup`
  (`sampling.metal:1654-1657`) and p from `target_rows[accepted].draft_probability` (`:1658`); write the
  q actually drawn into `draft_probs` (`:1511-1516`) or the rule is wrong. DFlash weights, p and the
  preset are untouched.
- exact because: RRSw/speculative sampling is distribution-exact for any proposal and any candidate set,
  provided the residual `(p−q)₊/Z` uses the same q (`FACTS.md:77`, `sampling.metal:693-697,763-769`).
  The mask is a pre-cycle function of *already observed* target output (history), never of this cycle's
  draws; it selects which candidates get tested, it does not delete mass where p>0. Greedy lanes and the
  preset are unchanged. **Must verify q is drawn from the same buffer the accept kernel reads**, else KILL.
- memory delta: +≈20 uint32/lane (≈160 B) ring; **0 MB** at the 10.7 GB ledger scale (`FACTS.md:50-62`).
- gain arithmetic: τ cap 4 (`VerifyBudget.hpp:77`); spec 68's oracle top-16 proofreader reached τ=3.901
  at W=5 → 22.67 tok/s @15 GB (`68-draft-proofreader/evidence/t3/t3-report.md:6,50`, via
  `w1-L41-cont.md:29`), an unattainable ceiling. Optimistic 10.7 GB frame case: τ 2.055→3.9 with MB/token
  **unchanged** at 472.6 → 13.05 tok/s (+0.87, DERIVED from `FACTS.md:14-15,128-131`). To hit 24.4 at
  τ=3.9 needs MB/token ≤225.7 (−52.2%, DERIVED), below the Belady floor 254 (`FACTS.md:37-38`). Sibling-row
  union bytes are **NOT FOUND**; if they raise MB/token, even +0.87 vanishes. Not a 2× path.
- dead-list check: closest = spec 21 drafter–sampler alignment KILL +0.6% τ (`FACTS.md:115`;
  `w1-L41-phys.md:59`) and tree/sibling verification KILL "+30% bytes for +10–15% acceptance"
  (`FACTS.md:117-119`). Changed condition: those changed q *values* or verified *all* siblings; this
  changes which candidates get a row, using a nucleus the sampler computes for free (spec 21's stated
  limit was "stored q not reproducible" — `w1-L41-lite.md:71`), and must pay its own byte-union cost.
  The cap-4 and oracle ceilings are unchanged, so this is a cheap kill-shot, not a revived path.
- cheapest offline test: no model. Join `draft_reference.bin` (3,154×7×16 ids/logits/q,
  `draft-proofreader/index.json:21-30`) to `chunk-00000.bin` target top-32 p; use previous cycle's top-32
  as the nucleus proxy, simulate accept+residual for masked and unmasked candidate sets, report τ and
  accepted/verified. On `routes.jsonl` (592 cycles × 48 layers × 8 rows × 11 routes, `inverse`=slot;
  `FACTS.md:101-102`) count the distinct (block,expert) union per candidate set. Sabotage: mask=all must
  reproduce baseline τ exactly; mask=one fixed token must reduce τ; recording q but drawing q′ must fail
  a brute-force distribution test. Kill if τ does not rise or union bytes rise faster than τ.
- confidence: **low** — exactness provable and test cheap, but the oracle ceiling is below 24.4 and the
  byte-union cost is unmeasured.

### IDEA 2 — Byte-priced, pre-cycle-measurable verify width (L41 × L13/L1, extending arch Idea A)

- lens / stance: L41 / integrator. Pair L41's *exactness* problem with L13/L1's *byte* signal. The width
  chooser is both miscalibrated in acceptance (finding 2.4) and blind to per-row union bytes; fixing both
  at once is the mechanism that recovers the half of a τ gain that D23 lost to arena churn.
- mechanism: In `draft_select_dflash` (`sampling.metal:1354-1534`), build a second **best-first**
  predecessor chain from the existing 16×16 edge table so the confidence vector is a function of draft
  weights + anchor only — fixed before any proposal is drawn (`w1-L41-arch.md:31-39`, IDEA A). Feed that
  vector to `VerifyBudget`'s row chooser, but price a row by its *predicted expert-union miss bytes* from
  the current arena (`blocks[].slot`, `ExpertStore.cpp:2401`; per-row 11 routes in `routes.jsonl`) instead
  of the current time-only a+b·rows fit (`VerifyBudget.cpp:189-205`). Keep the online time fit as a floor.
  Byte-cut stages (L4/L30/L1) then automatically widen the width; greedy lanes and q unchanged. **Do not
  duplicate arch Idea B** (actual-q feature): that changes the acceptance input, this changes the price.
- exact because: with best-first confidence the chosen width N is measurable w.r.t. pre-cycle information
  (draft weights, anchor, arena state), so verifying a prefix stays exact — the stopping-time condition
  in `VerifyBudget.hpp:43-46,125-132` and commit `0d2754e`. Accept `u·q<p` and residual are unchanged
  (`sampling.metal:1649-1672`); p, q, temperature, penalties and greedy lanes untouched.
- memory delta: +7 floats/lane (28 B) for the second confidence array + reuse of the route scratch;
  **0 MB** at the 10.7 GB ledger scale.
- gain arithmetic: D23's τ gain was predicted +0.76 but realised +0.39 tok/s (`FACTS.md:26`); recovering
  the lost half is **+0.37 tok/s** at most (DERIVED). spec 21's aligned-q +0.6% τ is +0.014 tok/s in the
  frame (DERIVED from `FACTS.md:131`; table above). Total ≤+0.4 tok/s → ≈12.6, inside the ±0.2–1.0 spread
  (`FACTS.md:12`). Inside h=1 the whole gain is **0** (finding 1). The width is still capped at 4
  (`VerifyBudget.hpp:77`), so this cannot reach 24.4.
- dead-list check: closest = verify-width sweep "all rows −38% tg/s" (`FACTS.md:119`) and cost-min per-cycle
  width 1.55% REJECTED (`70-sixteen-at-10gb/ideas/SHORTLIST.md:45-50`); `SHORTLIST.md:70-81` unit-tested
  sequential sampled exactness. Changed conditions: (a) A4 exactness (`spec.md:15,74-75`) plus the source's
  own "(not exact)" label (`Runtime.cpp:2732`) create a compliance requirement the width sweep did not
  have; (b) the width's price is wall-ms only (`VerifyBudget.cpp:218-241`) with seed from 12/4 GB
  (`:17-25`) — per-row union bytes at 10.7 GB are a new input. If offline shows union bytes vary <5%
  across candidate row sets, (b) fails and this rejoins the dead list.
- cheapest offline test: no model. Replay `routes.jsonl` at 2362 shared slots (`FACTS.md:53,91`) with
  `draft_reference.bin` accepted labels: for each cycle enumerate candidate row subsets, compute each
  subset's distinct-(block,expert) demand bytes and expected accepted tokens; fit a byte price and run both
  choosers. Require strictly more accepted per MB at fixed rows. Sabotage: set all union bytes equal and
  confirm byte-priced ≡ time-priced; feed sampled-path confidence into the "pre-cycle" vector and confirm
  a static dependency audit fails; force all-experts-resident and confirm the byte term vanishes.
- confidence: **low-med** on mechanism (0 MB, source-backed, offline-falsifiable), **low** on gain
  (≤+0.4 tok/s; 0 in the h=1 stack).

## Bottom line

Send **neither** record to the 2× forecast. L41 is a precision/compliance lens: 0 contribution if the plan
uses h=1 (it cancels), at most +0.4 tok/s if it does not. The only way L41 helps 24.4 is indirectly — byte
cuts raise the value of τ, and Idea 2 makes the width respond to byte cuts instead of leaking the gain to
arena churn — but that is a small multiplier on other lenses' work, not a path of its own. Do not credit
either idea in R6; if A4 enforces exactness, retain Idea 2 as a compliance fix and budget +4.9% rows for
the gated alternative instead (`w1-L15-arch.md:26`).
