# L15 (near-deterministic tokens verified cheaply) — archaeologist (half-built / flag-gated mechanisms)

## Headline

Engine archaeology finds exactly **one** half-built L15 mechanism: a complete, unit-tested **exact sequential row-stopping rule** that is flag-gated OFF (`SPLASH_VERIFY_SEQUENTIAL_SAMPLED`, default 0), while the shipped config uses the global-argmax row chooser that a source comment itself labels "not exact" (`runtime/model/Runtime.cpp:2731-2732`). Enabling the exact rule is a **compliance fix, not a gain**: an offline replay on the saved 3,154-cycle draft dataset shows it verifies **+5% more rows** than the shipped argmax, i.e. ≈ −4% tok/s at 10.7 GB. Everything else L15 could propose (confidence truncation, width changes, free-rider branches) is already shipped or on the dead list. **Net L15 contribution to 24.4 tok/s ≈ 0; if exactness of the shipped argmax is challenged, L15 is a ~4% tax.** One idea record below (the flag), plus the exactness conflict escalated.

## What the archaeology found (all read-only, wt-59-t4i)

| mechanism | state | where | what it does at 10.7 GB |
|---|---|---|---|
| `SPLASH_VERIFY_ADAPTIVE_SAMPLED=1` | **ON** in shipped config | `~/.kaplumba/bin/splash-chat:37`; read at `runtime/model/VerifyBudget.cpp:97-98` | Chooses verify rows by a learned acceptance model maximising E[accepted]/cost; this IS L15's "cheap verify" and is already in the 12.19 baseline (FACTS.md:10,74-76). |
| `SPLASH_VERIFY_SEQUENTIAL_SAMPLED` | **implemented, unit-tested, OFF by default** | `VerifyBudget.hpp:122-135,186-188`; `VerifyBudget.cpp:99-100`; `dev/tests/engine/verify_budget_test.cpp:559-621` (line 617 asserts "sequential flag is not off by default") | Per-lane stopping rule: keep verifying while running survival ≥ threshold derived from the cost table. Exact by construction (only reads confidence[0..i], no target output, no other lane). |
| exact rule's kernel branch | present in the shipped binary | `runtime/metal/kernels/decode/sampling.metal:1551-1571` | Same survival rule on GPU. Currently dead code in production. |
| argmax chooser branch | **ON** | `sampling.metal:1572-1607`; wired at `Runtime.cpp:2726-2736` | Global ranking of survivals; `Runtime.cpp:2731-2732` calls it "not exact". More efficient than sequential by measurement below. |
| `kSampledMaxRows=4` | default, not overridden | `VerifyBudget.hpp:77`; `splash-chat` has no `SPLASH_VERIFY_SAMPLED_MAX_ROWS` (F6-c.md:29) | Caps sampled rows at 4; the dead list shows cap 3–8 barely moves rows/cycle (w0-F8a-a.md:89). |
| `kSeed` cost table | **tuned for 12 GB / 4 GB expert configs, not 10.7 GB** | `VerifyBudget.cpp:17-25` comment + values {0.60,0.69,0.85,1.0} | A prior that washes out after ~kPriorCycles=5 cycles (`VerifyBudget.hpp:67`), so low impact; re-seeding for the 4950M arena is cheap but bounded. |
| `SPLASH_VERIFY_EXPLORE_CYCLES=32` | default, not overridden | `VerifyBudget.hpp:65`; `VerifyBudget.cpp:106-112`; cap applies at `Runtime.cpp:2755-2757` | Every 32nd cycle is forced to max rows (capped at 4), keeping the cost fit spread; ≈ +2% rows on 3% of cycles — negligible. |

No other half-built L15 mechanism exists: a full source grep for `near.certain|near.deterministic|punctuation|closing tag|cheap verify` found only the comment at `VerifyBudget.hpp:90` ("later ones only at a near-certain confidence"). The engine has no token-class-specific path — near-determinism is handled generically through `confidence[]` (`DraftSelector.hpp:33-36`).

## Offline measurement of the gated-off rule (MEASURED offline, no model)

Replayed the exact CPU/GPU row formulas on the saved draft data `~/.kaplumba/data/draft-proofreader/draft_reference.bin` (3,154 cycles; header `index.json:21-30`; parse as in `w1-L15-phys.md:59-69`), using the shipped 1-lane seed cost and `kSampledPrior` (`VerifyBudget.cpp:20-25`, `VerifyBudget.hpp:92`):

- 1-lane `sequentialThreshold` = (cost[2]−cost[1])/cost[1] = (0.69−0.60)/0.60 = **0.15** (MEASURED from cited constants).
- argmax (`sampling.metal:1594-1607`) mean rows = **3.1934**; sequential (`sampling.metal:1557-1571`) = **3.3491**; **Δ = −0.156 rows/cycle, i.e. the exact rule costs +4.9% rows** (MEASURED offline).
- Absolute row counts use the pre-refit prior on a @15GB dataset, so they are NOT the shipped 2.3 rows/cycle (FACTS.md:15); the *ratio* (+4.9%) is the transferable quantity.

## Idea

### IDEA Enable the exact sequential row rule — compliance, not gain
- lens / stance: L15 / archaeologist (mechanism is fully built, unit-tested, flag-gated off).
- mechanism: Set `SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1` (already parsed at `VerifyBudget.cpp:99-100`, wired at `Runtime.cpp:2722-2736`, executed at `sampling.metal:1551-1571`). Row r of a lane is kept iff its own running survival from confidence[0..r] stays ≥ threshold `(cost(2)−cost(1))/cost(1)` (`VerifyBudget.cpp:142-148`); it never reads a later proposal, another lane, or a target output, so it is a stopping time of the draft's own information (`verify_budget_test.cpp:583-590` asserts exactly this). No code change — flag only. At 10.7 GB it would replace the global argmax and make the row choice provably distribution-exact.
- exact because: the row count depends only on draft confidences up to the proposal and a threshold from the online cost table (history); a prefix of the draft verified under such a rule preserves the rejection-sampling distribution (`VerifyBudget.hpp:44-46,125-135`; `verify_budget_test.cpp:575-606`). This is the exact alternative to the argmax that `Runtime.cpp:2731-2732` labels "not exact".
- memory delta: **0 MB**. Flag toggle; no buffers, slots or state change.
- gain arithmetic: **negative.** +4.9% rows/cycle (MEASURED offline above) on a baseline where essentially all 472.6 MB/token is expert reads (FACTS.md:13-14) → ≈ +23 MB/token (DERIVED). BASE-effective relation 14.76 + 0.142·MB (FACTS.md:24) gives 81.85 → ≈ 85.1 ms/token → **≈ 11.7 tok/s (−4%)** (DERIVED/GUESS: uses the offline row ratio as a proxy for the @10.7GB refitted model). It is a cost if exactness is already satisfied; it is worth paying only if the shipped argmax fails the A4 distribution test. Contrast: the shipped adaptive argmax already returns +8–11% over fixed3 (`w0-F8e-c.md:164`) and is in the baseline.
- dead-list check: closest kills are (a) **70 cost-min verify width** — "49.18→48.42 ms/token = 1.55% < 3% bar; W never ≥4" (`w0-F8c-b.md:40`, `w0-F8c-c.md:63`), and (b) **26-h4 confidence-truncated block** — "net near zero: ~−5% tau offsets ~+2–3% bytes" (`w0-F8a-a.md:83`). Changed condition claimed: none for speed; the only change is the spec's explicit A4 distribution-exactness gate (`spec.md:15,74-75`), which the source itself flags as unmet by the argmax (`Runtime.cpp:2731-2732`). This is a compliance item, not a re-proposal of a killed speed idea.
- cheapest offline test: (1) acceptance-rule unit test — run `dev/tests/engine/verify_budget_test.cpp` with the flag on and compare row histograms to the argmax on `draft_reference.bin` (the replay above is a template); (2) distribution test — enumerate the one-position accept rule `u·q < p` with residual resampling (`sampling.metal:1644-1672`) over brute-force (p,q) grids for both row selectors and check the retained-token marginal; (3) if it must be priced live, one ABAB at the guarded 10.7 GB config. Sabotage: force `threshold=0` and confirm the row histogram collapses to the 4-row cap.
- confidence: **med** on the mechanism/cost, **low** on any gain — it is fully implemented and the +4.9% row cost is measured offline, but the exactness dispute (below) is unresolved on disk.

## Exactness conflict to escalate (findings, not an idea)

The record must be decided before A4:
- `Runtime.cpp:2731-2732`: the argmax is explicitly "(not exact)" and the sequential rule is the exact replacement.
- `w0-F8e-c.md:26` (DERIVED): "Sampled `auto` verify width exactness | KILL | p=q chain P(A)=0.49959 vs target 0.31581 — no distribution guarantee", citing `spec/splash-iq3-expert-prefetch-50tps/implementation_notes.md:535,543`.
- Opposing: `DEVELOPMENT.md:1982-1986` and `w0-F6-c.md:30` state sampled outputs keep the exact distribution under `--verify-rows auto` (any verified prefix is exact under rejection sampling, `VerifyBudget.hpp:44-46`).

Why the disagreement is plausible: the argmax at `sampling.metal:1584-1592` ranks ALL positions' survivals globally, so whether position i is verified depends on confidences at positions > i and on other lanes — not a stopping time in the strict sense; the sequential branch avoids this (`verify_budget_test.cpp:583-590`). This is a proof question for R4/R5, not a speed claim.

## Why L15 contributes ~0 to 24.4 (cross-checked, no new idea records)

- The physicist bound (`w1-L15-phys.md:3,14-16`): even deleting 100% of rejected-row bytes gives 14.1 tok/s (+15.8%), ≈31% of the byte cut 24.4 needs. L15's premise is backwards — near-deterministic positions are the already-cheap accepted ones (60–72% of positions have q ≥ 0.999, `w1-L15-phys.md:33`).
- The direct L15 idea is dead: confidence truncation net ~0 (`w0-F8a-a.md:83`); width changes and `all` lose (`w0-F8a-a.md:88-90`; `w0-F8e-b.md:42-43`); free-rider branches +1–5% (`w0-F8b` summary in FACTS.md:117-122); cost-min width 1.55% (`w0-F8c-b.md:40`).
- 15 GB tuning is not a hidden lever here: `kSeed` (12 GB/4 GB experts, `VerifyBudget.cpp:17-25`) and `kSampledPrior` (prose-oriented intercepts, `VerifyBudget.hpp:92`) wash out after 5 / 64 cycles respectively; the 10.7 GB smaller arena makes confidence-based trimming *less* attractive, so no changed condition invalidates the kills.

No new hardware, no output change, no memory growth in any finding above.
