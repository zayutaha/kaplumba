# L41 — sampling preset — archaeologist read of wt-59-t4i

Read-only. Engine tree `/Users/zayaantaha/.kaplumba/dev/wt-59-t4i` (binary md5-identical to shipped, FACTS.md:11).
Preset = `nothink`, `~/.kaplumba/bin/splash-chat:48-49`: T=0.7, top_p=0.8, top_k=20, min_p=0,
presence_penalty=1.5, repetition_penalty=1.0.

## Mechanism census (the archaeology, before the ideas)

| mechanism | state | source | what it does at 10.7 GB |
|---|---|---|---|
| `SPLASH_DRAFT_MATCH_SAMPLER=1` | ON | `splash-chat:37`; `DraftSelector.hpp:73-77`; `sampling.metal:1424-1528` | Draft q filtered by target top_p/min_p and the drawn q recorded for `u·q<p`. **Preset fact:** top_k=20 is INERT in the draft — only 16 candidates exist (`ExecutionGeometry.h:46`) and `cut_k = top_k<count` (`sampling.metal:1454-1456`); so only top_p=0.8 shapes q. |
| `SPLASH_DRAFT_MATCH_PENALTIES` (=1) | OFF, killed @15 GB | `DraftSelector.cpp:36,42-48`; `splash-sampled-tgs/implementation_notes.md:202-209`: acceptance .550→.508, 13.76→13.34 tg/s | Presence 1.5 not mirrored in q; q support ⊇ p still, so exact but α lower as turns lengthen. |
| `SPLASH_DRAFT_MATCH_PENALTIES=2` (`penalizeSelection`) | half-built, OFF by default | commit `a65eccb` (2026-11-06); `DraftSelector.hpp:86-90`; `sampling.metal:1063-1089,1277-1284,1394-1422` | Penalizes all 248k logits per proposal row before top-16 and recomputes confidence. Live-tested ONCE @15 GB (`splash-sampled-tgs/evidence/draft-penalties2-ab.md:1-17`): single-turn acceptance 75.4→73.3%, tg/s inside spread; multi-turn +11% on one unreplicated run with TTFT spikes. No 10.7 GB test found (NOT FOUND). |
| `SPLASH_VERIFY_ADAPTIVE_SAMPLED=1` | ON | `splash-chat:37`; `Runtime.cpp:2722-2736` | Global-argmax row chooser (`sampling.metal:1572-1607`) ≈2.3 rows/cycle (FACTS.md:15). Source comment calls it "(not exact)" (`Runtime.cpp:2731-2732`; commit `0d2754e`). |
| `SPLASH_VERIFY_SEQUENTIAL_SAMPLED` | built + unit-tested, OFF | `VerifyBudget.cpp:99-100`; `sampling.metal:1551-1571`; `verify_budget_test.cpp:559-621` | Exact per-lane stopping rule. Offline +4.9% rows (`w1-L15-arch.md:26`) → ≈−4% tok/s (`w1-L15-arch.md:36`). Compliance tax, not a gain; already reported by L15/L41-cont, NOT re-proposed here. |
| `SPLASH_VERIFY_EXPLORE_CYCLES=32` | default, tuned @12 GB | `VerifyBudget.hpp:65`; `VerifyBudget.cpp:106-112`; commit `824f466` | Every 32nd cycle forced to cap 4 rows; ≈+2% rows on 3% of cycles (`w1-L15-arch.md:17`). Negligible at 10.7 GB. |
| `SPLASH_VERIFY_PRIOR` modes; `kSampledPrior` | greedy overrides exist, **sampled prior hardcoded** | `VerifyBudget.cpp:85-96`; `VerifyBudget.hpp:63,92`; `VerifyBudget.cpp:263-267` | {0,−2,−3,−3.5,…} conservative ~2-row prior, refit every 64 cycles; washes out (`w1-L15-arch.md:54`). |
| `SPLASH_VERIFY_SAMPLED_MAX_ROWS=4` | default (env override 1-8 exists) | `VerifyBudget.hpp:77`; `VerifyBudget.cpp:101,115-124` | Cap makes τ≤4; more rows killed (`FACTS.md:117-119`; `README.md:35`). |

**Preset-specific finding:** the confidence feature that drives the ON row chooser is
`candidate_confidence()` = 1/Σexp(s−max) at **temperature 1 over all 16 candidates, before top_p and before
penalties** (`sampling.metal:1342-1351,1397-1398`). The kernel already computes the *actual* normalized q of the
selected proposal (`sampling.metal:1511-1519`) but never feeds it back. T=0.7 + top_p=0.8 is exactly where the
proxy and the true q diverge most, and presence 1.5 widens it further because the proxy ignores penalties.
At 10.7 GB a verify row carries ≈422 MB of expert-union reads (971 MB/cycle ÷ ≈2.3 rows, DERIVED from
FACTS.md:14-15), roughly 2× the byte value it had at the 15 GB configs these knobs were tuned on.

## Ideas

### IDEA A — Make the shipped argmax row chooser a stopping time without paying the sequential tax
- lens / stance: L41 / archaeologist (the exact rule is built and flag-gated; use its proof to retrofit the ON path).
- mechanism: In `draft_select_dflash` (`sampling.metal:1354-1534`) `confidence[i]` follows the *sampled*
  predecessor, so the global-argmax chooser (`sampling.metal:1572-1607`) ranks survivals that depend on x_i and
  on later positions — not a stopping time (`Runtime.cpp:2731-2732`; commit `0d2754e`). Walk a second,
  **best-first** predecessor chain in the same kernel (argmax of the existing 16×16 edge table, no extra loads)
  and give `draft_verify_rows` a confidence vector that is a function of draft weights + anchor only, fixed
  before any proposal is drawn. The sampled-path q in `q_probs` is left untouched.
- exact because: accept `u·q < p` and residual still use the true draw probability (`sampling.metal:1649-1672,
  693-697,763-769`); only N (verified rows) changes, and N is now measurable w.r.t. pre-cycle information —
  the stopping-time condition stated in commit `0d2754e`. Target p and the preset are untouched; greedy lanes
  untouched.
- memory delta: +7 floats/lane (28 B) for the extra confidence array; **0 MB** at the 10.7 GB ledger scale.
- gain arithmetic: 0 tok/s by design — it protects the 12.19 baseline (FACTS.md:12). The alternative
  compliance route, `SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1`, costs +4.9% rows (MEASURED offline,
  `w1-L15-arch.md:26`) ≈ −4% tok/s → ≈11.7 (`w1-L15-arch.md:36`, DERIVED). If A4 enforces exactness, A
  recovers ≈+0.5 tok/s versus that fix (DERIVED). If the shipped argmax is judged exact, A is unnecessary work.
- dead-list check: closest = L15's sequential flag (`w1-L15-arch.md:31-39`) — not re-proposed; A edits the ON
  path, not the gated one. Spec 21 (`README.md:23`) killed q-alignment, not row-choice data dependency.
  Changed condition: spec A4 (`spec.md:15,74-75`) plus the source's own "not exact" comment.
- cheapest offline test: no model. (1) Static dependency audit: assert the new array reads only unary/edge
  tables + anchor, never `tokens[]` or `uniforms[]`. (2) Brute-force enumerate `u·q<p` with residual over
  (p,q) grids for both row selectors; retained-token marginal must match. (3) Replay `draft_reference.bin`
  (3,154×7×16 logits+q; `draft-proofreader/index.json:21-30`) to compare row histogram with the current
  argmax — if best-first shifts E[rows] by >5%, re-price with the byte model. Sabotage: feed sampled-path
  confidence into the "independent" array and confirm the dependency audit fails.
- confidence: **med** — proof and kernel edit are modest; value is compliance, not speed.

### IDEA B — Feed the draft's actual q back as the verifier confidence feature
- lens / stance: L41 / archaeologist (the exact feature is computed in-kernel and discarded for row choice;
  the nothink preset maximizes the mismatch).
- mechanism: Replace `confidence[position] = candidate_confidence(scores)` (`sampling.metal:1397-1398`) with
  the normalized q of the *selected* token (`sampling.metal:1511-1519`), or a blend with the T=1 proxy. The
  acceptance model refits on whatever feature it receives (`VerifyBudget.cpp:242-267`), so no retraining or
  format change. Note top_k=20 never cuts the 16-candidate draft (`sampling.metal:1454-1456`) — one more
  reason the T=1 proxy is a poor predictor of acceptance under this preset.
- exact because: q written to accept/residual is unchanged (it is the true draw probability); only row count
  changes. Pair with Idea A (or the existing sequential branch) so the count is a stopping time of draft
  information; p, q, temperature and penalties are untouched. Greedy lanes unchanged.
- memory delta: **0 MB** — reuses the existing per-lane confidence buffer.
- gain arithmetic: at 10.7 GB each row ≈422 MB of union reads (DERIVED from FACTS.md:14-15). All rejected-row
  waste is ≤6% of reads → ceiling ≈+0.5 tok/s (`w1-L41-cont.md:33-35`, DERIVED); realistic Δα₁ ≈0.01
  (spec 21's aligned-q scale) → +0.1…+0.3 tok/s (GUESS). Not a 2× path.
- dead-list check: closest = spec 21 KILL (`README.md:23`, aligned-q +0.6% τ) and 26-h4 confidence truncation
  net ~0 (`w0-F8a-a.md:83`). Changed condition claimed: neither changed the *feature definition* of the row
  chooser; both acted on q values or forced confidence caps. Do NOT simply enable `MATCH_PENALTIES=2`: it was
  live-tested @15 GB with lower acceptance (`draft-penalties2-ab.md:6-11`).
- cheapest offline test: no model. Replay `draft_reference.bin` (3,154 records × 7 × 16 logits+q): recompute
  feature_old and feature_new=q(selected), refit `VerifyBudget::fit` on each, run both row selectors, and
  compare E[rows], E[accepted] and accepted-per-byte against distinct (block,expert) pairs in `routes.jsonl`.
  Sabotage: replace q with a constant and confirm the acceptance log-likelihood degrades. Kill if the new
  feature does not Pareto-improve accepted per row at fixed rows.
- confidence: **low-med** — cheap and offline-falsifiable, but α headroom is small and already mined.

## Bottom line
L41 cannot reach 24.4: cap 4 ⇒ τ≤4 ⇒ ≤23.8 tok/s even with a perfect q (`w1-L41-lite.md:24-33`, DERIVED).
Both records are compliance/precision items worth ≤+0.5 tok/s each; spend the 2× budget on byte/overlap
lenses. No output change, no memory growth and no new hardware in any finding above.
