# w1-L16-arch — Lens L16 (drafter-side signals that predict cache-friendly cycles), stance: archaeologist

Read: WORKER-RULES.md, LENSES.md, FACTS.md (2ef948fa), spec.md, README.md, SIXTY_SHORTLIST.md,
72/tasks.md, w0-F8a-a, w0-F8e-a, existing w1-L16-lite/cont, and read-only source in
`~/.kaplumba/dev/wt-59-t4i`. No model loaded, no build, no edits outside this report.

## Archaeology finding (what is actually half-built in the shipped tree)

The engine contains **three complete, flag-gated-off mechanisms that turn an early signal into
cache-friendly work**. None is enabled in `~/.kaplumba/bin/splash-chat:25-45`:

| mechanism | gate (off in shipped config) | status |
|---|---|---|
| `ColdScorePredictor` (`cold-score-v1`/SCM1 epoch13) | `SPLASH_EXPERT_COLD_SCORE_CHECKPOINT` → `ExpertStore.cpp:3835-3839` | frozen artifact + trainer + tests present; **live-killed @~16 GB**; never run @10.7 GB |
| `ExpertPredictor` (learned ranker over early-router scores, shadow→active) | `SPLASH_EXPERT_PREDICTOR_ADMISSION` + `..._SHADOW_DIR` → `ExpertStore.cpp:3777,3805-3822` | active-admission code complete; sibling `SPLASH_EXPERT_TOKEN_TABLE=3` **live-killed @10.7 GB** |
| `VerifyBudget::sequentialRows` + 32-cycle full-row explorer | `SPLASH_VERIFY_SEQUENTIAL_SAMPLED` (off, `w0-F6-b:38`); `SPLASH_VERIFY_EXPLORE_CYCLES` default 32 (`VerifyBudget.hpp:31-34,65`) | exact by construction; row-count economics already killed |

Important scope note: the two learned predictors are fed by the target's **1-layer lookahead early-router
scores** (`predictionScores` buffer at layer `index+1`, `ExpertStore.cpp:3330-3371`), not by the DFlash
drafter's logits. They are the engine's built-in *"signal that predicts future expert demand"* — the
functional core of L16 — but they are adjacent to, not literally, drafter-side. I state this rather than
stretch the label. The `VerifyBudget` item is genuinely drafter-confidence-driven.

Dead-list checked before proposing: README.md:28-40, F8a-a (01–40), F8e-a, SIXTY_SHORTLIST.md,
72/tasks.md, FACTS.md §Dead:111-123.

---

### IDEA L16-A1 — Enable the frozen `cold-score-v1` cold-miss admission at 10.7 GB

- lens / stance: L16 / archaeologist (flag-gated off, frozen checkpoint, bit-exact by design; predict what it would do at 10.7 GB)
- mechanism: `ExpertStore.cpp:3835-3842` constructs `ColdScorePredictor` only if
  `SPLASH_EXPERT_COLD_SCORE_CHECKPOINT` is set; `ColdScorePredictor.cpp:169-170` returns null otherwise, so the
  feature is inert today. When on, it copies the 8 producer early-router score rows
  (`ExpertStore.cpp:3367-3371`), applies the frozen `alpha*max(row)+bias` + softmax at `p>=0.05`
  (`ColdScorePredictor.cpp:196-239`, `.hpp:13-27`), masks resident/in-flight/already-planned experts
  (`ExpertStore.cpp:2523-2539`), and `mergeCandidates` **adds** nominations before the existing router
  predictions, up to 12 experts / 256 MiB (`ExpertStore.cpp:2540-2557`). At 10.7 GB those extra speculative
  reads land in a 2362-slot arena (FACTS.md:53) through `READ_CACHE=1`'s cacheable fd (FACTS.md:87-88).
- exact because: `ColdScorePredictor.hpp:13-19` — "never changes routes, routing weights, tokens or the
  sampled distribution"; admission is **add-only** (`ExpertStore.cpp:2540-2541`: "can never remove a candidate
  that policy would have read"), so no verified row, router weight, logit or q/p changes. Greedy tokens and
  the sampling distribution are untouched by construction. (The risk is bytes/page-cache, not output.)
- memory delta: +~0.1 MB resident (98,324 B checkpoint, `splash-iq3-read-ahead-42-47tps/handover.md:142-143`;
  8×512-float score buffer + four 512-B masks, `ExpertStore.cpp:3844-3848`); 0 MB arena/staging. Steady total
  stays 10.70 GB (FACTS.md:17). **But** extra speculative reads grow Cached Files, which spec R7/A3 forbids
  rising above today's — an independent kill (the old live arm added +1.84 GB of unused prefetch).
- gain arithmetic:
  - MEASURED @~16 GB: on 9.4 vs off 9.8 tok/s (−4.1%); unused prefetch 1.89→3.73 GB (+1.84 GB, ×1.97);
    hit 70.0 vs 70.6% (`splash-cache-efficiency-ideas/handover.md:65-71`; F8e-a:5). Offline quality: 64.60%
    candidate precision, 24.34% strict-miss byte recall — below the ≥50% incremental-precision bar
    (`…read-ahead-42-47tps/handover.md:138-143`, MEASURED/DERIVED).
  - DERIVED/GUESS @10.7 GB: apply the same ×1.97 to BASE unused prefetch 80.78 GB (FACTS.md:13) →
    +78.4 GB over 1377 tokens = **+56.9 MB/token**; 472.6→529.5 MB/token. FRAME (FACTS.md:131):
    B=0.5295×2.055=1.088 GB/cycle → 32.73+1.088×0.699/4.84×1000=189.9 ms/cycle → ÷τ 2.055 =
    **92.4 ms/token → 10.8 tok/s** (−1.4 vs BASE; direction agrees with the live −0.4 at 16 GB).
  - Absolute information ceiling even if the predictor were *perfect*: 1-cycle oracle hit 56.8% vs 53.0%
    (FACTS.md:96,91) → 409×0.038×2.405 = 37 MB/token saved → 435 MB/token → **12.7 tok/s** (DERIVED,
    F8-L16-cont arithmetic). 24.4 needs ≤185 MB/token (FACTS.md:33); the oracle is ~2.4× short.
- dead-list check: closest = cold-score-v1 live admission KILL (F8e-a:5; handover.md:65-71, "**Do not
  extend the predictor**", :96-98) and logistic prefetch scorer ABAB 16.04→15.53 (−3.2%, F8a-a:99).
  Changed condition? All adverse: arena 4385 slots → 2362 (`…read-ahead-42-47tps/handover.md:74` →
  FACTS.md:53), wasted prefetch already 12.4% (FACTS.md:13), capacity cliff closer (FACTS.md:92). The frozen
  98 KB checkpoint binary is **NOT FOUND** on disk (find over `~/.kaplumba` and the repo returned only
  `ColdScorePredictor.*` source and trainer files; SHA `467fdbed…` cited at handover.md:142-143), so it cannot
  even be re-run offline without retraining, which spec.md:19 forbids.
- cheapest offline test: replay `69…/t3/oracle/routes.jsonl` (FACTS.md:101-103) with a scorer rebuilt from
  the documented formula; measure hit and speculative bytes at 2362 slots vs the shipped policy. Sabotage:
  replace nominations with 12 random experts — if hit/bytes are unchanged, the signal adds nothing. This
  tests a *different* model than the killed artifact, so it cannot certify a verified gain; kill on the
  existing live evidence instead.
- confidence: **high** it stays disabled — measured negative live, no changed condition helps, artifact missing.

---

### IDEA L16-A2 — Turn the `ExpertPredictor` shadow ranker into active admission at 10.7 GB

- lens / stance: L16 / archaeologist (complete active-admission path, flag-gated off; its simpler sibling was measured at 10.7 GB)
- mechanism: `ExpertStore.cpp:3777` gates `SPLASH_EXPERT_PREDICTOR_ADMISSION`; `:3805-3822` requires a shadow
  checkpoint dir and loads a source-identity-bound predictor. With `SHADOW_DIR` set but ADMISSION off, it only
  logs candidates (`slotTrace->shadowPrediction`, `:3351-3365`) — a genuine half-built shadow→online switch.
  When on, `topCandidates(index+1, rowScores)` (`:3358`) feeds `planCandidateAdmissions` (`:2458-2503`) with a
  budget of 8 experts / 256 MiB (`:3789-3793`); `.hpp:33-35` documents the shadow-only vs active distinction.
  Its sibling `SPLASH_EXPERT_TOKEN_TABLE` (`:3759-3776`) is the only predictor-family flag ever run at 10.7 GB.
- exact because: `ExpertPredictor.hpp:14-15` — "never changes target routes or starts expert reads"; selection
  only adds speculative reads; router logits, verify rows and sampling q/p are untouched. Exact by construction.
- memory delta: +checkpoint bytes only (loaded via `fromEnvironment`, `.hpp:28-37`); 0 MB arena/staging, total
  stays ≤10.7 GB. Same Cached-Files-growth caveat as A1 under spec A3.
- gain arithmetic: the 10.7 GB sibling is a direct MEASURED kill — `SPLASH_EXPERT_TOKEN_TABLE=3` gave
  **11.91 vs 12.19 tok/s (−2.3%)** (`69-ten-gb-no-loss/implementation_notes.md:384-385`; `splash-chat:41`);
  the logistic scorer gave −3.2% (F8a-a:99), cold-score −4.1% (F8e-a:5). Same 1-cycle-oracle ceiling of
  12.7 tok/s (A1). No arithmetic path to 24.4; a perfect version still leaves 435 MB/token vs ≤185 needed.
- dead-list check: predictor family killed repeatedly — 38 logistic scorer (F8a-a:99), cold-score (F8e-a:5),
  token-table @10.7 GB (69 notes:384-385), draft-guided retention oracle +3.5% (README.md:37). Changed
  condition since the kills: none; the only 10.7 GB test of this family is itself negative. Predictor
  checkpoint binaries likewise NOT FOUND (only trainer source under `~/.kaplumba/dev/*`), so no faithful
  offline proof is possible in the planning phase.
- cheapest offline test: same `routes.jsonl` replay; count candidate→next-demand hits at 2362 slots with a
  random-candidate sabotage. Kill if hit gain <+3.8 pt (the oracle ceiling) or speculative bytes rise.
- confidence: **high** it is dead; **high** that no 10.7 GB evidence supports resurrecting it.

---

### IDEA L16-A3 — `SPLASH_VERIFY_SEQUENTIAL_SAMPLED` (draft-confidence → verify rows → expert union) and the 32-cycle explorer

- lens / stance: L16 / archaeologist (genuinely drafter-side exact signal, fully implemented, off by default)
- mechanism: `VerifyBudget.hpp:121-135` implements `sequentialRows`, an exact stopping time using only draft
  confidences at/before position i (never later rows, target outputs or this cycle's draws). Shipped config
  has `ADAPTIVE_SAMPLED=1` but not `SEQUENTIAL_SAMPLED` (`splash-chat:37`; `w0-F6-b:38`). The explore cadence
  forces every 32nd cycle to verify all rows to keep the online cost fit's spread (`VerifyBudget.hpp:31-34,65`);
  `SPLASH_VERIFY_EXPLORE_CYCLES` can retune it. Both change rows/cycle and therefore the union of experts read
  per layer (FACTS.md:79).
- exact because: `VerifyBudget.hpp:44-46` — "Verifying a prefix of the draft block is exact under rejection
  sampling"; `:126-133` proves the stopping time depends only on the draft's own information. Any row prefix
  preserves the sampled distribution; greedy still picks the argmax.
- memory delta: 0 MB (verify scratch sized for max rows); total stays 10.70 GB.
- gain arithmetic: row economics already measured — T(W)=62.35+21.95·W ms and union 2.09× for 2→8 rows
  (w1-L16-lite:39-42 citing SIXTY_LOG); D13 abort-rows 1.55% <3% gate; trimming the every-32nd full verify
  ≤1.6% (F8a-a:70); verify-width sweep "more rows cost more than τ gains" (FACTS.md:119). Even the optimistic
  87.1% draft-only-miss share with zero acceptance cost yields only ~16.7 tok/s (w1-L16-cont:79-84). At best a
  rounding error on top of a real byte cut, never a 2x lever (DERIVED).
- dead-list check: D13 abort-rows, D15 sibling-byte budget, verify-width sweep, 26-h1 trim-every-32nd-full-
  verify (F8a-a:70), unconditional tree verify/free-rider branches (FACTS.md:119-120). No changed condition:
  same sampling preset (temp .7/top_p .8/top_k 20/presence 1.5, `splash-chat:49`), τ 2.055 (FACTS.md:15).
  `cycles.jsonl` needed to price it is @15 GB (FACTS.md:107); a 10.7 GB capture is NOT FOUND.
- cheapest offline test: replay `…/draft-proofreader/cycles.jsonl` applying `sequentialRows` at each recorded
  confidence vector; report rows/cycle and expert union vs today's adaptive choice. Sabotage: invert confidence
  ordering; if rows/union do not move, kill. Cannot be a *verified* 10.7 GB gain from the @15 GB data.
- confidence: **high** it cannot reach 2x; **low** that a live A/B deserves a GPU slot.

## Net verdict to the coordinator

Three half-built drafter/cache signals found in the shipped tree, all flag-gated off; **zero survive as 2x
levers**. The only predictor-family live number at the shipped 10.7 GB config is −2.3% (token table), and the
two frozen predictors were measured −3.2%/−4.1% at 15–16 GB with doubled prefetch waste. The whole L16
information ceiling (perfect 1-cycle lookahead: +3.8 pt hit → 12.7 tok/s) is ~17× short of the ÷2.56 byte cut
24.4 needs. Archaeology adds a concrete "do not resurrect, and here is the gate + the missing checkpoint"
rather than a new idea: spend the slot on h/R/f and wasted-prefetch bytes (FACTS.md:146-147), which none of
these signals touches.
