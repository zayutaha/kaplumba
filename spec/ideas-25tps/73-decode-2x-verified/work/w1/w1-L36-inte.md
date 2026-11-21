# L36 speculative decoding for offloaded MoE — stance: integrator (w1-L36-inte)

Sources: `W/` = `/Users/zayaantaha/.kaplumba/dev/wt-59-t4i/`. FACTS line refs are to
`spec/ideas-25tps/73-decode-2x-verified/FACTS.md`. No model was loaded; all arithmetic below is
DERIVED from FACTS numbers or GUESS where stated.

Scaling convention (fixed bytes/cycle): `tok/s ≈ 5.93·τ` from the measured ratio
`12.19/2.055` (FACTS:12-15), or `≈5.78·τ` from the frame's 172.9 ms/cycle (FACTS:131-132).
They differ by 2.5%; numbers below use the measured ratio (5.93) unless the frame formula is
shown explicitly. Both framings agree that τ must roughly double (2.055→≈4.1) for 24.4 tok/s.

## What today's shipped stack does that BLOCKS this lens

Speculative decoding's only two outputs are (a) τ = committed tokens/cycle and (b) which bytes a
verify row forces. Four shipped facts stop L36 from converting either into tok/s on its own:

1. **Verify is priced in ROWS, not bytes.** `W/runtime/model/VerifyBudget.hpp:18-21` fits
   `cost = a + b·R` to wall time; `:36-46` shares that table across greedy/sampled. The acceptance
   model is `logit(p)=slope·logit(conf)+intercept[position]` (FACTS:75; `VerifyBudget.hpp:79-92`),
   so the selector optimises E[accepted]/**row count**. The engine's real cost per extra row is the
   **marginal expert-read union** (F6-a:39-41), which varies per row and per cycle; the cost model
   cannot see it. Result: it truncates cheap rows and keeps expensive ones.
2. **A hard cap makes the literal 24.4 target unreachable by acceptance alone.** Sampled
   `kSampledMaxRows = 4` (`VerifyBudget.hpp:77`, F6-a:17-18), rows are a **prefix**
   (`sampling.metal:1594-1607`, F6-a:20,66), and `τ = accepted + 1` (F6-a:33). So at most 3 proposals
   can be accepted per lane and **τ ≤ 4**, giving a hard ceiling of
   `12.19 × 4 / 2.055 = 23.7 tok/s` at fixed bytes (DERIVED from FACTS:12-15). Even a perfect drafter
   cannot cross 24.4 without widening rows or cutting bytes. Bonus row needs all 7 accepted
   (F6-a:35), unreachable at the cap.
3. **16 candidates are kept but only one per position is verified.** Workspace is `positions × 16`
   (`W/runtime/ops/DraftSelector.cpp:60`; ExecutionGeometry.h:46 in F6-a:9-10), yet
   `accept_sampled_lane` checks a single `draft_tokens[accepted]` with
   `q = sparse_lookup(...)` of that one token (`sampling.metal:1649-1672`, F6-a:28-31). The target
   row already carries a full vocabulary distribution (needed for the correction/bonus draws,
   `sampling.metal:690-700`), so multi-candidate target probs are available — but the accept kernel
   is not plumbed for them. The user explicitly allows multi-candidate verify (spec.md:20); the
   engine does not exploit it.
4. **Waste is structural, not schedulable.** Every verified row's reads/compute run before
   acceptance keeps only the prefix through the first rejection (F6-a:44; FACTS:79), and reads are a
   per-expert union shared across rows (F6-a:39). So a rejected row's bytes are sunk, while two
   correlated rows cost ≈ one row's bytes — the exact asymmetry L36 must exploit. Unconditional
   branch/tree schemes (dead list) never exploit it, which is why they died at +1–5%.

**Integrator conclusion:** no single L36 lever reaches 24.4. The pairs that *multiply* are
(1) byte-priced width × a warmer/better arena, and (2) multi-candidate acceptance × the expert-union
overlap that makes extra candidates nearly free. Pair (3) is a cheap turn-level version of (1).

---

### IDEA 1 — Residency-priced verify width (L36 cache-aware verification × L01/L02 cache state)
- lens / stance: L36 (cache-aware verification, integrator). Pair: adaptive verify-row choice × the
  arena residency/replacement lens. The multiplier: a warmer arena makes extra rows free, so τ
  rises *because* bytes do not — width and cache size reinforce rather than add.
- mechanism: Keep the exact prefix/`sequentialRows` stop rule (`VerifyBudget.hpp:122-135`) but
  replace its cost input `b·R` with `b̃·E[marginal expert bytes of extending the prefix by one row]`.
  Estimate that marginal per row from (i) the token→expert table learned from rejected rows
  (`W/runtime/model/ExpertStore.cpp:3247-3257`, F6-a:46) and (ii) the arena residency bitmap plus the
  shipped 1-layer lookahead's predicted routes (`W/runtime/model/ExpertLookahead.hpp:3-8`, F6-a:51).
  A row whose predicted experts are resident/zero-union is nearly free → the rule keeps it (τ up);
  a cold row is truncated. Host-side change to the cost fit + stop rule only; no kernel change,
  `kSampledMaxRows=4` unchanged. Pair with L01 replacement: Belady@2362 = 74.2% hit vs LRU 53%
  (FACTS:91) means far more rows become free under a better policy.
- exact because: row choice remains a stopping time on draft confidences **and residency**, both
  independent of target outputs/this cycle's draws — exactly the property proved at
  `VerifyBudget.hpp:44-46`, `:125-132` and F6-a:66. Acceptance rule
  (`sampling.metal:1649-1672`) and residual draw are untouched; verifying a prefix is exact under
  rejection sampling. Residency is cache state, not model output, so conditioning on it leaks
  nothing.
- memory delta: ~0 MB. Reuses the lookahead route buffer and residency bitmap already resident;
  a few hundred bytes of marginal-byte counters. No new weights, no arena change. Total stays 10.7 GB.
- gain arithmetic: Today ~2.3 rows/cycle, τ=2.055 (FACTS:15). If byte-pricing keeps a 3rd row when
  its union adds <~X MB and bytes/cycle stays ≈971 MB, use `tok/s ≈ 5.93·τ` (frame cross-check:
  wall=32.73+0.971·0.699/4.84·1000≈172.9 ms → 5.78·τ, 2.5% lower). τ 2.055→2.5 gives
  **≈14.8 tok/s** (DERIVED, +21%); τ→2.8 gives **≈16.6**. With the cache pair, if hit 52%→~70%
  (Belady@2362, FACTS:36,91) makes most extra rows free, τ→3.5 at near-flat bytes gives
  **≈20.8 tok/s**. Still
  short of 24.4 alone — this is a byte-cut/τ stackable, not a 2x lever. GUESS range +10–30% pending
  the offline test; note D23 caution: τ changes can leave bytes/cycle nearly flat (FACTS:26,134).
- dead-list check: closest = "cost-min verify width per cycle" (70 SHORTLIST:45-51;
  49.18→48.42 ms/token = 1.55% < 3% gate; `w0-F8c-a.md:70`) and "cache-aware candidate rescoring"
  (03/32 V2/44/70 D14; ≤~2%, required fields absent from traces — `w0-F8a-c.md:33`, `w0-F8b-a.md:9`).
  Changed condition: those fit total **ms** against **row count**; this prices **marginal physical
  SSD bytes** against arena residency, optimising τ per byte with the *already-shipped* lookahead
  predictor instead of a new drafter signal. Different objective and different data; but the 1.55%
  kill is a real warning, hence low–med confidence.
- cheapest offline test: replay `69…/t3/oracle/routes.jsonl` (592×48 cycles, 8 rows × 11 routes,
  `inverse`=arena slot; FACTS:101-103) under LRU and Belady at 2362 slots. For each cycle compute
  `Δbytes(k) = union(rows 1..k) − union(rows 1..k−1)`; count how often extending 2→3 or 3→4 rows
  adds <5% of a row's bytes. Feed the resulting keep-rule into the shipped acceptance model
  (`VerifyBudget.hpp:92`) to get τ, then into the FACTS frame. Kill if blended gain <+10%.
- confidence: low–med — exactness is clean and the data exists, but the nearest dead twin gained 1.55%.

### IDEA 2 — Union-overlap-sized multi-candidate RRSw (L36 multi-candidate literature × L11 expert-union shaping)
- lens / stance: L36 (literature: multi-candidate speculative sampling — RRSw / SpecInfer-style
  rejection sampling over several proposals from q, exact for any q) × L11 (expert-aware
  tree/union shaping). The multiplier: candidates at ONE position route to nearly the same experts,
  so k candidates share one expert-read union → τ rises while bytes/cycle stays nearly flat.
- mechanism: At each proposal position the selector already holds 16 ranked candidates
  (`DraftSelector.cpp:60`, F6-a:9). Verify the top-k of them at that position with exact
  multi-candidate rejection sampling (residual resampling over the kept mass — the generalisation of
  the engine's current single-token `u·q<p`, `sampling.metal:1649-1672`, `:690-700`), instead of only
  `draft_tokens[accepted]`. Target probabilities for all 16 candidates come from the same row's
  logits already computed for the correction/bonus draw — no second target forward. Set k per
  position from the measured expert-union overlap of that position's candidates (high overlap →
  larger k), not uniformly. Plumb k uniforms/position into the accept kernel (layout at
  `W/runtime/metal/abi/Sampling.h:18-24`, F6-a:36). Compensate the row-count cost model from Idea 1
  so the selector is not penalised for the extra candidates.
- exact because: multi-candidate rejection sampling returns a draw from the target distribution for
  any proposal distribution q and any k (RRSw/SpecInfer result); it is the same argument the engine
  already applies to one candidate with residual resampling, extended to a candidate set. Verifying
  different k at a position changes only how many tokens can be kept there, never the distribution.
  Greedy lane (token equality, `sampling.metal:1825-1837`) is untouched.
- memory delta: +0 to a few KB. Candidate ids/probs already in the positions×16 workspace; needs
  k uniforms/lane (16 uniforms exist today) and k p-values per row — transient, no weights. Arena
  unchanged, total ≤10.7 GB.
- gain arithmetic: Hard cap bound first: at 4 sampled rows τ≤4 → ≤23.7 tok/s at fixed bytes
  (DERIVED above), so even perfect multi-candidate acceptance cannot clear 24.4 alone — it must be
  paired with a byte cut (Idea 1 or a replacement/memory lens). With acceptance ~0.805/drafted token
  (FACTS:15) and k=2–4, per-position acceptance rises toward ~1, so accepted/cycle approaches the
  number of verified rows (~2.3–4 today); τ≈2.8–3.5 is a plausible GUESS → 16.6–20.8 tok/s at flat
  bytes (`12.19×τ/2.055`). If the cap is raised to 6 rows *and* union overlap keeps B flat, τ≈4.5–5
  → 26.7–29.7 tok/s (DERIVED; speculative — needs the offline union proof). The whole bet is the
  overlap claim: if Δbytes per extra candidate ≈ row bytes (dead condition), tok/s falls instead.
- dead-list check: closest = "unconditional tree verify / free-rider branches" (F8e-a:28; F8a-c:58;
  F8b-a:35): GUESS envelope central ~0%, best +4% raw, "tree verify ≈16 tok/s because bytes/rows
  grow faster than tau"; and "multi-candidate verify at W=8" (F8c-a:96: τ=3.1395 vs oracle 3.64,
  needs T(W=8)≤196 ms — likely NO-GO). Changed conditions: (a) user decision **explicitly allows**
  multi-candidate verify for this spec (spec.md:20) — it was not an allowed lever in those kills;
  (b) k is sized by measured expert-union overlap so bytes need not grow with k (dead versions were
  unconditional); (c) target is the 10.7 GB config, not 15 GB. If (b) fails offline, this is dead.
- cheapest offline test: two-file, no model. From `~/.kaplumba/data/draft-proofreader/draft_reference.bin`
  (3,154 cycles × 7 positions × 16 candidates, raw logits + q; FACTS:104-105) compute k=2,4 exact
  RRSw acceptance and τ (positions 5–7 never live-verified — label them GUESS). From `routes.jsonl`
  compute, per position, `union(experts of top-k candidates)` vs `union(top-1)`, i.e. ΔMB per
  candidate. Feed (τ, B) into the FACTS frame. Kill if B grows faster than τ (reproduces the old kill);
  sabotage: force k=1 and confirm the script reproduces today's τ=2.055.
- confidence: med — highest upside and explicitly allowed, but it lives or dies on an unmeasured
  overlap statistic; two prior tree/free-rider kills are a real warning.

### IDEA 3 — Turn-warmth-conditioned verify cap (L36 adaptive width × L42/L07 cross-turn locality)
- lens / stance: L36 (adaptive verification width) × multi-turn/cross-cycle locality. The
  multiplier: reuse makes the *early* cycles of a warm reply cheap, so a warmth-gated cap spends
  verify width exactly when its byte price is lowest — cold turns stay narrow.
- mechanism: Replace the fixed `kSampledMaxRows=4` (`VerifyBudget.hpp:77`) with a cap from arena
  warmth measured at reply start: count distinct resident expert pairs from the previous turn's
  routes (the token→expert table already tracks them, `ExpertStore.cpp:3247-3257`) and map warmth to
  cap 2–6. Warm turn → wider prefix (more τ) at no SSD cost; cold turn → keep 4 or fewer. Uses the
  exact same stopping-time rule as Ideas 1–2; only the `maximum` argument changes
  (`VerifyBudget.hpp:133-135`). Host-only, zero kernel change.
- exact because: cap is cache state, chosen before/independently of the target's outputs and draws;
  prefix verification is exact for any cap (`VerifyBudget.hpp:44-46`, F6-a:66). No acceptance-rule
  change.
- memory delta: 0 MB (a warmth counter derived from existing per-expert statistics). Total ≤10.7 GB.
- gain arithmetic: Today τ=2.055 → 12.19 tok/s. Warm turns with cap 6 instead of 4 could sustain
  τ≈2.5–2.8 → 14.8–16.6 tok/s (DERIVED, fixed bytes); cold turns unchanged. Blended over a 4-turn
  chat (FACTS:12), if ~half the cycles are warm: ≈+1.3–2.2 tok/s (GUESS). Not 2x; a cheap stackable
  that raises the *effective* τ ceiling without touching bytes.
- dead-list check: closest = "idle-turn-prefetch / hot pins lose 7.5 pt in sim" (README:18) and
  "draft-guided retention oracle ceiling +3.5%" (README:37; `w0-F8a-c.md:30`); both use cross-turn
  state to prefetch/evict experts, not to set verify width. Changed condition: no cache mutation at
  all — warmth only sets a stopping-time cap, so the hot-pin eviction damage cannot occur. Also
  distinct from "cost-min width 1.55%" (that used per-cycle ms, not cross-turn warmth).
- cheapest offline test: from `routes.jsonl` (4 real requests, 592 cycles; FACTS:101) split by turn,
  measure end-of-turn→next-turn resident-pair overlap. Compute how often warmth≥threshold would have
  allowed a 5th/6th row whose union was already resident (Δbytes≈0). Simulate τ under the shipped
  acceptance model and feed the FACTS frame. Kill if warm cycles <25% or Δbytes not ≈0.
- confidence: low — cheap and exact, but cross-turn reuse is reported as weak (draft-guided retention
  ceiling +3.5%) and the gain is small.
