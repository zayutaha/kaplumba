# w1-L16-lite — Lens L16 (drafter-side signals that predict cache-friendly cycles), stance: literature

Read: WORKER-RULES.md, LENSES.md, FACTS.md (2ef948fa), README.md, SIXTY_SHORTLIST.md, 72/tasks.md,
F8a-a/b, F8d-b/c, 26/out/h4-literature.md, 44/implementation_notes.md, 27/implementation_notes.md,
SIXTY_LOG.md. No model loaded, no build, no edits outside this report.

## Literature surveyed (paper/engine — method — exact? — new here?)

Numbers/claims from prior on-disk survey `26-haiku-idea-sweep/out/h4-literature.md:1-96` are abstract-level
("as claimed in abstract", full texts not read). Items not in that file are from general knowledge, flagged MEMORY.

| Paper / engine | Drafter-side signal used to pick cache-friendly work | Exact? | New here? |
|---|---|---|---|
| MoE-SpAc, arXiv 2603.09983 (h4:15-17) | draft-position routing as "Speculative Utility Estimator" for eviction/admission | policy-only, exact if math unchanged | NO — maps to draft-guided retention / D14-family; already killed |
| DraftExpert, arXiv 2607.24434 (h4:11-14) | confidence-based expansion truncation (shrink verify block when unsure) | exactness needs re-verify of changed kernel shape (h4:64-65) | NO — = killed confidence-truncated block / D13 / D15 |
| SP-MoE, arXiv 2510.10302 (h4:8-10) | draft-stage speculative expert prefetch, cutoff-layer depth | exact (prefetch only) | NO — deeper prefetch / lookahead all dead (h4:73-76) |
| MoE-SpeQ, arXiv 2511.14102 (h4:21-22) | quantized drafter predicts experts + adaptive draft-length governor | extra resident weights → memory violation | NO — drafter fine-tune family, D25, h4:89-90 |
| FlashMoE, arXiv 2601.17063 (h4:18-20) | ML recency+frequency cache policy | policy-only exact | NO — measured LFU/hot-pin no better than LRU (FACTS §Dead, README:17,38) |
| SpecMoEOff, arXiv 2508.21706 (h4:23) | expert transfer reduction, abstract only | unknown | NO evidence on disk, no mechanism to A/B |
| EAGLE-2 (MEMORY, Li et al. 2024) | per-node draft confidence orders a dynamic verify tree | tree speculative sampling is distribution-exact | NO — engine already has learned logistic acceptance model + adaptive sampled verify (FACTS §Verify mechanics:73-76) |
| SpecInfer/Medusa (MEMORY, 2023) / tree verify | draft tree topology | exact for any tree | NO — unconditional tree verify, free-rider branches, D15 all dead (FACTS §Dead:119-120) |
| PowerInfer / PowerInfer-2 (MEMORY, 2023/24) | small sparse-activation predictor → load only predicted neurons | NOT exact unless 100% recall + fallback | NO — Markov expert predictor 79% recall @128 cands = 0 tg/s (README:28; F8a-a:40) |
| Pre-gated MoE / Fiddler (MEMORY, 2023/24) | earlier-layer gate predicts experts, prefetch | exact only if predictor == real gate | NO — shadow-routing (05), token-table (11), margin-aware (09) prefetch all KILLED (README:8,13,15) |
| REST/RESTA (MEMORY, He et al. 2024) | retrieval/n-gram proposes tokens | exact on its own | NO — prompt-lookup codrafter (02/23) and D16 n-gram rows KILLED (README:2; SIXTY_LOG:143-148) |
| LLM-in-a-flash (MEMORY, Almaraz et al. 2024) | data bundling, persistent paged cache | exact | different lens (L30/L01); not a drafter-side signal |

## Why this is a ZERO-new-idea verdict

The whole L16 family is bounded twice over, with the bounds already measured offline:

1. **Perfect-predictor byte ceiling.** A *perfect* drafter-side cache predictor (routing head / overlap-biased
   proposal) can address ≤8.8% of draft misses (3 layers) and remove ≤6.5% of bytes, realistically ~2%
   (DERIVED, `44-residency-biased-drafter/implementation_notes.md:7-13`; `SIXTY_LOG.md:128-133,232-238`).
   Draft-guided retention with a 1-cycle *oracle* gives only +3.5% calibrated (+4.9% spec) hit-driven gain
   (MEASURED sim/DERIVED, `27-sim-row-ideas/implementation_notes.md:51-52,70-73`; `w0-F8a-a.md:46`).
2. **What 2x needs.** ÷2.56 bytes/token, ≤185 MB/token (DERIVED, FACTS §What 2x requires:33-34). An oracle
   L16 predictor is ≈÷1.07 bytes — roughly 17–18× short of the required byte cut on its own. It cannot be
   a primary lever; at best a rounding error on top of a real bytes/token cut from other lenses.
3. **The consumer side is also dead.** Row-count/τ manipulation already has a cost model T(W)=62.35+21.95·W ms
   (DERIVED, `SIXTY_LOG.md:257-263`); sibling union blows up 21.8→45.5 experts (2.09×) for 2→8 rows
   (MEASURED, `SIXTY_LOG.md:135-141`); rows 5–7 are already unverified in ~94% of cycles
   (`w0-F8d-c.md:23`); D13 abort-rows = 1.55% < 3% bar (`SIXTY_LOG.md` via `w0-F8d-b.md:19`).
4. **Signal quality is insufficient even before the ceiling.** Adjacent-position routes share <1 expert
   and a token-only table cannot predict deeper layers (`44/implementation_notes.md:13-15`); Markov predictor
   only 79% recall at 128 candidates (README:28-29).

No drafter-side signal in the 2023–2026 literature is exact-and-new-here: each is either non-exact
(PowerInfer-style dropping, needs fallback), needs extra resident weights (memory cap violated), or is a
verbatim relative of a killed idea (D14, D25, D16, 05/09/11, draft-guided retention, D13/D15/D28).

Below are the three closest literature candidates, **shown failing** the dead-list check — NOT proposals.

---

### IDEA MoE-SpAc draft-lookahead utility for cache admission/eviction
- lens / stance: L16 / literature (paper: MoE-SpAc, arXiv 2603.09983, h4:15-17; prior on-disk survey idea 1, h4:25-47)
- mechanism: use the drafter's already-computed routing of the 7 draft positions as a future-demand score in
  arena admit/evict (93 slots/layer), instead of history-only ARC. Policy-only: changes which bytes are read,
  not the math.
- exact because: cache victim choice never changes router logits, expert math, token ids or sampling q/p — greedy
  tokens and sampled distribution are untouched by construction.
- memory delta: 0 MB (same slots, different victim). Total stays ≤10.7 GB.
- gain arithmetic: prior survey guessed +3–5% tg/s from closing 25% of the LRU→Belady gap (h4:39-42). KILLED by
  measurement: even a 1-cycle *oracle* gives only +3.5% calibrated (+4.9% spec) (DERIVED/MEASURED sim,
  `27-sim-row-ideas/implementation_notes.md:51-52,70-73`), below the +5% gate. Against the 2x target, the
  oracle's ~+3.5% is dwarfed by the required ÷2.56 bytes/token (FACTS:33-34). NOT a viable path to 24.4.
- dead-list check: KILL — "draft-guided retention / drafter-lookahead ARC admission, oracle ceiling +3.5% < +5%
  gate" (`w0-F8a-a.md:46`, `w0-F8a-b.md:39`, README:37). Nothing changed since the kill: same config, same trace.
- cheapest offline test: already run — replay hit traces with admission=`draft-set in next block`; oracle arm is
  in `27-sim-row-ideas/implementation_notes.md:51`. Re-running cannot raise the oracle ceiling.
- confidence: HIGH that it is dead (oracle ceiling is an upper bound; a real signal is strictly worse).

### IDEA DraftExpert / EAGLE-style confidence-truncated verify block
- lens / stance: L16 / literature (papers: DraftExpert arXiv 2607.24434 h4:11-14; EAGLE-2, MEMORY; h4 idea 2, h4:49-67)
- mechanism: when drafter confidence is low at position 3–4 (acceptance ~35%, h4:52), verify 2–3 rows instead of
  4 so the union of target experts read is smaller; high-confidence cycles keep the full block.
- exact because: tree/block speculative sampling remains distribution-exact for any fixed row set, BUT changing the
  row count changes kernel shape — greedy identity and sampled exactness must be re-verified, not assumed (h4:64-65).
- memory delta: 0 MB (verify scratch already sized for max rows).
- gain arithmetic: prior survey's own estimate: 30% of cycles drop 4→2 rows, −15% union bytes on those cycles →
  ~4.5% expert bytes saved (~+2–3% tg/s), but τ loss ~0.35 committed token/cycle ≈ −5% on truncated cycles →
  net near zero / wash (GUESS, h4:60-63). Independently killed by cost model: T(W)=62.35+21.95·W ms makes
  row-count tuning worth 1.55% < 3% (`SIXTY_LOG.md:257-263`, D13 `w0-F8d-b.md:19`); union 2.09× for 2→8 rows
  (MEASURED, `SIXTY_LOG.md:135-141`).
- dead-list check: KILL — D13 abort rows (1.55% < 3%), D15 sibling byte budget (union blows budget),
  "verify-width sweep: more rows cost more than τ gains" (FACTS §Dead:119), unconditional tree verify /
  free-rider branches (FACTS §Dead:119-120). No changed condition: same route statistics and cost model.
- cheapest offline test: already done — union-size + τ-weighted net from route traces (h4:66-67); net < +1%.
- confidence: HIGH that it is dead (two independent offline kills + survey's own wash estimate).

### IDEA drafter routing head / overlap-biased proposal q̃ (token→expert prediction)
- lens / stance: L16 / literature (engines: MoE-SpeQ h4:21-22, PowerInfer/Pre-gated MoE from MEMORY; killed ideas D14/D25/spec-44)
- mechanism: add a router head to the drafter (or bias q toward tokens whose predicted experts are resident) so
  proposal tokens are chosen for cache friendliness.
- exact because: biasing the proposal q is distribution-exact under speculative sampling (accept with u·q<p,
  residual resampling); however a *new routing head* requires drafter retraining — explicitly forbidden by
  spec 70 (`SIXTY_LOG.md:232-234`) — and adds resident weights (memory cap).
- memory delta: routing head adds resident weights (>0, forbidden); q̃-only variant 0 MB.
- gain arithmetic: hard upper bound from spec 44: token-only tables cover only the first few layers; even a
  perfect bias removes ≤8.8% of draft misses (3 layers) and ≤6.5% of bytes, realistically ~2% (DERIVED,
  `44/implementation_notes.md:7-13`; `SIXTY_LOG.md:128-133,232-238`). D25 repeats ≤6.5% bytes (~2% realistic)
  < +3% bar. ~17× short of the ÷2.56 bytes/token the 2x target needs (FACTS:33-34).
- dead-list check: KILL — D14 = verbatim duplicate of spec 44 residency-biased drafter; D25 drafter routing head
  (forbidden retrain + ceiling); README:28-30 ("drafter fine-tune ×4", Markov 79% recall); h4:89-90.
- cheapest offline test: already run — `evidence/ub_layers.py` on r38 cap4/cap5 `precise.bin`
  (`44/implementation_notes.md:13-15`); bound is structural, cannot improve with more data.
- confidence: HIGH that it is dead (hard structural upper bound below the keep bar, plus memory/retrain violation).

## Bottom line
0 new survivable ideas for L16. Every exact, new-sounding literature method in this family is either already
implemented, already killed (with an oracle/perfect-predictor ceiling at ≤6.5% bytes / +3.5% hit), non-exact,
or memory-forbidden. The frame confirms why: even an oracle drafter-side cache predictor is ~17× too small a
byte cut to reach 24.4 tok/s. Recommend the coordinator spend L16's slot on lenses with real byte leverage
(cut bytes/miss, τ-per-byte, overlap/R) rather than on further cache-prediction signals.
