# W1 / L26 — Drafter cost per cycle, exact reductions — physicist

## Bound first (the answer to "what can this lens give?")

**Ceiling: +4% tok/s (12.19 → ≈12.7), and that requires a FREE drafter. Realisable: ≈+1%. This lens cannot reach 24.4.**

Steps (all from FACTS.md §Frame, §Baseline, §Cycle time ledger):
- BASE: 472.6 MB/token, τ=2.055, 168.2 ms/cycle, 12.19 tok/s — MEASURED `FACTS.md:13-15`.
- Calibrated fixed work G = 32.73 ms/cycle; SSD rate R = 4.84 GB/s; page-cache fraction f = 0.301 — MEASURED fit `FACTS.md:131-133`.
- B/cycle = 472.6 × 2.055 = 971.2 MB = 0.9712 GB; SSD term = 0.9712 × 0.699 / 4.84 = 140.3 ms; wall_cycle = 32.73 + 140.3 = 173.0 ms → 11.88 tok/s (model, −2.6% vs measured, within ±5%).
- Drafter cost upper bound d = 7 ms/cycle — GUESS `FACTS.md:48`, source `18-ane-drafter/feasibility.md:35` (its neighbours :33-34 tag the same estimate GUESS; F8b-a calling it MEASURED is wrong, FACTS corrects it). The drafter backbone itself is only ~1.2 ms [GUESS] `feasibility.md:33`; the bulk is the shared lm_head pass + selector.
- Drafter sits inside G (GPU kernels 41.03 ms @15GB, "dense GGUF 15.22 (lm_head and drafter inside)" `FACTS.md:41-44`). d ≤ 7/32.73 = 21% of G, but only 7/173 = 4.0% of the cycle. Set d = 0 (impossible — a drafter is required): cycle −4.0% → tok/s +4.2% → 12.19 → ≈12.7. Need +100% (24.4). **~25× too small.**
- With the realistic d = 5.5 ms: +3.2% → ≈12.6. Still ~30× short.

Why the big τ lever is closed here: the drafter sets τ, but every τ lever that is not "retrain the drafter" is dead or belongs to another lens — fine-tune flat (2.3809→2.3749 `w0-F8c-c.md:12`), sampler-alignment +0.6% τ (:23), proofreader −1.01% (:29), residency-bias ≤2% (`w0-F8b-a.md:9`), "turn off 54% unused speculation" −5.4% (`w0-F8c-c.md:60`), verify levers 0.00% (:70). Multi-candidate verify is allowed (`spec.md:20`) but costs bytes → lens B, not L26. The oracle τ=4.129→23.99 tok/s bound (:30) knows the realised sample and is not realisable.

Realisable L26 numbers, all sub-gate: proposalQkv reorder + deferred-retry copy 0.42+0.27 ms [GUESS @15GB] `w0-F8c-c.md:11` (=0.4% cycle); monolithic decode graph 1.5 ms [DERIVED, PARKED] `61-decode-one-command-buffer/tasks.md:15-16` (=0.9%); skip-unused-verify-rows 2.66 ms of 15 ms [DERIVED, wall-clock unmeasured] `w0-F8c-c.md:64` (=1.5%). Adding all three optimistically ≈4–5 ms/cycle ≈+2.5% → ≈12.5 tok/s. Spec 43's 8-bit drafter already failed the +3% keep gate at +2.0% with footprint going UP (`w0-F8b-a.md:8`).

Only one idea clears the "concrete + exact" bar; it is a stackable minor, not a path to 2x.

---

### IDEA Fuse the two lm_head passes (draft + target verify) into one weight-resident dispatch
- lens / stance: L26 drafter cost / physicist (realisable part of the bound).
- mechanism: The DFlash drafter runs 8 rows in one batched forward (`Model.hpp:603` draftQueryRows=8; `ExecutionGeometry.h:5-6`), then applies the **target's** vocabulary head to its 8 finalHidden rows (`DFlashDraft.cpp:336-341`; projection passed from `Runtime.cpp:2694-2696`). Later in the SAME command graph the target verify applies that identical head to its own hidden rows (`Runtime.cpp:1943`, `Qwen4ExpTarget.cpp:758-762`). Two dispatches read the same resident 0.53 GB Q6_K lm_head buffer (`FACTS.md:55`). Concatenate the draft and target input rows into one GEMM dispatch, reading the weight tile once, writing two disjoint logits regions (~8×248,320×4 ≈ 8 MB extra scratch) so the selector still sees draft logits (`Runtime.cpp:2711`). Both heads are already in one command buffer per cycle (`Runtime.cpp:4118,4127-4130`).
- exact because: it is one linear projection with identical weights and identical row vectors, split into two output regions; no logit, probability, candidate or acceptance-rule value changes. Greedy tokens and the sampling distribution are untouched (spec 73 non-goals, `spec.md:28-35`).
- memory delta: +~8 MB scratch (second logits region); no new weights, no arena change. Total stays ≤10.7 GB.
- gain arithmetic: one avoided read of 0.53 GB lm_head `FACTS.md:55` at decode bandwidth 95% of 203 GB/s ≈ 200 GB/s (`w0-F8c-c.md:61`, MEASURED) → 0.53/200 = 2.65 ms/cycle (DERIVED). Cycle 173.0 → 170.3 ms → 11.88 → 12.07 tok/s model, i.e. +1.5% → 12.19 → ≈12.4 tok/s measured (DERIVED). ~1/25 of the needed +12.2 tok/s.
- dead-list check: closest is the 61 monolithic decode graph (PARKED, ~1.5 ms/cycle ≈1%, `w0-F8b-a.md:39`, `61…/tasks.md:15-16`) and 70 "fused dense decode dispatches" ≤+0.4 tok/s (`w0-F8c-c.md:49`). No changed condition is claimed; the difference is scope — this is one specific double read of one weight buffer inside an already-single command buffer, not a 48-step graph rewrite. It stays below the +3% keep gate and does not change go/no-go.
- cheapest offline test: capture the current per-cycle command graph (`SPLASH_RUNTIME_INSTRUMENTATION` dispatch names, `Runtime.cpp:4135-4139`) on a saved 1-cycle trace; count lm_head dispatches and their input/output buffers; build a Metal microbench of one fused vs two separate q6_k GEMMs at M=8 and M=verify_rows and compare ms — no model load needed. KILL if fused minus separate < 0.5 ms/cycle. Also KILL if the weight buffer is already served from cache in the second dispatch (would make the saving ~0).
- confidence: **low** — the fusion is mathematically straightforward and the double read is confirmed in source, but the logits buffer is shared/overwritten between draft and target (`Runtime.cpp:1943` vs `2686`), scratch layout may block concatenation, and the gain is inside the historical noise band (±0.2–1.0 tok/s, `FACTS.md:12`).

**Note on "more ideas":** I deliberately report one. The other L26 reductions on disk (0.42/0.27 ms reorder, 1.5 ms monolithic graph, 2.66 ms unmeasured row-skip) are all sub-+3% re-proposals with no changed condition; the larger knobs (8-bit drafter, ANE split, fewer draft rows, proofreader) are already killed with numbers cited above. None is a route to 24.4, so padding the record count would mislead. Drafter cost only matters for 2x **indirectly** — if per-verify-row cost fell enough to buy a higher τ at constant GPU time — and that is lens B's multi-candidate-verify question, which must be answered against bytes/token, not against this lens.
