# spec 100 — trained expert predictor (feasibility first)

## Goal
User 2026-11-24 "go ahead". Today's next-layer lookahead (layer L+1's router applied to layer L's state) is ~50%
precise / ~56% recall; ~1/3 of SSD reads are unpredicted and lookahead depth 2/3 lost 10% (bad guesses cost SSD
bytes, the bottleneck). Test whether a tiny TRAINED predictor (per target layer, input = router-input hidden state
of an earlier layer, output = expert set 1..4 layers ahead) is clearly more accurate. Timing-only, so exact.

## Phase A (this spec): data + offline verdict. No engine behaviour change.
R1 Engine flag SPLASH_HIDDEN_TRACE=<path> (+ _LIMIT_BYTES): for every DECODE MoE block, write the exact vector the
   block's router consumes, for each LIVE verify row: fp16, with a JSONL index (cycle id, block, row, offset) whose
   cycle/block/row numbering matches SPLASH_MOE_TRACE records of the same run (so labels join exactly). Off ⇒ no
   cost, no allocation. Readback must not change outputs (copy after the GPU wrote it; if a sync is needed it is
   trace-only).
R2 Unit test of the writer/index format; a check that the dumped vector of a block equals the router input (e.g.
   re-apply router weights in a test, or compare to an existing debug path). Sabotage: dump the wrong buffer ⇒ test
   fails. Clean -Werror build. Worker does not load the model.
R3 (coordinator) One short chat run with ≥6 varied prompts (train) + a second run with different prompts (test),
   SPLASH_HIDDEN_TRACE + SPLASH_MOE_TRACE + SPLASH_EXPERT_PREDICTOR_TRACE (today's predictions, baseline).
R4 (coordinator, offline Python research tool) Train per-target-layer linear/MLP multi-label predictors
   (h_L → experts at L+k, k=1..4); score precision/recall@budget on the TEST run vs today's lookahead. GO only if
   recall at today's precision rises by ≥ 15 points at k=1 or useful (≥ today's k=1) accuracy at k≥2.

## Restrictions
Exact output; ≤ +0.1 GB if later built; no retraining of target/drafter; no new hardware; no Python in engine.
