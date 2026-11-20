# Assignment T8 — verify row cost at the 10.7 GB config (R6)

Goal: measure how much a verify cycle costs as the number of verified rows W grows from 1 to 8,
including expert bytes. This feeds the Phase 2 gate (R7 = τ(k,W)/T(W) ≥ 16.0 tok/s).

## Read first
- Spec R6/R7, plan.md step 5, tasks.md T8.
- Code map of current verify: VerifyBudget.cpp `parseSampledMaxRows()` already accepts 1..8;
  SPLASH_VERIFY_SAMPLED_MAX_ROWS + SPLASH_VERIFY_ADAPTIVE_SAMPLED=1 + `--verify auto` forces a row cap.
  Runtime.cpp:2652-2762 row selection; sampling.metal `draft_verify_rows` L1532-1610;
  MoE.cpp `moe_combine` L611-615 sums in fixed `slot` order.
  Baseline harness: copy spec 69's bench/run69.py into your worktree and edit the copy if needed;
  arm flags go inside the gpujob command after `env`.

## Steps (work ONLY inside your worktree)
1. Build your worktree (make BUILD=build-wt-70-t8 -j<N>). Confirm the baseline builds and flag-off is unchanged.
2. For W = 1,2,3,4,5,6,7,8 run a short decode at the 10.7 GB config through gpujob with
   `SPLASH_VERIFY_ADAPTIVE_SAMPLED=1 SPLASH_VERIFY_SAMPLED_MAX_ROWS=W --verify auto` (use run69.py's
   `--verify` option or set the server arg in your copy). Record from /status deltas:
   cycle wall time, expert read bytes, expert reads, accepted tokens, tok/s, phys_footprint.
   Two reps per W if time allows; report medians and spread.
3. Sibling rows: if feasible under a new default-off flag (e.g. SPLASH_VERIFY_SIBLING_TEST=1), fill the
   extra rows with the drafter's top-2..k siblings at the same position instead of the chain's later
   positions, and repeat a subset of W values. If not feasible in the time available, say so explicitly
   and state what the chain-only measurement does and does not tell us about sibling expert-union overlap.
4. Fit T(W) = ms per verify cycle and bytes(W) = MB per cycle (linear or simple piecewise; report R²).
   Write ./out/row-cost.md with the table, both fits, and a plain-language explanation of the cost shape.

## Hard rules
- No quantisation/KV quantisation/memory increase/quality loss. New behaviour behind default-off flags.
- Do not touch ExpertStore.cpp (Phase 1 owns it in another worktree) or SlotRecycler (Phase 3a owns it).
- Do not git add/commit. Finish with a short summary: W table, fits, files changed, and any kill signal
  (e.g. bytes(W) growing near-linearly with W, which would make R7 fail).
