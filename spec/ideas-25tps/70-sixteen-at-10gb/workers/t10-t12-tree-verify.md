# Assignment T10–T12 — exact multi-candidate tree verify (R8/R9)

ONLY START if T7 (offline τ table) + T8 (row cost) give a (k,W) with τ(k,W)/T(W) ≥ 16.0 tok/s.
Check ./out/R0-verdict.md equivalent: wt-70-t7/out/summary.md and wt-70-t8/out/row-cost.md.

Goal: implement flag-gated, EXACT multi-candidate verification: several candidate tokens per position,
tree attention mask, per-branch recurrent state, commit only the accepted branch.

## Read first
- Spec R8/R9/A3, plan.md step 7, tasks.md T10–T12.
- Code map (verify in your worktree):
  * VerifyBudget.hpp:77 kSampledMaxRows=4; VerifyBudget.cpp:115-124 parseSampledMaxRows accepts 1..8.
  * Runtime.cpp:2652-2762 row budget/selection; sampled cap at 2755-2757.
  * sampling.metal:1649-1672 `accept_sampled_lane` = current single-candidate `u < p/q`;
    `decode_accept_dflash` L1839-1871; `draft_select_dflash` L1359-1530 produces 16 candidates/position
    (ProposalProbs L1428-1433, one token chosen L1521-1528).
  * Attention mask computed on the fly at paged_attention_tile.h:174-268 (causal_end L196-197,
    score masking L224); no mask buffer exists. Sibling K/V must have distinct staged slots.
  * GDN state: gdn.metal:31-62, one HeadDim² matrix per (lane,layer,head), advanced through 8 rows
    L249-281; per-branch copies needed.
  * Combine order fixed `slot` index (MoE.cpp:611-615 / moe.metal:451-476) — do not change it.

## Steps (work ONLY inside your worktree)
1. New flag `SPLASH_MULTICAND_VERIFY=1` (default off). Implement the exact acceptance rule from T7's
   verified script: draw k candidates without replacement from the drafter q, recursive rejection sampling
   with residual update on each rejection. Implement it in the engine's sampled acceptance path and add a
   CPU-side unit test (dev/tests/engine/) that checks the accepted-token distribution equals p within 3σ
   over 1e6 draws on a small vocab, with a sabotage of the residual update that FAILS — record the message.
2. Tree layout from the gate's chosen (k,W): anchor + chain of top-1 + k−1 siblings at the first m positions.
   Extend the verify attention kernel with a per-row visible-end/parent mask (tree mask). Test: a tree of
   one chain must be BIT-IDENTICAL to today's verify (flag off / k=1).
3. Per-branch GDN/state scratch: bounded by W_max, fixed size, no context-length dependence; commit only the
   accepted branch. State the exact extra bytes in ./out/memory.md and prove the total stays inside the
   10.7 GB gate (run69.py footprint + vm_stat wired/cached + zero swap growth).
4. Greedy ident suite flag on vs off (`--verify auto`, temperature 0) and same-seed sampled regression.
   Coverage claims require sabotage runs that fail.
5. Write ./out/phase2-result.md: what was implemented, exactness proof, memory numbers, tok/s ABAB ×2
   (through gpujob, 10.7 GB config, scenario tg4), and whether A3 is satisfied.

## Hard rules
- Only your worktree. No installed binary/model changes. No quantisation change, KV quantisation,
  quality loss, memory increase above the 10.7 GB gate, Python in engine code, new hardware ideas.
- Do not touch ExpertStore.cpp or SlotRecycler (other workers own them). Do not git add/commit.
- Finish with a short summary: exactness test result, greedy identity, memory delta, tok/s, sabotage messages.
