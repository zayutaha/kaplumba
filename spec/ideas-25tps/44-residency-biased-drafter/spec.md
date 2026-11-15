# 44 — Residency-biased drafter (q̃), exact

## Goal
Fewer disk bytes per committed token. Draft proposals are drawn from q̃ ∝ q·exp(β·r(c)), where r(c) is the share of
candidate token c's predicted experts that are already resident. The verifier already consumes the probabilities the
drafter wrote (draft_select_dflash writes q_probs, sampling.metal:1535/1608/1617; acceptance reads them, :1755;
residual draw reads them, :748-765), so if q̃ is exactly what the proposal token was drawn from and what is written to
q_probs, sampled output stays distribution-exact and greedy stays greedy-identical. Target metric: multi-turn sampled tg/s.

## Non-goals / restrictions
- No memory increase (footprint in bytes, `footprint -p PID -f bytes`, steady and peak). Allowed extra: ≤64 KiB.
- No quality loss: greedy output token-identical; sampled path must use q̃ in BOTH proposal and acceptance/residual.
- No KV quantization; no verifier change other than reading q̃.
- Do not edit ExpertStore.cpp / SlotRecycler.cpp / RuntimeArenas.hpp (owned by spec 45). A read-only residency
  snapshot may be obtained through an existing public accessor; if none exists, add ONE const accessor in a header and
  say so in implementation_notes.md.

## Requirements
R0 Verify premise in code: show (file:line) that the proposal token at each position is drawn from the same values
   written to q_probs, that acceptance and residual use them, and that greedy acceptance does not depend on q
   magnitudes. If false, stop and report.
R1 Offline: from existing captures (~/.kaplumba/scratch/r38/cap*, spec 36 traces), estimate for β∈{0.5,1,1.5,2}:
   draft-row demand misses avoided and acceptance change (τ). Use TokenExpertTable predictions per candidate.
   The agy estimate (r44/m1/out.md: +5–8%, τ −0.5%) is a hypothesis, not a fact.
R2 Implement SPLASH_DRAFT_RESIDENCY_BETA=<float> (default 0 = off, bit-identical to today). Per cycle, upload a
   residency bitmap (48×512 bits) and per-candidate predicted experts (TokenExpertTable, layers it covers) and bias
   candidate scores before the softmax in draft_select_dflash; write q̃ to q_probs.
R3 Tests: (a) β=0 byte-identical output vs main; (b) greedy token identity at β=1.5, ≥4 prompts × 128 tokens;
   (c) a unit/kernel test that q_probs equals the distribution the token was drawn from; sabotage (bias proposal but
   write unbiased q) and show (c) fails. (d) sampled-distribution check: fixed seed many draws on a small case,
   chi-square vs target.
R4 Live ABAB on the production launcher env, multi-turn (reuse spec 43 bench/mt.py, 4 turns, sampled recommended
   settings), base vs best β, ≥3 pairs interleaved, report tg/s median+range, τ, MB/token, kept-hit, footprint bytes.
## Acceptance
Keep (default-on + deploy with backup) only if tg/s median ≥ +3% with non-overlapping ranges, identity PASS, footprint
not higher. Otherwise KILL with numbers.
## Open questions
None.
