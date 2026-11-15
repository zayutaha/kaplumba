# 45 — Multi-turn cache carry-over (keep last reply's experts through the next prompt)

## Goal
Raise kept-hit at the start of each new reply in multi-turn chat. Sims (agy r40-s6/out.md, r44/m4/out.md) say the next
prompt's prefill evicts the previous reply's decode working set, and that 90% of turn-2 decode experts were used in
turn-1 decode or turn-2 prefill; first-16-token hit +5–6 pt, first-64 +1.5 pt if protected/restored. Those are sim
numbers from a baseline (LRUP 93 slots) that is not production (LRFU + optimal table); prove it live first.
Target metric: multi-turn sampled tg/s (and per-turn first-64-token tg/s), without hurting TTFT.

## Non-goals / restrictions
- No memory increase (footprint bytes). No extra slots. No quality loss (cache policy only; output must be
  token-identical greedy). Must not undo spec 42 (SPLASH_PREFILL_SLOT_MARGIN=8, deployed).
- Owns ExpertStore.cpp, SlotRecycler.{hpp,cpp}. Spec 44 may add one const accessor header-side; rebase on it.

## Requirements
R0 Live measurement, production launcher env, 4-turn sampled chat (spec 43 bench/mt.py): per turn, kept-hit and tg/s
   for decode tokens 1-16, 17-64, 65+, plus TTFT. If turn≥2 first-64 kept-hit is within 1 pt of steady state, KILL.
R1 Implement (flag-gated, default off) the cheapest variant that the R0 data supports, chosen from:
   (a) prefill admission protects decode-touched slots: during prefill, victims come first from slots last used by
       prefill / not used by decode within the last N decode cycles; SPLASH_PREFILL_PROTECT_DECODE=N;
   (b) idle restore: after a reply ends and before/at next request, re-read the last reply's top experts that were
       evicted (budget ≤ the evicted ones; no new slots), SPLASH_TURN_RESTORE=1; must yield to the next request's
       reads (cancel on new request);
   (c) both. Measure TTFT; (a) must not raise TTFT by more than 3%.
R2 Tests: unit tests for victim selection order (sabotage: invert protection and see the test fail); greedy identity
   across a 4-turn session flag on/off.
R3 Live ABAB multi-turn, ≥3 interleaved pairs, fresh server per rep: overall tg/s median+range, per-turn first-64
   tg/s, TTFT, kept-hit, footprint bytes.
## Acceptance
Keep (default-on in launcher + deploy with backup) if overall multi-turn tg/s median ≥ +3% non-overlapping, or
first-64 tg/s ≥ +8% non-overlapping with overall not lower; TTFT ≤ +3%; identity PASS; footprint not higher.
## Open questions
None.
