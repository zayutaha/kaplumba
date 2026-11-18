# Tasks
- [x] T1 Re-collect dataset (agy). 6,269 decode tokens, 19 multi-turn requests, 3 domains; ~/.kaplumba/data/draft-proofreader
  (162 MB + 4.3 MB draft_reference, 3,154 cycles). Verify + sabotage pass. Tools: tools/ (Python, offline only).
- [x] T2 Bounds (agy; evidence/t2). Verdict GO:
  - Oracle top-8 proofreader: τ = 4.13 at width 5 → ~24.0 tok/s DERIVED (+58%); top-16: 4.40 / 25.6 tok/s.
  - Full oracle: 8.0 at W8 = 33.6 tok/s.
  - Drafter as-is: τ 1.95, best 15.2 tok/s at W2.
  - Cost model T(W) = 62.35 + 21.95·W ms (DERIVED from spec 30; each verify row ≈ 22 ms, mostly expert reads).
  - When a draft is rejected, the right token is in the drafter's top-8 77-91% of the time.
  - CAVEAT: the live auto width capped verification at ≤4 rows, so the analysis only scored positions 1-4. W5 and W8 bounds
    are therefore truncated (W5 = W8 in the table). Positions 5-7 need scoring against the committed tokens (T3).
  - CAVEAT: the oracle knows the realised sample. A learned proofreader gets a fraction of the oracle gap.
- [x] T3 (offline, no GPU) Rescore positions 5-7 using the committed continuation (the drafter's 7x16 candidates exist for all 7
  positions); recompute bounds at W5-8. Then a CHEAP learned-proofreader probe: a tiny model (e.g. a re-ranker over the drafter's
  top-16 at each position, input = drafter logits + candidate tokens of earlier positions + target features at the anchor)
  trained on 80% of the requests, tested on 20% held-out. Report the held-out τ at W2-8 and the tok/s through the cost model.
  GO for engine work only if held-out ≥ +30% tok/s. Verdict NO-GO (-1.0% vs as-is best, +9.5% vs live; switching precision 5.6-8.5% cannot overcome cand 0 base rate in sequential verify). Stop: no T4.
- [ ] T4 Engine design (only after T3 GO): Metal re-ranker, memory proof, exact q accounting in the verifier.
