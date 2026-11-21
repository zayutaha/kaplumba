verdict: SURVIVES

killing fact (if KILL): none found on the exact angle — the intended mechanism is distribution-exact. Single q buffer proof: `DecodeTensor::ProposalProbs` is bound as the draft-select writer (Runtime.cpp:2715, DraftSelector.cpp:148), as `SamplingBuffers.draftProbabilities` for the residual draw (Runtime.cpp:1568, Sampling.hpp:123, Sampling.cpp:311), and as `AcceptanceBuffers.proposalProbabilities` for acceptance (Runtime.cpp:2917, Sampling.hpp:134, Sampling.cpp:396) — one buffer, so drawn q == written q == residual q.

recomputed gain (physics angle): not my angle (exact). For reference only: claimed ≤6.5% byte cut → 12.54 tok/s is a dead-list-capped DERIVED figure (w1b-GB1.md:13; breakeven δ≤0.811ε, w1-L12-inte:31).

what would prove it offline (if SURVIVES/UNSURE):
- data: draft_reference.bin (3154 cyc ×7×16 candidates + raw logits + q, FACTS.md:105) + routes.jsonl `inverse` (FACTS.md:101-102).
- script: for β in {0,.1,...,1}, set q̃=softmax(scores+β·resident) and replay accept `u·q̃<p` + residual `(p−q̃)_+`; compare committed-token histogram to β=0 over ~200 seeds (require KL≈0).
- sabotage: accept with q̃ but draw residual from q_unbiased → histogram MUST diverge (proves test detects drawn≠written).
- greedy check: assert greedy argmax tokens bit-identical with the bias applied inside vs outside the `if(sampling)` branch.

notes:
1. EXACT core: softmax writes q at sampling.metal:1427-1433; the SAME q is drawn at :1511-1520, read for accept via sparse_lookup at :1661-1665, and used for residual at :764-766 (all `ProposalProbs`). Biasing scores before :1427 keeps all three consistent → exact for any full-support q; greedy argmax (:1521-1526) never reads q.
2. MANDATORY GATE A: insert the bias INSIDE `if(sampling)` (sampling.metal:1400), after the common scores at :1387-1389. Adding it to shared `scores[i]` would change greedy argmax (:1521-1526) and greedy token-equality acceptance → greedy no longer token-identical.
3. MANDATORY GATE B: modify scores BEFORE the softmax (:1427-1433), so drawn q (:1511-1520) == written q (:1513) == accept/residual q. Rewriting q only at acceptance (after the draw) is INEXACT — this is the "provided drawn q equals written q" condition.
4. GATE C: exp-based bias preserves support over the 16 candidates; never zero a candidate whose target p>0 (residual `(p−q)_+` still covers it, but keep support full/intact).
5. No exactness kill; real kills are history (D14 = spec 44, ≤6.5% bytes / ~2% realistic — 44-residency-biased-drafter/implementation_notes.md:10; SIXTY_LOG.md:128) and physics (breakeven δ≤0.811ε, w1-L12-inte.md:31), owned by other killers.
6. Residency signal (mincore / past arena slots) is past-state only → no leak of this cycle's target draws; VerifyBudget row mispricing changes speed, not distribution (verified prefix is a stopping time on draft-only info).
