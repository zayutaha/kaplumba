verdict: KILL

killing fact (if KILL): Jeon Thm 3.1 is a single-level **tree** result: the k without-replacement candidates are sibling NODES, and continuation after accepting one requires that node's own target-evaluated child subtree ("continue ... if child nodes exist"; otherwise sample from q(·|τ)) — ar5iv:2402.14160 §3.2.2. Splash has ONE chain per lane: position j+1's candidate q uses j's SELECTED token (`predecessor_index = selected; token[j] = candidates[j*C+selected]`, sampling.metal:1527-1528; edges keyed on predecessor, :1385), verify rows are conditioned on ProposedTokens/chain (`addVerifyInput(...DraftInputTokens, ProposedTokens, InputTokens...)`, Runtime.cpp:3006-3012), and accept continues to the next position (`while(accepted<7)... output_tokens[accepted]=token; ++accepted`, sampling.metal:1659-1667; `p = target_rows[accepted].draft_probability`, :1664). If RRSw accepts any candidate other than the chain token at a position with later rows active, those later target rows / GDN-KV commits are p(·|WRONG prefix) — the sampled distribution changes. Greedy is fine (separate accept_greedy_lane, :1831-1837); the sampled branch is the kill.

recomputed gain (physics angle): n/a — killed on exactness before byte math. Note: the claimed ×1.10 τ (2.3716→2.6093 at W=4) is a SINGLE-POSITION number (wt-70-t7/out/summary.md:15,29) fed into `tau=1+a1+a1·a2+...` (:11), which assumes continuation after ANY accept; it never checks that the accepted candidate IS the chain token. That continuation branch is exactly the inexact one, so the ×1.10 is not realizable at fixed rows.

what would prove it offline (if SURVIVES/UNSURE): n/a (KILL).

notes:
- "Stop on non-chain accept" is the only exact fix: emit the accepted candidate, then end the cycle. It collapses the gain — continuation prob becomes P(accept AND accepted==chain) < a1(k), unmeasured anywhere; T7 records only a1(k), not candidate identity.
- A mathematically faithful multi-level RRSw needs k children/level × L verify rows (RSD-C N_l=∏b_l), i.e. the already-killed tree/unconditional-tree-verify family (FACTS.md:116, D15 union 2.09×), NOT "candidates inside one row at zero bytes".
- T7's brute-force max|exact−p| ≤1e-13 (summary.md:48-58) is single-position only; it cannot exercise the multi-position branch under test — the AGENTS §3 false-coverage pattern.
- Resident-candidate ordering (GB2-03) independently breaks RRSw: accept ratio must use the conditional q of the ACTUAL draw order; GB2-03's "ordering changes neither p, q, nor the accept test" holds only for single-candidate Leviathan verify.
- Nucleus-mask / q-surgery pieces (GF2-04/07) are exact if honest q is written and p>0 support is kept — they do not rescue the chain-prefix break.
