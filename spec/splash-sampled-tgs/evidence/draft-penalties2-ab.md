# SPLASH_DRAFT_MATCH_PENALTIES 0 vs 2 (cand15), single-turn + multi-turn
Clean runs only (make/clang idle before and after). Contaminated: pen0 a0_2, a0_3; pen2 a2_2.
Single-turn tg/s (1024 tok, seq-sampled, keep-lane):
- pen0 clean (a0_1 14.68, a0_4 14.29): median 14.48, spread 14.29-14.68 (n=2)
- pen2 clean (a2_1 14.55, a2_3 14.65): median 14.60, spread 14.55-14.65 (n=2)
- Contaminated, excluded: pen0 14.45, 14.57; pen2 14.83
Acceptance (accepted/drafted): pen0 75.2%, 75.6% (mean 75.4%); pen2 71.9%, 74.7% (mean 73.3%)
TTFT single-turn: 12.3-12.6 s both arms.
Multi-turn (mt_run, nothink, one run each):
- pen0: token-weighted 12.78 tg/s, per-turn 12.0-14.3; TTFT ms [2800, 15700, 98900, 9900, 91000, 76500]
- pen2: token-weighted 14.20 tg/s, per-turn 13.1-14.9; TTFT ms [2400-2700 each]
- pen0 MT post-run build check not captured (caveat).
Verdict: no single-turn gain. Acceptance is slightly lower with pen2, and tg/s is within spread.
Multi-turn pen2 +11% (14.20 vs 12.78) on one run each, with much steadier TTFT, but unreplicated and pen0 TTFT spikes unexplained. Needs repeat before any claim.
