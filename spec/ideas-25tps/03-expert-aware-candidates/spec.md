# 03 expert-aware-candidates — let the drafter prefer words whose parts are already in memory
## Goal
Speculative sampling is exact for ANY proposal as long as q is reported honestly. So when two draft candidates are
near-tied, choose the one whose experts are resident: zero SSD bytes for that token, small tau cost. Trades a
little acceptance for a lot of bytes (109 MB/token demand today). Target: -25% bytes/token at ≤-5% tau → ~+10%.
## Restrictions
Exact output (distribution-identical, tested); memory: the token->expert table is carved out of the existing expert
budget (net zero); no training.
## Requirements
R1 Residency-aware re-rank among candidates within epsilon of top-1. R2 q reflects the final proposal. R3 Exactness
distribution test passes. R4 Report bytes/token, tau, tg/s vs epsilon (0 = today).
## Acceptance
Some epsilon gives ≥+8% tg/s ABAB with exactness test passing; committed, default off.
