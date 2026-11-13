# 04 self-draft-phase2 — the target model as its own drafter, end to end
## Goal
If spec/splash-self-draft-resident shows per-token acceptance ≥0.75 and projected ≥22 tg/s, build it: resident-only
target drafts B=6-8 tokens with no SSD reads; its routing pre-issues every verify read; verify is exact.
Expected: tau 2.7 → 5+, SSD stall 66 → <30 ms. This is the route past 25.
## Restrictions
Exact; no memory increase (draft KV must fit inside today's budget: report it); DFlash kept behind a flag.
## Requirements
R1 Draft loop (B tokens, q recorded, routing recorded). R2 Read pre-issue from draft routing. R3 Exact acceptance.
R4 ABAB x3 vs today's stack on 3 long prompts, sampled settings, plus memory footprint via /usr/bin/time -l.
## Acceptance
≥25 tg/s median sampled on long replies, exactness test pass, footprint not above today's. Committed, default off until the user approves go-live.
