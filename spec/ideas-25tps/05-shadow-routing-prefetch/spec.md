# 05 shadow-routing-prefetch — use the resident-only pass for routing only
## Goal
Even if the resident-only model is a poor word-drafter, its per-layer routing may match the full model ≥85%.
Then run it once over DFlash's drafted block purely to learn which experts verify will need, and issue all 40 layers'
reads up front. Attacks the 73% "never requested" stalls directly. Target: stall 66 → ~30 ms → ~+30%.
## Restrictions
Exact; no memory increase; one shadow pass per step max; default off.
## Requirements
R1 Shadow pass produces routing for all block positions × layers. R2 Reads pre-issued, deduped against resident/in-flight.
R3 Report pass cost, stall before/after, tg/s ABAB x3.
## Acceptance
≥+15% tg/s median, exact, committed.
