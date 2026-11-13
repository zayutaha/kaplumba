# 11 token-table-prefetch — the word itself tells us most of its parts
## Goal
Routing is strongly word-dependent, especially in early/mid layers. The engine already has a token→expert table
(stats only, 16 layers). Turn it into a predictor and fire reads for ALL drafted tokens' likely parts at step start,
before any GPU work — zero GPU cost, attacks the 73% "never requested" stalls. Target: lookahead misses −30%, ~+10%.
## Restrictions
Exact (prefetch only); no memory increase (table bytes carved from expert budget); confidence-gated to cap wasted bytes.
## Requirements
R1 Per-layer precision of table prediction measured offline. R2 Confidence-gated step-start prefetch for drafted
tokens. R3 Footprint unchanged (reported). R4 Sweep confidence/layer range ABAB x3; bytes/token reported.
## Acceptance
≥+6% tg/s with bytes/token ≤+8% and footprint ≤ today; committed default off.
