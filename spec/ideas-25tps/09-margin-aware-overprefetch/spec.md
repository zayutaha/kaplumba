# 09 margin-aware-overprefetch — when the lookahead is unsure, fetch one more
## Goal
The 1-layer lookahead predicts the next layer's 8 parts from a partial sum; its mistakes cluster where the 8th
choice is a near-tie. The router's own margin says when. Fetch the 9th part only then: few extra bytes, many
fewer stalls. Target: lookahead miss rate down a third at <+5% bytes → ~+8%.
## Restrictions
Exact (prefetch only); no memory increase (uses existing lookahead slots or bounded extra ring); flag-gated.
## Requirements
R1 Offline evidence that misses correlate with small margins. R2 Conditional prefetch. R3 Theta sweep ABAB.
## Acceptance
Some theta gives ≥+5% tg/s with bytes/token ≤+5%; committed default off.
