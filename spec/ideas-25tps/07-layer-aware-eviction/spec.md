# 07 layer-aware-eviction — stop throwing away parts we are about to use
## Goal
Hit rate is ~82%. The cache evicts without knowing (a) which layer we are on this step — parts of layers already
passed are safe victims, parts of layers ahead are not — or (b) which parts the lookahead has already named.
Use that free knowledge. Each +1% hit ≈ −6 MB/token ≈ −1.5 ms step. Target 82 → 86%+, ~+5% tg/s, zero cost.
## Restrictions
Exact; no memory increase (same slot count); flag-gated; ABAB.
## Requirements
R1 Victim order: executed-layer first, then lowest conversation-frequency; never evict lookahead-named parts.
R2 Prefill-end warm set weighted by recent prompt routing. R3 Hit-rate and tg/s ABAB x3.
## Acceptance
Hit rate +3 points or more with no tg/s loss; committed.
