# 17 cache-policy-simulator — find the ceiling of the cache before building anything
## Goal
Three queued ideas (07, 14, 16) try to raise the 82% hit rate. Before spending agents on them, replay real routing
logs through a simulator and ask: what does the perfect (clairvoyant) policy achieve with today's memory? If the
answer is 85%, those ideas are capped at +3 points and we stop; if it is 92%, we know which policy gets closest.
No model runs beyond one logging run; the rest is offline.
## Restrictions
Research/tooling only; exact engine untouched; one logging run at most.
## Requirements
R1 Routing log. R2 Simulator: LRU, LFU, layer-aware, hot-pin, Belady. R3 Table + recommendation.
## Acceptance
Table committed; explicit go/kill for 07, 14, 16 with the Belady number.
