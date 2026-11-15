# Implementation Notes — engine-per-layer-slots

## Context
Branch in `~/.kaplumba/dev/wt-stack`: `agent/stack`.
Greedy 48-layer allocation table from `spec/ideas-25tps/28-per-layer-slots`:
`115,122,112,76,95,106,115,106,84,78,82,89,117,95,94,68,74,94,123,94,103,96,129,77,90,75,81,85,99,93,85,58,69,90,108,92,93,106,152,62,63,84,112,72,88,92,82,89`
Total slots: 4,464.
Min slots: 58 (layer 31). Max slots: 152 (layer 38).
Baseline uniform: 93 slots per layer across 48 layers = 4,464 slots.
