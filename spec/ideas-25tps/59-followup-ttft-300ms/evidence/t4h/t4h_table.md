# T4h: stopped at workspace gate

**Summary:** No source changes were made. A fixed 32-way absolute-position KV partition would make partial and merge order stable, but the existing plan's allocation bound grows from 256 to 8,192 split slots for a 2,048-row chunk. For the layer-3 Qwen geometry (24 query heads, head dimension 256), the planner formula gives 50,724,864 bytes before and 1,623,195,648 bytes after, a **1,572,470,784-byte (1.46 GiB) increase**. Per the T4h memory instruction, work stops here for a decision; no build or GPU gate was run.

## Workspace calculation from the plan

`PagedAttention::prefillWorkspace` bounds slots as `max(tiles * prefillSplits(tiles))` for every tile count through the chunk maximum (`runtime/ops/PagedAttention.cpp:303-315`). At 2,048 rows there are 256 eight-row tiles. The current row-count plan peaks at 256 slots over tile counts 1..256. A fixed 32-split plan requires 256 * 32 = 8,192 slots. Each slot covers `8 * 24 * 256` float partials plus `8 * 24 * 2` float statistics:

| Plan | Slots | Partials + statistics | Total bytes |
|---|---:|---:|---:|
| Current bound | 256 | 198,144 bytes/slot | 50,724,864 |
| Fixed 32 splits | 8,192 | 198,144 bytes/slot | 1,623,195,648 |
| Delta | +7,936 | — | **+1,572,470,784** |

This is a planner-formula calculation, not a runtime allocation measurement. No persistent allocation or phys_footprint measurement was made.

## Gates

Gates 1-5 were not run because the proposed fixed-split plan exceeds the explicit workspace limit. Gate 6 identifies the workspace increase above; this fails the no-increase requirement. No sabotage, model dump, prompt identity, speed, or footprint data were collected. No gpujob logs were created for T4h.
