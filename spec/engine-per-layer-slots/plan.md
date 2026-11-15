# Technical Plan — engine-per-layer-slots

## Architecture and Data Flow
In `ExpertStore.cpp`:
1. Function `expertSlotsByLayer()` parses `SPLASH_EXPERT_SLOTS_BY_LAYER` as a `std::vector<uint32_t>`.
2. Inside `ExpertStoreCapacityPlan::plan(...)`:
   - When `isolateBlocks` is true and `expertSlotsByLayer()` returns a non-empty vector:
     - Check `slotsByLayer.size() == blockCount` (48 for Qwen Flash).
     - Calculate each pool's required minimum slots.
     - Assign `pool.slots = slotsByLayer[block]` and compute `pool.arenaBytes`.
     - Check total bytes against `arenaBudget` and individual buffers against `bufferCapBytes`.
     - Set `plan.pools = pools` and return without executing uniform binary search.
3. Wire optimal table into `splash-chat` or launcher:
   `115,122,112,76,95,106,115,106,84,78,82,89,117,95,94,68,74,94,123,94,103,96,129,77,90,75,81,85,99,93,85,58,69,90,108,92,93,106,152,62,63,84,112,72,88,92,82,89`
   Total sum = 4,464 slots (identical to 93 * 48).

## File Touchpoints
- `~/.kaplumba/dev/wt-stack/runtime/model/ExpertStore.cpp`: add `expertSlotsByLayer()`, support in `ExpertStoreCapacityPlan::plan(...)`.
- `~/.kaplumba/bin/splash-chat`: optionally configure `SPLASH_EXPERT_SLOTS_BY_LAYER` in `ENGINE_ENV`.
- `~/.kaplumba/bin/stack/splash`: deploy compiled binary.

## Risks and Fallbacks
- If `SPLASH_EXPERT_SLOTS_BY_LAYER` is invalid (wrong count, exceeds budget, or below minimum), fallback to throwing a descriptive `std::invalid_argument` before allocating GPU buffers.
- If unset, the existing uniform allocation runs unchanged.
