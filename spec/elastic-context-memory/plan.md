# Technical Plan — elastic-context-memory

## Architecture & Data Flow
1. **Initial Memory Split:**
   - In `splash-chat` / engine configuration, configure `--initial-context 2048` and `--max-context 16384`.
   - The memory planner budgets for a 2,048-token active KV pool and increases `expert-memory` by `(16384 - 2048) * 98304` bytes (~1.34 GB).
2. **Chunk Expansion Engine (`KvPool` / `Scheduler`):**
   - In `runtime/engine/KvPool.cpp` and `runtime/engine/Engine.cpp`:
     When the request's sequence length reaches `active_context_limit - chunk_margin` (e.g. within 64 tokens of the active 2k limit):
     - Trigger `expandContextChunk(1024)`.
     - Request `ExpertStore::shrinkTo(...)` to yield the required memory blocks.
     - Expand the KV page table / buffer by 1,024 slots.
     - Update active sequence ceiling.
3. **Sliding Window at 16k:**
   - In `runtime/engine/Engine.cpp`:
     When sequence length hits 16,384 tokens:
     - Log/emit warning: `"[warning] context reached 16k ceiling; applying sliding window eviction"`.
     - Evict the oldest `N` KV blocks (preserving system prompt / attention sink tokens at index 0..63) and shift position offsets.
4. **Safety & Fallbacks:**
   - If `ExpertStore::shrinkTo` cannot yield slots (all active in current cycle), queue the shrink until cycle boundary completes.
   - If physical footprint exceeds budget, cap expansion immediately.

## File Touchpoints
- `runtime/engine/MemoryPlan.hpp` / `cpp`: dynamic phase budgets.
- `runtime/engine/KvPool.cpp`: dynamic chunk growth.
- `runtime/model/ExpertStore.cpp`: `shrinkTo` / `grow` coordination.
- `runtime/engine/Engine.cpp`: token position monitoring, 16k warning, sliding window trigger.
- `bin/splash-chat`: CLI options and client warning display.
