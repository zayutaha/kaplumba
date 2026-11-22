# 76 Plan — Context-Elastic Expert Arena

## Architecture and Data Flow

In the current engine architecture (`runtime/model/ExpertStore.cpp` and `RuntimeArenas.cpp`), the expert arena size is statically determined at startup based on `--expert-memory 4950M`, yielding 2,362 slots regardless of active sequence length. Simultaneously, `KvCache` pre-allocates or budgets for up to `--max-context 16384`.

For short and medium contexts ($L \le 2,048$), the KV cache utilizes only a fraction of its memory headroom. By implementing an elastic coordination layer between `KvCache` and `ExpertStore`:

```text
At Context <= 2,048 tokens:
[Dense Weights: 3.62 GB] [Active KV: 0.15 GB] [Elastic Expert Arena: 7.14 GB (3,562 slots)] [Runtime: 0.5 GB]
===> Total Steady Memory: 10.65 GB <= 10.70 GB!
Cache Hit Rate: 75% | SSD Wait: 50 ms | Decode Speed: 21–23 tok/s

As Context grows (2,048 -> 4,096 tokens):
[Dense Weights: 3.62 GB] [Active KV: 0.80 GB] [Elastic Expert Arena: 5.90 GB (2,962 slots)] [Runtime: 0.5 GB]
===> Coldest slots evicted via LRFU | Total Steady Memory: 10.70 GB

At Context >= 4,096 tokens:
[Dense Weights: 3.62 GB] [Active KV: 1.50 GB] [Baseline Expert Arena: 4.74 GB (2,362 slots)] [Runtime: 0.5 GB]
===> Reverts to baseline 2,362 slots
```

## Touchpoints

1. `runtime/model/ExpertStore.hpp` & `ExpertStore.cpp`:
   - Introduce `elasticSlots(uint32_t activeContextTokens)` to dynamically adjust active arena capacity.
   - Extend `SlotRecycler` to respect elastic slot target, reclaiming excess slots using existing LRFU scores.
2. `runtime/model/Runtime.cpp`:
   - Update `Runtime::decode` cycle preparation to observe current context length and notify `ExpertStore`.
3. `~/.kaplumba/bin/splash-chat`:
   - Enable `SPLASH_CONTEXT_ELASTIC_ARENA=1` in engine environment.

## Risks and Fallbacks
- **Risk**: Heap fragmentation when resizing buffers.
  - **Fallback**: Pre-allocate the physical virtual address space (virtual reservation without committing physical pages until needed), or use page-aligned sub-allocations.
- **Risk**: Eviction latency spike during rapid context growth.
  - **Fallback**: Asynchronous gradual eviction spread across decode cycles (evict at most 32 slots per cycle).
