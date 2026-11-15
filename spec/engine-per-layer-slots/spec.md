# spec/engine-per-layer-slots — Engine per-layer expert slot allocation

## Goal
Enable tailored per-layer expert slot counts in `ExpertStore.cpp` when block isolation
(`SPLASH_EXPERT_ISOLATE_BLOCKS=1`) is active. Today, every layer receives an identical
share (e.g. 93 slots = ~9.2 GB). By giving busy layers more slots and quiet layers
fewer slots (keeping the exact same total memory budget), reduce SSD read bytes by ~4.2%
and increase decode throughput by ~+2.2% with zero extra RAM.

## Non-goals / restrictions
1. Exact output: greedy generation must remain 100% bit-identical to baseline.
2. Zero net memory increase: total arena slots across all 48 layers must sum to exactly the existing total (4,464 slots).
3. Backward compatible: if `SPLASH_EXPERT_SLOTS_BY_LAYER` is unset, default uniform allocation behavior is preserved.
4. No Python changes in engine: engine modification in pure C++ in `~/.kaplumba/dev/wt-stack`.
5. GPU access discipline: serialized model benchmarking, exit code 75 respected, interleaved ABAB x3 testing.

## Requirements
R1. Parse `SPLASH_EXPERT_SLOTS_BY_LAYER` (comma-separated integers) in `ExpertStore.cpp`.
R2. When `SPLASH_EXPERT_ISOLATE_BLOCKS=1`, assign each block/layer its corresponding slot count from the table instead of throwing an exception.
R3. Validate that the table matches `blockCount` (48), each layer meets minimum slot requirements, and total arena bytes do not exceed `arenaBudget`.
R4. Provide the verified 48-layer greedy allocation table from `spec/ideas-25tps/28-per-layer-slots` (`sum=4464`, `min=58`, `max=152`).
R5. Verify build (`make -j8 build/splash`) and bit-identical greedy output against baseline.
R6. Run interleaved ABAB x3 benchmark (uniform vs per-layer) recording tg/s and MB/token.

## Acceptance criteria
- AC1. Engine compiles cleanly and loads successfully with `SPLASH_EXPERT_SLOTS_BY_LAYER`.
- AC2. Bit-exact greedy output matches baseline token-for-token.
- AC3. Interleaved ABAB x3 benchmark demonstrates reduced MB/cycle and throughput improvement within projected range (~+2%).
- AC4. Updated binary deployed to `~/.kaplumba/bin/stack/splash`.
