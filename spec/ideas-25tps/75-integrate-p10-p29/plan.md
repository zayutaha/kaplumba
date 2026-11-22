# 75 Plan — Technical Design and Verification

## Architecture & Data Flow

### 1. P29: Fixed Split-K in `LinearGguf.cpp`
- **Location**: `runtime/ops/LinearGguf.cpp` in `~/.kaplumba/dev/splash-exact`.
- **Mechanism**:
  - `Linear::ggufBaseline`: When `SPLASH_SPLIT_INVARIANT=1` and `(n <= 640 && n % 8 == 0 && (k / 64) % 4 == 0)`, return `LinearConfig{.tile = LinearTile::GgufPrefill, .splits = 4}`.
  - `LinearPlan::scratchSize`: When `config_.tile == LinearTile::GgufPrefill` and `splits > 1`, size partials buffer as `splits * storageRows * n * sizeof(float)` and counters buffer as `rowTiles * colTiles * sizeof(uint32_t)`.
  - `Linear::addGgufPrefill`: When `splits > 1`, dispatch `prefillSplitKernel` with `{splitRowTiles, columns / tileN, splits}` and pass `partials` and `counters` Metal buffers.
- **Why it works**:
  - Distributes narrow prefill projections across 4 GPU threadgroup splits along the reduction dimension ($K$), eliminating GPU core under-utilization without altering summation order or numerical precision.

### 2. P10: 2048-Aligned Typeahead in `splash-chat`
- **Location**: `~/.kaplumba/bin/splash-chat`.
- **Mechanism**:
  - While user types in terminal input loop, monitor buffer length.
  - `cut_2048_aligned(text)`: Computes `aligned = int((len(text) / 3.4) // 2048) * 2048`.
  - If `aligned >= 33`, takes prefix up to `aligned * 3.4` characters, backed off to last whitespace.
  - Sends prefix to `/v1/chat/completions` in the background with `stream=False, max_tokens=1`.
  - Prefix tokens are committed to the engine KV cache.
  - When Enter is pressed, full prompt prefill hits the cache for all aligned 2048-token chunks.
  - Leaves `--expert-memory 4950M` intact.

## Verification & Sabotage Strategy (AGENTS §3)
1. **P29 Sabotage**:
   - Introduce an intentional 1-ulp bias in the split reduction kernel or alter split count to an unsupported dimension ($S=3$). Verify that bitwise identity test fails immediately with a diagnosable mismatch.
   - Revert sabotage and verify all test matrices match reference.
2. **P10 Sabotage**:
   - Set `_SPLASH_P10_SABOTAGE=1` (forces unaligned cut) and verify that cache hit count differs.
   - Verify greedy identity: output tokens for prompt with typeahead ON vs OFF must have identical md5.

## Risks & Fallbacks
- **Memory**: Ensure `SPLASH_CHAT_TYPEAHEAD=1` does not keep duplicate background buffers. Staging memory is per-request and reclaimed immediately.
- **Rollback**: If any test fails, revert `LinearGguf.cpp` and `splash-chat` to their clean `dfcca31` baseline.
