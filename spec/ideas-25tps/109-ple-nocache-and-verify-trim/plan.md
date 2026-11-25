# Technical Plan — Spec 109

## Architecture & Data Flow
1. **PLE Stream Isolation (`SPLASH_PLE_NOCACHE=1`)**:
   - File: `runtime/model/WeightSource.hpp`, `runtime/model/WeightSource.cpp`
   - Add `enum class WeightCacheMode : uint8_t { Environment, BypassCacheNoReadahead };`.
   - Overload `WeightSource::WeightSource(const std::filesystem::path &path, WeightCacheMode mode)` (keep existing single-arg constructor delegating to `WeightCacheMode::Environment`).
   - Add `[[nodiscard]] bool bypassCacheNoReadahead() const noexcept;` (for deterministic testing).
   - In `WeightSource::Impl`: when `mode == WeightCacheMode::BypassCacheNoReadahead`, always set `fcntl(file, F_NOCACHE, 1)` AND `fcntl(file, F_RDAHEAD, 0)` cleanly, failing cleanly via `fail(...)` if either returns `< 0`.
   - File: `runtime/model/GgufTarget.cpp` (`GgufTargetLoader::streamTable()`)
   - When `SPLASH_PLE_NOCACHE=1`, create an internal owner struct holding `{std::shared_ptr<const GgufPlanned> planned; WeightSource bypassSource;}` and pass an aliasing `std::shared_ptr<const WeightSource>` to `openRowReader(...)` pointing to `bypassSource`, keeping `planned` alive for buffer/descriptor lifetimes and delegating reads/`checkUnchanged()` directly to `bypassSource`.

2. **Verify-Row Trimmed PLE & Token Embedding Staging (`SPLASH_PLE_VERIFY_TRIM=1`)**:
   - Files: `runtime/model/QwenTarget.hpp`, `runtime/model/QwenTarget.cpp`, `runtime/model/Qwen4ExpTarget.hpp`, `runtime/model/Qwen4ExpTarget.cpp`, `runtime/model/Qwen4Steps.hpp`, `runtime/model/Qwen4Steps.cpp`, `runtime/model/StreamedEmbedding.hpp`, `runtime/model/StreamedEmbedding.cpp`, `runtime/model/Runtime.cpp`
   - Add `metal::MetalBuffer verifyRows = {}` as an optional trailing parameter to `addVerifyInput(...)`.
   - Pass `decodeArena->batchSlice(DecodeTensor::VerifyRows, lanes)` in `Runtime.cpp:encodeBatchVerifyInput`.
   - In `Qwen4Steps`: expose a small pure helper `trimVerifyRowPleIndices(std::span<const uint32_t> indices, std::span<const uint32_t> verifyRowsPerLane, uint32_t lanes, uint32_t heads, std::span<uint32_t> out)` and matching helper for `StreamedEmbedding::stageVerifyTokens(tokens, verifyRows, lanes)` (or shared tiny utility) so:
     - Active rows `r < active` (`active = clamp/validate(verifyRows[lane], 1..kVerifyRows)`) keep their exact indices/tokens.
     - Inactive rows `r >= active` copy `lane 0 row 0`'s valid token/indices (`indices[0..heads-1]` / `tokens[0]`).
     - Because `SparseRowStore::stage` hashes distinct IDs cleanly, all inactive rows hit `row 0`'s already-staged unique IDs, causing **0 extra disk reads** while populating valid `slots[inactive]` pointing inside staged memory.
   - Causality invariant: Every verify kernel (`NgramEmbedding`, `HyperConnection`, `GDN`, `PagedAttention`, `MoE`, `Sampling`) computes row `0..active-1` and commits only `retained <= active` rows without depending on rows `>= active`.

3. **O(N) Command Prepare Generation Stamp (`SPLASH_PREPARE_GEN_STAMP=1`)**:
   - File: `runtime/metal/MetalBackend.mm`
   - Add `uint64_t preparedSequence = 0;` inside `struct MetalAllocation`.
   - Add `uint64_t prepareSequence = 0;` inside `struct MetalBackend::Impl` (accessed on the submitting thread, same invariant as `pipelines`, or incremented per `prepare()` call cleanly at function entry so failed calls never reuse a sequence).
   - When `SPLASH_PREPARE_GEN_STAMP=1`, instead of allocating `std::vector<...> bound`, sorting, and uniquing: increment `const uint64_t seq = ++prepareSequence;` (throwing `MetalBackendError` on wraparound if `seq == 0`), scan dispatch bindings + indirect grids, and for each allocation whose `preparedSequence != seq`, set `preparedSequence = seq` and append `*owner` directly to `command.retainedAllocations`.

## Sequencing & Dependencies
- Create isolated worktree `~/.kaplumba/dev/wt-109-ple-trim` branched from `agent/108-reader-spin` (`2bbf4ae`) with dedicated `BUILD=build-109`.
- T1: Spec, plan, tasks, notes committed in main repo.
- T2: Implement `WeightSource::WeightCacheMode` + `GgufTarget` `SPLASH_PLE_NOCACHE=1` + unit test & sabotage.
- T3: Implement `verifyRows` propagation + `SPLASH_PLE_VERIFY_TRIM=1` in `Qwen4Steps` & `StreamedEmbedding` + unit test & sabotage.
- T4: Implement `SPLASH_PREPARE_GEN_STAMP=1` in `MetalBackend.mm` + unit test & sabotage.
- T5: Run full unit test suite & build release `build-109/splash` (`-Werror`).
- T6: Run `bench/run109.py` via `gpujob.py` (4/4 greedy identity + sabotage, interleaved 3-rep `tg4` A/B with `footprint -p <pid> -f bytes --noCategories`, `iostat`, `/status` breakdown).
- T7: Evaluate, deploy if winning (or record honest verdict if neutral/negative), and update all notes & commits.

## Risks & Mitigations
- **Risk**: `verifyRows` buffer might not be written in standalone Metal unit tests calling `addVerifyInput` directly without `DraftSelector`.
  **Mitigation**: Keep `verifyRows` default `{}`; when `!verifyRows` (or `verifyRowsPtr[l] == 0` / invalid on direct test), fall back safely (`verifyRows == {}` skips trim; if present in runtime, validate `1 <= active <= kVerifyRows`).
- **Risk**: Thread-safety of `preparedSequence` if any test calls `preparePipelines` / `submitCommandAsync` concurrently on one backend.
  **Mitigation**: `MetalAllocation::accounting` or `Impl` can hold `std::mutex prepareMutex` ONLY around the `prepareSequence` assignment? Better: check if `pipelines` is already single-thread (`MetalBackend.mm:1084`: "Used only by the submitting thread"); locking `prepareMutex` only during the fast O(N) loop or asserting single-thread invariant keeps TSAN clean too! Even better: `std::lock_guard` inside `prepare()` protects `pipelines` too if TSAN ever tests concurrent submission, zero contention in decode (once per 180 ms cycle = 10 ns!).

## Requirements Mapping
- R1 -> T2
- R2 -> T3
- R3 -> T4
- R4 -> T2, T3, T4
- R5 -> T2, T3, T4, T5
- R6 -> T6, T7
