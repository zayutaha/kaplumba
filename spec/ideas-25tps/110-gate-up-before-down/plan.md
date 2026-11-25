# Technical Plan — Spec 110

## Architecture & Data Flow

```text
BEFORE (ResidentSplitOverlap):
  GPU: [resident g/u + resident down + lookahead] ---- IDLE WAIT ---- [load(g,u,d)] [miss g/u] [miss down] [combine]
  SSD: [======== demand g, u, d ========][ahead block+1...]

AFTER (SPLASH_PROJ_OVERLAP=1):
  GPU: [resident g/u + resident down + lookahead] -- wait g,u -- [load(g,u)] [miss g/u] -- wait d -- [load(d)] [miss down] [combine]
  SSD: [=== demand g, u ===][==== demand d ====][ahead block+1...........................................]
                            |<-- OVERLAPPED GPU (repack g/u + gate_up GEMM) DURING SSD down + ahead -->|
```

## File Touchpoints
1. **`runtime/ops/MoE.{hpp,cpp}`**
   - Current: exposes `addRoutedResident`, `addRoutedResidentDown`, `addRoutedRound`, `addRoutedResidentOutput`, `addExpertLoad`. Missing passes run only via `addRouted` or `addRoutedRound`.
   - Change: expose static helpers `addRoutedMissingGateUp(...)` (calls `addExpertGateUp(..., MoeTileExecutionMissing)`) and `addRoutedDown(...)` (calls `addExpertDown(..., buffers.residentDownDone ? MoeTileExecutionMissing : MoeTileExecutionAll)`).

2. **`runtime/model/ExpertStore.{hpp,cpp}`**
   - Current: `Impl::load()` stages all 3 projections (`z = 0, 1, 2`) into one `demand` batch (`now.pieces`), waits for all 3 via `readers->finish(*demand)`, writes `grid = {loadGroups, staged, 3}`, then returns to GPU.
   - Change (gated behind `projSplitEnabled()`, env `SPLASH_PROJ_OVERLAP=1`):
     - `ExpertStore::routedByLoad(...)`: return `true` when `pipelineRounds(parts, block) != 0 || projectionOverlap(parts, block)` where `projectionOverlap` checks `projSplitEnabled() && phase == Decode && executionMode == ResidentSplitOverlap && parts.size() == 1 && routable <= roundPlaces(...)`.
     - Reuse `impl.grid` (`8 * sizeof(uint32_t) = 32 B`, still 1 Metal page) with `downGrid` at offset `4 * sizeof(uint32_t)`, and allocate `downSources` (past `sources` when `SPLASH_PROJ_OVERLAP=1`, max `80 * 3 * 8 = 1,920 B`, keeping `sources` <= `16 KiB` 1 page for 512 experts!).
     - Keep `ProjSplit` state in `ExpertStore::Impl`:
       - `std::shared_ptr<SsdReaders::Batch> guBatch, downBatch;`
       - `Reads guReads, downReads;`
       - `std::vector<Deferred> deferredDown;`
       - `uint32_t downGroups = 0; uint32_t stagedCount = 0; bool active = false;`
       - `drainProjSplit()` waits/stops `guBatch`/`downBatch` safely on error, `abandon()`, `drainPipe()`, and `~Impl()`.
     - Inside `loadProjGateUp(...)`:
       - Calls `completeStaged()`, `staged.clear()`, prediction capture / token table / `activeJob` / `abandon()` / `route(...)`.
       - Halts prior unstarted `ahead`, computes `early` intent.
       - Inside `stageProjGateUp`:
         - Consumes completed `ahead` pieces (`z = 0, 1, 2`), cancels unstarted speculative tasks on routed experts.
         - Waits (`std::this_thread::yield()`) for any in-flight `z < 2` (or `merged`) pieces of routed `ahead` experts (`deferAhead` path: start `demand` batches first, wait for `z < 2` deferred `ahead` right after submitting `guBatch`/`downBatch`!). Saves unfinished `z == 2` pieces of deferred `ahead` groups in `projSplit.deferredDown`.
         - Coalesces remaining waiting experts identically (`count` consecutive experts & places). Emits `z < 2` (and `piece.merged`) into `projSplit.guReads`, and non-merged `z == 2` into `projSplit.downReads`.
         - Submits `guBatch` (`Priority::Demand`, `readers->readers()`) FIRST, then `downBatch` (`Priority::Demand`, `readers->readers()`) IMMEDIATELY AFTER so `guTasks` strictly precede `downTasks` in `ScheduledPriorityOrder` (`sequence`), and workers transition cleanly from `gu` to `down` with zero gap.
         - Starts `early` `startAheadLocked()` while keeping `taken[]` locked (`1`) on all current block places so `ahead` never touches `down`'s staging spans.
         - Calls `readers->finish(*guBatch)` (caller assists `z < 2` ONLY!), checks `guBatch` failure/status, retries any failed `z < 2` deferred `ahead` pieces synchronously in a tiny retry batch.
         - Populates `jobs`, `sources`, `grid = {guGroups, stagedCount, 2}`, and writes `downSources[j * 3 + 0] = jobSources[3 * j + 2]`, clearing `downGrid = {downGroups, 0, 1}` initially until `loadProjDown` finishes.
     - Inside `loadProjDown(...)`:
       - Waits for `projSplit.deferredDown` (`ahead` `z == 2` pieces), finishes `projSplit.downBatch` via `readers->finish(*projSplit.downBatch)` (assisting remaining `z == 2` reads if needed), retries failed `deferredDown` / `z == 2` pieces if any, verifies `checks()`, accounts `use.readBytes` + `use.demandReadBytes`, clears `waiting`, sets `downGrid = {downGroups, stagedCount, 1}`!
     - Inside `ExpertStore::addLoad(...)`: when `projectionOverlap(parts, block)` is true:
       - `hostDeferred` round 0 (`loadProjGateUp`, `then = startAhead`), while GPU runs `addRoutedResident` (+ `addRoutedResidentOutput` + `lookahead` chain if `lookahead`), then `resume()`.
       - `addExpertLoad` (`grid` offset 0, repacking `z = 0, 1`) + `addRoutedMissingGateUp`.
       - `hostDeferred` round 1 (`loadProjDown`, empty `then` since `startAhead` already launched after round 0!), then `resume()`.
       - `addExpertLoad` (`grid` offset `4 * sizeof(uint32_t)`, `downParams` where `projections[0] = size.load.projections[2]`, reading `downSources`) + `addRoutedDown`.
       - `MoE::addCombine` follows in `MoE::add`.

3. **`dev/tests/engine/expert_store_test.mm`**
   - Add projection-overlap parity & fault tests: partial-hit, all-miss, zero-miss, deferred-ahead `z==2`, mid-step error/abandon cleanup under `SPLASH_PROJ_OVERLAP=1` vs `0`.

## Risks & Fallbacks
- **Host-step latency vs overlap:** Extra `Awake` host step per layer costs `~23 µs * 48 = 1.1 ms/cycle`. If `moe_repack(g,u) + gate_up(Missing)` overlaps `< 1.1 ms` behind `down` (or if `startAhead` contention slows `down`), `B110_OPT` could be neutral/negative -> measure with interleaved 3x `tg4` and keep default OFF (`0`) unless clean positive delta!
- **Exception / teardown safety:** `projSplit.downBatch` MUST be finished/stopped in `loadProjGateUp` error path, `abandon()`, `drainPipe()`, and `~Impl()`. Keep RAII / `drainProjSplit()` enforced everywhere.
- **`non-staged` tiles / `loadRepeat`:** Support both staged and register paths cleanly (`downParams` + `addRoutedMissingGateUp`/`addRoutedDown` work for all split-stream tiles; `loadRepeat` loops preserve benchmark compatibility).

## Requirement -> Task Mapping
- R1, R2, R3 -> T2
- R4 -> T3, T4
- R5 -> T5, T6
