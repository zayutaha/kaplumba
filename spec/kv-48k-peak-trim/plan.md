# Technical Plan: `kv-48k-peak-trim`

## Architecture & Data Flow

Live `/status` diagnostics on the 48k active conversation showed:
- `memory_actual.current_bytes = 13.27 GB` (`12.36 GiB`), `peak_bytes = 15.97 GB` (`14.87 GiB`).
- `kv = 2.18 GB` (`pages_allocated = 1527`, `full_pages = 106` [636 MiB], `slim_pages = 1413` [1.48 GB], `pinned_blocks = 549`).
- `disk = 4.294 GB / 4.295 GB` (100% full `4G` quota, `kv_blocks = 1330`, `kv_demotions = 988`, `kv_restores = 837`, `write_behind.refused = 2`).
- `memory_governor.denied_reservations = 3477`.
- `memory_plan.model.memory.shared_prefill_bytes = 1,150,091,264` (`1,096.8 MiB`) allocated whenever a follow-up prompt exceeds `kCompactCachedPrefillRows` (`128` rows).

Note: `Engine::releaseIdleWeights` (`Engine.cpp:2420`) already releases `shared_prefill` 100 ms into decode and between requests even under `--idle-release off` (`current_bytes` settled at `12.06 GB` when idle with normal KV). However, `shared_prefill` still jumped by `+1.15 GB` during any follow-up prefill >128 tokens (`4 × 2048` chunk group), and linear multi-turn state accumulation + 4 GiB disk exhaustion held `549` blocks pinned (`106` Full pages = `636 MiB`), causing both the elevated baseline and the `15.97 GB` peak.

### Touchpoints

1. **T1 — `StateCache`, `Cache`, `Engine` (`runtime/engine/StateCache.{hpp,cpp}`, `Cache.{hpp,cpp}`, `Engine.cpp`)**
   - Expose `bool StateCache::sharedHead(uint64_t kvBlock) const noexcept` (reads `Entry::sharedHead`).
   - Expose `uint32_t KvCache::children(uint64_t blockId) const` (`block(blockId).children`).
   - Add `Cache::thinLinearAncestorStates(uint64_t tipBlock)`:
     - Only active when `window_ && window_->trim`.
     - Starting from `parent = kv_.key(tipBlock).parent`, walk upward while `parent != 0`, stopping if `!kv_.contains(parent)` or `kv_.children(parent) > 1` (preserve fork points and everything above them).
     - Skip blocks that are `states_.resumePoint() == block` or `!states_.contains(block)` or `states_.sharedHead(block)` or `states_.inUse(block)` or `states_.pinned(block)` or `states_.persisting(block)` or `certainReuse(block)` or `states_.writing() && ...` (skip if `block` is actively writing? check `!states_.persisting(block)`).
     - Retain up to `kLinearAncestorsKept` (`1`) most recent non-head eligible linear ancestor behind `tipBlock` (unless total chain/pins justify, `1` ancestor + `tipBlock` = 2 recent states + `sharedHead` always preserved). Evict any older eligible linear ancestors along that unbranched stem via `states_.evict(block)`.
     - Call `thinLinearAncestorStates(block)` after `publishCompositeState`, `publishStateToDisk`, and `keepReply` (moved or forwarded through `Cache::keepReply`).
   - Add disk-full unpin fallback in `Cache::copy()`:
     - When `startCopy` fails because `tier_->acquireSlot(kv::PageForm::Full, model::DiskBudget::Draw::Cache)` returns `nullptr` (disk full for cache copies), release uncopied idle non-`sharedHead`, non-`inUse`, non-`certainReuse`, non-`resumePoint` tail holders whose `tailPins` contain at least one uncopied (`!kv_.kvCopied(b)`), non-active, window-passed Full block (`states_.checkpointCandidate` first, then `states_.ordinaryCandidate`), excluding `hotResumeTail` and any state protecting a running request's `head`/`newest` chain boundary, then retry/allow `trimWindows(false)` to demote those unpinned Full pages to Slim.

2. **T2 — Compact Cached Prefill Scratch (`runtime/model/QwenTarget.hpp`, `runtime/model/Runtime.cpp`, `runtime/model/Inkling2LoopSteps.cpp`, `dev/tests/engine/prefill_scratch_test.cpp`)**
   - Bump `kCompactCachedPrefillRows` from `128` to `512` in `QwenTarget.hpp`.
   - Verify `PrefillArena` + `Inkling2LoopSteps` `alternatePrefill` memory size at `1 chunk × 512 rows` vs `4 chunks × 2048 rows` (`1,150 MB`) and check all `Runtime` / `Inkling2LoopSteps` invariants (including `requireStaging` / `RelativeAttention` / `Draft` context rows).

3. **T3 — Optional Checkpoint Backoff (`runtime/engine/Engine.hpp`, `Engine.cpp`, `EngineMemory.cpp`, `dev/tests/engine/engine_memory_rules_test.cpp`)**
   - Add `uint64_t optionalCheckpointDeniedEpoch = 0;` (plus flag `bool optionalCheckpointDenied = false;` so epoch `0` is distinguishable) on `Engine::Request`.
   - In `Engine::reserveReplyCapture`: return early if `!governor().admits(ClaimClass::Growth)` or if `active.optionalCheckpointDenied && active.optionalCheckpointDeniedEpoch == resourceEpoch_`. If `allocate` fails to yield buffers (`!buffers`), set `active.optionalCheckpointDenied = true; active.optionalCheckpointDeniedEpoch = resourceEpoch_;`.
   - In `Engine::reserveCapture` and `Engine::publishStateBoundary`: for `kind == StateClass::Checkpoint` when `!fromLane && (!governor().admits(ClaimClass::Growth) || (active.optionalCheckpointDenied && active.optionalCheckpointDeniedEpoch == resourceEpoch_))`, skip fresh allocation (`!fromLane` path returns empty without touching `tryReserve`), while still permitting `fromLane` zero-net recycling and all `StateClass::InUse` / `StateClass::Ordinary` boundaries. Record `optionalCheckpointDenied` if a non-`fromLane` `StateClass::Checkpoint` `reserveCapture` returns `!result.buffers`.

4. **T4 — Bump Disk Cache Quota (`crates/server/src/bin/studio_model_manager.rs`)**
   - Change `"--max-cache-disk", "4G"` to `"--max-cache-disk", "8G"` in `backend_command` (`BackendKind::Splash`).
   - Update unit tests asserting the default Splash arguments.

## Sequencing & Dependencies

1. T1 (`Cache` / `StateCache` / `Engine`) -> build & sabotage-test via `engine-cache` and `engine`.
2. T2 (`kCompactCachedPrefillRows` -> 512) -> build & sabotage-test via `prefill-scratch`.
3. T3 (optional checkpoint backoff) -> build & sabotage-test via `engine` (`engine_memory_rules_test.cpp`).
4. T4 (`studio_model_manager.rs` `4G -> 8G`) -> `cargo +stable test --offline --locked`.
5. Rebuild `build/splash` (reusing metallibs) + `target/release/studio-model-manager`, run `bench_kv_opt_ab.py`, deploy, and verify live `:9321/status`.

## Risks & Fallbacks

- **Risk (T1):** Over-aggressive thinning might break an existing unit test that expects historical states on a short linear test chain to stay resident.
  - **Mitigation:** Keep `sharedHead`, any branch point (`children > 1`), `resumePoint`, `inUse`, `pinned`, `certainReuse`, and `kLinearAncestorsKept = 1` newest ancestor behind `tipBlock`, and only thin when `window_ && window_->trim`. Run full `engine` + `engine-cache` + `cache-property` suites immediately.
- **Risk (T2):** Raising `kCompactCachedPrefillRows` to `512` might fail `Inkling2LoopSteps` staging check or still allocate too much if `PrefillTensor` stays large.
  - **Mitigation:** Measure exact `PrefillArena` + `Inkling2LoopSteps` bytes for `1 × 512` vs `4 × 2048` on Inkling geometry in `prefill-scratch` test. If `512` is < ~400 MiB vs `1,150 MiB` (`>700 MiB` savings), it's a big clean win; otherwise tune (`256` or `512`).
- **Risk (Codex sandbox/credits):** If Luna (`codex exec`) fails due to credit exhaustion or sandbox restrictions, fall back cleanly to a `self` subagent per `AGENTS.md` §6.2.

## Requirement -> Task Mapping

- R1 -> T1
- R2 -> T2
- R3 -> T3
- R4 -> T4
