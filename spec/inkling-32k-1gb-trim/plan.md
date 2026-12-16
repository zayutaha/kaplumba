# Plan: inkling-32k-1gb-trim

## Architecture & Combined Savings Budget (32k context)
Measured deployed `72e0554` baseline:
- Cold 32k prefill peak service footprint: `~14,720–14,973 MiB`
- Cold 32k decode service footprint: `~13,527 MiB` steady (`~14,211 MiB` peak before host-claim clears `687 MiB` empty Full extents)
- Cached follow-up (`r2`) / branch-back (`r3`/`r4`) service footprint: `~13,550–13,990 MiB`
- Multi-turn 32k peak / decode: `~15,045 MiB` / `~13,840 MiB`

Combined stacked mechanisms (all bit-exact, zero speed regression):
1. **R1 — Lossless 12-bit Packed BF16 Embedding (`-220 MiB` always)**:
   - Touchpoints: `runtime/metal/MetalBackend.{hpp,mm}`, `runtime/ops/Embedding.{hpp,cpp}`, `runtime/model/GgufImage.cpp`, `runtime/model/WeightImages.hpp`, `runtime/model/LoadedModel` / `Inkling2Loop.cpp`, `runtime/engine/MemoryPlan.cpp`.
   - Design:
     - Add runtime Metal source compilation helper in `MetalBackend.mm` (`[device newLibraryWithSource:...]`) cached in `MetalBackend::Impl` for auxiliary kernels (`gguf_embed_packed12_vec4`), avoiding any dependency on `xcrun metal`/`metallib`.
     - Add a `Packed12` embedding format (`signs` uint8/px + `exps` 4-bit nibbles + `directory` uint32[vocab+1] + `escapes` `{uint16 col, uint16 bits}` + `base` uint32 constant). During `GgufImage` load (`embeddingRows`), if the tensor is `GGUF_FMT_BF16` and its optimal 15-exponent contiguous window `[base, base+14]` covers `>= 99%` of elements (both Inkling-2-Mini and Unbound have `base=114`, `0.0194%` escapes = `89,661` escapes), build the packed representation in memory (parallelized via `parallelFor`) and store it in `EmbeddingWeights` / `LoadedModel` with `actualAllocatedBytes` reflecting the true `~695.9 MB` instead of `926.3 MB`. Non-BF16 / wide-exponent models (e.g. Prime `IQ3_M`) seamlessly keep their existing format.
     - Dispatch `gguf_embed_packed12_vec4` (from `metal-vector.mm`, verified `exact=1`, `12.0 vs 9.6 us` at 16 rows, `59.7 vs 83.2 us` at 2048 rows) in `ops::Embedding::add`.
   - Accounting: Keep `MemoryPlan` backward-compatible for tests (only update `actualAllocatedBytes` / runtime `LoadedModel`, or make `PackedEmbedding` opt-in/measured cleanly so pinned static planner tests don't break while live `MemoryGovernor` & `phys_footprint` see the `-220 MiB` reduction!).

2. **R2 — Early Prefill Release During Decode + Compact Cached Prefill (`-1,086 MiB` decode, `-950..1,000 MiB` follow-up/branch-back)**:
   - Touchpoints: `runtime/model/Runtime.cpp`, `runtime/model/Inkling2LoopSteps.{hpp,cpp}`, `runtime/model/Inkling2LoopTarget.hpp`, `runtime/model/QwenTarget.hpp`, `runtime/model/RuntimeArenas.cpp`, `dev/tests/engine/prefill_scratch_test.cpp`.
   - Design: Port `inkling-compact-both.rA1ldQ` cleanly and enable by default for `Inkling2Loop` (with opt-out/override env hooks if needed for A/B).
     - `prefillScratchDue()`: when decoding (`resident && promptComplete`) and no prompt is incomplete, release `prefillArena` + `Inkling2LoopSteps` prefill scratch `100 ms` after last prefill use (still keeping the 30s idle timer at ready).
     - `canUseCompactPrefill()`: when a restored request (`logicalPosition == restoredTokens > 0`) runs a single-command tail prefill of `<= 128` (`kCompactCachedPrefillRows`) tokens and no other resident request has `!promptComplete`, swap both `prefillArena` and `Inkling2LoopSteps` to the compact `1 × 128`-row allocation (`~80 MB` runtime arena + compact loop steps vs `1,150 MB`), restoring in `2.4–4.0 ms`.

3. **R3 — Liveness Aliasing in Full Prefill Scratch (`-206 MiB` prefill peak)**:
   - Touchpoints: `runtime/model/Inkling2LoopSteps.{hpp,cpp}`, `runtime/model/Inkling2LoopTarget.cpp`, `runtime/model/RuntimeArenas.{hpp,cpp}`, `runtime/model/Runtime.cpp`.
   - Design:
     - Inside `QwenTarget::addPrefillLayers`, per layer `index`: all chunks run `addPrefillLayer` (attention, mixer, gates, MoE routing) BEFORE `MoE::addResident`/`addPrefillExperts` run. After `addPrefillLayers` finishes all 48 layers, `addDraftContext` runs. Prior to `addPrefillLayers`, `addDraftRebuild` runs.
     - Therefore:
       1. `Inkling2LoopSteps` non-carried phase-A tensors `{messages (75.5 MB), mixed (56.6 MB) + gateConcat (18.9 MB), gateForget (18.9 MB) + gateGain (18.9 MB)}` (`188.74 MB` total) never overlap `PrefillArena`'s MoE phase-B tensors `{expertOutput (75.53 MB), groupedInput (75.53 MB), expertIntermediate (37.76 MB)}` (`188.82 MB` total). When `MoE` scratch is present in prefill (`!decode && !aneFfn` and sizes fit), `Inkling2LoopSteps` omits those 5 buffers from `inkling2-prefill-scratch` and `Inkling2LoopTarget` views them inside `step.buffers.moe`!
       2. Inside `PrefillArena`, `ContextProjected` (`9.44 MB`), `ContextHidden` (`9.44 MB`), `ContextKv` (`8.39 MB`) (`27.27 MB` total) never overlap `MoE groupedInput` (`75.53 MB`)! Place them inside `MoE groupedInput` in `PrefillArena` when `groupedInput` is large enough and `!aneFfn` / streamed MoE (verify `addDraftRebuild` runs before target prefill and `addDraftContext` runs after all layers!).
     - Note: Check `Inkling2LoopSteps::scratchBytes` and `PrefillArena::prefillTensorBytes` vs pinned `model_execution_plan_test` / `engine_memory_plan_test` (those tests pin `35B`/Qwen layouts without `Inkling2Loop` or check `Inkling2Loop` specifically — update `family_values_golden` or Inkling pins only if needed, keeping all Qwen plans untouched!).

4. **R4 — Rolling Local KV Admission + Releasable Ring + Post-Prefill Empty Extent Trim (`-636+ MiB` prefill peak, `-687 MiB` initial decode residue)**:
   - Touchpoints: `runtime/ops/RollingPrefillKv.hpp`, `runtime/ops/PageStorage.{hpp,cpp}`, `runtime/engine/Cache.{hpp,cpp}`, `runtime/engine/Engine.{hpp,cpp}`, `runtime/engine/EngineMemory.cpp`, `runtime/engine/KvCache.cpp`, `runtime/model/Inkling2LoopTarget.cpp`, `runtime/model/QwenTarget.hpp`, `runtime/model/Runtime.cpp`, `runtime/model/Model.hpp`.
   - Design:
     - Integrate `inkling-rolling-kv-native.Sg8iGm` cleanly (without `SPLASH_TEST_ROLLING_PREFILL_KV` stderr spam).
     - In `Engine::prepare` / `Engine::growLane` for a single-lane multi-chunk prefill command (`plan.kind == WorkKind::Prefill && !plan.pass && plan.items.size() == 1 && scheduled.tokenCount > kPrefillRows`):
       - Compute the exact `PrefillTokenRange` chunks (2048-row chunks covering `[begin, end)`) and the non-`passed` checkpoint boundaries in `(begin, end]` (including `promptReplayBoundary` if inside `(begin, end]`).
       - Call `cache_.ensureRollingTokens(id, begin, end, *rollingPlan, heldPages(active))` directly in `growLane`! Then `reserveCaptures`'s `ensureTokens` sees `needed <= pages.size()` and returns `{}` with zero extra `Full` allocations!
       - If `awaitedBoundary` or `reserveCaptures` cuts `end` short (`Prepared::Replan`), call `cache_.discardRollingGrowth(id)` before returning `Prepared::Replan`.
     - Wrap `rollingWindow_` in `Runtime::Impl` so it is released right alongside `prefillScratch` (`releasePrefillScratchIfIdle` / `compact` switch / decode idle release), leaving `0 B` resident during decode or idle.
     - In `Engine::prepare` (or `Cache::trimWindows`), when all resident requests are decoding (no active prefill lane) and `trimWindows` trimmed pages, call `pool_.reclaimEmptyExtents(false, ...)` so leftover empty `Full` extents (`~687 MiB`) are freed immediately instead of lingering until a host-pressure claim!

5. **R5 — 2-Lane-Safe Candidate A (Disk-Backed Passed Full Tails) + Idle Non-Active Conversation Drop**:
   - Touchpoints: `runtime/engine/KvCache.{hpp,cpp}`, `runtime/engine/Cache.{hpp,cpp}`, `runtime/engine/WriteBehind.cpp`, `runtime/engine/Engine.cpp`, `runtime/engine/EngineMemory.cpp`, `runtime/engine/Status.cpp`.
   - Design:
     - `KvCache::tailFull` & `orders` accept `Slim` pages on pinned tail blocks iff an exact non-foreign, non-draining `Full` disk copy exists (`kv_.slot` && `copyForm == Full`).
     - `Cache::restoreRequest` handles both idle `Slim` tail pages (`pool_.movePages` -> `Full` + disk restore) and concurrent-lane-active `Slim` tail pages (`admitPages(Full)` private page + disk restore of all 48 layers into `active.privatePages`), eliminating the `lanes == 1` restriction!
     - `WriteBehind` allows background `Full` tail copy of passed `replayPoint`/checkpoint tail blocks in nonpersistent 4G mode when `!claimWaiting` and disk quota allows (`>= 200 MiB` free), so `trimWindows` can trim passed tails down to `Slim` (`-5 MiB/page`).
     - Idle non-active chat drop (R8): when `Engine::idle()` for `30 s`, drop disk-backed leaf pages outside the newest point's chain (+ its tail) and active lanes (keeping newest chat warm at `0 ms` follow-up TTFT while freeing `1–2+ GiB` in multi-chat Studio!).

6. **R6 — Verification & Deployment**:
   - Build & run ASAN/UBSAN + Metal tests per task with explicit sabotage tests (`AGENTS.md §3`).
   - Run `kvbench.py` (`--verify-rows all` exactness + `/v1/judgments` float32 logits + 5-pair interleaved `cold` and `multi` A/B at `--verify-rows auto --max-concurrent-requests 2` + 2-lane overlap + PDF/image attach check).
   - Deploy validated binary to Studio (`splash-1.7.3/.../engine/splash` with backup), verify live Studio on `:9321` & `:18821` with `Inkling-2-Mini-Unbound`.

## Mapping: Requirements -> Tasks
- `T0` -> Setup worktree, baseline build & tests
- `R1` -> `T1` (Lossless 12-bit packed embedding)
- `R2` -> `T2` (Early prefill release + compact cached prefill)
- `R3` -> `T3` (Prefill liveness aliasing)
- `R4` -> `T4` (Rolling local KV admission + ring release + empty extent reclaim)
- `R5` -> `T5` (2-lane Candidate A + idle non-active chat eviction)
- `R6` -> `T6` (End-to-end deterministic, logit, speed, concurrency, image, and Studio deployment gates)
