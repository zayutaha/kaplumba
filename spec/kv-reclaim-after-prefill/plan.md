# Technical plan

## Architecture and data flow

`Engine::releaseIdleWeights(now)` already asks the model to release idle prefill scratch between commands. When that call returns true, the engine will call `cache_.releaseEmptyExtents(true)`. The existing cache/pool path releases wholly empty extents while retaining one runway per page form. Cached prompt pages remain owned by non-empty extents and are not touched by this operation.

The regression will use `EngineHarness` with synthetic KV storage and its fake `model::Model`. Configure the fake to report a successful prefill-scratch release; create a cached prompt and extra empty extents; call the production engine hook; then inspect the pool/cache snapshots and perform a cache lookup for the saved prompt. Negative cases make the fake decline release and ensure the engine does not reclaim through this hook.

## File/module touchpoints

- Splash checkout `runtime/engine/Engine.cpp`: couple empty-extent reclamation to successful prefill-scratch release.
- Splash checkout `dev/tests/engine/TestExecutor.hpp`: provide a deterministic test override/knob for the scratch release result.
- Splash checkout `dev/tests/engine/engine_memory_test.cpp`: add lifecycle regression cases to the existing engine suite.
- Kaplumba `spec/kv-reclaim-after-prefill/`: requirements, plan, task status, and implementation handover.

## Interfaces and formats

No public interface or persisted format changes. Reuse `Cache::releaseEmptyExtents(true)`.

## Sequencing

1. In one cohesive code step, add the deterministic fake-model control, engine lifecycle regression, and production hook; first prove the regression fails with the hook temporarily disabled, then restore the fix and prove it passes.
2. Compare post-fix deterministic output and speed; update notes and task status, then commit each completed task.

## Risks and fallbacks

- Calling pool reclaim too often could cause later cache/prefill allocations to grow extents again. Trigger only after scratch was actually returned, which is an infrequent long-decode lifecycle transition.
- A test that checks only pool arithmetic could miss the original bug. Drive `Engine::releaseIdleWeights` and verify cached-prefix lookup through `Cache`.
- Existing 13k A/B data predates this lifecycle change. Re-run interleaved production measurements if the current model service can be safely stopped/restarted; never run a second model concurrently.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| 1, 2 | T1 |
| 3, 4 | T1 |
| 5 | T2 |
