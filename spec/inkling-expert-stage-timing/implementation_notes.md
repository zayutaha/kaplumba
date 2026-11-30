# Implementation notes

## Spec committed

This step is instrumentation-only. The live Studio and original engine stay unchanged. The pre-existing `.worktrees/inkling-route-probe` contains uncommitted changes and must not be edited; use a fresh isolated source worktree.

## T1 — runtime instrumentation

- Fresh isolated Splash worktree: `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/stage-timing`, base `47ddab6dd0a943e650b4d4871c342b148ecbf382`, with the reviewed T2a route trace patch applied. Source changes are archived in `evidence/stage-runtime.patch`.
- `runtime/model/ExpertStore.cpp` now emits `inkling_expert_stage` only when `SPLASH_TRACE_EXPERT_ROUTE=1`. The event shares store/sequence/phase/block with its route and contains round, total possible rounds, monotonic host start/end nanoseconds, direct read bytes during `stage()`, and IDs staged for this round. Formatting/output exceptions are swallowed. No new GPU wait or synchronization was introduced.
- Build command: `make -j5 BUILD="$PWD/build-route" PRODUCTION_AIRS= -o "$PWD/build-route/splash.metallib" -o "$PWD/build-route/host-step.metallib" "$PWD/build-route/splash"`. Build succeeded; binary SHA-256 `0e639a87a51c9b21c9863e47231a50f014f4c2cfb754f898774103e049edde72`.
- Full synthetic `expert-store` fixture passed with route trace unset, `0`, and `1`. The complete test fixture intentionally exercises injected read failures, so some route attempts correctly have no completed stage record; completeness validation uses the focused successful-load fixture added in T2.
- No model process, live service, gateway, or product runtime was touched.

## T2 — focused fixture and fail-first checks

- Added opt-in `SPLASH_EXPERT_STORE_TRACE_FOCUS=1` branch to the isolated `expert_store_test.mm`. It runs only `streamedExperts` and `streamedUnionLoads` for the first synthetic shape, avoiding separate tests that intentionally inject read failures. Full existing fixture remains the default.
- Rebuilt the focused test with `make -j5 BUILD="$PWD/build-route" PRODUCTION_AIRS= -o "$PWD/build-route/splash.metallib" -o "$PWD/build-route/host-step.metallib" "$PWD/build-route/engine-tests/expert-store"`.
- Full synthetic fixture: PASS with `SPLASH_TRACE_EXPERT_ROUTE` unset, `0`, and `1`. Focused fixture: PASS with route tracing unset, `0`, and `1`. Unset/zero logs contain zero route/stage records. Trace-on receipt has 278 route records and 342 stage records, all accepted by `verify_stage_trace.rb`.
- Validator checks malformed JSON, route/stage key and phase/block association, monotonic integer intervals, nonnegative read bytes, unique staged/missing IDs, stage round continuity and bounds, and complete coverage of routed misses. Actual fail-firsts: changing the stage block by +1 failed with `stage block disagrees with route [1, 1]`; dropping the first stage failed with `route has no stage records [1, 1]`; corrupting JSON failed with `malformed stage record: expected object key`.
- Evidence: `evidence/trace-off-unset.log`, `trace-off-zero.log`, `trace-on.log`, `fail-first.log`, `fail-missing.log`, and `fail-malformed.log`; exact source delta is `evidence/stage-trace.patch`. The full fixture's route stream includes expected fault-injection attempts without completed stage records; do not use it as the completeness receipt.
- Focused commands: `SPLASH_EXPERT_STORE_TRACE_FOCUS=1 env -u SPLASH_TRACE_EXPERT_ROUTE build-route/engine-tests/expert-store build-route/splash.metallib`; repeat with `SPLASH_TRACE_EXPERT_ROUTE=0` and `=1`. Validate with `ruby spec/inkling-expert-stage-timing/verify_stage_trace.rb off|on <log>`.
- None of this measures actual Studio memory, model output, disk-to-GPU deadline performance, or acceptance throughput. Parent task T2b.2b stays open; the live service was not stopped or changed.
