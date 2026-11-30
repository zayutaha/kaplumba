# Implementation notes

## Spec committed

This step is instrumentation-only. The live Studio and original engine stay unchanged. The pre-existing `.worktrees/inkling-route-probe` contains uncommitted changes and must not be edited; use a fresh isolated source worktree.

## T1 — runtime instrumentation

- Fresh isolated Splash worktree: `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/stage-timing`, base `47ddab6dd0a943e650b4d4871c342b148ecbf382`, with the reviewed T2a route trace patch applied. Source changes are archived in `evidence/stage-runtime.patch`.
- `runtime/model/ExpertStore.cpp` now emits `inkling_expert_stage` only when `SPLASH_TRACE_EXPERT_ROUTE=1`. The event shares store/sequence/phase/block with its route and contains round, total possible rounds, monotonic host start/end nanoseconds, direct read bytes during `stage()`, and IDs staged for this round. Formatting/output exceptions are swallowed. No new GPU wait or synchronization was introduced.
- Build command: `make -j5 BUILD="$PWD/build-route" PRODUCTION_AIRS= -o "$PWD/build-route/splash.metallib" -o "$PWD/build-route/host-step.metallib" "$PWD/build-route/splash"`. Build succeeded; binary SHA-256 `0e639a87a51c9b21c9863e47231a50f014f4c2cfb754f898774103e049edde72`.
- Full synthetic `expert-store` fixture passed with route trace unset, `0`, and `1`. The complete test fixture intentionally exercises injected read failures, so some route attempts correctly have no completed stage record; completeness validation uses the focused successful-load fixture added in T2.
- No model process, live service, gateway, or product runtime was touched.
