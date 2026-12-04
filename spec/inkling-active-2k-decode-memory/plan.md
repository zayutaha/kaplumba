# Plan: Inkling active 2k decode memory

## Data flow

Studio server `:9321` submits a cached follow-up. The last prefill command completes, the engine waits 100 ms, then asks the model runtime to release prefill-only allocations. A future prefill restores those allocations first; short cached suffixes use a one-chunk 128-row arena. Decode keeps small RoPE frequency tables in dedicated buffers so freeing the large arena cannot invalidate decode.

```text
cached prompt -> prefill scratch -> prompt complete -> 100 ms -> release scratch
                                                        decode uses retained RoPE tables
next prompt -> restore full or compact scratch -> prefill
```

## Touchpoints

- `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src/runtime/model/Runtime.cpp`: track scratch use, release/restore arenas, and retain decode RoPE tables.
- `runtime/model/RuntimeArenas.{hpp,cpp}`: size the 1x128 compact prefill arena.
- `runtime/model/Inkling2LoopSteps.{hpp,cpp}` and `Inkling2LoopTarget.hpp`: release/restore target prefill scratch and bind compact layouts.
- `runtime/model/QwenTarget.hpp`, `runtime/model/Model.hpp`, `runtime/engine/Engine.{hpp,cpp}`: model release hooks and timer scheduling between commands.
- `dev/tests/engine/...`: release/restore and compact-layout tests; sabotage the release or restore path and confirm a diagnosable failure.
- Active package: `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26/engine/splash`; retain a byte-for-byte rollback copy.

## Order and risks

1. Implement and test target scratch release/restore while retaining decode tables.
2. Add the engine timer and safe runtime release/restore boundary.
3. Add compact cached prefill sizing and gates; verify a second turn and branch back.
4. Build against the current protocol-16 source and the unchanged production metallib. Run unit/sabotage checks.
5. Interleave five baseline/candidate pairs through the current Studio server. Each pair warms an identical 2,048-token prefix, then runs the same 512-token cached follow-up.
6. Compare output and token IDs at a fixed seed with `--verify-rows all` on both builds. Production `auto` remains the setting for memory and speed measurements.
7. Keep the candidate installed only if memory, exact output, speed, and readiness gates all pass; otherwise restore the saved binary and restart the original backend.

Main risk: `PrefillArena` owns decode RoPE tables in its shared allocation today. The implementation must move those tiny tables to retained buffers before releasing the arena. Releasing while a command graph still holds views is forbidden; the engine timer only runs between completed commands and checks that no resident request is mid-prefill.

## Requirement mapping

- R1 -> T1 and T2.
- R2 -> T3.
- R3 -> T1-T4, built from the current protocol-16 source.
- R4-R5 -> T4.
- R6 -> T5.
