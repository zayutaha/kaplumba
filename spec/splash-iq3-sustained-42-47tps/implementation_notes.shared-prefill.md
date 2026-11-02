# T1.4b — shared prefill arena release/recreate

Date: 2026-11-02

## Change

- Splash worktree: `/private/tmp/splash-shared-prefill`
- Branch: `work/iq3-shared-prefill`
- Base: `c561775`
- Commit: `e2e3ffd`
- Changed: `runtime/model/RuntimeArenas.hpp`, `runtime/model/Runtime.cpp`, `dev/tests/engine/model_execution_plan_test.cpp`.

`Runtime::prefillAsync` ensures the shared `PrefillArena` exists before encoding a prompt. Its final-layer completion callback releases the arena only when every lane is prompt-complete or terminal. Earlier layer passes return before retirement; partial lanes keep the allocation. The callback runs after the command and any ANE retry complete. A later prompt lazily reconstructs the arena through its factory. `PrefillArena` construction rebuilds all views and group-cell views, recomputes target/draft RoPE inverse frequencies, and zeros linear split counters. Member destruction order drops group-cell, chunk, and tensor views before the base buffer.

`actualRuntimeMemory()` reports zero shared-prefill bytes while the arena is released. The live 18 GiB guard, `MemoryPlan`, L2, and arena growth were not changed.

Instrumented runtime builds intentionally retain the shared arena because `RuntimeInstrumentation::lastCapturedRows` reads its last captured rows after prefill; production builds release it.

## Verification

Dedicated build directory: `/private/tmp/splash-shared-prefill-build`.

- Build and run: `make BUILD=/private/tmp/splash-shared-prefill-build /private/tmp/splash-shared-prefill-build/engine-tests/model-execution-plans && /private/tmp/splash-shared-prefill-build/engine-tests/model-execution-plans` — passed.
- Instrumented compile: `make BUILD=/private/tmp/splash-shared-prefill-build /private/tmp/splash-shared-prefill-build/engine/model/RuntimeInstrumented.o` — passed.
- `git diff --check` — passed.
- Fail-first: removing the lane completion guard failed with `a partial prompt released the shared arena`.
- Fail-first: removing the final-command guard failed with `a non-final prefill command released the shared arena`.
- Fail-first: skipping lazy recreation failed with `prefill arena factory returned no arena`.
- Restored implementation passed the focused test after each sabotage.
- No model was loaded.

The focused lifecycle test uses a lightweight arena probe, so it verifies release gating and factory recreation without loading model weights or creating Metal buffers. Runtime integration was compiled in normal and instrumented configurations; no end-to-end model run was performed.
