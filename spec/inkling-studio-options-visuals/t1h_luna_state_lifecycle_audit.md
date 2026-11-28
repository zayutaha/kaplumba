# T1h Luna task — shared-prefix state lifecycle

Read repository `AGENTS.md`, `spec/inkling-studio-options-visuals/spec.md`, `plan.md`, `tasks.md`, `implementation_notes.md`, `t1f_cache_identity_audit.md`, `t1g_build_identity_audit.md`, and `evidence/t1e-20261129/cache-toggle-findings.md` first. Complete T1h only.

## Assignment

In the verified engine source tree `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src`, trace how the engine publishes, holds, evicts, and reacquires composite states for an exact matched KV prefix. Focus on why the T1e Thinking-toggle interval saw `kv_hit_tokens +2,912`, `lost_state_misses +1`, state-cache evictions +1, and a cache resume boundary of zero, when the prompt tokens match through 2,912.

The source's deterministic build id matches the active binary when its production Makefile constants are used; do not recompute it without those constants. Consult the exact engine source and tests, especially `runtime/engine/Cache.cpp`, `Cache.hpp`, `StateCache.*`, `KvCache.*`, `Engine.cpp`, and `dev/tests/engine/engine_cache_test.cpp`.

## Constraints

- Read-only. Do not edit source/tests/live installation, build, benchmark, load a model, call local services, or stop/restart any process.
- Do not claim the Thinking option caused eviction unless the source/counters establish causality. T1e counters are aggregate and host pressure was warning.
- Do not recommend retaining extra state in a way that increases the measured memory footprint. If state retention necessarily raises memory, say so and stop short of recommending it.
- Do not weaken token/salt/image isolation or alter Thinking/template semantics.
- Use the Codex CLI Luna worker through `cxjob.py`; do not launch nested workers, stage, or commit.

## Deliverable

Write `spec/inkling-studio-options-visuals/t1h_state_lifecycle_audit.md` in the worktree. Include:

1. The source path and line numbers for state publication, state-cache capacity/reclaim policy, request hold/release, `lostStateMisses`, and `resumeBoundary`.
2. Which causes are established vs merely plausible for T1e. Distinguish eviction, never-captured state, branch/state-chain mismatch, host memory pressure, and ordinary cache policy.
3. The narrowest memory-neutral fix, if any, and what invariant it preserves. If no such fix is source-justified, state that.
4. A regression test that enters real cache lookup/admission, including a fail-then-pass sabotage proving the intended path.
5. Exact prerequisites that block implementation (including compiler/toolchain limitations).

No implementation.
