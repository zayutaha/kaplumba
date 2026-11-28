# Plan

## Architecture and data flow

Use the currently running Splash engine for baseline and final live measurements. Benchmarks must not launch a second model. Keep inference/weight changes in isolated worktrees; each implementation step gets its own task/spec amendment and review. Use the existing `scripts/gpuq` only for diagnostics if useful; start the engine directly and respect its lock per repository AGENTS.md. Record cache state for every prompt so cache-hit throughput is not mistaken for cold prefill.

```text
same Splash model + settings -> sampled decode / prefill measurements -> profile hot path
                                                       -> one isolated exactness-gated change
                                                       -> interleaved A/B -> Studio smoke check
```

## File/module touchpoints

- `spec/ideas-25tps/`: prior measured ideas and kill results; review before proposing work.
- `crates/engine`, `crates/kernels`, `runtime/model`, `scripts/`: possible profiling/implementation surfaces after evidence selects a task.
- Current Studio installation: `~/.kaplumba/bin/stack-s93/root/server/`; use only for final integration, preserving `~/.kaplumba/bin/splash-studio`.
- `spec/inkling-performance-100tps/evidence/`: baseline, candidate and final logs.

## Sequencing

1. T1: Read-only Luna survey of the current model/runtime and prior performance evidence; return viable decode/prefill candidates with exactness and memory risks. No model load, code edit, or live inference.
2. T2: Coordinator records an A/B baseline on the one existing service, including memory and cache state.
3. T3+: For each selected optimization, amend/create a focused spec, implement one reversible task, run unit/exactness tests, then interleave live A/B tests. Do not combine independent kernel changes.
4. Final: run full decode/prefill acceptance, measure memory, then verify the installed Studio remains healthy.

## Risks and fallbacks

- The targets may exceed the measured hardware ceiling. Continue testing evidence-backed paths; if a measured ceiling is reached, report the best verified result and the limiting work rather than altering quality or memory constraints.
- Cold prompt processing and cache reuse are different measurements. Report both and do not count a cache hit as cold prefill throughput.
- Stochastic decode varies; use fixed seeds and per-run numbers, not only a mean.
- Memory measurements must use `phys_footprint` from `/usr/bin/time -l`; do not substitute RSS or `top` values.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| 1 Baseline/config identity | T1, T2 |
| 2 Sampled decode | T2, final benchmark |
| 3 Prefill sizes and cache state | T2, final benchmark |
| 4 Memory ceiling | T2, every candidate, final benchmark |
| 5 Exactness | every candidate |
| 6 Profile and prior-art review | T1, each candidate spec |
| 7 Studio verification | final benchmark |
