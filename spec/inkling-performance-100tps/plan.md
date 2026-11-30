# Plan

## Architecture and data flow

Use the currently running Splash engine for baseline and final live measurements. Benchmarks must not launch a second model. Keep inference/weight changes in isolated worktrees; each implementation step gets its own task/spec amendment and review. Use the existing `scripts/gpuq` only for diagnostics if useful; start the engine directly and respect its lock per repository AGENTS.md. Record cache state for every prompt so cache-hit throughput is not mistaken for cold prefill. For memory, count active physical pages across backend and gateway, include resident model-file pages once, then subtract measured KV allocation; validate that OS counters do not omit or double-count file-backed pages.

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
- `spec/inkling-performance-100tps/bench/stack_memory_monitor.mjs`: T4 sampled process-tree `phys_footprint` and synchronized active-KV monitor; captures all Studio gateways forwarding to the one tested backend.
- `spec/inkling-performance-100tps/evidence/`: T4 current-runtime argv/identity, sampled memory JSONL, and refreshed decode/prefill JSONL.

## Sequencing

1. T1: Read-only Luna survey of current model/runtime and prior performance evidence; return viable decode/prefill candidates with exactness and memory risks. No model load, code edit, or live inference. Complete.
2. T2: Coordinator records a one-process baseline on the live service, including memory and cache state. Complete for earlier speed targets; recheck process configuration before using it as the 8 GB memory baseline.
3. T3: Luna performs read-only feasibility research on the combined speed and 8,000,000,000-byte non-KV targets. Audit memory accounting, resident-weight lower bounds, and measured candidate results. No model load, live request, or product-code edits. Complete; report also flags live max-context drift from the saved T2 baseline.
4. T4: Refresh the baseline against the one currently running server, including exact launch args, complete process tree, sampled decode and cold-prefill cases, synchronized stack footprint, and active KV subtraction. Do not change build, model, weights, KV precision, or serving settings. Complete; results in `evidence/current-live-summary.md` and sibling JSONL.
5. T5: Trace the current running build ID to its exact source snapshot/revision and determines which compiler/toolchain is available for that source. Complete. The exact build identity is reproduced in `research/current-build-source.md`.
6. T6+: Amend this spec with an evidence-backed candidate. For each selected optimization, create a focused task/spec, implement one reversible change, run unit/exactness tests, then interleave live A/B tests. Do not combine independent kernel changes.
7. Final: run full decode/prefill/memory acceptance, measure memory, then verify the installed Studio remains healthy.

## Risks and fallbacks

- The targets may exceed the measured hardware ceiling. Continue testing evidence-backed paths; if a measured ceiling is reached, report the best verified result and the limiting work rather than altering quality or memory constraints.
- Cold prompt processing and cache reuse are different measurements. Report both and do not count a cache hit as cold prefill throughput.
- Stochastic decode varies; use fixed seeds and per-run numbers, not only a mean.
- Memory measurements must use `phys_footprint` from `/usr/bin/time -l`; do not substitute RSS or `top` values.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| 1 Baseline/config and memory accounting | T1, T2, T3, T4 |
| 2 Sampled decode | T2, T4, final benchmark |
| 3 Prefill sizes and cache state | T2, T4, final benchmark |
| 4 8 GB non-KV whole-stack ceiling | T2, T3, T4, every candidate, final benchmark |
| 5 Exactness | every candidate |
| 6 Profile and prior-art review | T1, each candidate spec |
| 7 Studio verification | final benchmark |

T6a: interleave startup modes auto/all/auto/all on the recovered production binary. Use the same fixed 256-token prose and code requests for each arm and capture actual engine decode time, draft acceptance and cycle output. Check each arm reports its intended mode and exact installed model hash. Relaunch ordinary Studio after the screen. Escalate only a candidate that shows sufficient benefit to justify full acceptance.
