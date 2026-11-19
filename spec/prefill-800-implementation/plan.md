# Technical plan

## Architecture and flow

Target is the historical Splash Qwen/MoE implementation in `~/.kaplumba/dev/wt-58-int` / its owner worktrees, not the Rust/Gemma engine in the primary checkout. Existing `runtime/main.mm` constructs `ProcessFootprintGuard` before argument parsing and model startup. Add the missing process-lifetime GPU lock in Splash itself so benchmark agents can launch directly without a parent queue or external lock. The source lock must use nonblocking kernel `flock` on the canonical shared lock path; Splash owns its descriptor for process lifetime, and lock ownership is never held by a parent harness. Do not modify the existing validated footprint reader (`runtime/engine/ProcessFootprintGuard.hpp`).

Then P0 establishes a baseline ledger around source commit `681fb7b`; never run its unprotected binary, and create the runnable control by applying only T0’s reviewed lock safety patch. P0 also reconciles the exact benchmark protocol. P1 first checks a larger CPU panel on the already accepted GDN `attn_qkv` projection, then measures that same-step split. The selected CPU share remains fixed for the initial comparison; tune the ratio only if panel 1024 is exact and improves CPU completion. No second projection or row-split redesign is in this pass. P2 tests grouping expert routes across existing chunks while leaving chunk-local state/cache behavior unchanged. The reviewer audits evidence independently before coordinator updates the plan.

## File/module touchpoints

- T0 safe process ownership: Splash `runtime/main.mm`; new `runtime/engine/GpuProcessLock.hpp/.cpp` or an existing engine module, build target/Makefile, non-model unit/integration tests. Existing guard: `runtime/engine/ProcessFootprintGuard.hpp` and `runtime/main.mm:457`.
- P0 evidence/data flow: `spec/ideas-25tps/58-prefill-800-exact/evidence/` (append new evidence only; never rewrite frozen runs), `bench/` only if existing driver must be changed to direct non-queue execution, accepted reference build `681fb7b`, baseline source `wt-58-int`.
- P1 CPU work: one GDN `attn_qkv` shape only; `runtime/ops/CpuColumnSplit.{hpp,cpp}`, `runtime/ops/CpuMatmul.{hpp,cpp}`, and only its existing projection hook/tests if required. Baseline engine commit `681fb7b`; candidate source includes `8619e52`. Current panel is 256; T19 exactness sweep covered 256/128/64/576, not 1024. T19 CPU-only at a different shape improved from 1.5–1.6 TFLOPS at panel256 to 2.38–2.40 at panel512/1024, while T21b's production-shaped 256-panel CPU job averaged ~10.7 ms. These figures justify testing, not a prediction.
- P2 cross-chunk expert grouping: inspect/own `runtime/ops/MoE.cpp`, `runtime/model/ExpertStore.cpp`, `runtime/model/RuntimeArenas.hpp`, `runtime/model/Model.hpp`, kernels in `runtime/metal/kernels/shared/` and exact probe/tests. Keep P2 file ownership disjoint from P1; serialize if actual source overlap is unavoidable.
- Reviewer: read-only access to commits, diffs, evidence, and current source; no implementation edits.

## Interfaces and formats

- Lock: the canonical lock file shared with the Rust engine: `$KAPLUMBA_HOME/gpu.lock`, otherwise `$HOME/.kaplumba/gpu.lock`, otherwise the engine-defined temporary fallback; use `flock(LOCK_EX | LOCK_NB)`, held by process lifetime; on contention print stable diagnostic and return sysexits `EX_TEMPFAIL` (75). Kernel closes it on normal exit/crash. Do not add a blocking mode, queue, helper-owned lock or user-set bypass.
- Footprint: existing supported `proc_pid_rusage(..., RUSAGE_INFO_V4)` source in ProcessFootprintGuard, hard 18 GiB. Sampling failure is fatal/fail-closed as current code does. The guard is never optional.
- P1 scratch is fixed-size, computed with `CpuMatmulScratch::bytesFor`, and borrowed from existing prefill/expert reservation. No duplicate full weights; page-rounded actual reserve and peak are measured.
- P2 preserves the current prompt chunk representation, route order, per-token accumulation order, and compatible state/KV outputs. Buffer ownership/lifetimes are proven before alias/reuse. Do not raise maximum command rows to avoid cross-chunk merging.
- Evidence is append-only and includes build id, binary/source commit, prompt identity, exact env, direct command, paired order, times, OS peak footprint, and diagnostic logs.

## Sequencing and dependencies

1. S0 spec set committed (this folder).
2. T0 process lock + safety proof, with non-model tests only. No Splash model run until T0 is accepted and direct-launch behavior is proven.
3. P0 baseline ledger/reconciliation, including independent budget-agent calculation. It is the decision gate before performance changes.
4. P1 accepted CPU split and challenger experiments. P2 starts only after P0 and has independent source ownership; P1/P2 GPU runs are serialized by the coordinator and may not queue.
5. Independent reviewer checks claims and numerical logic; coordinator amends/reopens plan based on review.
6. Coordinator integrates only accepted commits and assesses target using end-to-end measurements.

## Risks and fallbacks

- Historical `gpujob.py` and `modellock.py` queue/hold a parent lock; they conflict with direct engine-owned nonblocking serialization. T0 resolves this with in-process ownership. Do not invoke the old queue/harness.
- A machine-wide lock is needed only to prevent other Splash processes from entering GPU model loading; lock location must be stable across worktrees and same user. If path cannot be written, fail closed before model allocation.
- ProcessFootprintGuard already exists. Do not duplicate its sampler or guess FFI layouts. The lock should be acquired before model mmap/Metal allocations and released by RAII/FD closure.
- P0 may show baseline or 800 target evidence is insufficient; stop optimization claims and update the ledger, not constraints.
- Do not start a row-split implementation in P1: the current GPU projection path truncates columns, not row ranges. Revisit only under a separate spec if the bounded panel experiment fails and a source design proves disjoint GPU/CPU row ownership.
- R9b may remain too invasive or fail exactness; preserve per-chunk execution and retain independent P1 gains.
- ABAB drift/thermal variance requires paired differences and spread; a single result is not a gate.

## Requirement → tasks mapping

| Requirement | Tasks |
|---|---|
| T0 direct-run mutual exclusion and live guard | T0.1–T0.4 |
| P0 baseline and budget ledger | P0.1–P0.4 |
| P1 accepted CPU split, one-shape panel experiment | P1.1–P1.6 |
| P2 R9b bounded prototype/evidence | P2.1–P2.5 |
| Independent review and reconciliation | R1, C1 |
| End-to-end target status | C2 |

### Canonical paste feasibility amendment

Use the [measured decision gates](feasibility-4788.md) for P0.2 and C2. Compare read-only range replay and compute-only schedule against the whole request budget separately. A successful phase replay advances a candidate to integration; only the client timer can accept 800 tokens/s.
