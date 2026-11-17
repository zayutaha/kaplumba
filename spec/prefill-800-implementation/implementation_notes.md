# Implementation notes and per-owner handover

## Coordinator

- Source plan: `/Users/zayaantaha/coding/kaplumba/spec/prefill-800-review/PLAN.md`, commit `78866d7d`.
- User authorized implementation of the reviewed plan on 2026-11-17. Scope is Splash Qwen/MoE, fixed M4 Pro, cold 4,788-token paste, ≤5.985 s target, exact output, no higher peak memory, follow-up unchanged.
- Do not use `gpujob.py`, `modellock.py`, `scripts/gpuq`, or queues. Current repository AGENTS §10 requires direct load, engine-owned lock, nonblocking busy exit 75, and always-on 18 GiB process guard. Historical runner queues and holds a parent lock. Splash already has a validated `ProcessFootprintGuard` in `runtime/engine/ProcessFootprintGuard.hpp`, instantiated in `runtime/main.mm:457`; T0 adds only the missing Splash engine-owned nonblocking GPU lock on Rust engine’s canonical lock path (`$KAPLUMBA_HOME/gpu.lock`, else `$HOME/.kaplumba/gpu.lock`, else its temp fallback); use `SPLASH_FORCE_LOAD=1` where Splash host admission supports force-load, without disabling the live guard. Do not load from the unprotected 681fb7b binary: the control executable must be that source plus only the reviewed T0 lock patch.
- One model/GPU run at a time. T0 and all non-GPU work can be developed/tested without loading a model. Coordinator assigns a single run owner and does not have another agent wait in a queue.
- Separate worktree/build directory per owner; no concurrent writes to same files. No deployment.

## P0 ledger/integration owner

- Before any Splash model run, complete T0. Preserve the historical benchmark evidence; new files append under spec 58 evidence. Confirm prompt and model provenance against frozen run data; no assumed path substitutions.
- T21b (`8619e52`) is accepted under Amendment 5 despite 3/5 faster paste5k pairs. Model delta was median −0.20 s, paste8k −0.29 s, identity and sabotage passed, footprint lower. Re-gate against the frozen accepted baseline as the plan requests.
- Budget handover: do not substitute current Rust/Gemma baseline or model for the Splash target; do not combine the historical numbers between these engines.

## P1 CPU owner

- Existing CPU split's scratch/event contracts and per-format fallback are recorded in spec 58 implementation notes T21b. T21b2 is an untested stash; keep it excluded.
- Preserve fixed-size scratch. Record inclusive wait separately from GPU idle; T21a's release figure included queued GPU work.

## P2 MoE owner

- T10b is NOT STARTED in product. Grouped expert tiles/scratch are per chunk; current multi-source design changes MoE, arena and ExpertStore. Historical T9 model predicts −0.47 s for one tiling over all chunks, explicitly unmeasured. Recompute after tail optimization and on actual routes; do not add overlapping estimates.
- Existing first pipeline submits timed out at 120 s; precompile before the probe. Timeout is not an identity result.

## Independent reviewer

- Read-only. Inspect code diff, lock/guard proof, evidence provenance, sabotage path, math, line citations and gate compliance. Do not edit product sources or trigger model runs.

## Environment / commands

- Review work was documentation-only; no builds, tests, model loads, or benchmarks run in this task.
- Historical Splash `gpujob.py` and `modellock.py` are intentionally not the run path. The model token count is measured from the frozen prompt at runtime; target seconds = count / 800, not a hardcoded 5.985. After T0 the direct binary command must be written down by P0 after inspecting the current server's protocol; busy must return 75 with no wrapper retry or queue.

## P1 static source review (before P0 acceptance)

- Candidate is one knob change on accepted GDN `attn_qkv` only: panel 1024 on CPU’s trailing columns, initially keeping the accepted 83.75% GPU share. `CpuColumnSplit.cpp:83-88` passes panel 256 and `:66` reserves using panel 256. `CpuMatmul.cpp:157-223` uses panel size for two mapped B panels and the C block.
- Historical exactness proof: spec 58 `implementation_notes.md:909-910` covered 256/128/64/576, not 1024. Historical CPU-only throughput at a different shape: 1.5–1.6 TFLOPS at panel256 vs 2.38–2.40 at 512/1024 (`:911-919`). T21b production slice averaged ~10.7 ms over 36 calls and is close to GPU part (`:1181`). These support a test, not a model speed prediction.
- Static sizing for M=1664, K=2560, Ncpu=1664, rowBlock=M, panel=1024: `bytesFor` regions are A 17,039,360 B0+B1 20,971,520 C 6,815,744 row dequant 49,152; total 44,875,776 bytes (≈42.8 MiB), page-aligned. Under existing 96 MiB reserve before margin. Recompute on actual P0 shapes and ensure `gpuColumns` admission uses selected panel before timing.
- Row splitting is deferred: CPU API can receive offset pointers in principle, but current `Linear`/GPU path only truncates first-segment columns; GPU row-range dispatch and disjoint ownership are a separate design. No code was changed, built or run.


## P1.2/P1.4 decision (2026-11-17)

- Exactness and sabotage passed for panel1024 at both measured GDN qkv M sizes. Static scratch estimate is 44,875,776 B (~42.8 MiB) at M1664, leaving ~53.1 MiB of the current 96 MiB reserve. This is only a calculation, not a model footprint measurement.
- Five A-B kernel pairs panel256→1024 at c=8576: M1664 combined median unchanged (10.552 ms both; 2/5 faster); M1460 9.503→9.446 ms (5/5 faster; ~0.75%). It fails the ≥3% microbench gate; keep panel256 and do not integrate. CPU-only subcall time improved but is not the combined gate. Source evidence commits: exactness `ccb7b3fe969c64f896f8870c76d1cf59feb606fe`, ABAB `49e18eb13805f151955a15ad7894b19d05e5317b`.
- No P1 model run or source-engine integration was done.

## Amendment 1 (2026-11-17)
User chose the single GPU runner (gpujob.py) for all model runs; direct launch is withdrawn. Codex is done with this
spec; Claude agents take over from T0. Worktree for implementers: `~/.kaplumba/dev/wt-800-impl`, branch
`agent/prefill-800-impl` from 681fb7b, build dir `build-800`.
