# Technical plan

## Architecture and data flow

Studio gateway at 18821 forwards one request at a time to the existing Splash server at 9321. Splash is the only model process. `--expert-memory` bounds the resident streamed-expert arena; uncached weight pages may be served through memory-mapped files and macOS file cache. `--max-cache-disk` controls persistent chat/KV state and is not assumed to control expert weight streaming.

```text
Studio request -> one Splash process -> resident expert slots (cap)
                                   -> host/file-backed reads for misses
                                   -> exact BF16 KV + unchanged model weights
```

Audit the actual bundled executable and launch path before changing arguments. The original serving command is visible in the recorded process argv; do not edit the launcher file or guess environment variables. Capture a restart plan before stopping the service.

## File/module touchpoints

- `spec/inkling-performance-100tps/evidence/baseline-summary.md`: active model/build hashes, 8 GiB settings, baseline speed and memory.
- `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26/engine/splash`: installed Splash CLI help/build identity; read-only audit only.
- Installed Splash server/runtime source and `server.server` launch code: how expert cache capacity, memory maps, and disk cache are configured.
- `spec/inkling-expert-offload-sweep/evidence/`: per-cap config, memory, cache, speed, restore proof.
- `spec/inkling-performance-100tps/bench/`: matched benchmark harnesses; change only if a separate task authorizes it.

## Sequencing and dependencies

1. T1 Luna read-only audit: find actual controls and write a restart/restore recipe. Do not start or contact the running model.
2. Coordinator reviews T1, confirms exact restore args, snapshots baseline `/status` and process identity.
3. For each screened lower cap, stop only the existing Splash model service, restart with one cap change and identical remaining args, check target/layout hashes and bf16 KV, then run the matched serial screen. Restore 8 GiB before any next cap; use one model process only.
4. Stop lowering the cap after a clear speed regression; that and smaller cache candidates are disqualified from the no-regression target. If a cap passes the screen, run the full agreed sample matrix before considering it useful. Do not add code changes to this config sweep.
5. Restore the 8 GiB service, verify Studio, record and commit each task's evidence/status.

## Risks and fallbacks

- Splash's M4 Pro uses unified memory; a distinct CPU-RAM-vs-GPU-RAM mode may not exist. Report the actual data path rather than inventing one.
- More SSD-backed misses may reduce throughput or increase memory pressure through file caching. Record both `phys_footprint` and expert hit rates; a cache-cap number alone is not memory evidence.
- The server watchdog may relaunch the model with original args. Do not fight it or edit its config; use only the safe direct, temporary restart route identified by T1.
- If changing the cap cannot be done without persistent launcher edits or a second model, stop at the audit and mark the experiment blocked for this runtime.
- Cap changes alter residency only; model math must remain identical. Verify hashes and use fixed-seed outputs. If output identity differs, reject the candidate and investigate before further runs.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| 1 CPU/SSD behavior and supported controls | T1 |
| 2 Temporary restart/restore procedure | T1, T2 |
| 3 Progressive lower cache caps | T2, T3 |
| 4 Per-cap performance/memory evidence | T3 |
| 5 Reject bad candidates, report tradeoffs | T3, T4 |
| 6 Separate future code changes | T4 |

## T6 production-kernel mapped-weight gate

Use an isolated Splash source worktree and the existing production MoE fixture/Metal libraries. Create a large-enough routed-expert fixture in exact repacked plane format, populate an anonymous Metal buffer and a `MAP_SHARED` file mapping from identical bytes, wrap the mapping with `MetalBackend::wrapSharedMemory`, and execute the same `MoE::plan` and `addMoeStep` path against each backing. Check the active production expert pipeline, nonzero outputs, and bitwise output equality before timing. Interleave warm runs and cold file-cache runs; record `/usr/bin/footprint`, host memory pressure/swap and mapped-page residency. Do not run a second model process or touch Studio. Keep mapped-buffer ownership alive through command completion and release it only after Metal is done. A pass authorizes a separate full-service integration spec; a small-fixture pass alone is not a memory win.

| T6 requirement | Task |
|---|---|
| Production compute binding, exact output, nonzero work | T6a |
| Warm fixture timing | T6a |
| Isolated backing memory and cold/host behavior | T6b |
| No service/config mutation | T6a, T6b |

## T7 whole-service mapped-image trial

Build on T6's production buffer API, not on the synthetic blit. Inspect `GgufPreparation`/`ImagePlan` and `WeightImages` ownership, then add an opt-in candidate that maps the exact already-prepared image backing and wraps it with the existing Metal no-copy API. Preserve the ordinary allocation path as default. The mapped owner must survive all command graphs and release/restore cycles; no writable runtime changes may target the immutable mapping. Start from the exact current model, BF16 KV and shaders in a separate Splash worktree/build. Run one model process only, temporary direct launch, initially idle-ready footprint and host pressure, then a matched Studio chat with exact answer/output checks and baseline speed gates. If per-process footprint falls while host physical residency does not, do not call that an 8 GB total-memory pass. Restore and verify the unchanged normal Studio service after the candidate trial.

| T7 requirement | Task |
|---|---|
| Mapped immutable exact image with safe ownership and opt-in default-off | T7a |
| Ready-state whole-service and host-memory measurement | T7b |
| Exact output, speed and Studio streaming acceptance, or restore | T7b |

## T5 ready-residency experiment

Current automatic expert floor is 85% of cap (100% with KV spill). The explicit 8 GiB setting pins floor to cap; normal automatic growth can also occur while idle. Neither existing setting separates a low ready footprint from the current steady-state capacity. Screen an isolated, opt-in build that retains the same explicit expert capacity, uses an independently budgeted floor, and gates elastic growth while no real request is admitted. Verify that bootstrap can exercise required paths at the candidate floor. Use the same shader libraries, external service settings and one native process. Compare ready footprint and first-request delay before any full suite; if the floor plus runtime exceeds 8 GB, report the gap and assess retaining fewer warmup-only allocations. An isolated candidate must not replace the running service until the whole-service and exactness gates pass.
