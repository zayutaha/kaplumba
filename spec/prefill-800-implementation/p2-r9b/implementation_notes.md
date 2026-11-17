# P2 R9b implementation notes

No implementation or verification has occurred. Spec prepared 2026-11-17 from the reviewed coordinator plan and spec 58 T10b notes. Start only after the coordinator assigns this work package and points to the committed P0 evidence and P0/T11 source worktree. Keep this log current; record exact route vectors, byte counts, timeout/precompile details, commands, commits, and negative results.

## T2 GPU per-route comparison (2026-11-17)

Scope stayed at T2: no model load, model/server run, T3 integration, or timing gate. Build used `build-p2`; all build/GPU commands ran through gpujob. The P0 vector was `2048,2048,603` (N=4699). For the listed m32l study, commands included `SPLASH_MOE_TILE=staged`; otherwise iq4nl selected the register tile and did not provide the required `moe_expert_gguf_m32l_*` functions. Identical gate/up/down formats use the non-mixed m32l kernel names.

### Build and precompile

Build command:

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- make -j8 BUILD=build-p2 build-p2/splash.metallib build-p2/engine-tests/moe-m32-probe`

Build passed after correcting the new Makefile target to set `BUILD_CONFIG := $(CONFIG_DIGEST)`. Successful build log: `evidence/p2-r9b/build-probe-success.gpujob.log`.

Final precompile command:

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- env MOE_PROBE_PRECOMPILE=1 MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_TILE=staged ./build-p2/engine-tests/moe-m32-probe ./build-p2/splash.metallib 3 iq4nl iq4nl iq4nl`

Outcome: `PRECOMPILE READY: 24 pipeline dispatch variants, no command buffer submitted`. The dispatch list included chunk routing, `moe_gather_rows_list`, `moe_expert_gguf_m32l_gate_up`, `moe_expert_gguf_m32l_a`, merged routing, and `moe_gather_rows_list_merged`; no unrelated pipeline family was added. Observed gpujob wall time was about 15 seconds including wrapper startup/queue. Log: `evidence/p2-r9b/iq4nl-all-formats-precompile-sabotage-off-final.gpujob.log`.

### Per-format commands and results

Commands used this template, one gpujob at a time:

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- env MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_TILE=staged ./build-p2/engine-tests/moe-m32-probe ./build-p2/splash.metallib 3 FMT FMT FMT`

For sabotage, the same command added `SPLASH_MOE_MERGED_SABOTAGE=1`. For revert, sabotage was omitted. The argv order is rounds, gate, up, down.

| Format | A vs A2 determinism | C merged vs A today | Sabotage result |
|---|---|---|---|
| iq2s | BITWISE IDENTICAL, 0 of 120294400 bf16 elements differ | BITWISE IDENTICAL, 0 of 120294400 differ | SABOTAGE DETECTED, 120187953 of 120294400 differ [PASS] |
| iq3s | BITWISE IDENTICAL, 0 of 120294400 bf16 elements differ | BITWISE IDENTICAL, 0 of 120294400 differ | SABOTAGE DETECTED, 120188125 of 120294400 differ [PASS] |
| iq4nl | BITWISE IDENTICAL, 0 of 120294400 bf16 elements differ | BITWISE IDENTICAL, 0 of 120294400 differ | SABOTAGE DETECTED, 120187523 of 120294400 differ [PASS] |

The sabotage diagnostic was `SABOTAGE DETECTED (<count> of 120294400 bf16 elements differ) [PASS]`; no run printed `SABOTAGE NOT DETECTED`. These mismatches came from `params.sabotage` corrupting the source token in `moe_gather_rows_list_merged`, not from changing an output after the expert passes. Every arm reported zero `routeRows/groupedRoutes mismatches`; the merged path routed one 4699-row group and gathered from the three separate chunk input buffers using chunk offsets. Probe output did not print a memory statistic.

After all sabotage runs, the revert command was:

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- env MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_TILE=staged ./build-p2/engine-tests/moe-m32-probe ./build-p2/splash.metallib 3 iq2s iq2s iq2s`

Revert passed: `C merged: BITWISE IDENTICAL (0 of 120294400 bf16 elements differ)`; A vs A2 was also 0/120294400. Log: `evidence/p2-r9b/per-route/iq2s-revert-check-sabotage-off.gpujob.log`.

### Probe defects corrected and dead ends

- Replaced the old “C merged” one-N-row chunk arm with one N-row routing/grouping pass; its merged gather reads separate chunk buffers, then one listed gate/up and down pass runs over group tiles. Per-route output indexing maps `token offset * topK + local route` and skips the shared route slot when reading routeRows.
- Removed the old post-hoc `outC[0]` flip. The sabotage flag now reaches `params.sabotage` in the real merged gather source selector. Added `total_rows` to the merged-gather ABI so sabotage wraps at N while chunk offsets continue to identify source buffers.
- The first corrected comparison had all 120294400 elements differ because the subset helper's fallback expert passes filtered descriptors by subset tags that this standalone study did not set. The probe now supplies explicit all-tile gather/pass lists and invokes the listed expert passes, which matches the m32l path and avoids subset-tag filtering.
- Initial probe-target build failed because its custom Makefile target had an empty build-config digest. After adding the target-specific digest, a later build caught probe-local `plans`/`cs` scope and unused-parameter errors; those were corrected. The final build passed.
- One precompile attempt set env vars before gpujob rather than inside its command, so the wrapper ran the default 2048-row benchmark instead. Its output is retained as `default-probe-env-placement-dead-end.gpujob.log`, excluded from T2 results; it inadvertently printed timing output. Correct precompile commands put env vars after `gpujob ... -- env`.
- iq4nl initially selected the register pipeline and reported `missing Metal function: moe_expert_gguf_sg`. Re-running precompile and the remaining arms with `SPLASH_MOE_TILE=staged` selected the requested listed m32l path.
- No command hit the post-precompile 120-second timeout. No memory value was printed by the per-route study.

Run stdout and gpujob logs, including setup dead ends, are retained under `evidence/p2-r9b/per-route/` and its parent directory. No task checklist was edited.

Exact probe invocations (each command was run separately through gpujob, in the order below; the sabotage form adds the env flag inside the wrapped command):

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- env MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_TILE=staged ./build-p2/engine-tests/moe-m32-probe ./build-p2/splash.metallib 3 iq2s iq2s iq2s`

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- env MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_TILE=staged ./build-p2/engine-tests/moe-m32-probe ./build-p2/splash.metallib 3 iq3s iq3s iq3s`

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- env MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_TILE=staged ./build-p2/engine-tests/moe-m32-probe ./build-p2/splash.metallib 3 iq4nl iq4nl iq4nl`

Sabotage invocations used those same three commands with `SPLASH_MOE_MERGED_SABOTAGE=1` inserted after `SPLASH_MOE_MERGED=1`; the final revert invocation repeated the iq2s command without that flag.

Exact sabotage invocations:

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- env MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_MERGED_SABOTAGE=1 SPLASH_MOE_TILE=staged ./build-p2/engine-tests/moe-m32-probe ./build-p2/splash.metallib 3 iq2s iq2s iq2s`

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- env MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_MERGED_SABOTAGE=1 SPLASH_MOE_TILE=staged ./build-p2/engine-tests/moe-m32-probe ./build-p2/splash.metallib 3 iq3s iq3s iq3s`

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- env MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_MERGED_SABOTAGE=1 SPLASH_MOE_TILE=staged ./build-p2/engine-tests/moe-m32-probe ./build-p2/splash.metallib 3 iq4nl iq4nl iq4nl`

Clarification on the env-placement dead end: the accidental default benchmark printed `graph GPU ms (median of 3): 38.582` and `replay total ms: 38.504`; it was not a T2 timing run and was not used for any decision. Its full output is retained in `evidence/p2-r9b/default-probe-env-placement-dead-end.gpujob.log`.

## T3 cold-prefill C1 wiring (2026-11-17)

No model or server was loaded; no identity, ABAB, or T4 timing run was made. Source remains uncommitted for coordinator review.

### Implementation

- New production flag: `SPLASH_MOE_MERGE_CHUNKS`, exact value `1`, default OFF. `MoE::mergeChunksEnabled` reads it; `QwenTarget::prefillSteps` enables grouping only when the first chunk has zero committed tokens and the command has multiple chunks. One-token decode is outside this path. Cached/multi-turn groups remain on the chunk path; with the flag enabled their streamed subset work is serialized per chunk to reuse the group arena without changing chunk output ownership.
- Cold prefill still uses its existing chunk vector and per-chunk GDN/KV/cache work. `QwenTarget::addPrefillLayers` emits per-chunk router selection into group-offset selected/weight views, runs one group route/tile plan, and passes separate normalized chunk inputs and offsets to `ExpertStore::addSubsetLoads`. The merged gather is the existing `moe_gather_rows_list_merged`. The explicit map is `(chunkIndex=c, row=r, routeSlot=s) -> groupRow=offset[c]+r, groupRoute=groupRow*routesPerToken+s`; combine uses that route-row offset while reading/writing each chunk's original residual/output rows in slot order.
- `SPLASH_MOE_MERGED_SABOTAGE=1` now also sets the source-selector sabotage bit when the production `ExpertStore` path invokes the same merged gather; the probe continues to pass its explicit sabotage argument.
- `QwenTarget::addPrefillLayers` calls `backend_.preparePipelines(graph.dispatches())` before the graph's first submission when the cold merged path is selected. This prepares the actual dispatch variants, including `moe_combine`, without submitting a command buffer.
- `RuntimeArenas.cpp` sizes the opt-in group scratch for the frozen P0 `N=4699` rows; `RuntimeArenas.hpp` binds those ten MoE fields as one group scratch, reused serially for the ordinary chunk path. Per-field page alignment remains in `prefillArenaBytes`. C1 is `796,442,624 B` vs current `771,489,792 B`, for an exact reserve delta of **24,952,832 B**. Larger commands (`>4699` routed rows) fall back to chunk-local execution. This is the arena reserve delta, not a `phys_footprint` measurement; the coordinator still owns the model footprint gate.

### Build, pipeline precompile, and probes

Build command (gpujob): `python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- make -j8 BUILD=build-p2 build-p2/splash build-p2/splash.metallib`.

Precompile command (gpujob): `python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- /usr/bin/time -p env MOE_PROBE_PRECOMPILE=1 MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_TILE=staged ./build-p2/engine-tests/moe-m32-probe ./build-p2/splash.metallib 3 iq4nl iq4nl iq4nl`. Result: `PRECOMPILE READY: 24 pipeline dispatch variants, no command buffer submitted`, real time **6.57 s**. Unique probe variants: `gguf_float_f32_f32`, `moe_route_select_f32_e512`, `moe_group_routes_e512`, `moe_gather_rows_list`, `moe_expert_gguf_m32l_gate_up`, `moe_expert_gguf_m32l_a`, `moe_gather_rows_list_merged`; production graph preparation additionally includes `moe_combine`.

Per-format T2 probe commands were re-run with `MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_TILE=staged`, 3 rounds, and all results were recorded under `evidence/p2-r9b/t3/`:

| Format | A/A2 | C merged vs chunked | Source-selector sabotage |
|---|---|---|---|
| iq2s | 0/120,294,400 differ | 0/120,294,400 differ | 120,187,953/120,294,400 differ; `SABOTAGE DETECTED ... [PASS]` |
| iq3s | 0/120,294,400 differ | 0/120,294,400 differ | 120,188,125/120,294,400 differ; `SABOTAGE DETECTED ... [PASS]` |
| iq4nl | 0/120,294,400 differ | 0/120,294,400 differ | 120,187,523/120,294,400 differ; `SABOTAGE DETECTED ... [PASS]` |

Final iq2s revert check: 0/120,294,400 differ. All routeRows/groupedRoutes mismatch counters were zero.

### Unit checks and setup notes

- `build-p2/engine-tests/execution-plans`: PASS (CPU-only), including new flag default/value parsing and `(chunk,row,slot)->groupRow/groupRoute` test. Deliberate command `./build-p2/engine-tests/execution-plans --sabotage-merged-chunk-map` failed with `FAIL execution plans: merged chunk map mismatch: expected (chunk=1,row=3,slot=7)->(groupRow=2051,groupRoute=20517)`.
- `build-p2/engine-tests/model-execution-plans`: PASS with `SPLASH_PREFILL_EXPERT_MAJOR=0`; the default expert-major environment hit its existing slot-limited expectation before this T3 case.
- Full GPU-backed `expert-store` suite was attempted through gpujob both with and without `SPLASH_MOE_TILE=staged`; both reached `FAIL: missing Metal function: moe_expert_gguf_sg`. The staged retry's focused `--subset-loads` invocation is queued as of this note; its result will be appended after completion. This failure is retained as unresolved, not a pass.
- The first T3 compile caught a missing `route_row_offset` initializer after widening `MoeCombineParams`; fixed before the passing build. No `tasks.md` files were changed.

### Coordinator model commands (not run here)

Flag ON:
`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- python3 -I /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/evidence/p2-r9b/model/ident.py /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/evidence/p2-r9b/t3/model-on p2-t3-on --bin /Users/zayaantaha/.kaplumba/dev/wt-800-p2/build-p2/splash --scen paste5k SPLASH_MOE_TILE=staged SPLASH_MOE_MERGE_CHUNKS=1`

Flag OFF:
`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- python3 -I /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/evidence/p2-r9b/model/ident.py /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/evidence/p2-r9b/t3/model-off p2-t3-off --bin /Users/zayaantaha/.kaplumba/dev/wt-800-p2/build-p2/splash --scen paste5k SPLASH_MOE_TILE=staged SPLASH_MOE_MERGE_CHUNKS=0`

### UNRESOLVED

The model path has not been loaded, by instruction, so coordinator identity/sabotage/footprint gates remain outstanding. The merged `addRoutingMerged`/grouped combine path has compile and probe support but no real-model graph execution proof in this task. The full ExpertStore test's missing `moe_expert_gguf_sg` and the queued focused subset-load result also remain to resolve/report.

### T3 completion update

The earlier queued focused subset-load test completed: `expert_store_test --subset-loads` PASS, including bitwise checks for one-part and three-part union subset loads. The full ExpertStore suite remains a failure in its later stream-execution tests with `FAIL: missing Metal function: moe_expert_gguf_sg`, even when `SPLASH_MOE_TILE=staged`; the focused subset mode passes with staged. Evidence: `evidence/p2-r9b/t3/expert-store-subset-loads.gpujob.log`, plus the full-suite logs `expert-store.gpujob.log` and `expert-store-staged.gpujob.log`.

Final build after the last source edits passed. The probe now calls `addRoutedSubsetMerged` without an explicit sabotage boolean, so its sabotage runs exercise the shared `SPLASH_MOE_MERGED_SABOTAGE` environment handling used by the model path. Final sabotage outputs remained iq2s `120,187,953`, iq3s `120,188,125`, and iq4nl `120,187,523` differing bf16 elements out of `120,294,400`; final iq2s revert remained 0 differences. Final logs: `iq2s-sabotage-final.gpujob.log`, `iq3s-sabotage-final.gpujob.log`, `iq4nl-sabotage-final.gpujob.log`, and `iq2s-revert-final.gpujob.log`.

The final files changed are `runtime/ops/MoE.cpp`, `runtime/ops/MoE.hpp`, `runtime/model/ExpertStore.cpp`, `runtime/model/QwenTarget.cpp`, `runtime/model/QwenTarget.hpp`, `runtime/model/RuntimeArenas.cpp`, `runtime/model/RuntimeArenas.hpp`, `runtime/metal/abi/MoE.h`, `runtime/metal/kernels/shared/moe.metal`, `dev/benchmarks/moe_m32_probe.mm`, and `dev/tests/engine/execution_plans_test.cc`. `git diff --check` is clean. No `tasks.md` was edited.

Final fallback-path review: with `SPLASH_MOE_MERGE_CHUNKS=1` and multiple chunks, the shared arena is reused serially on every non-merged path. Routing, streamed subset/load work, and each chunk's expert/combine work are ordered per chunk. Dense FFN layers and non-streamed MoE layers also walk chunks serially. The cold merged group remains limited to at most four chunks and 4699 rows; larger/cached paths do not overlap writes to shared MoE scratch. The final QwenTarget rebuild passed through gpujob after this correction.

## T3 regression diagnosis (2026-11-17)

No product fix was made. The diagnosis used one profiled cold `paste5k` run per arm (4788 prompt tokens, `cached_tokens=0`, `SPLASH_MOE_TILE=staged`), plus one timer run for the merged path. The answers matched the expected md5 in every run: `47452f3071195907d4b76af5ab70ec7e`. The existing op timing hook was enabled with `SPLASH_GPU_OP_TIMES=1 SPLASH_GPU_LABELS=1`; status snapshots captured ExpertStore host-step stats. Artifacts are under `evidence/p2-r9b/diag/`.

### Measured phases

| Phase | Flag off | Flag on | Delta |
|---|---:|---:|---:|
| TTFT | 12143.2 ms | 25973.0 ms | +13829.8 ms |
| Attributed GPU operations, all | 12084.0 ms | 13224.2 ms | +1140.2 ms |
| MoE expert load kernel | 494.5 ms | 1344.1 ms | +849.6 ms |
| MoE expert kernels | 4367.0 ms | 4412.4 ms | +45.4 ms |
| Router matmul (`gguf_float_bf16_f32`) | 154.3 ms | 279.6 ms | +125.3 ms |
| Route select | 49.3 ms | 65.1 ms | +15.8 ms |
| Group routes | 9.1 ms | 13.1 ms | +4.1 ms |
| Gather | 114.7 ms | 137.9 ms | +23.3 ms |
| Combine | 83.7 ms | 82.1 ms | −1.6 ms |
| ExpertStore prefill host-step work (cumulative) | 2385.3 ms | 14847.7 ms | +12462.4 ms |

The host-step counters identify the dominant extra work: ON had 2598 expert loads vs 1906 OFF (+36%), 70,231 routed experts vs 32,078 (+119%), and 137.683 GB prefetch reads vs 68.519 GB (+69.164 GB). Demand read bytes were effectively flat (2.917 vs 2.902 GB). This host load/read-ahead increase accounts for nearly all of the TTFT increase beyond the measured GPU delta. The integration point is `runtime/model/QwenTarget.hpp:726-732`: it replaces the three chunk `MoeLoadPart`s with one `groupPlan`/part before calling `ExpertStore::addSubsetLoads`; that scheduler then sizes subsets and adds `impl->load` host steps at `runtime/model/ExpertStore.cpp:4161-4185`. The fix needs to preserve the chunked ExpertStore scheduling semantics while sharing the merged expert compute; simply grouping routes is increasing host work and prefetch.

There is also a concrete redundant-route defect in this model target. `Qwen4ExpTarget::addPrefillLayer` still unconditionally calls `MoE::addRouting` at `runtime/model/Qwen4ExpTarget.cpp:298`, while the merged branch adds routes again at `runtime/model/QwenTarget.hpp:729`. The ON GPU trace has 144 extra calls each for router matmul (300→444), route-select (240→384), and group-routes (235→379). This is about 145 ms of extra GPU routing, a real but secondary cost compared with the 12.462 s host-work increase.

### Candidate checks

- **Pipeline compilation:** a temporary env-gated timer around `backend_.preparePipelines` logged 26 calls before their prefill submits. First call was 0.028 ms, max was 3.315 ms, and all calls totaled 4.741 ms. It is called on the actual model path, but compilation does not explain the regression. The timer hook was removed from source after measurement.
- **Per-chunk routing/planning:** the merged `MoePlan` is constructed once per layer for `totalRows`; the chunk loop builds three route-input views. The profile confirms an unintended second route pass in `Qwen4ExpTarget` as above. CPU plan/offset work itself is not timed separately; the large measured delta is in ExpertStore host loads, not pipeline preparation.
- **Arena reserve/growth:** the `RuntimeArenas.cpp:141-148` opt-in size selects the 4699-row workspace before the per-chunk group tensors are multiplied at `:150+`. `SPLASH_EXPERT_GROW_LOG=1` showed dynamic prefill scratch need 1,352,876,032 B OFF vs 1,689,190,400 B ON (+336,314,368 B); planned baseline was 515,522,560 B vs 833,585,152 B (+318,062,592 B). OFF had four pool resizes totaling 1113.2 ms; ON had eight totaling 2236.6 ms. However both ended at the same expert arena (8,765,718,528 B), staging (220,200,960 B), and 4187 slots. Peak allocated memory was 14,476,820,480 B OFF and 14,731,657,216 B ON (+254,836,736 B). Growth is real and adds about 1.12 s of resize time, but does not explain the measured 12.46 s host-work increase. The actual dynamic reserve delta is much larger than the static C1 +24,952,832 B estimate because the group-sized MoE workspace is repeated across chunk views.
- **CPU route work/sync:** the new code builds offsets and route views on the host; that work is bounded by three chunks per layer. The dominant measured CPU phase is instead ExpertStore host-step work/read-ahead (table above). No separate host per-token sort or synchronization wait was found in the merge code.
- **Tile/fallback:** both runs explicitly used `SPLASH_MOE_TILE=staged`; both use the same `moe_expert_gguf_m32l_gate_up_mixed`, `moe_expert_gguf_m32l_gate_up`, and `moe_expert_gguf_m32l_a` kernels. Expert-kernel time is nearly flat. There is no tile-family fallback explaining the regression.

### Fix plan; not implemented

1. In `Qwen4ExpTarget::addPrefillLayer`, skip its ordinary per-chunk `addRouting` when `step.reuseMoeScratch` is set; the merged route builder owns that work. This removes the measured extra router dispatches.
2. Rework the merged `MoeLoadPart`/`ExpertStore::addSubsetLoads` interface so the expert-store host scheduler sees the original per-chunk route parts (or an equivalent exact union with preserved chunk scheduling), while the merged gather and expert kernels still use the explicit group offsets. Re-profile host-step loads, work, and prefetch bytes; require these to return near the OFF counts before timing the model again.
3. Allocate one group-sized scratch region for the merged path rather than multiplying that full group workspace into every chunk view. Keep chunk-sized scratch for fallback paths and remeasure actual `phys_footprint`.

No identity campaign, ABAB, or fix timing pair was run because no fix was implemented. No `tasks.md` was edited.

## T3 sabotage and fix (2026-11-17)

Stopped at step 1. The production model path did not dispatch `moe_gather_rows_list_merged` for the requested `paste5k` input, so the source-selector sabotage could not test that kernel. `MoE::addRoutedSubsetMerged` reads `SPLASH_MOE_MERGED_SABOTAGE` and copies it into `MoeGatherMergedParams::sabotage`, but `ExpertStore::addSubsetLoads` reaches that call only after `QwenTarget::addPrefillLayers` passes its group eligibility check. That check requires `mergedRows <= ops::kMoeMergeMaxRows` (`runtime/ops/MoE.hpp:21`, 4699). The actual cold prompt has 4788 rows, so the three-step group is rejected (`eligible=0`) on each of its 48 sparse blocks; fallback chunk dispatches run instead.

The sabotage run used `SPLASH_MOE_TILE=staged SPLASH_MOE_MERGE_CHUNKS=1 SPLASH_MOE_MERGED_SABOTAGE=1 SPLASH_MOE_MERGED_DIAGNOSTICS=1` with `ident.py --scen paste5k`. Its md5 was `47452f3071195907d4b76af5ab70ec7e` (reference match), and the per-dispatch counter was **0**; there were no merged dispatches and therefore no dispatch-level sabotage parameter values. A follow-up diagnostic run, with the same env and instrumentation, logged 48 `MOE_MERGE_GROUP steps=3 rows=4788 cold=1 eligible=0` decisions, 0 `MOE_MERGED_DISPATCH` records, and the same md5. Existing unsabotaged merged-flag baseline evidence also has the reference md5; no additional no-sabotage revert run was made after the failing gate.

The read site is `runtime/ops/MoE.cpp` in `MoE::addRoutedSubsetMerged`; it is not reached because the 4788-row group exceeds the 4699-row limit. Diagnostic lines are env-gated by `SPLASH_MOE_MERGED_DIAGNOSTICS=1` and remain in source. Exact gpujob logs:

- `evidence/p2-r9b/fix/step1-diagnostic-build.gpujob.log`
- `evidence/p2-r9b/fix/step1-sabotage.gpujob.log`
- `evidence/p2-r9b/fix/step1-branch-diagnostic-build.gpujob.log`
- `evidence/p2-r9b/fix/step1-branch-diagnostic.gpujob.log`

No step 2 or step 3 work was performed. The selector wiring fix and subsequent checks remain unimplemented.

## T3 eligibility gate and cap (2026-11-17)

### Part (b): rejected prompt follows the OFF path

The prefill computes one merge eligibility decision from the command's rows, estimated chunk count, cold-start positions, sparse-MoE geometry, feature flag, and current 4699-row ceiling. It does so at the start of `Runtime::prefillAsync`, before expert-arena shrink/prefetch/sizing. The result is carried through `QwenTargetPrefillChunk` into target setup. For rejected commands, no merge scratch arena is sized, the per-chunk routing is not suppressed, and the merged subset-load branch is skipped; ordinary chunk-local routing/load/combine scheduling runs. Flag-off defaults remain unchanged.

The build passed with the required `gpujob.py p2 --timeout 3600 -- make -j8 BUILD=build-p2 build-p2/splash build-p2/splash.metallib` command. The final timing pair used `ident.py` on paste5k, OFF then ON, `SPLASH_MOE_TILE=staged`; JSON artifacts are `evidence/p2-r9b/gate/p2-b-final-off.json` and `p2-b-final-on.json` (server logs beside them). Both report 4788 prompt tokens and md5 `47452f3071195907d4b76af5ab70ec7e`.

- OFF `paste5k_ttft`: 12.081238125 s; md5 `47452f3071195907d4b76af5ab70ec7e`.
- ON `paste5k_ttft`: 12.100624958 s; md5 `47452f3071195907d4b76af5ab70ec7e`.
- ON delta: +0.16%, within the approximately 3% criterion. Part (b) passes.

Part (b) changes are in `runtime/model/Runtime.cpp`, `runtime/model/RuntimeArenas.cpp`, `runtime/model/RuntimeArenas.hpp`, and `runtime/model/QwenTarget.hpp` (about 40 net lines, separate from the pre-existing R9b implementation hunks in this worktree). No part (a) work was started; stop here per task sequence.

## T3 budgeted cap (2026-11-17)

Part (a) was started by replacing the 4699-row fixed cap in the runtime eligibility check and arena sizing with a page-rounded scratch budget calculation. The calculation derives a row cap from the existing chunked MoE scratch reserve plus a 150 MiB allowance and sizes the selected merged group to its actual row count. Diagnostics report reserve, allowance, total budget, computed cap, requested rows, chunks, and eligibility.

The required build command was run through gpujob, but failed before linking: `runtime/model/QwenTarget.hpp:695` still refers to the removed `ops::kMoeMergeMaxRows` constant. This gate failure was not repaired or followed by model runs. Therefore there is no verified byte budget/cap, no paste5k merge dispatch or sabotage result for this change, and steps B-D remain unstarted. Current uncommitted diff is 4 files / 75 insertions / 7 deletions; see worktree diff.

## T3 budgeted cap (continued, 2026-11-17)

Repaired the stale model gate by passing the computed cap through `QwenTargetPrefillChunk` and `PrefillStep`; the required `gpujob.py p2 --timeout 3600 -- make -j8 BUILD=build-p2 build-p2/splash build-p2/splash.metallib` then completed successfully. The paste5k budget diagnostic reported page-rounded reserve 848,199,680 bytes, allowance 157,286,400 bytes (150 MiB), total budget 1,005,486,080 bytes, and row cap 6,144 for 4,788 requested rows across 3 chunks. Thus paste5k was eligible. Paste8k was not run because the Step B gate failed.

Step B diagnostics showed merged dispatches on paste5k, counter 1 through 514 (chunks=3, rows=4788). The three flagged-run hashes were clean `25d24bba75a05d72939661120b78da51`, sabotage `8bdf2416c77e080fbedbc53e5f798f3a`, and clean rerun `25d24bba75a05d72939661120b78da51`. Although sabotage changed the hash and the clean rerun matched its first run, the clean output did not match the required reference `47452f3071195907d4b76af5ab70ec7e`. The current flag-OFF control failed with `invalid MoE prefill rows`, so its recorded hash is not a valid identity result. Stop at Step B; do not proceed to C or D. The worktree code diff is now 5 files, 81 insertions and 8 deletions.

## T3 OFF regression and divergence (2026-11-18)

Part 1: the prefill row-budget calculation and cap were being applied even when `SPLASH_MOE_MERGE_CHUNKS` was unset. That changed the ordinary OFF row limit/arena sizing and caused `invalid MoE prefill rows`. Gated the budget/cap on `ops::MoE::mergeChunksEnabled()`; OFF now leaves merged rows/chunks disabled and uses the existing sizing path. Required `gpujob.py p2 --timeout 3600 -- make -j8 BUILD=build-p2 build-p2/splash build-p2/splash.metallib` build passed. The OFF `paste5k` identity gate with `SPLASH_MOE_TILE=staged` and no merge flag returned reference md5 `47452f3071195907d4b76af5ab70ec7e`, both before and with the default-off dump enabled.

Part 2: added default-off `SPLASH_MOE_DIVERGE_DUMP=<dir>` diagnostics in `runtime/ops/MoE.cpp`. They record per layer/chunk route indices and counts, gathered row checksums, per-expert row counts and tile outputs, expert intermediate/output row checksums, and combined output checksums. OFF with the dump remained byte-identical (`47452f3071195907d4b76af5ab70ec7e`). ON remains `25d24bba75a05d72939661120b78da51`; ON plus `SPLASH_MOE_MERGED_SABOTAGE=1` remains `8bdf2416c77e080fbedbc53e5f798f3a`.

The first mismatch is transformer layer 0 at combine. Layer-0 route-select indices and all 52,668 row-aligned gathered input, gate-up intermediate, and expert down-output checksums match across OFF and ON. The combined output matches on chunk 0, then differs on chunks 1 and 2: OFF/ON md5s are `5d9919c8c712d6317d17dd192f0d70c8` / `1ae2bb06841ca8a301d26771d2bef4f2` for chunk 1, and `276fe5a3a08fb7b2642b6acb7b13acf2` / `ff2c94fc71ff5b40a21a917e1eb182dd` for chunk 2. The first differing op is the `Qwen4ExpTarget::addPrefillExperts` combine call at `runtime/model/Qwen4ExpTarget.cpp:306`: it passes route row offset `0`. `runtime/model/QwenTarget.hpp:752` already records each step's merged route offset, but this override does not pass it. The combine kernel indexes routes with `(row + params.route_row_offset) * routes_per_row` at `runtime/metal/kernels/shared/moe.metal:507`. Later chunks therefore reuse chunk 0's route rows/weights. Layer 1 route-select indices first differ on chunks 1 and 2 as this propagates. No Part 2 fix was made.

The small-row staged tile suspicion (`runtime/ops/LinearGguf.cpp:353-357`, threshold 32) is not the first divergence: all layer-0 per-expert counts match between arms chunk by chunk and in merged totals, and all expert outputs match row-for-row. For example, expert 2 is OFF and ON `[16, 7, 52]`, merged total `75`; expert 5 is `[32, 7, 31]`, merged total `70`. Full 513 expert/shared-slice counts are in `.../evidence/p2-r9b/div/layer-000-expert-rows.tsv`.

Evidence: `.../evidence/p2-r9b/div/layer-000-comparison.txt`; `.../div/layer-0-1-dumps.tar.gz` (OFF/ON detailed layer 0 and 1 dumps); model outputs and server logs in `off-detail-model/`, `on-detail-model/`, and `sabotage-model/`. The full dump archive was trimmed to the first two layers after confirming later layers only propagate the established divergence.


## T3 combine offset fix (2026-11-18)

Changed the merged-path Qwen4Exp combine call to pass `step.moeRouteRowOffset`, the start row stored when the merged route rows are constructed. Chunk 0 remains offset 0; later chunks now read their corresponding merged route rows. The fixed-budget cap remains enabled only when `SPLASH_MOE_MERGE_CHUNKS=1`; the flag-OFF path retains its prior sizing and row behavior. `SPLASH_MOE_TILE=staged` was used for all explicit ON and timing arms.

The required gpujob build passed. All three ON identity runs matched every reference:

| Run | short | chat4 | mid | paste5k | paste8k | followup |
|---|---|---|---|---|---|---|
| on-1 | `6da908628e8e94c681eeb7d13b395863` | `c351f25aec70024bfccf3b8a4b4fe762` | `f9ffc9b414f9eae148f9dff3ea6fa8a1` | `47452f3071195907d4b76af5ab70ec7e` | `8b3c0854a2df352fc430ac78fe9479fb` | `a81769ce2c0b1d2788c0544f9f969510` |
| on-2 | `6da908628e8e94c681eeb7d13b395863` | `c351f25aec70024bfccf3b8a4b4fe762` | `f9ffc9b414f9eae148f9dff3ea6fa8a1` | `47452f3071195907d4b76af5ab70ec7e` | `8b3c0854a2df352fc430ac78fe9479fb` | `a81769ce2c0b1d2788c0544f9f969510` |
| on-3 | `6da908628e8e94c681eeb7d13b395863` | `c351f25aec70024bfccf3b8a4b4fe762` | `f9ffc9b414f9eae148f9dff3ea6fa8a1` | `47452f3071195907d4b76af5ab70ec7e` | `8b3c0854a2df352fc430ac78fe9479fb` | `a81769ce2c0b1d2788c0544f9f969510` |

Sabotage (`paste5k`, merge ON) changed the hash to `fcc3d7489d15ef49dbbf735234234cf7`. Plain flag-OFF `paste5k` returned `47452f3071195907d4b76af5ab70ec7e`.

No additional Step C host edit was needed: the eligible merged branch already emits `addRoutingMerged` once, calls `addSubsetLoads` with the merged plan plus separate chunk input buffers and offsets, and then calls combines per original chunk buffer. The route offset is now passed into those combines. The arena is sized once for the merged row count and its group scratch is shared through the steps. These are the requested route-pass, chunk input/load mapping, and group-scratch behaviors in `runtime/model/QwenTarget.hpp` and `runtime/model/Runtime.cpp`/`RuntimeArenas.*`.

Interleaved `paste5k_ttft` values (all outputs retained the reference hash): OFF-1 **12.094630125 s**, ON-1 **12.041631791 s**, OFF-2 **12.106063709 s**, ON-2 **11.912859084 s**. No footprint delta was measured in this task.

Commit preparation is split as follows:

- Piece 1 (source): `runtime/model/Qwen4ExpTarget.cpp`, `runtime/model/QwenTarget.hpp`, `runtime/model/Runtime.cpp`, `runtime/model/RuntimeArenas.cpp`, `runtime/model/RuntimeArenas.hpp`, `runtime/ops/MoE.hpp`.
- Piece 2 (default-off dump hooks): `runtime/ops/MoE.cpp`, `runtime/ops/MoE.hpp`, `runtime/model/Qwen4ExpTarget.cpp`, captured in `evidence/p2-r9b/combine/dump-hooks.patch`. `git apply --check` passed against a scratch copy of Piece 1. The Piece 2 hooks were present but unset during the plain flag-OFF identity run, which returned `47452f3071195907d4b76af5ab70ec7e`.

Evidence outputs are under `evidence/p2-r9b/combine/` (`on-1`, `on-2`, `on-3`, `sabotage`, `off`, and the four `timing-*` directories).

Final source state after separating Piece 2 from the worktree passed the required gpujob build; `git diff --check` also passed. The dump-hook patch still passes `git apply --check` on the Piece 1 scratch copy.
