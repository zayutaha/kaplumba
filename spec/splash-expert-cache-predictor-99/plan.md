# Technical plan

## Architecture and data flow

1. Run Splash against the exact current IQ2_XS model identity with the existing 8 GiB expert arena, 16 GiB process cap, BF16 KV, FP32 state, `verify-rows=all`, and the agreed sampling parameters.
2. Capture bounded selector router-score rows, actual target route labels, decode-cycle context, and native expert-cache counters. The deferred raw trace path serializes after generation so tracing does not write JSON on the decode hot path.
3. Join selector rows to the next target block's selected experts (p+1). Enforce identity, row alignment, all 48 blocks, and clean trace footers before training.
4. Split by source group, not by individual rows. Train per-block rank-4 and rank-8 low-rank SiLU residual heads. Use the trainer's ranking-weight grid (0 and 0.1) and early stopping; normalization is fitted from training rows only.
5. Evaluate route candidate coverage and cache upper bounds offline, keeping all diagnostic numbers separate from actual residency. Run exact per-pool Belady at the current 5,629-slot geometry. If it cannot reach 99%, find the minimum slots/bytes per pool for 99% and test that allocation against the 16 GiB `phys_footprint` cap.
6. If the Belady bound reaches 99%, test small route-history alternatives (previous same-layer route set and smoothed per-layer transition counts) on held-out traces. Keep splits by source group and report every 128-token window.
7. Only if an offline candidate has a credible path to 99%, load it through Splash's existing predictor path. First run in shadow mode; then test candidate admission/prefetch with bounded slot/byte budgets. The target's router and expert computation stay unchanged.
8. Replay the same fixed-seed held-out workload with the predictor off and on. Compare token IDs, native per-request hit counters, tok/s, and measured `phys_footprint`.

## Feasibility result on the current hardware

- The predictor-off 8 GiB arena has LRU 74.71% weighted hits on the held-out eight-window soak. The exact demand-only perfect-future Belady upper bound is 89.665% weighted and 84.324% in the weakest window, so route-history prediction cannot make the current slot geometry reach 99%.
- A proportional capacity bisection across five held-out long-context traces found first all-window 99% points at 21.02–28.77 GB of expert arena, before model, KV, and staging memory. A separate 512-slot-grid upper-envelope search considered every pool split under the 8.076 GB arena budget, rounded allocations upward by at most 512 slots per pool, and added 512 KiB for alignment uncertainty. That envelope spent 10.121 GB and still reached only 89.277% in the weakest soak window.
- `/usr/bin/footprint` sampled the native process at a 7,597-token prompt. At the current 8 GiB arena it peaked at 15,679,098,960 bytes (14.60 GiB), leaving 1,500,770,224 bytes under the 16 GiB process cap. This is less than the optimistic 2.045 GB arena expansion used above. The 99% hit-rate objective is infeasible under the present 24 GB hardware, 16 GiB process cap, and current IQ2_XS route schedule. Predictor integration is gated on a user-approved higher-memory environment.

## Touchpoints

The current reference implementation is in the Splash scratch checkout `/private/tmp/splash-t10a-slot-trace` (branch `perf/t10a-slot-trace`); its binary is `/private/tmp/splash-t10c-buffer-build/splash`.

- `runtime/model/ExpertStore.cpp`: existing p+1 prediction, candidate selection, bounded prefetch admission, and actual route hit accounting. `SPLASH_EXPERT_PREDICTOR_SHADOW_DIR` loads a predictor; `SPLASH_EXPERT_PREDICTOR_ADMISSION` enables admission. Admission defaults to 8 candidates and 256 MiB, with a configured maximum of 4 GiB.
- `runtime/model/ExpertPredictor.cpp` and `ExpertPredictor.hpp`: identity-bound low-rank score correction and top-candidate selection.
- `runtime/model/ExpertCandidateSelector.cpp` and `.hpp`: residency-, in-flight-, slot-, and byte-budget-aware candidate admission.
- `runtime/model/ExpertStoreStats.hpp` and `runtime/engine/Status.cpp`: native counters. The authoritative per-window hit measure is the request-local delta `compute_ready_hits / routed` (resident hits are counted only after populated resident slots are verified); `source_ready_hits` does not count as a hit.
- `dev/tools/ExpertPredictorTrainer.hpp` and `dev/tools/expert_predictor_train.cpp`: bounded CPU trainer and checkpoint output. Supported ranks are 4 and 8; supported pilot ranking weights are 0 and 0.1.
- `dev/tools/expert_predictor_t10c2.rb`, `expert_predictor_capture_manifest.rb`, `expert_predictor_join.rb`, `expert_predictor_shard.rb`, and `expert_predictor_replay.rb`: workload capture, identity manifest, route/feature joins, bounded training shards, and offline replay.
- External pilot artifacts: `~/.kaplumba/experiments/splash-expert-predictor/pilot-20261031/t10c2-aeb411/`. These stay outside the repository and are not model source files.

## Sequencing and dependencies

1. Finish fresh identity-bound training and validation captures, including separate long-context training sessions and held-out near-window/soak sessions.
2. Audit archives and per-window LRU baseline. Do not train from a trace until all checks pass.
3. Train the supported rank/ranking-weight grid offline. Select on the held-out split only by per-window candidate and replay metrics; do not tune on the soak.
4. Offline evaluation and upper-bound analysis (T3/T4) proved that offline candidate coverage (top-128: 41.51%) and perfect-future Belady replacement (89.665% weighted, 84.324% worst window) cannot reach 99% under the 8 GiB arena. Proportional sweeps proved 99% requires 21.02–28.77 GB arena, exceeding total machine memory (24 GiB). Live prefetch admission (T5) and live 99% proof (T6) were therefore closed as infeasible without hardware expansion.
5. Q2_0 follow-on (T7) was closed as out of scope on this hardware due to identical or higher expert memory requirements.

## Risks and fallbacks

- **A high candidate recall may not translate to timely residency.** Measure actual `compute_ready_hits`; distinguish wrong predictions, late reads, admission denials, and eviction conflicts.
- **Long-context distribution shift.** Add distinct near-window training groups and test separate held-out coding/chat/explanation sessions plus the 1,024-token soak.
- **Cache-budget pressure.** Perfect-future replacement is only 89.665% weighted / 84.324% weakest-window at the current 8 GiB arena. A conservative upper envelope that grants 2.045 GB more cache still reaches only 89.277% weakest-window. Improving route prediction or prefetch lead time cannot overcome this capacity ceiling; the 99% gate needs a user-approved higher-memory environment. Never skip a routed expert.
- **Trace perturbation.** Keep bounded raw capture and defer serialization/writes until the request ends; verify captured outputs/state hashes against trace-off runs.
- **Target output divergence.** Disable admission immediately and treat any token-ID mismatch as a failed acceptance gate; predictions may only prefetch.
- **Training split leakage.** Split by source group and preserve independent prompt hashes; reject artifacts whose identity or split manifest differs.
- **Insufficient sample size.** Do not claim generalization from one prompt or a whole-run average. Extend held-out prompts within the agreed pilot/overnight plan.

## Requirement-to-task mapping

| Requirement | Tasks |
|---|---|
| 1, 3: identity, labels, alignment, trace integrity | T1 |
| 2: balanced, group-disjoint, near-window and multi-turn data | T1 |
| 4: request-local LRU baseline | T2 |
| 5: train rank 4/8 with separate validation | T3 |
| 6: live candidate admission and per-window observability | T5 |
| 7, 9: 99% per window, speed, and memory gates | T5, T6 |
| 8: exact output and route parity | T6 |
| 10: bounded pilot and extension decision | T3, T6 |
| 11: Belady upper bound, capacity threshold, and temporal baselines | T4 |
| Q2_0 follow-on if confirmed | T7 |
