# Technical plan: sustained exact 50 token/s

## Architecture and data flow

The existing Splash native engine receives a single chat request, prefills the target, then repeatedly obtains a DFlash2 proposal block, executes target verification, retains the accepted prefix plus the target correction/bonus, advances target state and streams emitted tokens. The target's MoE router selects experts from target hidden states as each layer executes. A predictor may only issue speculative I/O; an unavailable or wrongly predicted expert takes the normal exact demand path. There is no assumption that the full set of future target routes is available before preceding target layers run.

```text
chat -> template/prefill -> [draft block -> target verify + exact MoE routing
                             -> accept/correct -> state commit -> emit] ...
                                   ^           ^
                        causal ahead reads   native demand fallback
```

Record a monotonic timestamp and actual model token ID at the engine's emission boundary. For streaming measurements use the first emitted token batch as the decode start, then count model token IDs in subsequent batches until final emission; use `(N - first_batch_size)/(t_last-t_first)` for that interval and separately report total N and TTFT. If the first batch has one token this reduces to `(N-1)/(t_last-t_first)`. If cycle/buffered emission prevents a valid per-token interval, measure the native generation interval and its exact token count instead, explicitly defining and proving its endpoints. Never derive token IDs or counts from the number of HTTP chunks. For the target-alone parity control use the same template, input IDs, settings, stop rules, and initial state, and compare actual IDs through the same termination boundary. Record startup, warmup and cache state.

For each cycle collect emitted and accepted counts, the verified row budget, draft and target intervals, I/O queue/read/repack/demand wait, target GPU and host scheduling/idle intervals, and the context length. Do not sum overlapping phases as if they were serial. Derive throughput as `sum(emitted) / complete-cycle wall time`; calculate the required cycle budget as `20 ms * mean emitted tokens per cycle`, using measured position-wise survival rather than the aggregate acceptance fraction. DFlash proposals are generated as a block, not by assuming seven serial draft calls. Compute acceptance medians independently for greedy and sampled workloads; use the median of each workload's repeated-run median, and publish all individual rates.

## Touchpoints and sequencing

1. **Evidence and isolation — T0.** The original Splash checkout is `/private/tmp/splash-t10a-slot-trace`, HEAD `f281612e09e00b587dc8f4693b20e4867c26c956`, with a substantial dirty patch and untracked files. `/private/tmp/splash-50tps-work` is an isolated copy of that tracked patch and untracked files; verify its identity again before use. Record exact status, binary/checkpoint hashes and source patch in evidence without exposing secrets. Its build artifacts must remain independent. Do not claim the old binary corresponds to a source patch unless a reproducible rebuild proves it.
2. **Measurement and correctness — T1–T3c.** Inspect `runtime/model/Runtime.cpp`, `runtime/engine/Status.cpp`, sampling/streaming and existing Ruby harnesses. Add the smallest opt-in native token-ID/cycle trace and Ruby analysis necessary for exact accounting; include actual exit and EOS conditions. T2a independently analyzes existing token and cycle trace data; T2b fills demonstrated native attribution gaps. T3a validates the guarded live startup and traces on one short request. Split T3b into four gates: **T3b0** archives the exploratory one-row probe without treating it as target-alone; **T3b1** proves target-alone greedy parity against DFlash on the actual native path (or adds an explicitly tested target-only reference path if none exists); **T3b2** exercises non-one-hot sampled proposal probabilities, rejection and residual correction through the production Metal kernels, with boundary cases and fail-first kernel sabotage; **T3b3** validates the native sampled distribution against the fixed target sampler using a preregistered statistical test and exercised-path sabotage. T3c collects the paired performance matrix only after a valid reference/control and correctness gates exist. Test the real native entry path and sabotage the actual code or measurement it invokes, not an independent simulator. Establish paired target-alone versus DFlash baselines for greedy and sampled workloads and repeat with low-overhead telemetry. Fixed seeds alone do not prove equal distributions. Existing HTTP output chunks cannot establish per-token timing.
   Before any model load, T2c must establish a live per-process guard. Splash's `--max-memory` governs Metal allocations, not total physical footprint. Reuse the validated approach in `crates/memory-guard` (`proc_pid_rusage` with the macOS SDK's versioned `rusage_info_v4` and `ri_phys_footprint`), with a synchronous sample before loading and monitoring of the native model process throughout its lifetime. Do not invent struct layouts or field offsets. Measurement failures and confirmed over-limit events must stop the run safely; preserve the separate OS peak measurement. Exercise the guard with a tiny test limit and prove fail-first behavior before loading model weights.
3. **Logical rows and cost model — T4.** Audit the existing dirty `runtime/engine/NativeArguments.cpp`, `runtime/model/Runtime.cpp`, `runtime/ops/DraftSelector.*`, and `runtime/ops/MoE.cpp` changes; distinguish already present uncommitted work from verified behavior. Compare `auto`, `all`, and valid controlled 1–8 row settings. Report physical tile geometry, row survival, active expert unions, demand bytes, full-cycle wall time, and actual emitted-token speed. Any winner must retain greedy parity; compare deterministic settings against target-alone.
4. **Causal read-ahead — T5–T7.** Audit `runtime/model/ExpertStore.cpp/.hpp`, `SsdReaders.*`, `runtime/ops/MoE.cpp`, and the existing dirty bank changes before adoption. The candidate pipeline must key work by request/cycle/target/epoch rather than array position, never overwrite a bank while readers or GPU consumers hold it, and deduplicate or promote the same in-flight target when the horizon changes. Reusing one bank per horizon without promotion can retire and reread the same target. Bound demand and ahead places, reserve slots transactionally only at the matching target boundary, track leases and completion, and preserve exact native fallback for failed/late reads. Record useful bytes only after actual routing. Exercise failure, cancellation, reset, prefill, release, and race edges before live A/B.
5. **Target compute — T8–T10.** Profile actual Splash target kernels and per-layer host/GPU intervals, including physical verify rows, attention/GDN, dense projection, MoE grouping and expert kernels. Measure active expert-union cardinality and weight bytes; compare against measured device bandwidth under comparable traffic. Prototype only the dominant bottleneck: row-aware physical kernels, shared-prefix attention reuse, expert-grouped verification, kernel fusion, or reduced host synchronization. Examine each mechanism's causality and bit-level output impact before adoption. For any Metal kernel read relevant available references first, cite paths/lines, and run interleaved A/B with positive and negative outcomes recorded.
6. **Assembly and acceptance — T11–T12.** Compose only individually validated wins, repeat greedy target-alone parity, sampled-distribution validation and the full live benchmark matrix, check cache hits and resource limits for every run, and integrate into `bin/chat` and the WebUI using the verified binary. Commit task-sized changes and maintain evidence and handover continuously. If the design does not meet a gate, retain a clear negative result and continue with the next measurement-driven alternative; do not present an estimated 50 token/s as achieved.

## Experimental gates and alternatives

- **Baseline gate:** emitted token IDs, monotonic timing, complete-cycle count, actual binary/model identity, OS footprint, swap, and path-sensitive sabotage are required before ranking optimizations. At least three interleaved repetitions per compared arm, with individual results, median and spread; repeat further only when variance prevents an interpretation.
- **Cycle feasibility:** compare measured `T_cycle / emitted` with 20 ms. For any proposed change, compute the required improvement from measured values, include all overlapping and sequential costs, and bound an idealized improvement by removing only the measured cost being targeted. A failure of one approach is not proof all exact approaches are impossible.
- **I/O gate:** measure demand wait on the critical path, useful versus unused prefetched bytes, queue latency, SSD bandwidth under concurrent GPU load, and interference. Keep deeper read-ahead only if it reduces repeated full-cycle wall time or user-visible speed without a correctness/memory regression; 99.8% readiness is an additional acceptance requirement.
- **Verification gate:** for each logical row budget compare actual emitted tokens/cycle against whole-cycle time; physical dense operations may remain eight rows. A controlled row mode is useful only if it corresponds to the runtime path actually invoked and remains exact.
- **Compute gate:** use the target's observed active weights, route union and bandwidth, not total checkpoint size, to construct a lower-bound model. Do not infer compute or memory saturation from wall time alone. Keep a kernel change only after direct path-specific correctness, fail-first validation and repeated uninstrumented A/B.
- **Speculative frontier:** test a faster or higher-acceptance exact-compatible proposal mechanism only after identifying a reproducible target/draft cycle bottleneck. The target and target distribution remain fixed; any proposal modifications must satisfy the exact verifier and measure wasted work on rejected prefixes.
- **Memory gate:** measure OS `phys_footprint` for each candidate, long prefill and long decode. Account for resident pages, staging, draft and target buffers once each; do not add overlapping mapped weights and arenas as if all were independent allocations. Keep the 18 GiB live guard and zero-swap condition.

## Risks and fallback behavior

- Existing dirty code may be incomplete, unsafe, or include unrelated work. Preserve it, identify each change, and use a separate reproducible baseline; never reset the original tree.
- The Splash launcher uses per-install/per-port locks, which do not establish a machine-wide lock across all possible model runtimes. Verify process ownership directly before a model run and do not start another model process while one exists.
- `predictorLate` can include unfinished or unused speculative reads; it is not the same as exposed demand wait or a duplicate SSD read. Compare actual route demand and timing.
- A 100% oracle cache result is not proof of a live causal predictor or higher speed. 99.8% readiness remains a separate acceptance target.
- GPU completion and reader lifetime must both precede staging reuse; speculative read failures fall back to target demand. Request changes, partial command graphs and cancellation must drain or invalidate stale ownership without double-free or overwrite.
- The 50 token/s target may be infeasible with the fixed checkpoint and resources. Continue the experiments; report quantitative evidence honestly and do not weaken the acceptance criteria silently.

## Requirement-to-task mapping

| Requirement | Tasks |
|---|---|
| R1 | T0, T2c, T3a–T3c, T11 |
| R2 | T1, T2a, T2b, T3a–T3c, T11 |
| R3 | T1, T3b1–T3b3, T3c, T4–T12 |
| R4 | T2a, T2b, T3a–T3c, T5, T8–T10 |
| R5 | T3–T4, T8–T10 |
| R6 | T5–T7 |
| R7 | T5–T7, T11 |
| R8 | T4–T10 |
| R9 | T11–T12 |

The guard and physical-footprint constraints also map to T2c and T11.
