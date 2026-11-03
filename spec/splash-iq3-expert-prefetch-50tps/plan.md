# Technical plan

## Current scope and evidence

The user authorized implementation after the S2 research amendment. S1/S2 performed documentation/source review only; implementation now proceeds through the small tasks below, with independent worktrees/build directories and one model-loading coordinator.

Retain the agreed IQ3_S checkpoint, INT8 KV, FP32 recurrent state, hardware, exactness and resource limits. Sampled chat uses temperature 1.0, top-p 0.95, top-k 2. The implementation remains incomplete; neither 50 tok/s feasibility nor impossibility is established.

| Evidence | What it establishes | What it does not establish |
|---|---|---|
| T3d and T7.1 clean default runs | Roughly 2–2.5 tok/s with the documented default LRU/shared/full/all configuration; T7.1 records native expert-source counters | Performance of the different ARC/block-isolated/overlap candidate; a compute-only floor; a physical model-byte floor |
| Handover and `/tmp/tokenspeed.txt` | Reports of 6.68–8.9 tok/s from successive experimental configurations worth recovering | Repeated representative results, complete arm identity, current sampled top-k=2 acceptance, or exactness/resource acceptance |
| T7.1 salted repeats | Nearly unchanged request throughput/source reads with zero KV prefix reuse and fresh prefill before each decode | A resident decode cache, a capacity-thrash diagnosis, or isolated cross-request retention failure |
| T2.4a historical INT8 oracle | Observed matching greedy outputs, keys/scales and reported row-zero logits in its receipt | Full valid V-prefix equality: the V witness indexes token-major storage as dimension-major |
| T2.4b | Integrated synthetic selector/proposal-law tests and subtraction sabotage | Real IQ3_S sampled probabilities, rollback and stopping correctness |

`review-2026-11-01.md` records the reasoning and source references behind this revision. Keep historical receipts; correct their interpretation instead of deleting inconvenient observations.

## Architecture and data flow

The real target router remains authoritative. Predictions schedule I/O; they cannot substitute experts, alter weights or skip verification. The target and DFlash are frozen.

```text
committed prefix + exact KV/recurrent/draft/sampler state
                         |
                    DFlash proposals
                         |
             chosen physical verifier geometry
                         |
              actual per-layer target router
                         |
               deduplicated expert demand
                         |
    bounded residency + prioritized loader + safe GPU leases
                         |
         reference-equivalent expert computation/commit
                         |
                     emitted tokens
```

Cache replacement, physical verifier work, expert computation and speculative yield are coupled. Optimize elapsed time and bytes per emitted token. An increase in accepted proposals is useful only if its additional verification and I/O cost pays for itself. Fewer logical rows do not establish a smaller physical graph.

### Cache and memory decision — 2026-11-03

Do not chase a larger cache by lowering accounting reserves or trimming prompt, KV, or staging allocations: the memory audit found no safe reclaim near the projected 1.6 GB gap. The 1.99 GB prefill arena is already returned to the expert arena during decode and is recreated for the next prefill; it is a phase transfer, not net headroom. Practical state-staging and PLE-cache savings are about 119 MB and 33 MB, respectively, with persistence/prefill tradeoffs. The equal-footprint per-layout replay improved only 5.98% on its 128-output training trace and was 3.53% worse on the independent held-out trace. Details and byte accounting are in [T6r cache layout screen](evidence/t6r-cache-layout-screen-20261103.md). Reject that static allocation profile and generic buffer trimming.

The selected large cache branch is an opt-in two-tier expert cache: keep 60 per-block L1 slots and use only the remainder of the existing per-layout slot budget as shared L2 through `GlobalSlotPool`. `SPLASH_EXPERT_TIERED_CACHE=1` selects the candidate; unset keeps current behavior. L1 eviction demotes the exact resident weight to L2 without copying payload bytes; a route reads and repacks from SSD only on an L1+L2 miss. This is not yet proven feasible or faster. Preserve route identity, the target reduction order, page-aligned allocation, staging and issued-read lifetimes. Reject a model/layout at plan time if 60 L1 slots per block do not fit the current total pool; do not add arena bytes or lower the limit. Validate actual L2 capacity and peak OS footprint before any throughput claim. If this branch does not reduce matched source demand and exposed host wait, continue to P4 causal scheduling; do not increase the memory cap to rescue it.

There are separate storage streams for routed experts, the PLE/n-gram table, and any KV spill/cache. A large table's total file size does not establish its active decode traffic. Account for each stream and its source descriptor/cache policy.

## Comparison identity comes first

Maintain two named arms rather than resetting all progress to the default:

- **D0 default control:** clean `87bd915`, 5,500M expert memory, LRU, shared same-layout pools, full-after-load expert execution, explicit all-row verification, default tile and read-ahead selectors. T7.1 did not record every selected tile detail; do not invent it.
- **C0 reported optimized candidate:** preserve the existing overlay and source identity. The handover proposes ARC, per-block pools, overlap, staged tiles, a bounded prefetch budget and optional OS file caching, often with auto verification. Recover the actual run manifests and isolate missing fields; a proposed recipe is not proof that every historical run used it. The prior sampled speed note used top-k=20 and is not the new top-k=2 result.

For every future arm record: commit and patch hash, binary/metallib hashes, checkpoint/draft/tokenizer, all relevant environment variables and CLI flags, logical verify policy, physical graph rows, selected kernels/tiles, payload versus staging memory, per-pool slot counts and ownership, file-cache policy, prompt/seed/sampler, warmup state, cache salt, prefill/restore token counts, tracing, process footprint and swap. Source snapshots must identify the exact absolute checkout; an audit of another worktree cannot describe this one.

Recover useful overlays in a separate reproducible checkout before attribution. Final delivery requires a clean committed build. Do not discard an optimization merely because its current working copy is dirty, and do not claim a reproducible speedup before identifying it.

## Sequence and decision gates for resumed implementation

### T5.1 — Convert causal predictions into a byte-weighted opportunity screen

Use the existing validated `expert_predictor_join.rb` output for row identities, score bits and exact next-block route labels. Stream the matching complete `ExpertSlotTrace` and build (1) observed source extent sizes per `(block, pool, expert, projection, piece)`, deduplicating repeat reads for the size map; (2) actual `route_miss` keys and timestamps; (3) resident and in-flight keys at each feature timestamp. Rank each active row from its captured score bits with deterministic expert-ID tie breaks, then compare the per-transition union at each shortlist width against the same request/cycle/block misses. Weight intersections by known deduplicated source bytes, report coverage where byte sizes are unknown, and reject future timestamps or incomplete/truncated traces.

The evaluator is an offline upper-bound screen: it assumes a correctly predicted cold expert can be admitted and ready by its observed demand, and therefore does not model contention, staging, evictions caused by new admissions, or physical device service. A positive result must be followed by the existing finite-service/deadline replay and then a matched trace-off runtime A/B. A weak byte-weighted bound rejects this predictor branch before training or runtime edits. Unit tests cover tie ordering, active-row filtering, cache/in-flight exclusion, extent deduplication, byte coverage, causal ordering and malformed/truncated inputs.

T5.2 extends the same replay with same-layer history from the preceding decode cycle. Same-cycle previous-layer routing is not causal here: the observed next-block feature timestamp may precede completion of the producer block's target route. Group the previous cycle's actual routes by layer/request/lane, rank experts by route frequency with expert-ID tie breaks, and cap its candidate list at DFlash's unique candidate count on the same transition. If the history universe is smaller, report the actual count rather than inventing candidates. Require the prior route timestamp to precede the feature and use the same cache-state/source-byte accounting. Report resident-at-feature candidates that are later demand misses as retention opportunities, separately from cold candidates suitable for new reads.

### 1. Repair the witness and recover the functional candidate

T0 download and basic loading are already completed. Do not repeat them as a substitute for progress.

Reopen the affected T2.4a proof: choose V indexing using the actual `valuesTokenMajor` layout, prove the witness isolates a selected token in both layouts, and distinguish live-prefix bytes from unrelated suffix/padding. `clearPages` is valid test isolation but the old 288-to-zero V count is not a repaired layout-aware witness. Retain valid historical key/scale/output observations with their scope.

Recover C0 and establish a short native chat run with the current user settings. T2.4c must exercise the actual selected tile, execution mode and verify policy against the same-format target-only reference, including processed probabilities, rejection/correction/bonus, state commits, stop and rollback. One aligned first row and repeated seeded text do not complete that gate. Small exploratory performance diagnostics may proceed while correctness is open, but cannot count as acceptance.

### 2. Measure a real cycle without changing its state or workload

A salted HTTP request performs prefill, and prefill can touch and evict the same ExpertStore pools used by decode. Therefore neither a 128-token repeat nor an eight-token repeat is a resident-cycle diagnostic by construction.

T7.2 may still check first-cycle shape: `max_tokens=8`, all-row verification, and trace assertions for `token_budget_before=8`, `maximum_retained=8`, `verified=8`. A request can take multiple cycles; inspect the actual trace. `max_tokens=1` bypasses DFlash verification. Treat this as a shape/timing observation only.

For the genuine resident-cycle diagnostic:

1. Capture one representative real cycle's complete pre-state, exact row/proposal inputs, RNG counters/uniform draws, actual routes, emitted IDs, expert source extents/per-pool union, exact PLE row IDs/extents and KV spill/source requirements. Preserve the full speculative graph, not just routes of accepted outputs.
2. Restore the identical target/KV/recurrent/auxiliary/draft/sampler state including RNG counters and uniforms **without running prefill**. Do not let a prompt rebuild silently change residency or state.
3. Check that the measured union fits every original cache pool, staging/lifetime constraint and process budget. Total free slots alone are insufficient; each layer/expert identity is distinct. Eight rows with ten routes allow up to 80 distinct experts per layer; no universal 25–40 bound is assumed.
4. Complete preload/repacking of only that cycle's required weights outside the timed interval and pin their lifetimes. Make its captured PLE/n-gram rows and KV/state inputs ready as well, with no source read or repack still in flight at the timer boundary. Residual auxiliary I/O prevents a no-I/O claim. Hindsight routes are allowed solely for this diagnostic.
5. Replay identical inputs with frozen verification decisions. The live authoritative router must still run: compare actual routes before timing and during replay; any mismatch invalidates the same-cycle diagnosis even if output IDs match. Assert matching output/state observations and zero timed engine-accounted source reads/repacking across all streams; device-wide background traffic need not be zero. Prewarming may change resident/nonresident dispatch partitions even with the same mode: record actual dispatch geometry and preserve numerical equivalence; do not attribute the whole elapsed difference to storage wait. If the union does not fit unchanged geometry, report the diagnostic unavailable there; do not enlarge memory or call a smaller graph equivalent.
6. Repeat over representative cycles/modes. Report complete wall time, GPU command span, measured host-step gaps and other overhead. A traced sample is not sustained chat performance; pair later performance claims with trace-off runs.

A direct resident-cycle measurement is useful even if restoring exact state needs a dedicated future harness. A layer-local microbenchmark can diagnose kernels if the whole cycle cannot fit, but its summed times are not a measured end-to-end rate.

### 3. Choose the next change using both compute and byte budgets

For measured emissions `A` per cycle, 50 tok/s requires complete cycle time `<= A/50` seconds. At measured concurrent storage capacity `B`, all physical model reads plus speculative waste must fit `B/50` bytes/output. Use ratio-of-sums across cycles. Do not derive either budget from an assumed five-GB/s SSD or from file API bytes alone.

Reject or prioritize branches using measured evidence:

| Observed constraint | First candidates to compare |
|---|---|
| Cross-layer replacement or one overloaded pool | Shared versus per-block pools, measured per-layer allocation and scan-resistant admission; account for actual payload/staging at equal total memory |
| Prefill evicts useful decode residency | Protect measured reusable decode experts from speculative/prefill scan pollution where capacity permits; charge any TTFT or demand penalty |
| Large verifier union per emitted token | Genuine smaller physical verification shapes or staged prefix verification, exact commit/rollback, and a policy maximizing emitted outputs per total time/bytes |
| Resident cycle too slow | Profile actual kernel categories and command gaps; compare supported expert tiles, dequantization/reuse and graph scheduling with exactness checks |
| Weights arrive late despite feasible byte budget | Start authoritative demand immediately; overlap independent shared/resident work; fix priority and avoid waiting for unrelated speculative requests |
| Measured compute and byte headroom, but insufficient lead | History guesses, DFlash-conditioned expert-union prediction, optional intermediate-target refinement |

Do not assign all time above `bytes / 273 GB/s` to launch overhead. Real kernels also perform dequantization, arithmetic, repeated reads, attention, state updates and synchronization. Likewise `gpu_span + host_wait` double-counts because host wait is a subset; `gpu_span - host_wait` is residual command span, not shader-busy time. Summed worker service times are not exposed wall stalls. Component sums alone do not prove zero overlap.

Larger expert-memory settings need measured total memory/pressure behavior. A prior 8G failure is evidence under its recorded host state, not a universal capacity theorem; the proposed 9200M footprint and zero-swap claims are unproved.

### 4. Train prediction only if it can improve the chosen runtime

Use causal history first as a baseline; optional DFlash/intermediate features must earn their added cost on held-out prompts. Predict unique `(checkpoint, layer, expert, representation)` fetches across rows that physically execute, including rejected speculative rows. Rejected-prefix routes must not become authoritative corrected-prefix labels.

A load helps only if its real feature-release time plus prediction, queueing, transfer, repack and publication reaches the use deadline. Evaluate on the accelerated candidate timeline, not the long baseline stalls. More layers/tokens of lookahead cannot cure a compulsory byte rate above storage capacity or a working set above bounded staging/residency.

Keep demand priority, duplicate suppression, generation/epoch ownership and GPU leases. Unused predictions must not cause an unconditional `finish` wait ahead of useful demand. Completion order must not change arithmetic aggregation. Report cold-byte coverage, useful-byte precision, timeliness, waste, rereads, eviction damage, memory occupancy and net elapsed benefit; candidate recall alone is insufficient.

### Research-backed shortlist and controlled comparisons

The primary papers, pinned repository commits, local references and rejected Gemini claims are in [research-2026-11-01.md](research-2026-11-01.md). These are selectable hypotheses after resume, not a requirement to implement every idea. No external speedup is a local result.

| Priority / files | Concrete future comparison | Reject or defer when |
|---|---|---|
| **P1: Verification cost** — `Runtime.cpp`, `VerifyBudget.*`, `MoE.*` | Native target-only versus supported static logical budgets on the same graph; then actual smaller physical shapes and supported staged/register tiles, measured separately. Record expert union, real source bytes, kernel/row occupancy, emissions and complete wall. Only after calibration compare pre-draw adaptive selection with the best static arm. SpecFit/Cascade/EVICT motivate this; official DFlash's five-row MLX guidance is a test hypothesis only. | Missing shape support, failed R3, or no net improvement after draft/decision overhead. A masked eight-row graph cannot count as a smaller physical graph. |
| **P2: Cache admission** — `ExpertStore.*`, `GlobalSlotPool.*` | Selected first: use 60 per-block L1 slots and shared L2 only from the existing per-layout slot budget. `SPLASH_EXPERT_TIERED_CACHE=1` opts into the candidate; no env setting preserves current behavior. An exact L1 eviction demotes the existing payload without a byte copy; a later `(block, expert)` route reuses a resident L2 slot. Keep every executed verification row's demand available before acceptance. Compare source reads, L2 reuse, complete cycle wall and total footprint with the same-memory per-block cache. | 60 L1 slots/block cannot fit, L2 identity/leases fail through promotion, effective capacity is too low after page alignment, full-cycle reads/wall do not improve, memory exceeds the current cap, or numerical/state parity changes. Do not copy large-cache/two-drive results from other machines. |
| **P3: Demand priority** — `ExpertStore.*`, `SsdReaders.*` | Promote the real router union and duplicate in-flight reads; preempt unissued wrong-guess chunks. Specifically examine blanket matching-batch `finish` waits. Preserve issued-read and GPU buffer ownership plus reduction order. ProMoE motivates priority/chunk control; existing overlap remains the control. | Wrong guesses still block required work, speculative cancellation reuses a live destination, or scheduling cost/complete wall worsens. There is no assumed immediate cancellation of a running read. |
| **P4: Byte/window prefetch** — store/predictor/stats | Admit by mixed-format byte sizes, measured accelerated deadlines/service and available reservations. Compare OFF, predictor-only/no transfer, bounded transfer, and same-budget history. SP-MoE motivates earlier draft features only where their actual target compatibility/timing is established; SpecPrefetch supplies the window/overhead-control precedent. | Features arrive late, queue/slot pressure rises, a causal feature is fabricated, or prediction/control/waste outweighs useful hidden delay. A count/recall improvement alone does not pass. |
| **P5: Metal attribution/storage** — `MetalBackend.*`, store allocation | First record CPU encoding/driver scheduling and GPU timestamps at existing boundaries. If warranted, compare GPU-only private expert arenas with existing shared arenas while retaining shared staging. Apple documents the mechanisms; source already has private-buffer support. | The proposed time category is small, CPU access to private data is required without a compatible diagnostic path, or correctness/memory/paired wall fails. No claim of separate UMA capacity or automatic gain. |
| **P6: Metal I/O** — loader/backend boundary | Only when read/host cost is material: pair existing asynchronous `pread` with MTL I/O into identical staging extents and the same repack. Keep file identity, read failure/fallback, events and cancellation lifetime correct. | No lower demand critical-path cost, added buffers/events/pressure, or a false zero-copy assumption. Apple API support alone is not a performance result. |

Width policy is a correctness decision. Initial adaptation uses committed history/residency or validated pre-draw features before candidate sampling. A later policy based on realized samples must prove its actual conditional proposal/stopping law; generic per-token renormalization is not a derivation. The source review's two-symbol counterexample in the research note demonstrates why unexamined candidate filtering can bias sampled chat.

For large predictor investment, first use a perfect-information, finite-capacity service/deadline model on real route traces as a diagnostic upper bound. T5b.3 joins each route source-demand event to native read extents and slot publication; the observed demand timestamp is its deadline. Keep real candidate release times separate from a hindsight schedule that assumes full future route labels at a declared earlier boundary (such as previous-cycle end). Model finite read service and staging, and separate native-source bytes from physical-device reads. A weak replacement-only bound does not answer whether earlier scheduled reads can hide enough of the remaining misses. If the model is heuristic, failure rejects that heuristic only. Simultaneous whole-cycle residency is not required by every streaming schedule. Publish an operating-point table with measured yield, cycle wall, all-stream bytes, concurrent capacity, actual allocations, readiness and causal predictor overhead; leave unknowns unknown.

### 5. Integrate and prove acceptance

The final policy must pass R3 on its actual paths and R8/R9 on the native chat and WebUI flow with the current sampler parameters. Report every representative run, spread, TTFT, tail gaps, row-use and group readiness, process footprint and host swap. Preserve the 50 tok/s and 99.8% row-use-readiness targets; no weaker target is introduced by this review.

### Native chat throughput clock correction

The chat capture client's first/last nonempty SSE text events are not a token clock: one event may contain zero, one, or multiple model token IDs. Keep those timestamps for transport/stream diagnostics only. Throughput evidence must use the native server's monotonic request deltas (`metrics.decode_output_tokens` / `metrics.decode_wall_ms`) or a reconciled native token-ID/cycle trace. Sample `/status` immediately before and after one isolated request, require zero active requests at both boundaries and exactly one completed-request delta, and require the native emitted-token delta to equal the response usage completion-token count. Report TTFT separately. Do not derive tok/s from SSE event counts or infer token count per text event. This captures the production server clock and prevents cross-request attribution; it does not remove the need for long, repeated R8 acceptance workloads.

## Touchpoints and dependency mapping

| Files/modules | Planned role | Requirements/tasks |
|---|---|---|
| Existing model installation outside repository | Reuse frozen IQ3_S and n-gram shards; no new download | R1 / completed T0 |
| Spec evidence/manifests | Reconcile D0/C0 and metric definitions before attributing results | R1, R2, R7 / T3e, T7.3g, T7.3h |
| `dev/tests/engine/model_runtime_oracle_test.mm`, `ops/PagedKv.hpp`, KV ABI | Future layout-aware witness repair, same-state correctness and rollback checks | R3 / T2.4a.5, T2.4c |
| `Runtime.cpp`, instrumentation and state capture | Physical/logical width, exact cycle capture/restore, separate timing | R2, R3, R7 / T3f, T7.2, T7.3i |
| `ExpertStore.*`, `ExpertStoreStats.*`, `SlotRecycler.*`, `WeightSource.*` | Actual pools, per-phase pollution, source extents, demand/prefetch scheduling and safe leases | R2, R5, R6, R7 / T6, T7 |
| `SparseRowStore.*`, PLE/n-gram embedding path | Separate requested/hit/read rows, stage time and source-byte scope | R7 / T3f |
| `MoE.*`, Metal kernels/CommandGraph | Profile-supported tile/physical-shape/execution changes with exact arithmetic | R3, R5, R6 / T6, T7 |
| `ExpertPredictor.*`, `GgufTarget.cpp`, predictor trainer/checkpoint and capture-manifest/shard tools | Preserve sealed quant identity for IQ3_S from GGUF file type through runtime shadow checkpoint and offline training artifacts; no routing/read side effects until the T5 gate passes | R4, R5 / T4.2, T5 |
| Native target-only control, `VerifyBudget.*`, actual MoE geometry/tile dispatch | Static cost curves, then pre-draw adaptive width including no-draft fallback | R3, R5 / T7.3, T7.4 |
| Metal boundary telemetry and optional storage/loader paths | Attribute CPU scheduling/GPU waits; select at most one supported P5/P6 trial | R6, R7 / T3g, T6r |
| Finite-capacity trace/service replay | Conditional oracle headroom, no claim from heuristic failure or future information. First bound fixed-capacity replacement with full-trace Belady and a clearly labeled free-warmup oracle; only then model service deadlines and staged residency. | R5, R7 / T5b.1–T5b.3 |
| Native server/chat/WebUI and immutable evidence | Same winning identity on the real user path | R8, R9 / T8 |

Before implementing each code branch, split it into a small task with disjoint ownership, required checks and a commit boundary. T2.4a.5a and T3e.1 start in parallel; the coordinator alone performs model-backed validation after review.

T7.3h is a focused live screen of the existing `SPLASH_EXPERT_READ_AHEAD=off` policy against `bounded:1` at the 9,200 MiB ARC/isolated geometry. Use the same short prompt, seed, output limit, prefix prime, binary, and all other environment/CLI settings; capture native `/status` request deltas, exact streamed output, Ready pressure, OS swap/footprint, and startup identity. Bracket the OFF arm with bounded-one controls and report each rate, median and spread. Keep tracing and physical-device sampling off in throughput arms; if IDs need native reconciliation, collect a separate trace-only run and label its overhead. OFF rejects only this read-ahead setting if it loses or fails to change performance; it does not establish whether other causal prefetch policies can work.

T7.3i uses the existing diagnostic `target-only-greedy` decode mode as an exactness and work baseline for IQ3_S, with the identical 9,200 MiB model/cache geometry and frozen greedy prompt. Capture native token and complete-cycle traces for one 128-token request and compare every emitted ID with the trace-on DFlash control from T7.3g. Report the first mismatch if any, cycles/output yield, ratio-of-sums wall and status decode counters. Trace overhead makes this diagnostic only; do not compare its traced rate directly with trace-off acceptance rates. If target-only is slower, the observed DFlash gain is limited by the current verify/cache policy; if faster or divergent, stop performance interpretation and resolve the corresponding path first. This one run does not close broad greedy parity across positions, sampled exactness, or R8.

T7.3s screens the existing `SPLASH_VERIFY_ROWS=auto|fixed1|fixed2|fixed3` controls on the trace-off native IQ3_S chat path. Use the pinned binary/model, 9,200 MiB expert cache, INT8 KV/FP32 state, DFlash/refit-8, isolated ARC, overlap/staged, bounded:1, same 83-token prompt, greedy seed 42, and 128-token cap. Serial process order is A(auto), B(fixed1), A(auto), B(fixed2), A(auto), B(fixed3), A(auto); the native engine lock must be released between servers. Capture `/status` token/wall deltas, startup row-policy logs, exact completion IDs/text hashes, memory-pressure warnings, per-process footprint and system swap. Stop the screen if any process fails its guard, swap grows materially, output accounting fails, or IDs diverge; no trace/profiler/device sampler. This is a diagnostic static-width screen, not R3/R8 acceptance; a winner requires follow-up balanced repeats and exactness review.

T7.3af.2 compares the current routed-expert predictor admission (`SPLASH_EXPERT_PREFETCH_DISABLE` unset) with candidate admission disabled (`=1`) at fixed 9,200M isolated ARC capacity. Alternate fresh trace-off processes A/B/A/B; both arms use the same 83-token greedy seed-42 prompt, a one-token prefix prime, and a native-status 128-token measurement request. Keep read-ahead bounded:1 and all other profile settings fixed. Use the per-request native `/status` delta as throughput, and Ready/after decode counters for demand, useful, and unused prefetch bytes. Capture output text hashes, process footprint, swap and guard status; do not sample device counters. This tests the current admission policy, not whether the offline DFlash feature can predict better. Reject an apparent speed gain if output accounting or resource gates fail.

T7.3t/uncompleted T7.3u screen `SPLASH_AHEAD_READERS` (bounded background-read workers), not the global 32-thread `SsdReaders` pool. Hold the pinned source/binary, model, 9,200 MiB geometry, bounded:1, prefetch limit 1, prompt, seed and output limit fixed. Compare 8 versus 16, then 8 versus 4, with one process at a time and A/B/A/B order. Use the native `/status` token/wall delta, disable synchronous whole-device sampling, retain separate cold and 64-token-prefix-warm receipts, and compare output hashes. Capture adjacent expert host-step/source-byte status deltas plus pressure, footprint and swap when available. A reader count is not accepted as a speedup unless replicated warm rates exceed spread without readiness/output/resource regressions; these screens are diagnostic and do not satisfy R8.

T7.3v completed the existing `SPLASH_WEIGHT_NOCACHE` comparison in `WeightSource.cpp`: `0` allows OS page-cache use and `F_RDAHEAD`; `1` enables `F_NOCACHE`. Four clean warm 128-token runs gave medians 10.434 versus 11.168 tok/s (+7.0% for 1), with matching output text. A matched 584-token natural-EOS follow-up measured 10.706 versus 11.511 tok/s (+7.5%), again matching output. One-request ExpertStore status deltas co-moved with the gain: summed host work fell about 7.7%, while source-byte totals stayed close. All runs retained `memory_pressure=warning`; physical-device reads, per-process footprint and swap deltas were not attributed. Use 1 in the tested launch profile and continue to treat this as a diagnostic, not R8 acceptance.

T7.3w tests whether mode 1 changes cache headroom: hold `SPLASH_WEIGHT_NOCACHE=1`, 8 ahead readers and all settings fixed; compare 9,200 and 9,500 MiB expert caches in one-process-at-a-time A/B/A/B order, two 128-token requests per process. A first 9,500 MiB launch with explicit 8,192 context failed because startup capacity was 8,185; therefore use `--max-context auto` for both arms and record each resulting capacity. Reject if the treatment cannot serve the fixed prompt/generation workload. Disable synchronous storage sampling and use native `/status` deltas; cold and 64-token-prefix warm runs stay separate. Record output hashes, memory pressure, live `footprint` physical-footprint snapshots and `vm.swapusage` deltas. A larger cache must beat the 9,200 spread and stay under the live 18 GiB guard with zero swap growth. Reject it otherwise; do not infer a general cache-capacity threshold from this one step.

T7.3w result: reject 9,500 MiB and retain 9,200 MiB. On the fixed binary and workload, 9,200M selected 32,761 context tokens with SSD KV available; 9,500M selected only 8,185 and disabled SSD KV/state staging. The 9,200M cold median was 11.674 tok/s (n=2); 9,500M cold median was 11.789 (n=5), a 1.0% difference inside the observed spread. No 9,500M warm reuse was possible. Its maximum recorded footprint was 17,447,833,848 B under the 18 GiB guard, but memory pressure stayed warning. The registered warm-gain condition is unmet; see `evidence/t7.3w-cache-headroom-nocache-20261102/report.md`.

### T7.4 — sampled-law gate for adaptive verify width

T7.4a is a source audit before runtime changes. In the pinned Splash tree, `runtime/metal/kernels/decode/sampling.metal`'s `draft_select_dflash` walks proposal positions, conditions each position's candidate scores on the previously selected candidate, and writes `confidence[position]` as it walks; for sampled lanes it also selects a token using a proposal uniform. `draft_verify_rows` consumes the entire confidence vector, computes survivals and picks the total row count by maximizing expected tokens / cost. A finite one-lane q-chain using the initial DFlash prior and seeded row costs produced a source-faithful counterexample with p=q: the selected width changed the second-token probability from 0.315810 to 0.499594. This establishes that current auto selection has no general exactness guarantee for sampled requests under its initial model; it is not a live user-run measurement or a claim against every separately derived stopping policy. T7.4b must make the enumeration durable and fail-first tested before changing runtime behavior.

T7.4b is an offline finite enumerator, not a product decoder. It ports the pinned one-lane row-selection formula over a finite 16-candidate draft chain and uses exact `p=q` target/draft distributions. Fixed widths and the committed-prefix decision reproduce the target second-token marginal 0.3158095487. The current initial auto selector chooses row counts 2/5/6 with masses 0.7313847650/0.0505673658/0.2180478692 and shifts that marginal to 0.4995935276. A separate width conditioned on the next proposal shifts it to 0.5318834264; the p=q A/B filter reproduces 0.75. Seven focused tests pass (7 runs, 15 assertions), and fail-first sabotage was confirmed for each named invariant. These results establish a mathematical sampled-law failure for the current selector input construction, not a live model distribution or native Metal execution result. See `evidence/t7.4b-width-law-enumerator-20261102/report.md`.

T7.4c is now a required correctness guard, not an optimization: sampled auto batches use a row width fixed from pre-draw remaining-output/physical limits, while all-greedy auto batches retain the existing confidence selector. In a mixed batch the deterministic maximum is used for all lanes to avoid cross-lane proposal-conditioned selection. Explicit fixed1/2/3/all modes remain unchanged. T7.4d separately compares this safe width with fixed2/fixed3 on native sampled and greedy workloads. Any further adaptive optimization must choose from pre-draw causal state or provide a complete joint stopping-law proof and beat the best static arm outside the interleaved spread. If not, close T7.4 and return to demand-readiness work.

Implementation sequence: T7.4c.1 adds a pure `VerifyBudget` row-policy decision and CPU tests; T7.4c.2 makes `Runtime::encodeDraftBatchGraph` use it, with `any sampled lane => everyRow` and the existing per-lane output-budget maximum; T7.4c.3 tests the production row trace on a sampled request and confirms a greedy auto control remains adaptive. The native graph still has its existing physical width; this change controls only the rows whose tokens can be retained. It is a sampled correctness repair and is not a throughput claim. The only model-loading work is the single serialized T7.4c.3 server process.

T7.3a exposes the existing fixed logical caps through a development native environment/CLI control, leaving the HTTP wrapper and eight-row physical graph unchanged. Native telemetry must report the actual configured cap, adaptive-budget availability and physical width without inferring the cap from budget presence. This permits matched static measurements before any adaptive-policy change; it introduces no sampler or arithmetic change.

The live isolated/all-row candidate failed at 64 leased slots in a block. T6r.2 first establishes one serving lane under block isolation, consistent with the single-user scope, while retaining the four-lane host/Metal ABI. A small shared startup policy parses the existing isolation environment setting consistently; the scheduler, lane admission, warmup and Ready concurrency use its runtime cap. The store then uses the same single-lane bound to require at least `min(experts, max(64, 8 * expertsPerToken))` slots per isolated block in both its byte minimum and allocator, and rejects unsupported direct decode widths before taking leases. Default non-isolated behavior remains unchanged. Minimum bytes include actual aligned layouts and fixed scratch. Model tests run only after focused fail-first checks; insufficient budget must fail at startup, never silently drop rows. This addresses correctness/capacity and does not promise a throughput gain.
