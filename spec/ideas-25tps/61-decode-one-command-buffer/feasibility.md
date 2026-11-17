# Spec 61 T1 feasibility

## Scope

T1 only; no engine edits and no model/server runs. The benchmark was compiled through `gpujob.py` into `build-61`. The decode graph encodes layer dispatches up front (`runtime/model/QwenTarget.cpp:550-574`); `CommandGraph::host` and `hostDeferred` mark CPU work between dispatch ranges (`runtime/metal/CommandGraph.hpp:75-96`). `Qwen4ExpTarget::addVerify` similarly walks all layers (`runtime/model/Qwen4ExpTarget.cpp:461-480`). This map includes standard streamed MoE loads and hot KV resolves, plus architecture/diagnostic conditional steps that can split a decode graph. Prefill-only events are excluded: `ExpertStore::Impl::longChunk` is explicitly `phase == Prefill` (`runtime/model/ExpertStore.cpp:995-1000`), and spilled-KV stream staging is prefill-only (`runtime/model/SpilledKvReads.cpp:43-61`).

## Host-deferred step table (path:line)

| Decode step and code | Host-decided values consumed after the step | GPU buffer route vs encode-time values | Verdict |
|---|---|---|---|
| Each streamed MoE load round: `ExpertStore::addLoad` emits `hostDeferred` for overlap or `host` otherwise, then `addExpertLoad` (`runtime/model/ExpertStore.cpp:4060-4095`). The callback runs `Impl::load` (`:4087-4091`); it consumes completed tile descriptors and routes experts (`:1450-1508`), then stages source addresses and slot IDs into `jobs`/`sources` (`:1913-1925`) and writes the 3D indirect grid (`:2179-2182`). | Unique routed expert IDs, selected cache/staging slots, three projection source offsets per job, staged job count, indirect grid counts. File reads and cache/lease decisions remain CPU work. | GPU can read `jobs`, `sources`, staging bytes, and grid through prebound buffer arguments; `MoE::addExpertLoad` already passes an `IndirectGrid` (`runtime/ops/MoE.cpp:684-689`). Pipeline, projection params, buffers, threads-per-group, and direct group geometry are prepared/encoded (`runtime/metal/MetalBackend.mm:1104-1109,1755-1787`). In-buffer host-write visibility is unresolved; see analysis below. | **NEEDS CHANGE** — define/prove CPU-write visibility after an in-buffer event wait before reusing this existing indirect dispatch. |
| Decode-cycle expert token-table prefetch, when enabled: `addCycleStart` defers `tokenCycleStart` (`runtime/model/ExpertStore.cpp:3255-3259`); Qwen4 inserts it before its layer loop (`runtime/model/Qwen4ExpTarget.cpp:475-478`). | Token-derived predicted expert IDs and ensuing read-ahead job/source/slot/grid data. It schedules read-ahead; later layer loads consume the data. | IDs and load descriptors can remain in stable shared buffers; fixed dispatch geometry/params are encoded. Same CPU-write visibility issue. | **NEEDS CHANGE** — same buffer visibility proof/transition as streamed MoE loads. |
| Hot KV block-cache resolve, once per attention layer when decode reads use `cache_`: `SpilledKvReads::decode` calls `addResolve` (`runtime/model/SpilledKvReads.cpp:33-41`); `KvBlockCache::addResolve` adds a host event (`runtime/model/KvBlockCache.cpp:406-432`). | GPU-produced block lists/counts are read by CPU; cache lookup decides each block's page location/slot and may claim/read misses (`runtime/model/KvBlockCache.cpp:227-283`). The next attention dispatch consumes `locations`. | `lists`, `counts`, and `locations` are already bound buffers; lane count, stride, layer, and attention dispatch geometry are fixed. Existing code checks CPU visibility and buffer capacity (`KvBlockCache.cpp:412-420`). Same visibility issue for the CPU-written locations. | **NEEDS CHANGE** — same buffer visibility proof/transition for `locations`. |
| Qwen4 verify input PLE/streamed embedding stage, conditional on streamed table/embedding: `addVerifyInput` runs GPU n-gram hash, then host-stages PLE rows and proposal embeddings (`runtime/model/Qwen4Steps.cpp:419-449`); the staged embedding slots are consumed by gather (`runtime/model/StreamedEmbedding.cpp:82-87`). | PLE hash indices drive host table-row lookup/copy; proposal token IDs drive embedding row slots; host fills staged weight bytes and row-slot arrays. | The gather already reads slot and weight/staging buffers; row count and embedding geometry are fixed. Must solve same in-buffer host-write visibility. | **NEEDS CHANGE** — same buffer visibility proof/transition for staged bytes and slots. |
| Target-only greedy commit, conditional path: after GPU sampling, host fills retained/accepted/verified counts before state-commit dispatches (`runtime/model/Runtime.cpp:2912-2942`). | Values are constants per active lane: retained=1, accepted=0, verified=1. | These need not remain host-deferred: bake/preinitialize them before command submission or use a tiny GPU fill dispatch. Current code writes shared buffers at a host event, so leaving it as-is retains the visibility problem. | **NEEDS CHANGE** — remove this host event by filling the constant count buffers before encoding/submission or on GPU. |
| MoE route trace, only when trace is enabled: `MoE::addRouted` adds a host callback after routed work (`runtime/ops/MoE.cpp:546-590`), which reads route/tile buffers and records diagnostics. | Trace-only copies of counts, descriptors, selected experts, weights, inverse/grouped routes, and optional verify rows. No later GPU dispatch consumes a value produced by this callback; combine follows in the graph (`:591-595`). | No indirect GPU argument is required from this callback. | **NEEDS CHANGE** — move diagnostic reads/recording to completion-side work so trace mode does not force a mid-graph command-buffer split. |
| Optional top-k dump and runtime logits capture: host callbacks copy logits for diagnostics (`runtime/model/Runtime.cpp:1881-1919`), used by decode graph builders (`:2808-2810,2922-2924`). | Host-owned diagnostic arrays only; no subsequent GPU dispatch consumes them. | No GPU argument. | **NEEDS CHANGE** — run copies after the graph completes, outside the monolithic GPU command buffer. |

The generic `StreamedEmbedding::addHostStage` also creates an awake host event (`runtime/model/StreamedEmbedding.cpp:77-80`), but `rg` finds no caller in this worktree; it is not counted as an active per-cycle step. The `ExpertStore::readBlockAhead` event (`ExpertStore.cpp:4100-4107`) is prefill-only by `longChunk`'s phase guard and is not counted.

**Counts for the seven active/conditional step classes above:** MOVABLE 0; BLOCKED 0; NEEDS CHANGE 7. None requires an inherently unmovable host decision: the dynamic values can be represented in already-bound or newly prebound buffers, or the optional event can be moved out of the graph. The required changes are synchronization/visibility and removal of host-only diagnostic/constant-fill events.

## Indirect-argument analysis

The backend prepares direct threadgroup counts and threads-per-group from `ComputeDispatch` (`runtime/metal/MetalBackend.mm:1104-1109`); dispatch byte bindings are supplied with `setBytes` during command encoding (`:1771-1774`). Direct dispatch sizes, kernel parameters, resource addresses, and threadgroup sizes are therefore encode-time values and cannot change after one command buffer is encoded. A dynamic value needed there must be replaced by a kernel-readable buffer field and an indirect grid, or its dispatch must be encoded after that value is known.

The expert loader is already an indirect-dispatch example: the host writes `grid[0..2]` after staging (`runtime/model/ExpertStore.cpp:2179-2182`), `MoE::addExpertLoad` binds the grid (`runtime/ops/MoE.cpp:684-689`), and the backend encodes `dispatchThreadgroupsWithIndirectBuffer` when a grid exists (`runtime/metal/MetalBackend.mm:1776-1784`). Expert slots/source offsets are likewise table data, not dispatch geometry (`ExpertStore.cpp:1917-1925`). KV block locations and staged embedding row slots are also buffer contents read by following kernels (`KvBlockCache.cpp:420-432`, `StreamedEmbedding.cpp:82-87`).

There is a concrete global risk: the backend says the current split uses a fresh command buffer after the host signal because its start makes CPU writes visible; a wait reached inside the same command buffer can leave stale GPU cache lines (`runtime/metal/MetalBackend.mm:1275-1278,1230-1233`). Therefore, buffer-addressability alone does not establish correctness for T2. The event microbenchmark below validates event ordering/stall behavior, but its CPU signals do not modify a GPU data buffer. T2 needs a separately proven coherent-write/cache-transition mechanism or another design that preserves visibility. No host-decision row is presently **BLOCKED** by an impossible decision; all seven are **NEEDS CHANGE** until the visibility and graph-only cleanup changes are specified.

## Microbench (method, numbers, sabotage messages, gpujob log)

Source: `dev/benchmarks/cb_event_wait.mm`; evidence copy and raw logs are under `evidence/t1/`.

V1 submits 48 command buffers per cycle, one tiny dispatch in each, waits with `waitUntilCompleted` before submitting the next, and records each boundary as `max(0, next.GPUStartTime - prior.GPUEndTime)`. V2 encodes 48 dispatches in one command buffer; each boundary has a GPU signal event and an event wait, and a CPU `MTLSharedEventListener` sets the next event value. It runs 200 cycles per variant. A checksum sums the 48 output words per cycle.

Idle measurement limitation: M4 Pro reports compute stage-boundary counter sampling unsupported (the first experiment logged `failed assertion ... sampleCountersInBuffer ... not supported on this device`); timestamp blit-boundary sampling is not advertised by `supportsCounterSampling`. Exact per-dispatch V2 timestamps were therefore unavailable. V2's reported statistic is an explicitly derived aggregate proxy: for each cycle, `(V2 commandBuffer.GPUEndTime - GPUStartTime - 48 * V1 mean individual command-buffer GPU duration) / 47`; the 47 resulting per-boundary averages per cycle are summarized across 200 cycles. V1 is direct per-boundary timestamp measurement. Do not interpret the V2 proxy as a direct per-boundary timestamp median.

| Variant | Result | Label |
|---|---:|---|
| V1 median idle | 125.250 us; p10 112.458 us; p90 144.125 us; 9,400 boundaries | MEASURED |
| V1 mean dispatch busy duration used for V2 subtraction | 3.085 us | MEASURED |
| V2 average-idle-per-boundary proxy median | 3.381 us; p10 2.742 us; p90 6.649 us; 9,400 repeated per-cycle averages | DERIVED from V2 whole-CB GPU time and V1 measured busy duration |
| Checksum | both real variants total 67,200; per-cycle expected 336 | MEASURED |

Wait sabotage output: `SABOTAGE skipped event signal: V2 command stalled at boundary 11 (status=2); releasing event for cleanup`. The timeout path observes the stall, prints the diagnostic, signals a cleanup value, then waits for completion. Checksum sabotage output: `ERROR: V2 checksum failed` and `SABOTAGE checksum detected: expected 336, got 384`.

Real gpujob log: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794930106772-81991-d61.log`. Wait sabotage log: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794930071983-81726-d61.log`. Checksum sabotage log: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794930088132-81843-d61.log`. Raw copies and full outputs are in `evidence/t1/t1_results.txt` and adjacent logs.

## GO/NO-GO and saving (labelled)

**NO-GO for T2 as currently sketched.** The route, cache, and staging decisions can be represented in buffers, and the event wait itself works, but code documents stale GPU cache lines for host writes consumed after a wait inside the same command buffer. The new benchmark tests event ordering only, not visibility of CPU-written indirect arguments or payload buffers. First establish a correct cache-coherent visibility path and cover the expert slots/sources/grid, KV locations, and staged embedding data; also move optional diagnostic events and the target-only constant fill out of the mid-command path.

- **MEASURED:** V1 median inter-command-buffer GPU idle = 125.250 us/boundary.
- **DERIVED:** V2 aggregate idle proxy = 3.381 us/boundary. Per-boundary delta = 125.250 - 3.381 = 121.869 us.
- **DERIVED:** For 47 boundaries in this 48-dispatch cycle, estimated saving = 121.869 us * 47 = 5,727.843 us = 5.73 ms/cycle. This assumes the V2 proxy corresponds to the real decode boundary distribution and does not include other host costs; exact V2 boundary timestamps remain unavailable.
- **MEASURED ceiling from the coordinator review:** 4-6 ms/cycle (approximately 3-5% tok/s) was the stated realistic range; the microbenchmark does not measure model-level tok/s.
- **GUESS:** Additional savings from overlapping host expert planning beyond removed GPU idle are not established by T1.

No step is blocked by a host decision that cannot be moved into a buffer. The blocker is the currently documented visibility limitation for CPU-written buffers at an in-buffer wait; unblock by proving a coherent visibility transition for the host-filled buffers or changing the design to preserve a fresh command-buffer start. Then address optional graph callbacks as listed above.

## Open questions

- What supported Metal operation guarantees GPU visibility of CPU writes after an `MTLSharedEvent` wait within the same command buffer on this M4 Pro, given the backend's stale-line warning?
- Can a targeted visibility experiment cover `jobs`, `sources`, indirect grid, KV `locations`, and staging payloads before any T2 prototype?
- Can the real runtime's V2 GPU idle be sampled per boundary on this device using a supported timestamp mechanism? The M4 Pro's legacy compute/blit counter path does not provide it.


## T1b visibility stress test

**Verdict: GO under the tasks.md rule:** the fastest correct tested variant had zero stale reads. The fastest case was one command buffer per 48-boundary cycle, no explicit flush, Variant A (GPU does not read target lines before the wait): 100,032 boundaries [MEASURED], 0 stale reads [MEASURED], and 123.095 us/boundary median idle [DERIVED aggregate proxy; p10 100.998 us and p90 141.755 us, DERIVED]. Per-boundary GPU timestamps were unavailable on this M4 Pro per the T1 device probe, so this is not a direct per-boundary timestamp measurement.

Stale reads per case (each ran 100,032 boundaries [MEASURED]):

| Flush option | Variant A: no early read | Variant B: cached lines |
|---|---:|---:|
| none | 0 [MEASURED] | 0 [MEASURED] |
| explicit memory barrier after wait | 0 [MEASURED] | 0 [MEASURED] |
| separate encoder per segment | 0 [MEASURED] | 0 [MEASURED] |
| fresh command buffer per segment control | 0 [MEASURED] | 0 [MEASURED] |

Other one-CB idle medians were 140.324 us/boundary for none/B [DERIVED], 127.172 for barrier/A [DERIVED], 134.212 for barrier/B [DERIVED], 124.709 for separate encoder/A [DERIVED], and 133.473 for separate encoder/B [DERIVED]. Fresh-CB control idle medians were 155.250 us/boundary for A [MEASURED] and 139.750 us/boundary for B [MEASURED]. Full p10/p90 statistics and the method are recorded in `evidence/t1b/t1b_results.txt`.

The test used shared storage [MEASURED]; `didModifyRange` was not used [MEASURED] because it applies only to managed storage. Fixed seeds were A `0x061b0a11` and B `0x061b0b22` [MEASURED configuration]. Each boundary refreshed the expert slot table (1 uint32), source offsets (4 uint32), indirect grid (3 uint32), KV locations (8 uint32), and staged embedding bytes (32 bytes) [MEASURED configuration].

Sabotage skipped the boundary 0 CPU write and produced five mismatches [MEASURED], covering all five buffers. First mismatch: boundary 0, expert_slot_table, expected 3716174876, got 1268118805 [MEASURED]. Message: `SABOTAGE message: skipped boundary 0 CPU write; expected checksum mismatch is counted below; sabotage was isolated in this run.`

Real gpujob log: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794931569032-14306-d61.log`. Sabotage gpujob log: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794931739365-15505-d61.log`. Source and log copies are in `evidence/t1b/`.

## Coordinator note on T1b (2026-11-17)

- The GO verdict is about correctness only: zero stale reads across all configurations is MEASURED; the GPU data-visibility question is answered for these tiny payloads only.
- The timing does NOT show a clear saving. Against the fresh-CB control (MEASURED inter-CB idle), the one-CB A case is 155.25 -> 123.10 us (about 32 us/boundary, about 1.5 ms/cycle, DERIVED) but the B case is 139.75 -> 140.32 us (no gain). Both one-CB numbers come from the aggregate proxy, not per-boundary timestamps.
- The proxy is inconsistent across tasks: T1 gave 3.38 us/boundary for one-CB, T1b gives 123.10 us for the same structure. The difference comes from the dispatch-busy subtraction (3.085 us in T1 vs 14.004 us in T1b); the proxy is not reliable enough to set the expected saving. The 5.73 ms/cycle figure from T1 should be treated as withdrawn.
- Payloads were 1 to 32 uint32 per buffer. Real expert tables and staged bytes are much larger; no test here covers a multi-MB staged buffer read after a wait in the same CB.
- Next step before any T2 design: a larger-payload visibility run plus a per-boundary timing method, or a real-model measurement behind a flag.
