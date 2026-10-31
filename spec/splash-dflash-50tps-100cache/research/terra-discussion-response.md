The rolling pipeline is a promising experiment, but the current measurements do not yet establish a path to 50 tok/s. I would build it as a bounded, opt-in pipeline and measure whether it reduces **end-to-end exposed wait** without increasing SSD contention or cache churn. The implementation needs more than an array of three `Ahead` objects: staging ownership, reader lifetime, GPU completion, and candidate leases all have to move together.

There are three arithmetic and measurement points to settle first:

- At 2.18 emitted tokens per cycle, 50 tok/s requires **43.6 ms per complete cycle**, including draft, target verification, acceptance, and host overhead. A 53 ms GPU critical path alone caps throughput at about **41.1 tok/s**, even with zero exposed I/O. The 40–45 ms envelope needs a separate measurement.
- 2.1 tokens per 148 ms is **14.2 tok/s**, but that corresponds to **70.5 ms per emitted token**, not 47.6 ms. The latter may describe a different interval or denominator.
- The current “useful prefetch bytes” counter records bytes as useful when a candidate is admitted for repacking. It does **not** establish that the actual router later used that expert. That distinction matters when estimating the value of deeper prediction. See [ExpertStore.cpp](/private/tmp/splash-t10a-slot-trace/runtime/model/ExpertStore.cpp:1353) and [its accounting](/private/tmp/splash-t10a-slot-trace/runtime/model/ExpertStore.cpp:1621).

## A. Rolling pipeline

The proposed 96/32/32/32 partition has **three total ahead banks**, so one bank must carry the live B+1 prediction and the other two B+2 and B+3. It cannot provide three far-ahead banks *plus* a separate B+1 bank without further partitioning.

Also, 192 places is a property of this model geometry, not a fixed `kPlaces` constant. [The allocation](/private/tmp/splash-t10a-slot-trace/runtime/model/ExpertStore.cpp:342) derives the count from the execution limits and MoE shape. I would enable this layout only when its capacity requirements are verified; otherwise retain the existing scheduler.

### Internal representation

`ExpertStore` uses a private implementation, so existing public callers need not see any new type. Put the state inside `ExpertStore::Impl` in [ExpertStore.cpp](/private/tmp/splash-t10a-slot-trace/runtime/model/ExpertStore.cpp:398), and update the explanatory comments in [ExpertStore.hpp](/private/tmp/splash-t10a-slot-trace/runtime/model/ExpertStore.hpp:1). An optional configuration field is the only public change I would initially consider.

This is the proposed shape; names and storage details may change during implementation:

```cpp
enum class BankState : uint8_t {
  Empty,
  Reading,
  Halted,        // No new reads; taken reads may still be running.
  RepackPending, // A GPU dispatch may still read this bank.
  Retiring
};

enum class AheadKind : uint8_t {
  LivePrediction,
  TemporalPrediction
};

struct PlaceRange {
  uint32_t begin = 0;
  uint32_t end = 0; // exclusive
};

struct AheadBatchData {
  // Immutable after the batch starts. Reader tasks capture this object,
  // not a mutable Ahead descriptor.
  Reads reads;
  std::vector<int32_t> groupByExpert;
  std::vector<std::pair<size_t, size_t>> pieceRanges;
};

struct Ahead {
  BankState state = BankState::Empty;
  PlaceRange places;
  uint64_t generation = 0;
  uint64_t epoch = 0;       // Invalidates stale callbacks after transitions.
  uint32_t block = kNoSlot;
  AheadKind kind = AheadKind::TemporalPrediction;

  std::shared_ptr<const AheadBatchData> data;
  std::shared_ptr<SsdReaders::Batch> batch;
  std::vector<uint8_t> counted;
  ExpertStoreStats::Use *use = nullptr;

  // Set while a GPU repack can read this bank's staging bytes.
  uint32_t gpuReaders = 0;
};

struct AheadPlan {
  uint64_t epoch = 0;
  uint32_t block = kNoSlot;
  AheadKind kind = AheadKind::TemporalPrediction;
  std::vector<uint32_t> experts;
  ExpertStoreStats::Use *use = nullptr;
};

static constexpr size_t kAheadBanks = 3;
std::array<Ahead, kAheadBanks> aheads;
std::vector<AheadPlan> pendingPlans;
```

A bank is identified by its **absolute target block, epoch, and generation**, not merely by `block % 3`. Modulo can suggest a preferred bank, but it cannot justify overwriting one whose reads or GPU use have not drained.

`AheadBatchData` keeps the read plan stable. The existing callback captures `this` and reads the single mutable `ahead` object ([startAhead](/private/tmp/splash-t10a-slot-trace/runtime/model/ExpertStore.cpp:1534)); replacing that object while a callback is running would let it observe another bank’s groups. A callback should capture immutable batch data and a staging/source lifetime that remains valid until `stop()` returns. Avoid a reference cycle between a batch callback and the object owning the batch.

The `jobs`, `sources`, and indirect `grid` buffers are also shared today. Three SSD banks do **not** by themselves make it safe to run three concurrent GPU repacks through those buffers. For a first version, retain the current serialized host → indirect repack → publish sequence and use the banks only for concurrent **reads**. If later measurements justify concurrent repacks, each in-flight GPU submission needs its own job/source/grid storage and completion ownership.

### State and scheduling

For decode block B:

1. **At B’s routing boundary**, consume only history already committed for the current request. Form bounded candidate sets for B+2 and B+3. The live predictor remains the source for B+1. Do not carry a speculative cycle’s rejected rows forward as authoritative history.
2. Rank candidates by measured incremental probability of a **nonresident demand miss**, rather than raw recurrence alone. Deduplicate against resident/populating slots and every active bank for the same `(epoch, block, expert)`.
3. Enqueue within a **single global speculative byte/group and reader budget**. `bounded:4` should not silently become four groups *per bank*. Give immediate demand and B+1 priority over B+2 and B+3; preempt or decline distant work when the budget is exhausted.
4. Start each eligible batch after the producer’s host step releases the GPU, as the current `then` callback does. A bank is reusable only after its taken reader tasks have ended **and** its last GPU consumer has completed.
5. At the B+1 prefetch boundary, choose completed groups from the matching bank, reserve slots transactionally, and issue the existing indirect repack. Mark the bank as GPU-owned before submission; clear that ownership only at a completion point guaranteed to follow the dispatch.
6. At B+1 demand routing, consume matching completed staging data for remaining misses; read any missing or failed pieces through the normal demand path. A speculative read failure must not fail the request unless the subsequent required demand read also fails.

The reader pool gives synchronous demand batches priority over background batches, but its background policy selects the **oldest** eligible batch ([SsdReaders.hpp](/private/tmp/splash-t10a-slot-trace/runtime/model/SsdReaders.hpp:8)). Thus, merely starting B+3 early can leave B+1 behind it. First try limiting and halting distant work when B+1 arrives; if traces show persistent priority inversion, add an explicit priority mechanism to `SsdReaders`. Even prioritized work cannot preempt a read already in progress, so measure that residual interference.

### Patch points

- **`stage()`** ([line 1040](/private/tmp/splash-t10a-slot-trace/runtime/model/ExpertStore.cpp:1040)): search all matching banks; keep per-place ownership across *all* banks, including halted readers and GPU-owned staging. Consume each group at most once. Demand allocation must remain within its available range and use multiple rounds when necessary. Do not reset `taken` in a way that makes other banks’ places appear free.
- **`planAhead()` / `startAhead()`** ([line 1508](/private/tmp/splash-t10a-slot-trace/runtime/model/ExpertStore.cpp:1508)): replace the single plan with bounded plans, select an empty safe bank, build immutable batch data, and capture that data in callbacks. Do not call the current global `retireAhead()` on every new plan.
- **`sourceAvailability()`** ([line 701](/private/tmp/splash-t10a-slot-trace/runtime/model/ExpertStore.cpp:701)): look up the matching epoch/block/expert across banks and distinguish complete, in-flight, failed, and absent groups.
- **`prepareCandidatePrefetch()`** ([line 1235](/private/tmp/splash-t10a-slot-trace/runtime/model/ExpertStore.cpp:1235)): select the matching bank explicitly; retain slot owner/generation checks and transactional rollback. Begin with completed groups only and separately measure the existing 4 ms bounded wait: it can extend a GPU-blocking host boundary, so fewer `predictorLate` events alone do not prove a speedup.
- **`publishCandidatePrefetch()` and `releaseCandidateReservations()`** ([line 1406](/private/tmp/splash-t10a-slot-trace/runtime/model/ExpertStore.cpp:1406)): associate each reservation with bank generation and submission identity. Publish only after the relevant GPU dispatch has completed successfully and the lease, slot generation, owner, and table entry still agree.
- **`route()`** ([line 721](/private/tmp/splash-t10a-slot-trace/runtime/model/ExpertStore.cpp:721)): revisit its current release of candidate reservations for other blocks. That assumption is safe for the current immediate-candidate lifecycle but conflicts with reservations retained for future blocks. My first version would **not reserve arena slots for B+2/B+3**: keep their bytes in staging and reserve only at the matching block’s prefetch boundary.
- **`load()`, `readBlockAhead()`, `release()`, destructor, and restore**: replace single-bank halt/retirement with explicit per-bank drainage. Preserve the existing long-prefill behavior, including its ability to use staging across multiple rounds.

The 96-place demand partition must be checked against the actual maximum live routed set and the number of rounds encoded by `addLoad()`. Today `roundPlaces()` and the graph’s round count use the full staging geometry ([line 505](/private/tmp/splash-t10a-slot-trace/runtime/model/ExpertStore.cpp:505)). Changing only allocation inside `stage()` could leave the graph with too few rounds. Prefill should drain all decode banks before using the full existing prefill staging schedule.

### History caveat

The cited recurrence script builds sets from each trace record’s `selected` entries, without filtering by `verify_rows` ([analyze_temporal_recurrence.rb](/private/tmp/splash-t10a-slot-trace/dev/tools/analyze_temporal_recurrence.rb:1)). Its deltas are record deltas; they do not by themselves prove the same overlap for committed conversational tokens or successive speculative cycles.

Before relying on 50.3% and 42.7%, replay the trace using active verify rows and committed request/cycle boundaries. Report, for each horizon, the fraction of **otherwise-demanded nonresident experts** predicted in time, actual demand bytes avoided, wrong-prediction bytes, evictions, and exposed wait saved. This is the relevant comparison with the live predictor.

## B. Arena sizing

Increasing from 8 GiB to 10 or 10.5 GiB may reduce misses, but **resident capacity alone cannot predict the hit-rate improvement**. Expert popularity is skewed; reuse distance, prefill pollution, replacement policy, speculative admissions, and prompt length determine how many extra slots are useful. A uniform-access estimate would imply roughly a seven-percentage-point increase in hit rate from 22% to 29%, but I would not use that as a forecast for chat.

Use the existing route/slot trace to replay the same committed workload at each arena size and policy, then verify the best candidates live. Record:

- routed-expert hit rate and **demand misses per emitted token**;
- demand and speculative bytes per token, including wrong predictions and evictions;
- cycle latency distribution, sustained output tokens divided by wall time, and context length;
- actual peak **physical footprint** and host swap growth during long chat and prefill.

The observed 15 GiB footprint at 8 GiB is encouraging, but a 17 GiB peak at 10 GiB is still an extrapolation. Other allocations and long-context peaks can change it. Also, process footprint subtracted from 24 GiB does not establish host unused memory. Keep the 18 GiB guard active and measure the host separately.

At the stated 70–100 MB of I/O per emitted token, 50 tok/s would require approximately **3.5–5.0 GB/s of sustained storage traffic** before allowing for extra wrong prefetches. That bandwidth requirement is a useful feasibility check alongside latency hiding.

## C. Verification rows

Yes: target verification runs through the target’s MoE layers, and each layer groups routes for the active verify rows by expert. An expert used by multiple rows can therefore be loaded once for that layer’s grouped work. The code applies the `verifyRows` mask in grouping ([MoE.cpp](/private/tmp/splash-t10a-slot-trace/runtime/ops/MoE.cpp:297)); router computation and other target operations should be profiled separately, since this does not imply every operation shrinks with the active row count.

The present CLI supports **`auto` and `all` only**, not fixed numeric row counts ([NativeArguments.cpp](/private/tmp/splash-t10a-slot-trace/runtime/engine/NativeArguments.cpp:177)). `auto` estimates accepted tokens per unit of cycle cost using proposal confidence and observed timing; the selector chooses a prefix of rows ([sampling.metal](/private/tmp/splash-t10a-slot-trace/runtime/metal/kernels/decode/sampling.metal:1396), [VerifyBudget.cpp](/private/tmp/splash-t10a-slot-trace/runtime/model/VerifyBudget.cpp:1)).

I would compare `auto` and `all` first, then add a **benchmark-only fixed 1–8 row mode** if we need a controlled cost curve. For every setting, measure emitted tokens/cycle, cycle wall time, demand misses, and tok/s on the same prompts. Fewer rows can reduce I/O and verification work but cap how many proposals a cycle can retain; it need not preserve the same acceptance count. The quality requirement is that every emitted token remains target-verified under the intended sampling semantics, not that the number accepted per cycle stays constant.

## Safety and validation

The key invariants for implementation are:

- A staging place is writable only after **all** reader and GPU consumers of its previous generation have finished. `halt()` alone is insufficient; it returns while taken reads can still run ([SsdReaders.cpp](/private/tmp/splash-t10a-slot-trace/runtime/model/SsdReaders.cpp:135)).
- A slot is reusable only after its lease drains; publication must validate owner and generation. Rollback removes unpublished mappings and releases leases even after partial preparation or GPU failure.
- Request cancellation, command failure, idle release, restore, prefill transitions, model teardown, and end-of-layer wraparound invalidate pending plans and drain affected work before memory reuse.
- History is bounded, request-scoped, and updated from valid committed work. Stale history may affect prediction quality, but must never affect model correctness.
- Admission and accounting distinguish **read**, **repacked**, **actually routed**, and **evicted unused**. This avoids treating early admission as proof of a hit.

I would implement and validate in this order: baseline instrumentation and history replay; bank ownership with prediction disabled; B+1 parity; bounded B+2/B+3 reads; then arena and verification tuning. Tests should deliberately delay and fail individual read pieces, cancel around GPU submission, force slot reuse and generation mismatch, exercise prefill/decode transitions, and sabotage the path under test to demonstrate that its checks fail. Live A/B runs should be interleaved and report medians and spread over short and 1k+ contexts.

Before turning this discussion into the repository’s required specification, I need to settle a few acceptance details:

1. What exact sustained-throughput interval should count toward 50 tok/s: decode-only after first token, or end-to-end including prompt processing and TTFT? [This determines the timer and denominator for the goal.]
2. Which short- and long-context chat prompts, sampling settings, and output lengths define the acceptance workload? [Acceptance and expert reuse vary substantially by conversation.]
3. Is 50 tok/s required for every workload, or as a median with a specified minimum across repeated runs? [This determines whether an occasional fast run is sufficient.]
4. May the implementation add a numeric verification-row option for controlled benchmarking, or should fixed rows remain test-only? [The current user-facing option supports only `auto` and `all`.]
5. Should temporal history survive between turns of the same conversation, and should it be cleared when switching conversations? [This determines how the predictor handles context changes and prevents cross-request contamination.]