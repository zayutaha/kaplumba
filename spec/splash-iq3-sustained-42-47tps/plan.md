# Plan: sustained 42 tok/s floor, 47 tok/s target

Parent spec: [`../splash-iq3-expert-prefetch-50tps/`](../splash-iq3-expert-prefetch-50tps/).
This plan implements [`spec.md`](spec.md). It does not restate the parent's
correctness contract; it assumes it.

## 1. Baseline and target physics

Measured current profile: 9,200 MiB expert cache, 86 slots/block, `F_NOCACHE=1`,
isolated blocks, DFlash/refit8, INT8 KV/FP32 state, 8 ahead readers, 11.0–11.5
tok/s. The trace-derived zero-host-gap envelope is 2.642 s per 128 outputs
(48.44 tok/s). The gap is exposed host/read time, not GPU compute.

At the measured rate the decode wall is `max(compute_envelope, physical_bytes /
rate)` plus unhidden overhead. The 128-token paired trace gives these
**synthetic 61.5/54.75 retention bounds**:

| Profile | Cache | Synthetic demand | Read wall at 5 GB/s | Allowed overhead at 5 GB/s (42 / 47) | Status |
|---|---:|---:|---:|---:|---|
| 60/3,400 | 13.188 GB | 14.729 GB | 2.946 s | 3.5% / fails | 42 fallback |
| 60/3,500 | 13.398 GB | 14.154 GB | 2.831 s | 7.7% / fails | **recommended 42** |
| 60/3,500 + 80/70 | 13.398 GB | 13.862 GB | 2.772 s | 10.0% / fails (46.17) | withdrawn for 47 |
| 60/3,584 | 13.574 GB | 13.325 GB | 2.665 s | 14.4% / 2.2% | **47 path A** |
| 60/3,584 + 80/70 | 13.574 GB | 12.944 GB | 2.589 s | 15.4% / 3.1% | **47 path B** |
| 60/3,584 + 90/80 | 13.574 GB | 12.821 GB | 2.564 s | 15.4% / 3.1% | synthetic only |
| 60/3,584 oracle | 13.574 GB | 12.789 GB | 2.558 s | 15.4% / 3.1% | bound only |

Allowed overhead in the last column is `target wall / max(compute envelope,
read wall) - 1`; a negative value means the profile already misses that target
before additional overhead.

The 12.82 GB row is **90/80**, not 80/70. The actual 80/70 at 3,584 is
12.944 GB; the 3,500 80/70 is 13.862 GB = 46.17 tok/s at 5 GB/s and is **not** a
47 route. The 42 profile is 60/3,500 at ≥4.85 GB/s (14.154 GB, 7.7% allowed
allowed overhead at 5.0 and 4.4% at 4.85); 60/3,400 at ≥5.00 and 60/3,584 at ≥4.53 are
fallbacks. The
47 profile is 60/3,584: real T4 at ≥5.05 GB/s, or real 80/70 at ≥4.90 GB/s,
with ≤2.0% overhead. The synthetic replay samples actual next-cycle routes and
invents false positives; it is a bound, not the T4 measurement. The real
predictor replay (T0.6) must reproduce it before 42/47 are claimed. All numbers
are projections from one 128-token trace and must be re-measured on ≥1,024-token
runs at 1k/4k/8k contexts.

## 2. Architecture

### 2.1 One global slot arena, two policy tiers

The current `ExpertStore` allocates per-layout arenas, each partitioned into
per-block/size pools (`Impl::Size`, `SlotRecycler`). A literal two-tier design
with a separate L2 buffer would copy 2.1 MB on every promotion: 13.4k L2 hits ×
2.1 MB ≈ 28 GB per 128 outputs, plus ~43 GB on insertion. That is ~0.3–0.5 s of
unified-memory traffic and would consume the whole 47 overhead budget. Reject
that design.

Use **one global slot arena per layout** with a global slot pool:

- `slotsTotal(layout) = 2,880 L1 target slots + 3,584 L2 slots` (logical; the
  exact per-layout bytes come from `minimumBytesOf`/`arenaBytes`).
- Each block has a `SlotMap` of up to 60 entries; an entry is a global slot
  index, not a private buffer.
- The MoE kernel reads the global arena through the block's `SlotMap`. The
  existing `ops::MoE::addExpertLoad`/`MoeExpertStream` interface must accept a
  global arena plus a slot map (or a per-expert buffer view) instead of a
  fixed per-block arena partition.
- A block miss checks the global pool for the expert. If present, it claims the
  slot and releases one of its own slots to the global pool: **no payload
  copy**. If absent, it evicts an unprotected global slot and loads from the
  SSD once.
- The 60/3,584 split is a target occupancy, not two fixed buffers. The global
  pool is 6,464 logical slots; the per-block L1 target is 60; the remainder is
  L2. A block may hold fewer than 60 while it waits; the policy refills its
  reservation.
- The L2 replacement is global LRU per layout, excluding protected slots and
  slots with live leases. The block's L1 victim is chosen by the existing
  per-block policy among its mapped slots. `SlotRecycler` and
  `CandidateReservationRollback` are extended to global slot indices,
  generation counters and read leases; a slot cannot be evicted while a GPU
  consumer or an in-flight read owns it.

The invariant is: **one SSD-to-staging read and one GPU repack per miss; no
L1↔L2 payload copy; the kernel addresses the resident slot directly.** The
current `ExpertStore` reads into shared staging and `MoE::addExpertLoad` repacks
into the destination projection planes (`ExpertStore.cpp:2299–2321`,
`MoE.cpp:434–439`). That staging/repack remains on an SSD miss; an L2 hit
avoids it. The global arena is **per layout**, not one 13.574 GB allocation;
each per-layout buffer must stay below the 14.302 GB single-buffer limit. The
2.1 MB slot is a source-extent proxy; the exact per-layout plane bytes and
alignments must be measured before the profile is fixed.

### 2.2 Predictor and protected set

- The T4 predictor runs at the end of the current cycle (or during draft) and
  emits per-block next-cycle candidate experts. Its union is the protected set.
- Protection is a per-slot epoch/bitmap, not a separate buffer. The protected
  fraction is capped (initial 25% of L2 slots); if the candidate union exceeds
  the cap, keep the highest-confidence candidates and drop the rest.
- Demand reads always outrank protected/speculative reads. A wrong prediction
  only loses a slot; it never changes routing or output.
- A better group/transition model is optional. It is trained offline in C++
  (`expert_predictor_train`), budget ~5 MB, and must beat 80% recall / 70%
  precision on held-out prompts or reduce 60/3,584 demand to ≤13.2 GB. The
  existing `ExpertPredictor` is the baseline; the model may predict groups
  rather than individual experts.

### 2.3 Prefill release, phase-aware budget and L2 growth

- The current engine startup hard budget is 17.996 GB, not 18 GiB. A 13.188+
  GB arena plus the 1.988 GB prefill cannot start under it; the 10,500 MiB
  startup was already refused with a 952.8 MB deficit. `MemoryPlan` and
  `MemoryGovernor` must validate two phases separately:
  - prefill: L1 arena only + prefill scratch, ≤17.996 GB;
  - decode: prefill scratch released, L2 grown, ≤**18.75 GB** (below the
    17.5 GiB OS cap of 18.790 GB and the live 18 GiB guard of 19.327 GB).
- `Qwen4Steps` allocates the 1.988 GB shared prefill scratch. After the last
  prefill chunk, release it (or transfer the buffer) before the L2 slots are
  allocated. A growth attempt before release must fail.
- The expert arena is initially the L1 target (6.048 GB); after prefill, free
  the scratch and grow the arena to the L2 target (3,500/3,584). Prefill peak
  and decode peak are both measured and logged as separate fields.
- Reclaim **0.55 GB** for 60/3,400, **0.75 GB** for 60/3,500 and **0.95 GB**
  for 60/3,584 at max context. The 0.95 GB is a total target: the identified
  reserves are pipeline 0.268 + runtime overhead 0.537 + state staging 0.119 =
  0.924 GB, leaving ~0.026 GB to prove separately. With only 0.924 GB reclaimed,
  the projection is 18.663 GB, 0.087 GB below the decode cap; that margin is
  too thin to claim 47 without a measured peak and demonstrated headroom. Audit
  the reserves with `MemoryAudit`; only count memory proven unused at max
  context. The live 18 GiB guard stays on.

### 2.4 Host/SSD overlap and causality

- Add a `ReadPipeline` (or extend `SsdReaders`/`ExpertReadAhead`) with a bounded
  in-flight byte budget, per-read deadlines, demand priority and a completion
  epoch.
- Only **speculative** next-cycle reads can be issued during the current cycle;
  the next cycle's actual routes are not causally known until its router runs.
  Within a cycle, later-layer routes become known as earlier layers complete, so
  their demand reads can overlap earlier layers' GPU work. The plan must label
  each read as causal or speculative; it must not claim future actual demand.
- Speculative reads consume physical SSD bytes even when wrong; they are counted
  in the physical-byte budget and cancelled/evicted when possible. The block's
  slot map is updated only on completion. Demand priority is absolute.
- If a read misses its deadline, the demand path preempts/falls back and the
  cycle records an exposed wait. No demand read waits behind speculative work.
- The acceptance measurement is the GPU command-buffer gap, not the sum of
  callback durations. The host-step callback sum may overlap and is not
  subtractable blindly.

### 2.5 Group repack (conditional, not on the 42 critical path)

Only if the measured 2.1 MB rate fails the 42/47 ladder:

- Build a co-occurrence graph per block from the 128-token and 1k/4k/8k traces.
  Weight edges by co-routing within the same and next cycle. Cluster within
  layout; group size 2 experts (4.2 MB payload) or 7 projection rows (5.04 MB).
  No artificial padding: the physical group extent is the payload.
- The group is a **source-read** unit, not a larger cache line. A 4.2 MB group
  fills two expert slots; the existing staging/GPU repack into projection planes
  remains. If only one of the two experts is used, the source amplification is
  2.0×, not 1.0×.
- Offline replay first: group pair, group hit rate, **total physical group
  bytes** including amplification, padding, speculation and retries. At 1.2×,
  the useful demand must be ≤11.35 GB for 47 and ≤12.70 GB for 42. The current
  60/3,584 synthetic demand is 13.3 GB, so the group cache must reduce the
  useful demand by ≥15% for 47; otherwise the group is rejected.
- The 3,500 + 80/70 route is already withdrawn: 13.862 GB at 5 GB/s is 46.17
  tok/s before overhead, and would need ≥5.25 GB/s. The group cannot rescue it
  unless the physical bytes drop below 13.62 GB.
- Sidecar format: magic/version, target quant identity, model hash, per-block
  group table `{layout, expert_a, expert_b, offset, bytes, sha256_a, sha256_b}`,
  and a payload area of contiguous 4.2 MB groups. Every expert payload is
  copied byte-for-byte; no re-quantization. The loader validates hashes and
  falls back to the original file if the sidecar is absent.
- The sidecar needs ~55 GB on the external SSD; the original model may remain
  on the internal disk. Do not modify the original shards. If the group gate
  fails, 42 uses the per-expert path at the measured rate and 47 is blocked.

## 3. Data flow per decode cycle

1. For each layer, the target router produces that layer's actual expert union
   (including executed rejected rows). Later-layer routes become known as
   earlier layers complete; this is the causal lookahead.
2. `ReadPipeline` issues causal demand reads for later layers while earlier
   layers' GPU work runs. At the cycle boundary, the predictor emits next-cycle
   candidates; those reads are **speculative** until the next cycle's router
   runs. The L2 protected epoch is updated from the candidate union.
3. Speculative reads are bounded and counted in physical bytes; demand reads
   preempt them. No future actual route is assumed known.
4. The current cycle's MoE kernels read their experts through the per-block
   `SlotMap` from the global arena.
5. On a block miss: global-pool hit → claim without copy; miss → evict an
   unprotected, unleased global slot, read into staging, GPU-repack into the
   destination planes.
6. On completion, publish the slot and update the block map. Demand priority is
   enforced; a late speculative completion never blocks the current cycle.
7. Counters record causal/speculative reads, physical/useful/unused bytes,
   L1/L2 hits, evictions, exposed gaps, slot leases and memory high-water marks.

## 4. Memory plan

| Item | Current | 60/3,400 | 60/3,500 | 60/3,584 | Notes |
|---|---:|---:|---:|---:|---|
| Expert arena | 9.647 GB | 13.188 GB | 13.398 GB | 13.574 GB | logical 2.1 MB/slot proxy; exact per-layout bytes required |
| Prefill scratch | 1.988 GB | 0 after prefill | 0 after prefill | 0 after prefill | released before L2 growth |
| Dense/draft/state/KV | fixed | fixed | fixed | fixed | KV grows with context; measure at 8k |
| Reclaim | 0 | ≥0.55 GB | ≥0.75 GB | ≥0.95 GB | high base + 8k target |
| Engine startup budget | 17.996 GB | prefill only | prefill only | prefill only | L1 arena + prefill |
| Engine decode budget | 18.75 GB | 18.65 after reclaim | 18.66 | 18.64 | below 17.5 GiB cap |
| OS footprint | 17.151–17.447 GB | ≤18.790 GB | ≤18.790 GB | ≤18.790 GB | 17.5 GiB cap |

The 8k context adds ~0.2 GB of INT8 KV/FP32 state; the reclaim targets include
it. The 3,400 and 3,500 targets fit the 0.924 GB reserves; the 3,584 target's
0.95 GB total target includes the 0.924 GB reserves plus ~0.026 GB additional
savings. With only the reserves, the projection is 18.663 GB, 0.087 GB below
the decode cap; accept 47 only if equivalent measured savings provide the
same headroom. The **recommended 42 profile is 3,500**; 3,400 is the lower-memory
fallback and 3,584 is the low-rate fallback. The 47 profile is 3,584 only: the
3,500 + 80/70 route is 13.862 GB = 46.17 tok/s at 5 GB/s and is not a 47
substitute. If 3,584 cannot meet both caps with measured headroom at max context,
47 is memory-blocked; 42 ships on 3,500.

## 5. Measurement and trace plan

- Raise the slot trace cap from 512 MiB to 2 GiB **or** stream trace records to
  disk with a bounded in-process ring. A 1,024-output, 8k-context capture can
  exceed the current cap; a truncated trace is not evidence.
- Capture per context tier (128/1,024/4,096/7,168 prompt), per mode
  (greedy/sampled), ≥1,024 outputs: paired slot events, MoE routes, **real
  predictor records**, token IDs, decode cycles, status before/after, footprint,
  swap and physical I/O. The 7,168-prompt cell is 8,192 total with generation;
  the 8,192-prompt + 1-token run is a separate max-prefill/memory test.
- Capture a 4,096-token continuous burn for C0 and C1 (greedy) to expose thermal
  throttling and slow degradation. A 24 s run is not a sustained proof.
- New offline replay `tools/iq3_two_tier_replay.rb` (extend the prototype):
  per-context demand, L1/L2 profiles, **real T4**, **real 80/70**, oracle, group
  physical bytes, per-window demand, projected wall at measured rates. The
  synthetic 61.5/54.75 replay is a control, not the predictor measurement.
- Replay both LRU and ARC for L2 (the engine policy is not plain LRU); report
  the sensitivity.
- Live harness: interleaved A/B, native `/status` request deltas, `/usr/bin/time
  -l`, `vm.swapusage`, disk0/physical-I/O counter, device temperature, cold and
  warm runs. No synchronous device sampling inside the scored request.
  Rolling 256-token windows with 50% overlap, plus the 4,096 burn.
- The 128-token screen is a gate only. Acceptance is ≥1,024 tokens, with all
  cells and both burns meeting the 42 floor.

## 6. File/module touchpoints

Splash worktree (`/private/tmp/splash-s2-integrated`, new worktree/build dir):

| File | Current behavior | Intended change |
|---|---|---|
| `runtime/model/ExpertStore.hpp/.cpp` | per-layout/per-block arenas, `SlotRecycler`, `prepareCandidatePrefetch`/`publishCandidatePrefetch`, `addPrefetch` | global per-layout slot pool, per-block slot maps, L2 occupancy, no-copy L2 hit, protected epoch, global leases, new counters; SSD miss keeps staging/GPU repack |
| `runtime/model/SlotRecycler.hpp` | per-size slot recycling | global slot indices/generations; lease-aware eviction |
| `runtime/model/ExpertCachePolicy.hpp` | ARC/LRU per pool | L1 victim policy + global L2 LRU/ARC sensitivity + protection |
| `runtime/model/ExpertReadAhead.hpp` | bounded candidate groups | deadline/in-flight budget; demand priority; causal vs speculative |
| `runtime/model/ExpertPredictor.cpp/.hpp` | T4 predictor | real predictor records; optional group/transition head; protected-set output |
| `runtime/model/Runtime.cpp` | decode loop, host steps, verify | causal layer-ahead demand issue, speculative next-cycle issue, slot-map publication, no demand starvation |
| `runtime/model/Qwen4Steps.cpp` | allocates `prefill_` | release/transfer prefill scratch after prefill |
| `runtime/model/WeightSource.cpp` | `F_NOCACHE`, `pread` extents | group extents, manifest validation, physical-byte stats |
| `runtime/model/SsdReaders.cpp` | worker pool/QoS | deadline queue, demand priority, in-flight byte cap |
| `runtime/engine/MemoryGovernor.cpp`, `MemoryPlan.cpp`, `RuntimeResources.mm`, `Bootstrap.mm` | fixed 17.996 GB startup plan, guard | phase-aware prefill/decode validation, decode cap 18.75 GB, post-prefill growth, reclaim accounting, `/status` fields |
| `runtime/engine/NativeArguments.cpp` | existing flags | `SPLASH_EXPERT_L2_SLOTS`, `SPLASH_EXPERT_L2_PROTECT`, `SPLASH_EXPERT_PREFILL_FREE`, `SPLASH_EXPERT_OVERLAP` |
| `dev/tests/engine/expert_store_test.mm`, new `expert_l2_test`, `expert_policy_test.cpp`, `verify_budget_test.cpp` | existing CPU tests | two-tier, no-copy L2 hit, staging/repack miss, lease, protection, prefill free, phase budget, overlap, fail-first |
| `runtime/model/ExpertStoreTrace`/`DecodeTrace` | 512 MiB bounded trace | 2 GiB or streaming, real predictor records, completeness markers |
| `tools/iq3_*` (Splash/Kaplumba) | capture/replay | per-context, real T4/80/70, group physical bytes, window/burn analysis |

Kaplumba spec/evidence:

| Path | Purpose |
|---|---|
| `spec/splash-iq3-sustained-42-47tps/{spec,plan,tasks,implementation_notes}.md` | this spec |
| `spec/splash-iq3-sustained-42-47tps/evidence/` | device curve, traces, replays, live receipts, reviews |
| `spec/splash-iq3-sustained-42-47tps/tools/` | extent harness, replay/cluster/window tools with tests |
| `spec/splash-iq3-sustained-42-47tps/reviews/` | Codex/Terra and Gemini/agy critiques |

## 7. Interfaces and formats

- `ExpertStoreOptions`: add `l2Slots`, `l2ProtectFraction`, `prefillFree`,
  `overlapBudgetBytes`, `overlapDeadlineUs`. Preserve all existing behavior
  when unset (single-tier, 9,200 MiB) so the parent profile remains a control.
- `/status` additions: `expert_cache.l1_slots_per_block`, `l2_slots`,
  `l1_bytes`, `l2_bytes`, `l2_hits`, `l2_evictions`, `protected_slots`,
  `demand_reads`, `causal_reads`, `speculative_reads`, `physical_bytes`,
  `useful_prefetch_bytes`, `unused_prefetch_bytes`, `prefill_freed_bytes`,
  `reclaim_bytes`, `engine_startup_budget_bytes`, `engine_decode_budget_bytes`,
  `prefill_peak_bytes`, `decode_peak_bytes`, `in_flight_bytes`,
  `deadline_misses`, `exposed_gap_ms`, `group_physical_bytes`, `partner_use`.
- `SlotMap`: per block, up to 60 entries `{expert, layout, slot, lease,
  generation}`. The kernel interface receives the global arena view and this
  map; no per-block private payload.
- Group manifest: header `{magic, version, target_quant_id, model_sha256,
  block_count, group_count, physical_bytes}`; per group `{block, layout,
  expert_a, expert_b, offset, bytes, sha256_a, sha256_b}`; payload area of
  4.2 MB payload groups, no artificial padding. The loader rejects a manifest
  whose quant identity, model hash or payload hash differs. The group is a
  source-read unit; the destination staging/GPU repack remains.
- Trace: add `real_predictor`, `causal_read`, `speculative_read`, `l2_hit`,
  `l2_evict`, `protected`, `deadline_miss`, `slot_lease`, `physical_bytes`
  events; keep the existing route/slot/token/cycle reconciliation.

## 8. Sequencing and dependencies

**Stage 0 — review, device, memory, traces.**

- T0.0 external review; reviews are in `reviews/`; triage and refine.
- T0.1 commit the parent's uncommitted T7.3af.2, extent-sweep, spatial-locality,
  victim/two-tier/lookahead evidence and tools; move prototypes out of
  `scratch/` with tests. Bookkeeping, not a speed claim.
- T0.2 external SSD extent gate. Measure the 2.1 MB ladder (3,500/3,400/3,584)
  and the 4.2 MB group rate, plus a mixed GPU-busy point. If the device is
  absent, stop and report; no 42/47 claim is possible.
- T0.3 memory audit and reclaim inventory, including the 17.996 GB startup
  budget, the 18.75 GB decode cap, the 18.790 GB OS cap and the 19.327 GB guard.
  No model.
- T0.4 raise/stream the trace cap, add real predictor records, prepare the
  context and 4,096-burn harness.
- T0.5 capture 128/1k/4k/7,168-prompt traces, greedy/sampled, ≥1,024 outputs,
  plus the 8,192-prompt + 1-token max-prefill run.
- T0.6 real-predictor two-tier replay (T4 and 80/70); synthetic bound as control;
  LRU/ARC sensitivity; per-window demand.
- T0.7 co-occurrence clustering and group physical-byte replay.

**Stage A — 42 floor (must ship independently of the group model).**

- T1.1 global per-layout slot pool, no-copy L2 hit, staging/repack on SSD miss,
  lease-aware eviction; CPU tests.
- T1.2 kernel slot-map interface; no fixed per-block payload partition.
- T1.3 L2 replacement + protected epoch + real T4 wiring; CPU tests.
- T1.4 phase-aware `MemoryPlan` (prefill ≤17.996, decode ≤18.75), prefill
  release, post-prefill L2 growth; fail-first tests.
- T1.5 reclaim 0.55/0.75/0.95 GB safely; for 3,584, prove 0.95 GB total
  (0.924 GB identified reserves + ~0.026 GB additional) or measure and report
  the smaller remaining margin; use-after-free and max-context tests.
- T1.6 overlap read pipeline: causal layer-ahead demand, speculative next-cycle
  only, deadlines, demand priority, physical-byte accounting.
- T1.7 status/trace counters, including phase budgets and physical bytes.
- T1.8 live 128-token screen at 60/3,500 vs 9,200 MiB control; exactness and
  footprint; native status. Gate, not acceptance.
- T1.9 1,024-token C0/C1, greedy + sampled, rolling windows; 42 floor.
- T1.10 4,096/7,168-prompt context runs; C3 is 8,192 total; 42 floor.
- T1.11 42 acceptance: all eight C cells plus B0/B1 4,096-token burns; three
  repeats; per-run minimum and median; exactness and memory.

**Stage B — 47 target (conditional).**

- T2.1 real improved predictor/group model offline; gate real ≥80/70 or demand
  ≤13.2 GB; held-out prompts and long contexts.
- T2.2 60/3,584 memory fit: 0.95 GB total reclaim (0.924 GB reserves + ~0.026
  GB additional), or equivalent measured savings that provide the same
  headroom; live load and footprint at 8k context.
- T2.3 group repack only if the 2.1 MB rate fails; total physical group bytes
  gate (≤13.62 GB for 47; useful ≤11.35 at 1.2×); manifest/loader/tests.
- T2.4 live 128-token screen at 60/3,584; exactness and memory.
- T2.5 1,024-token + context matrix; 47 target and eight-cell median. If 47 is
  memory/device/predictor-blocked, publish the measured ceiling and keep 42.

**Stage C — delivery.**

- T3.1 chat/WebUI integration, exact commands, raw evidence.
- T3.2 final acceptance report with all gates, negative results and retractions.

Dependencies: T0.2 gates Stage A/B; T0.3 gates T1.4/T1.5/T2.2; T1.1 gates
T1.2–T1.11; Stage B must not block Stage A. The 42 path uses the real T4
predictor and the **60/3,500** profile (3,400/3,584 are rate/memory fallbacks).
The 47 path uses **60/3,584 only**: real T4 at ≥5.05 GB/s or real 80/70 at
≥4.90 GB/s. The 3,500 + predictor route is not a 47 path (46.17 tok/s at 5 GB/s).

## 9. Requirement → task mapping

| Requirement | Tasks |
|---|---|
| Review/consistency | T0.0 |
| R1 identity | T0.1, T0.2, T3.1 |
| R2 sustained measurement | T0.4, T0.5, T1.9, T1.10, T1.11, T2.5 |
| R3 exactness | T1.1–T1.3, T1.8–T1.11, T2.4, T3.2 |
| R4 memory/swap | T0.3, T1.4, T1.5, T2.2 |
| R5 cache/no-copy | T1.1–T1.3 |
| R6 overlap/causality | T1.6, T1.7, T1.9–T1.11 |
| R7 read rate/group | T0.2, T0.6, T0.7, T2.1, T2.3 |
| R8 contexts/traces | T0.4, T0.5, T1.9, T1.10, T1.11, T2.5 |
| R9 acceptance matrix | T1.9–T1.11, T2.5, T3.2 |
| R10 delivery | T3.1–T3.2 |

## 10. Risks and fallbacks

1. **5 GB/s at 2.1 MB is unverified (top risk).** The device is absent. The
   42 ladder is 3,500 ≥4.85, 3,400 ≥5.00, 3,584 ≥4.53 GB/s; 47 needs 3,584 +
   real T4 ≥5.05 or real 80/70 ≥4.90. If none passes, the group path must meet
   the total physical-byte gate or 42/47 stop with a measured reason.
2. **Global slot refactor.** The kernel slot-map change touches `ExpertStore`
   and `ops::MoE`; lease/generation bugs can corrupt experts. The L2 hit is
   copy-free, but an SSD miss still reads staging and GPU-repacks into
   projection planes; the per-layout arenas must stay below the 14.302 GB
   single-buffer limit. Fail-first lease/eviction/repack tests and a single-tier
   control are mandatory.
3. **L2 protection and the synthetic predictor.** T4 precision is 54.75%; the
   61.5/54.75 replay samples actual next-cycle routes and invents false
   positives. It is an optimistic bound. Replay the real predictor records;
   cap the protected fraction, rank by confidence, and disable protection if it
   regresses.
4. **Memory at 8k context.** The 17.5 GiB cap is tight. 3,500 needs 0.75 GB and
   fits the reserves; 3,584's 0.95 GB total target is 0.924 GB of reserves plus
   ~0.026 GB additional. With only the reserves, the projection is 18.663 GB,
   0.087 GB below the decode cap; 47 needs a measured peak with demonstrated
   headroom. The 42 path uses 3,500, not 3,400.
5. **Engine phase budget.** The startup hard budget is 17.996 GB; a 13.188+ GB
   arena plus prefill cannot start under it. The decode plan must be validated
   separately at 18.75 GB, below the 17.5 GiB OS cap, with the 18 GiB guard
   still live. The 10,500 MiB refusal is the warning.
6. **Copy overhead.** A copy-based L2 is likely too slow; do not hide it in the
   overhead budget. Measure the copy bytes. The L2 hit must be a slot claim.
7. **Host overlap causality.** Only speculative next-cycle reads are available
   during the current cycle; demand reads follow the router. A wrong prefetch
   must never delay demand and its physical bytes must be counted.
8. **Sampled mode.** The sampled path is slower and the T7.4c guard must remain.
   42 is required for sampled; 47 is best-effort where the gates permit.
9. **Trace cap/memory.** A 1k+ trace can exceed 512 MiB; stream it or raise the
   cap without violating the guard. The real predictor records must be captured.
10. **Group repack economics.** A 4.2 MB group filling two 2.1 MB slots is 2.0×
    amplified if one expert is unused. At 1.2×, the useful demand must be
    ≤11.35 GB for 47; the current 13.3 GB requires a ≥15% reduction. The
    3,500 + 80/70 route is withdrawn. The group is conditional, not a rescue.
11. **C3 context.** 8,192 prompt + 1,024 generation exceeds the 8,192-token
    total limit. C3 is 7,168 + 1,024; the 8,192 + 1 run is max-prefill only.
12. **47 is not guaranteed at 8k.** If the compute envelope is <48.5, 47 is not
    required there; report the ceiling and keep 42.

## 11. Test strategy (fail-first is mandatory)

For every new branch, write the test, sabotage the branch, run the test, record
the exact failure, restore, and rerun. Minimum set:

- Global slot claim: an L2 hit must not copy payload; an SSD miss must use
  staging/repack. Sabotage the map and assert a wrong expert or copy counter.
- L2 eviction: a leased/in-flight slot cannot be evicted; sabotage the lease
  check and assert failure.
- Protection: a protected slot survives an unrelated miss; sabotage the
  protected bitmap and assert eviction.
- Prefill free: the L2 cannot grow before the prefill scratch is released;
  sabotage the order and assert a guard/allocation failure.
- Phase budget: prefill >17.996 GB or decode >18.75 GB must be refused;
  sabotage the phase boundary and assert the 10,500 MiB-style refusal.
- Reclaim: freeing a live buffer must fail; each reclaimed buffer has a
  use-after-free test; 3,584 must record whether it met the 0.95 GB total
  target or has only the 0.924 GB reserve estimate, and require a measured peak
  with headroom before accepting 47.
- Overlap: a late speculative read must not block demand; sabotage demand
  priority and assert the demand wait; charge speculative physical bytes.
- Exactness: wrong predictor/group/L2 state must not change emitted IDs;
  disable the feature and compare.
- Real predictor: synthetic coverage must not be accepted as a T4 measurement;
  sabotage a prediction record and assert the replay detects it.
- Context: 7,168 + 1,024 ≤8,192; a 8,192 + 1,024 request must be rejected;
  the 8,192 + 1 max-prefill run is allowed.
- Group: wrong payload hash/quant identity is rejected; partner-use and total
  physical bytes are charged; one-used-of-two shows 2.0× amplification.
- Sustained: rolling windows and the 4,096 burn are checked; a 24 s run alone
  cannot pass.

## 12. External review

Reviews completed 2026-11-02; both are under `reviews/`:

- Terra/Codex (`gpt-6.1-terra`, read-only) — verdict: neither 42 nor 47 is
  established; 42 is narrow at 4.85; 47 fails at 4.85; the predictor replay is
  synthetic; the engine budget and C3 context are wrong.
- Gemini 3.8 Flash (`agy`, plan mode) — verdict: 42 conditional/high risk; 47
  unproven; 3,500 + 80/70 is false; the engine 17.996 GB startup budget blocks
  the arena; group repack economics are bad unless physical bytes drop.

The P0 corrections are incorporated in `spec.md`, this plan and `tasks.md`.
The reviews' "neither established" verdict is accepted: **42 is the committed
floor; 47 is the conditional target.** Further review should happen only after
T0.2 (device) and T0.6 (real predictor) produce measured data. Neither reviewer
ran the model or edited the worktree.
