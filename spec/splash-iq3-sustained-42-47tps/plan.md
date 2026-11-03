# Plan: sustained 42 tok/s floor, 47 tok/s target

Parent spec: [`../splash-iq3-expert-prefetch-50tps/`](../splash-iq3-expert-prefetch-50tps/).
This plan implements [`spec.md`](spec.md). It does not restate the parent's
correctness contract; it assumes it.

## 1. Baseline and target physics

Measured current profile: 9,200 MiB expert cache, 86 slots/block, `F_NOCACHE=1`,
isolated blocks, DFlash/refit8, INT8 KV/FP32 state, 8 ahead readers, 11.0–11.5
tok/s. The trace-derived zero-host-gap envelope is 2.642 s per 128 outputs
(48.44 tok/s). The gap is exposed host/read time, not GPU compute.

The user directed that planning assume **4.8 GB/s** for the internal AP0512Z
and that the separate extent sweep be cancelled. This is an assumption, not a
new measurement; historical ~4.1 GB/s at ~2.1 MB remains recorded. Decode wall
is `max(compute_envelope, physical_bytes / 4.8)` plus unhidden overhead. The
128-token paired trace gives these **synthetic 61.5/54.75 retention bounds**:

| Profile | Cache | Synthetic demand | Read wall at 4.8 GB/s | Allowed overhead at 4.8 GB/s (42 / 47) | Status |
|---|---:|---:|---:|---:|---|
| 60/3,400 | 13.188 GB | 14.729 GB | 3.069 s | fails / fails | 42 fails at assumed rate |
| 60/3,500 | 13.398 GB | 14.154 GB | 2.949 s | 3.4% / fails | 42 borderline |
| 60/3,500 + 80/70 | 13.398 GB | 13.862 GB | 2.888 s | 5.5% / fails | withdrawn for 47 |
| 60/3,584 | 13.574 GB | 13.325 GB | 2.776 s | 9.8% / fails | 42 speed fallback; 47 fails |
| 60/3,584 + 80/70 | 13.574 GB | 12.944 GB | 2.697 s | 13.0% / 1.0% | synthetic only; ≤0.97% overhead needed for 47 |
| 60/3,584 + 90/80 | 13.574 GB | 12.821 GB | 2.671 s | 14.1% / 2.0% | synthetic only |
| 60/3,584 oracle | 13.574 GB | 12.789 GB | 2.664 s | 14.4% / 2.2% | bound only |

Allowed overhead in the last column is `target wall / max(compute envelope,
read wall) - 1`; a negative value means the profile already misses that target
before additional overhead.

At the assumed 4.8 GB/s, the 42 floor is speed-feasible on 60/3,500 only if
unhidden overhead stays ≤3.34%; 60/3,584 has more speed margin but fails the
current memory projection. The T4 60/3,584 demand misses 47 before overhead.
The synthetic 80/70 case leaves only ~0.97% overhead room for 47. The synthetic
replay samples actual next-cycle routes and
invents false positives; it is a bound, not the T4 measurement. The real
predictor replay (T0.6b) must reproduce it before 42/47 are claimed. All numbers
are projections from one 128-token trace; final acceptance uses native decode
timing over ≥1,024 tokens at 1k/4k/8k contexts.

## Immediate user milestone: 15 tok/s

Do not stop implementation until the spec's interim 15 tok/s gate passes. A
trace-off native screen on 2026-11-02 reached 11.7253 tok/s once; warm screens
for ARC/DFlash and launch-time alternatives were 10.88–11.49 tok/s. LRU, wide
prior, four/sixteen ahead readers, shared pools and read-ahead off did not
produce a reliable gain. The complete receipts are in
[`evidence/15tps-screen-20261102/`](evidence/15tps-screen-20261102/).

The same-capacity cache replay is also negative for the 15 path: at 4,128 total
logical slots, 86 per-block slots estimates 30.853 GB demand, while 60 per block
plus a global 1,248-slot L2 estimates 31.269 GB; 68–80 L1 slots with the
remaining slots in L2 are also worse. These are synthetic logical-byte replays,
not live measurements. Larger cache profiles are blocked by the exact memory
gate, so do not integrate an L2 policy that only adds metadata and cannot
reduce demand.

The build-time 4-row physical target-verify attempt was rejected at the Metal
compile gate: Apple MPP does not support the width-4 descriptor and GDN assumes
eight simdgroups. The experiment was reverted; do not retry by changing only a
row-count macro. One-setting screens also found `bounded:6`/limit6 at 10.4229
tok/s and `verify_rows=all` at 8.1432, below the 11.7253 baseline. The current
code task is to reduce exposed expert-read stalls without changing cache size or
Metal math. The concise short prompt stopped naturally at 804 tokens in the
width-8 baseline, so it cannot qualify for the 15 tok/s gate; use the frozen
long-output prompt at `evidence/prompts/15tps-long-output.txt`, request 1,536,
and require at least 1,024 actual generated tokens. A 9,800M launch was refused
at 8,192 context with a 236.29 MiB minimum-budget deficit; larger cache work
requires measured post-prefill growth and a passing physical-footprint gate. No
15 tok/s claim comes from the 128-token screen.

## 2. Architecture

### 2.1 One global slot arena, two policy tiers

The current `ExpertStore` allocates per-layout arenas, each partitioned into
per-block/size pools (`Impl::Size`, `SlotRecycler`). A literal two-tier design
with a separate L2 buffer would copy 2.1 MB on every promotion: 13.4k L2 hits ×
2.1 MB ≈ 28 GB per 128 outputs, plus ~43 GB on insertion. That is ~0.3–0.5 s of
unified-memory traffic and would consume the whole 47 overhead budget. Reject
that design.

Use **one global slot arena per layout** with a global slot pool:

- `slotsTotal(layout) = 2,880 L1 target slots + 3,584 L2 slots` (logical; exact
  provisional per-layout bytes and counts are in the T0.3b sizing report).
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
2.1 MB slot is a source-extent proxy. The source-geometry calculator now gives
exact aligned arena bytes for the provisional block-weighted distribution; the
runtime's final per-layout slot distribution must still match or update that
report before a cache profile is fixed.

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

- The current engine startup hard budget is 17.996 GB, not 18 GiB; the
  10,500 MiB startup refusal is recorded in the parent evidence. `MemoryPlan`
  and `MemoryGovernor` must validate prefill (≤17.996 GB) and decode (proposed
  ≤18.75 GB) phases separately while the 17.5 GiB OS cap and live 18 GiB guard
  remain active.
- The prefill scratch is 1.988 GB, but `Qwen4Steps` and `PrefillArena` currently
  retain their buffers and expose no release/restore API. The persistent chat
  runtime needs scratch again for later prompts. A safe implementation must
  restore/recreate buffers, reinitialize RoPE/counters/zeros, rebuild views,
  update runtime memory reporting, and prove no GPU command still owns them.
  Do not count the scratch as reclaimed until the full lifecycle is implemented
  and measured.
- T1.4a isolates the `Qwen4Steps` part of that lifecycle: release its prefill
  buffer only after a completed prompt command has finished, then allocate it
  lazily before the next prefill and reinitialize its zeroed scratch. Partial
  prompts keep the buffer. `allocatedScratchBytes()` and runtime memory
  reporting must show the released/reallocated size. This frees only the
  `Qwen4Steps` allocation; it does not claim the full 1.988 GB until
  `PrefillArena` is handled by T1.4b.
- The 9,200 MiB baseline measured 17,287,516,552 B `phys_footprint`, an
  8,669,642,752 B expert arena and 880,803,840 B expert staging buffer. The
  source-geometry calculator reproduces the current arena and gives exact
  provisional target allocations of 13,187,235,840 / 13,396,606,976 /
  13,573,210,112 B for 3,400/3,500/3,584 L2 slots. After assuming full prefill
  release, projections are 19.817/20.026/20.203 GB, already above both proposed
  decode and OS caps. With estimated max-context growth they reach
  20.017/20.226/20.403 GB. Full data is in `evidence/t0.3-memory/layout-report.md`.
- The old 0.55/0.75/0.95 GB reclaim targets are withdrawn. Pipeline/runtime
  reserves are budget bounds, not buffers; state staging is physically
  allocated and used by file-backed state writes. `MemoryAudit` verifies these
  distinctions. Any savings must identify actual owned allocations and be
  demonstrated in `phys_footprint`; do not infer freeable bytes from reserves.
- T0.3a source audit and T0.3b exact sizing are recorded under
  `evidence/t0.3-memory/`. No safe physical savings currently close the
  1.2–1.6 GB max-context gap. Stage A cache work is blocked until a smaller
  cache profile or verified allocation change passes a revised replay. Keep
  the live 18 GiB guard on.

### 2.4 Host/SSD overlap and causality

- Extend the shared `SsdReaders` queue with exact per-task byte counts,
  deadlines and demand/speculative priority. The in-flight byte limit must be
  enforced across the shared pool, not separately per batch. Every caller that
  submits SSD reads must provide its byte count: `ExpertStore`,
  `SparseRowStore`, `KvBlockCache` and `KvHistoryStream`.
- Split implementation into T1.6c1 (scheduler core and CPU tests) and T1.6c2
  (wire every reader callsite and validate causality). The core must preserve
  existing behavior until a caller opts into metadata; c1 alone is not a
  runtime read-budget claim.
- Demand batches take priority over queued speculative work. A `pread` already
  executing cannot be canceled safely; the scheduler must account for its
  bytes until completion, stop admitting speculation, and report any demand
  deadline miss. Do not claim zero demand wait behind work already in flight.
- Configure a demand byte reserve at least as large as the largest single
  demand task from the wired callers. Speculative admissions may use only the
  remainder; reject a configuration where a demand task cannot fit in the full
  budget. This makes demand admission possible while speculative reads are
  active without claiming that active `pread`s can be interrupted.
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

Only if replay and native runs show the per-expert path cannot meet a target:

- Build a co-occurrence graph per block from the 128-token and 1k/4k/8k traces.
  Weight edges by co-routing within the same and next cycle. Cluster within
  layout; group size 2 experts (4.2 MB payload) or 7 projection rows (5.04 MB).
  No artificial padding: the physical group extent is the payload.
- The group is a **source-read** unit, not a larger cache line. A 4.2 MB group
  fills two expert slots; the existing staging/GPU repack into projection planes
  remains. If only one of the two experts is used, the source amplification is
  2.0×, not 1.0×.
- Offline replay first: group pair, group hit rate, **total physical group
  bytes** including amplification, speculation and retries. At the assumed
  4.8 GB/s, conservative screens including the full overhead allowance are
  14.13 GB for 42 and 12.81 GB for 47 per 128 outputs. At 1.2× amplification,
  useful demand must be ≤11.78 GB for 42 and ≤10.68 GB for 47. The current
  60/3,584 synthetic demand is 13.3 GB, so the group cache needs about a 20%
  useful-demand reduction for 47; otherwise reject it.
- The 3,500 + 80/70 route was rejected at the historical 5 GB/s comparison
  (13.862 GB = 46.17 tok/s); current planning assumes 4.8 GB/s, where that
  route is slower still.
- Sidecar format: magic/version, target quant identity, model hash, per-block
  group table `{layout, expert_a, expert_b, offset, bytes, sha256_a, sha256_b}`,
  and a payload area of contiguous 4.2 MB groups. Every expert payload is
  copied byte-for-byte; no re-quantization. The loader validates hashes and
  falls back to the original file if the sidecar is absent.
- The sidecar needs ~55 GB on the internal SSD and does not modify the original
  shards. The last recorded free-space reading is 40.45 GB, so grouped repack is
  currently blocked. Reopen this task only if a fresh capacity check proves the
  internal SSD can hold the sidecar, build workspace, and original model
  together. Do not use an external drive. If the group gate fails or cannot fit,
  the per-expert path must pass in native acceptance using the 4.8 GB/s planning
  assumption; otherwise the target is
  blocked.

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

| Item | Measured current 9,200 MiB | 60/3,400 exact | 60/3,500 exact | 60/3,584 exact | Notes |
|---|---:|---:|---:|---:|---|
| Expert arena | 8.670 GB | 13.187 GB | 13.397 GB | 13.573 GB | exact source geometry, provisional L2 distribution |
| Arena delta | — | +4.518 GB | +4.727 GB | +4.904 GB | replace arena only; fixed/staging remains |
| Expert staging | 0.881 GB | 0.881 GB | 0.881 GB | 0.881 GB | same measured staging assumed; do not double-count in `target_weights_bytes` |
| Prefill scratch | 1.988 GB | assumed freed | assumed freed | assumed freed | release/restore not implemented |
| Footprint after assumed release | 17.288 GB | 19.817 GB | 20.026 GB | 20.203 GB | matched measured process baseline + arena delta − prefill |
| Estimated +0.2 GB max-context KV/state | — | 20.017 GB | 20.226 GB | 20.403 GB | estimate only; measure live |
| Excess over 17.5 GiB OS cap | — | +1.226 GB | +1.436 GB | +1.612 GB | at max context estimate; profiles currently fail projection |

The 0.2 GB max-context term is unverified. Exact byte totals and provisional
per-layout slot distributions are in `evidence/t0.3-memory/layout-report.json`.
The projection does not add ExpertStore staging or `target_weights_bytes`
again. The old reclaim sum is invalid: 0.268 GB pipeline + 0.537 GB runtime
overhead are accounting reserves, and the 0.119 GB state staging is live
storage. No profile is memory-approved. The **recommended 42 profile remains
3,500 only as a throughput hypothesis**; all cache profiles need a smaller
replayed capacity or verified physical savings. 3,400 and 3,584 are not proven
memory fallbacks. The 47 profile remains 3,584 only; 3,500 + 80/70 is 13.862
GB = 46.17 tok/s at 5 GB/s and is not a 47 substitute.

## 5. Measurement and trace plan

- Trace sinks write records to disk as they are produced. T0.4 raises the
  configurable limit to 4 GiB while leaving defaults unchanged, and stress
  tests one million records with a clean completion marker. T0.5b must choose an
  explicit limit for each live capture and verify counts, end markers and zero
  truncation; the stress test does not prove that a full capture fits.
- Use the T0.5a validator on each output file before replay. It accepts the
  current plain and gzip JSONL schemas and streams large compressed traces;
  same-process PID matching is T0.5c; cross-file token/cycle reconciliation
  and full live capture remain T0.5b.
- Capture per context tier (128/1,024/4,096/7,168 prompt), per mode
  (greedy/sampled), ≥1,024 outputs: paired slot events, MoE routes, **real
  predictor records**, token IDs, decode cycles, status before/after, footprint,
  swap and physical I/O. The 7,168-prompt cell is 8,192 total with generation;
  the 8,192-prompt + 1-token run is a separate max-prefill/memory test.
  Set `SPLASH_EXPERT_SLOT_TRACE_LIMIT_BYTES`, `SPLASH_MOE_TRACE_LIMIT_BYTES`,
  `SPLASH_EXPERT_PREDICTOR_TRACE_LIMIT_BYTES` and
  `SPLASH_DECODE_TRACE_LIMIT_BYTES` explicitly for each output file.
- Capture a 4,096-token continuous burn for C0 and C1 (greedy) to expose thermal
  throttling and slow degradation. A 24 s run is not a sustained proof.
- New offline replay `tools/iq3_two_tier_replay.rb` (extend the prototype):
  per-context demand, L1/L2 profiles, **real T4**, **real 80/70**, oracle, group
  physical bytes, per-window demand, projected wall at the 4.8 GB/s planning
  assumption. The
  synthetic 61.5/54.75 replay is a control, not the predictor measurement.
- Replay both LRU and ARC for L2 (the engine policy is not plain LRU); report
  the sensitivity.
- Live harness: interleaved A/B, native `/status` request deltas, `/usr/bin/time
  -l`, `vm.swapusage`, disk0/physical-I/O counter, device temperature, cold and
  warm runs. No synchronous device sampling inside the scored request.
  Rolling 256-token windows with 50% overlap, plus the 4,096 burn.
- Acceptance tooling: `tools/iq3_acceptance_matrix.rb` consumes status-capture
  and window-audit receipts, validates the required context/mode cells and
  repeat counts, and reports floor/target results without replacing native
  `/status` measurements.
- The 128-token screen is a gate only. Acceptance is ≥1,024 tokens, with all
  cells and both burns meeting the 42 floor.

## 6. File/module touchpoints

Splash worktree (`/private/tmp/splash-s2-integrated`, new worktree/build dir):

| File | Current behavior | Intended change |
|---|---|---|
| `runtime/model/ExpertStore.hpp/.cpp` | per-layout/per-block arenas, `SlotRecycler`, `prepareCandidatePrefetch`/`publishCandidatePrefetch`, `addPrefetch` | global per-layout slot pool, per-block slot maps, L2 occupancy, no-copy L2 hit, protected epoch, global leases, new counters; SSD miss keeps staging/GPU repack |
| `runtime/model/ExpertStore.hpp/.cpp` | constructor calculates actual pools during allocation | T0.3c pure `planCapacity`: exact fixed/staging/table bytes, pool membership, slots, and aligned arena bytes without allocating |
| `runtime/model/SlotRecycler.hpp` | per-size slot recycling | global slot indices/generations; lease-aware eviction |
| `runtime/model/ExpertCachePolicy.hpp` | ARC/LRU per pool | L1 victim policy + global L2 LRU/ARC sensitivity + protection |
| `runtime/model/ExpertReadAhead.hpp` | bounded candidate groups | distinguish causal demand from speculative reads and provide exact task sizes/deadlines |
| `runtime/model/ExpertReadSchedule.hpp` | — | CPU-only admission policy for byte budgets, deadlines, priorities and cancellation |
| `runtime/model/ExpertPredictor.cpp/.hpp` | T4 predictor | real predictor records; optional group/transition head; protected-set output |
| `runtime/model/Runtime.cpp` | decode loop, host steps, verify | causal layer-ahead demand issue, speculative next-cycle issue, slot-map publication, no demand starvation |
| `runtime/model/Qwen4Steps.cpp`, `Qwen4ExpTarget.cpp`, `QwenTarget.hpp`, `Runtime.cpp` | persistent target prefill scratch | T1.4a: release after completed prompt, lazy reallocation for later prompts, safe async lifetime |
| `runtime/model/RuntimeArenas.hpp`, `Runtime.cpp` | persistent shared prefill arena and views | T1.4b: release/restore lifecycle, view rebuild and RoPE/counter/zero reinitialization |
| `runtime/model/WeightSource.cpp` | `F_NOCACHE`, `pread` extents | group extents, manifest validation, physical-byte stats |
| `runtime/model/SsdReaders.hpp/.cpp` | shared worker pool/QoS; task count only | per-task bytes/deadlines/priority, one global in-flight byte cap, demand queue priority, completion accounting, caller-assisted finish through the same admission path |
| `runtime/model/SsdReadRequests.hpp` | — | shared exact-byte task construction, tunable default deadlines and per-index completion checks |
| `runtime/model/SparseRowStore.cpp`, `KvBlockCache.cpp`, `KvHistoryStream.cpp`, `KvPageTier.hpp`, `runtime/engine/RuntimeResources.mm` | shared SSD reader callers and sole `SsdReaders` construction | submit exact byte counts/deadlines for expert, KV, state and page-tier reads; configure the shared budget and reserve (at least the largest demand extent) |
| `runtime/engine/MemoryGovernor.cpp`, `MemoryPlan.cpp`, `MemoryAudit.cpp`, `RuntimeResources.mm`, `Bootstrap.mm` | fixed 17.996 GB startup plan, budget reserves, guard | phase-aware validation, physical allocation accounting, safe release/reuse admission, correct `/status` after scratch restoration |
| `runtime/engine/NativeArguments.cpp` | existing flags | `SPLASH_EXPERT_L2_SLOTS`, `SPLASH_EXPERT_L2_PROTECT`, `SPLASH_EXPERT_PREFILL_FREE`, `SPLASH_EXPERT_OVERLAP` |
| `dev/tests/engine/expert_store_test.mm`, new `expert_l2_test`, `expert_policy_test.cpp`, `verify_budget_test.cpp` | existing CPU tests | two-tier, no-copy L2 hit, staging/repack miss, lease, protection, prefill free, phase budget, overlap, fail-first |
| `runtime/BoundedTrace.hpp`, `runtime/model/ExpertStore.cpp`, `DecodeTrace.hpp`, `runtime/ops/MoeTrace.hpp` | bounded file traces; slot trace defaults to 512 MiB | shared 4 GiB configured maximum, defaults unchanged, footer reserve, slot begin PID, and completeness checks |
| `tools/iq3_*` (Splash/Kaplumba) | capture/replay | per-context, real T4/80/70, exact per-layout cache allocation, group physical bytes, window/burn analysis |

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
  `phase_memory.shared_prefill_release_reported_bytes`,
  `shared_prefill_release_reported_valid`, and `shared_prefill_release_reports`
  report only the shared arena's runtime-owned release event. These fields are
  distinct from OS phase-footprint observations and must not make
  `phase_memory.observations_valid` true by themselves.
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
- T0.2a harden and test the extent benchmark harness with temporary files;
  no device is needed for parser, boundary and short-read checks.
- T0.2b internal AP0512Z extent benchmark was **waived by the user**. Use
  4.8 GB/s for planning only; do not run a new extent or mixed-GPU benchmark and
  do not call the assumption a measurement. Historical size-specific results
  remain context. Native `/status` decode acceptance is the performance gate.
- T0.3a source/accounting pre-audit (completed): distinguish physical buffers
  from budget reserves and document matched-profile baseline/delta arithmetic.
- T0.3b exact sizing and physical-savings inventory (completed, negative
  gate): exact source-geometry sizing shows the profiles exceed the projected
  OS cap by 1.2–1.6 GB at max context. The inspected reserves are not buffers;
  the staging buffers are live; and prefill release/restore is not implemented.
  No credible closure path was identified. Stage A memory work remains blocked
  until the cache profile or allocation plan changes and is replayed.
- T0.3c read-only exact capacity planner (completed in Splash commit
  `51bb2c1`): factor the constructor's sizing rules into a no-allocation API
  that reports exact per-pool bytes and buffer-cap splits. The constructor
  consumes the same sizing helper. Focused capacity and isolated-geometry tests
  pass; no allocation changed and the failed L2 memory gate stays closed.
- T0.3d constructor/planner parity test (completed in Splash integrated commit
  `cdd2018`): compare planned capacity with constructed-store stats and actual
  Metal arena sizes in synthetic shared/isolated fixtures; no model or profile
  change.
- T0.3e joins exact per-layout arena sizing with two-tier replay over smaller
  L2 capacities. It produces a memory/read-demand Pareto curve; short or
  synthetic outcomes stay exploratory until real same-process context traces
  are available.
- T0.3f searches exact per-layout capacities against the corrected memory
  model. It must not count `MemoryPlan` reserve fields as freed allocations or
  silently treat the estimated 8k KV/state delta as measured. Output identifies
  the largest arithmetic fit under explicit assumptions, or an explicit no-fit
  result; it does not approve a live profile.
- T0.3g searches the exact per-layout L2 slot allocation under the best
  arithmetic-fit byte budget and replays the paired route trace using each
  layout's real expert byte size. The current uniform-slot replay is a proxy;
  the optimizer must report its assumptions and keep the 128-token result
  exploratory. It may identify a better small-cache profile, but cannot reopen
  the memory gate without real context traces and physical-footprint evidence.
- T0.4 raise the configurable trace maximum to 4 GiB and stress-test file
  streaming and completion markers; defaults stay unchanged.
- T0.5a offline trace validator (completed): check current real trace files
  against their begin/end counts and truncation markers.
- T0.5b1 slot PID writer (completed in Splash commit `fe1db30`): route and slot
  begin markers now carry the positive process PID; synthetic trace test and
  PID-zero fail-first pass.
- T0.5b2 capture context traces and burns with explicit per-trace limits and
  real predictor records. This live capture remains pending.
- T0.5c same-process trace-pair validator (completed in Kaplumba commit
  `992c14c8`): validates each file and rejects missing/mismatched PIDs; old
  slot traces without PID are intentionally rejected in pair mode.
- T0.6a isolated two-tier replay tool (completed): real trace cross-check plus
  explicitly labeled synthetic predictor mode. T0.6b adds real-event parsing
  and association; T0.6c still needs a captured trace to produce real T4
  results.
- T0.6b actual predictor parser/join (completed): validate
  `shadow_prediction` against target MoE routes and timestamps using exact row
  contexts; schema-faithful fixtures cover failures. T0.6c replays captured
  real predictor records when the full T0.5b traces exist; synthetic bound as
  control; LRU/ARC sensitivity; per-window demand.
- T0.7a offline layout-aware grouping tool (completed): parse current slot
  traces and estimate partner use/uncached source-read amplification.
- T0.7b grouped-source replay tool (completed): full unpadded pair bytes on a
  miss, group reuse and partner use. Current short-trace estimate exceeds both
  budgets and is exploratory; it omits L1 reservations/speculation/retries.
- T0.7c tiered group replay (completed): per-block L1 plus global L2; full,
  unpadded group bytes on a source miss; zero-copy tier changes. T0.7d runs the
  group analysis on complete context traces and models total physical bytes,
  including speculation and retries.
- T0.7d1 full-trace physical-byte gate tool and synthetic failure tests
  (completed/tightened in Kaplumba commit `717dcfc7`); it enforces the exact
  three L2 profiles and all 48 L1 reservations. T0.7d2 runs it on complete held-out
  context traces after T0.5b2. The tool is ready before the evidence exists;
  the speed gate cannot pass without those real traces.

**Stage A — intended 42 floor (memory gate still closed).**

- T1.1a pure global slot metadata pool can proceed without arena allocation:
  per-layout global IDs, block maps, generations, leases, protection and LRU;
  CPU-only state tests. It must not alter `ExpertStore` allocation or enable L2.
- T1.1b integrate the metadata pool with `ExpertStore` for no-copy L2 claims
  and staging/GPU-repack SSD misses; gated on a revised passing T0.3 memory
  plan. No larger arena before that gate.
- T1.2 kernel slot-map interface; no fixed per-block payload partition; also
  gated on T0.3 memory closure.
- T1.3a CPU-only bounded protected-candidate selector; T1.3b integrates the
  selector with L2 replacement, protected epochs and real T4 wiring.
- T1.4a Qwen4Steps prefill scratch release/recreate lifecycle; independent of
  the cache profile and safe to implement before the memory gate reopens.
- T1.4b shared `PrefillArena` release/restore lifecycle (completed): releases
  after the final prefill command when all lanes are done or terminal; rebuilds
  before a later prompt. Instrumented trace builds retain it for captured rows.
- T1.4c phase-aware `MemoryPlan` validation API (prefill ≤17.996, decode
  ≤18.75) can proceed without changing runtime allocations; the 17.5 GiB OS
  cap and live 18 GiB guard stay active in both phases.
- T1.4d refusal-safe post-prefill growth can be implemented after T1.4a/T1.4b/
  T1.4c. The runtime may keep its old cache when admission refuses. A larger
  cache profile remains unapproved until live max-context memory/swap proof;
  current exact sizing still fails that gate. The 8,191-prompt + 1-output live
  screen completed through the 4,128-slot load-time cache, but growth was
  refused at 36 MB host headroom. `decodeExpertBudgetBytes()` requested
  12.389 GB while the offline 1,869-slot candidate is 9.971 GB of arena; these
  accounting scopes must be reconciled before retrying growth. The safe-refusal
  implementation and live fallback are complete; larger-profile admission and
  memory proof belong to T2.2. `/status` phase memory fields were invalid, so
  the run did not prove prefill release. A read-only budget review found the
  runtime formula credits 1.988 GB of prefill release while the offline
  projection assumes none and lacks a measured footprint baseline/context-delta
  input. Do not change the target formula until those accounting inputs are
  measured and mapped to exact per-layout arena bytes.
- T1.5 reclaim/reuse only measured physical allocations sufficient to close
  the T0.3b footprint gap. Budget reserves do not count. Each saving needs a
  lifetime test and max-context footprint proof; if the gap cannot be closed,
  reduce/replay the cache profile or mark 42 blocked.
- T1.6a CPU-only read-admission policy; T1.6b registers its CPU test target;
  T1.6c1 builds the shared byte-aware scheduler core; T1.6c1b preserves the
  legacy caller-assisted `finish()` behavior through scheduled admission and
  byte accounting; T1.6c2 configures the shared budget at
  `RuntimeResources.mm`, wires every SSD reader caller including KV page-tier
  restores, and separates causal layer-ahead demand from speculative
  next-cycle reads.
- T1.7a status schema and validity flags (completed): publish static phase
  budgets and exact current single-tier counters; leave future L2, physical-I/O,
  scheduler and live phase-peak fields zero/invalid until their runtime sources
  exist. T1.7b wires those counters only after T1.1b/T1.3b/T1.4d/T1.6c2.
- T1.9a native `/status` rolling-window auditor (completed in commit
  `d2f1444d`): requires complete same-request snapshots at exact 128-token
  boundaries; computes 256-token windows at 50% overlap without interpolation.
- T1.9b native `/status` snapshot collector (completed in commit `17ab294f`):
  poll only the status endpoint, write token/wall counter snapshots with request
  identity, and reject missed boundaries rather than filling them from SSE or
  interpolation. Live capture remains pending the hardware/memory gates.
- T1.9c acceptance-matrix receipt auditor: join per-run native status/window
  reports across the required cells and repeats; missing evidence fails closed.
- T1.8 live 128-token screen at 60/3,500 vs 9,200 MiB control; exactness and
  footprint; native status. Gate, not acceptance.
- T1.9 1,024-token C0/C1, greedy + sampled, rolling windows; 42 floor.
- T1.10 4,096/7,168-prompt context runs; C3 is 8,192 total; 42 floor.
- T1.11 42 acceptance: all eight C cells plus B0/B1 4,096-token burns; three
  repeats; per-run minimum and median; exactness and memory.

**Stage B — 47 target (conditional).**

- T2.1 real improved predictor/group model offline; report held-out predictor
  quality and real demand. At 4.8 GB/s, 47 needs physical demand around
  ≤12.81 GB per 128 outputs for the full 2% overhead allowance; 80/70 alone is
  not enough (its synthetic demand leaves only ~0.97% overhead room).
- T2.2 live max-context memory proof: test the 1,869-slot runtime growth
  candidate and, only if pursuing 47, the 3,584-slot profile. Measure prefill/
  decode peaks, `phys_footprint`, guard and swap. No budget reserves count as
  savings. If 1,869 fails, do not approve the growth profile; if 3,584 fails,
  report 47 as memory-blocked.
- T2.3 group repack only if replay/native results justify it and internal free
  space can hold the sidecar; screen total physical bytes at 4.8 GB/s (≤14.13 GB
  for 42, ≤12.81 GB for 47, including overhead); manifest/loader/tests.
- T2.4 live 128-token screen at 60/3,584; exactness and memory.
- T2.5 1,024-token + context matrix; 47 target and eight-cell median. If 47 is
  memory/device/predictor-blocked, publish the measured ceiling and keep 42.

**Stage C — delivery.**

- T3.1 chat/WebUI integration, exact commands, raw evidence.
- T3.2 final acceptance report with all gates, negative results and retractions.

Dependencies: T0.2b was waived; 4.8 GB/s is a planning assumption. A credible
memory closure plan gates any larger live cache profile, while refusal-safe
runtime code and synthetic tests can proceed. T1.1a and T1.4c are
validation/state-only; T1.1b gates T1.2–T1.11. Stage B must not block Stage A.
If memory feasibility is re-established, the 42 throughput hypothesis is the real T4
predictor and the **60/3,500** profile. The 3,400 and 3,584 profiles are alternatives only
after separate memory proof; none is currently an approved fallback.
The 47 path uses **60/3,584 only** and requires a real predictor plus native
acceptance at the assumed 4.8 GB/s. The T4 synthetic row misses; synthetic
80/70 leaves only ~0.97% overhead room. The 3,500 + predictor route is not a
47 path.

## 9. Requirement → task mapping

| Requirement | Tasks |
|---|---|
| Review/consistency | T0.0 |
| R1 identity | T0.1, T0.2b, T0.5c, T3.1 |
| R2 sustained measurement | T0.5b2, T1.9a–T1.9c, T1.9, T1.10, T1.11, T2.5 |
| R3 exactness | T1.1a–T1.3b, T1.8–T1.11, T2.4, T3.2 |
| R4 memory/swap | T0.3a–T0.3g, T1.4a–T1.4g, T1.5, T1.7a–T1.7b, T2.2 |
| R5 cache/no-copy | T0.3g, T1.1a–T1.3b |
| R6 overlap/causality | T1.6a–T1.6c2, T1.7b, T1.9–T1.11 |
| R7 read rate/group | T0.2a–T0.2b, T0.3e, T0.6a–T0.6c, T0.7a–T0.7d2, T2.1, T2.3 |
| R8 contexts/traces | T0.4, T0.5a–T0.5c, T1.9a, T1.9, T1.10, T1.11, T2.5 |
| R9 acceptance matrix | T1.9c, T1.9–T1.11, T2.5, T3.2 |
| R10 delivery | T3.1–T3.2 |
| Immediate 15 tok/s milestone | T1.0a–T1.0c |

## 10. Risks and fallbacks

1. **Drive assumption is unverified at the expert extent.** The user directed
   planning at 4.8 GB/s and waived a new extent benchmark. Historical AP0512Z
   results include about 4.1 GB/s at ~2.1 MB and 4.8–5.3 GB/s at 4 MB; these
   remain context, not a fresh gate. Live `/status` acceptance decides speed.
   The memory gate independently fails the large profiles. The ~55 GB grouped
   sidecar is blocked by the last 40.45 GB internal free-space measurement
   unless capacity is rechecked and found sufficient.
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
4. **Memory at 8k context.** The exact arena projection is 20.017–20.403 GB at
   max context, over the 17.5 GiB cap by 1.226–1.612 GB. The old reserve sum
   was not physical reclaim. Find and measure actual savings or redesign/replay
   a smaller cache; until then both speed floors are memory-blocked.
5. **Engine phase budget and scratch lifetime.** The startup hard budget is
   17.996 GB; the 10,500 MiB refusal is recorded. Prefill scratch release and
   restore are implemented, and decode RoPE tables survive the release, but
   phase-memory status is still invalid. The max-context request added 421.5
   MiB of swap and did not admit growth. Any phase plan must validate physical
   peaks with the 18 GiB guard live.
6. **Copy overhead.** A copy-based L2 is likely too slow; do not hide it in the
   overhead budget. Measure the copy bytes. The L2 hit must be a slot claim.
7. **Host overlap causality.** Only speculative next-cycle reads are available
   during the current cycle; demand reads follow the router. A wrong prefetch
   must never delay demand and its physical bytes must be counted.
8. **Sampled mode.** The sampled path is slower and the T7.4c guard must remain.
   42 is required for sampled; 47 is best-effort where the gates permit.
9. **Trace cap/memory.** T0.4 raises the configurable maximum to 4 GiB, but
   full live captures may still exceed it. Set limits explicitly, verify clean
   end markers and zero drops, and keep trace memory bounded. Real predictor
   records are captured in T0.5b.
10. **Group repack economics.** A 4.2 MB group filling two 2.1 MB slots is 2.0×
    amplified if one expert is unused. At the assumed 4.8 GB/s, the conservative
    47 screen is 12.81 GB physical, or 10.68 GB useful at 1.2×; the current
    13.3 GB synthetic demand is well above it. The group is conditional, not a
    rescue.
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
- Prefill lifecycle: releasing scratch with a pending command must fail;
  restore must recreate views and RoPE/counter/zero contents; status must report
  physical allocations accurately. Sabotage ordering and verify failure.
- Phase budget: prefill >17.996 GB or decode >18.75 GB must be refused;
  sabotage the phase boundary and assert the 10,500 MiB-style refusal.
- Physical savings: freeing a live buffer must fail; each actually reclaimed
  or reused buffer has a lifetime test. Sabotage the memory plan by counting
  budget reserves as freed bytes and assert rejection. Require a measured
  max-context peak within both caps before accepting either target.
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
T0.2 (device) and T0.6b (real predictor) produce measured data. Neither reviewer
ran the model or edited the worktree.
