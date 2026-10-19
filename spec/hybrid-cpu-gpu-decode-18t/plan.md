# Plan: hybrid CPU+GPU decode to 18 tok/s

## 1. Governing performance model

The selected resource-clean exact-context candidate in
`spec/decode-boost-30pct/evidence/candidate/t2m-short/samples.txt` is 14.863
tok/s, or 67.28 ms/step; the corresponding 16,384-context result is 13.277
tok/s. A later 14.946/13.345 tok/s candidate is retained as a secondary
performance reference but is not resource-clean because system swap increased
during its series. The target is 55.56 ms/step, so the conservative 512-token
mission gate requires at least 13.3 ms/token of saving and a projected total at
or below 54.0 ms, rather than the stale 6.5 ms estimate.

The layer projections stream about 12.055 GB/token. Existing evidence puts the
3-bpw layer path near 205 GB/s while the 6-bpw head reaches about 253 GB/s. The
current interpretation is that 3-bpw layer GEMVs are constrained by GPU integer
decode issue before the measured DRAM wall. Hybrid execution tests whether idle
CPU integer/FP resources can consume a minority of independent output rows while
the GPU continues consuming the rest. It does not assume aggregate CPU+GPU
bandwidth equals their isolated rates; R7 measures contention directly.

For a projection with GPU-only time `G`, CPU-owned fraction `p`, GPU time
`G(1-p)` only as a first-order estimate, CPU completion `C(p)`, and boundary cost
`S`, the candidate time is:

```text
H(p) = max(G_gpu(1-p, concurrent), C_cpu(p, concurrent)) + S
saving = G - H(p)
```

Every term is measured. Linear GPU scaling and isolated CPU throughput are not
used as acceptance evidence.

## 2. Architecture and data flow

### 2.1 Ownership

Partition only on 16-row output-tile boundaries, matching the production
kernel's output geometry. For split-K2, a CPU-owned tile includes both existing
split partials. For a fused projection family, ownership covers the matching
tile(s) in every fused matrix required by that kernel. CPU and GPU never update
the same accumulator or raw-output slot.

```text
GPU produces transformed activation
              |
              +-- signal input-ready event --------------------+
              |                                                 |
              v                                                 v
 GPU GEMV on GPU-owned tiles                     persistent CPU workers
 (unchanged arithmetic/order)                    on CPU-owned tiles
              |                                                 |
              +---------------- wait CPU-done event <-----------+
                                      |
                                      v
                         unchanged GPU finalizer/consumer
```

The preferred protocol encodes a GPU signal after the transformed activation is
ready, then the reduced-grid GPU GEMV, then a wait for the CPU completion value,
then the unchanged finalizer. The CPU worker waits for input readiness, reads
the same shared activation and packed-weight storage, writes only its assigned
raw slots, and signals completion. T1/T5 must first prove that the Metal bindings
and host-visible memory semantics make this legal and fast. If they do not, no
alternative spin barrier is silently substituted.

### 2.2 Exactness boundary

The CPU path mirrors the raw layout expected by the active finalizer rather than
inventing a new merge. For SK2 this means emitting the two original FP32 split
partials independently and allowing the existing Metal finalizer to add them in
its established order. This avoids a CPU+GPU sum, preserves downstream kernels,
and makes the committed Metal path the direct oracle.

### 2.3 CPU execution

The CPU implementation has three layers:

1. independent scalar decoder/reference;
2. AArch64 SIMD decoder and ordered dot/accumulator primitive;
3. fixed row-tile worker over the active column-major trellis view.

Workers are created once per model and use fixed job slots, fixed CPU affinity or
QoS only where supported and measured, and no hot-path allocation. Use at most
nine performance workers; leave one P core and all E cores unclaimed. If the OS
does not honor affinity/QoS, record that fact and measure the actual behavior.

### 2.4 Candidate ordering

Do not assume every family benefits. Screen in this order, then follow measured
savings:

1. Gate/Up (`fused2_2col` family): largest byte/time share and naturally paired
   output ownership, but a CPU miss delays the co-GELU finalizer.
2. Down projection: large single projection with SK2 raw layout.
3. O projection: smaller share; useful only if boundary overhead is already
   amortized or a shared event can cover adjacent work. The current fused-QKV
   CPU transcription is disqualified by T3: at production dimensions it has
   raw partial and finalized-half mismatches, so it is excluded from T4-T6 and
   stays on the GPU unless a new exact candidate is developed.
4. LM head: default exclusion because it is 6 bpw and already near the measured
   DRAM wall. Test only as an isolated control unless evidence overturns that.

Sparse layer selection is measured before all-layer integration. It may reduce
event cost, but it advances only if the maximum arithmetic it can remove still
clears R8's 13.3 ms mission gate.

## 3. File and module touchpoints

| Path | Current role | Intended change if gates pass |
|---|---|---|
| `crates/kernels/src/linear_repacked.metal` | Active 3-bpw column-major decode helpers and GEMV kernels | Add reduced-grid/range variants that skip CPU-owned output tiles without changing surviving GPU tiles; no decoder algebra change |
| `crates/kernels/src/linear.rs` | Pipeline selection, buffer binding, production GEMV dispatch | Add explicit tile-range dispatch APIs and keep existing selectors as fallback |
| `crates/kernels/src/encoder.rs` | Deferred Metal command-buffer encoding/submission | Add a narrowly scoped shared-event signal/wait facility only after the event probe passes |
| `crates/engine/src/exl3.rs` | Independent EXL3 packing/unpacking and scalar format logic | Exact host decoder reference and AArch64 integer-lane decoder; no format change |
| `crates/engine/src/weights.rs` | Shared arena and zero-copy mmap-backed Metal views | Expose validated read-only CPU tensor views without copying or weakening lifetime/residency guarantees |
| `crates/engine/src/model.rs` | Projection orchestration and scratch ownership | Own the persistent hybrid worker/plan, schedule selected projection boundaries, report fallback/errors |
| `crates/engine/src/bench.rs` and metrics path | Decode metrics | Report hybrid partition, CPU work/wait, GPU wait, and fallback state without perturbing default timing |
| `crates/engine/tests/` | Exactness, routing, integration, memory proofs | New focused decoder, tile ownership, event protocol, concurrent split, fallback, and end-to-end tests |
| `crates/engine/tests/hybrid_decode_exact.rs` | New focused T2 decoder test | Compile a test-only Metal entry point appended to the committed `linear.metal` + `linear_repacked.metal` sources; call production `decode_state_mcg` / `extract_state_mcg_32` helpers as the Metal oracle, with no shipped kernel or routing change |
| `crates/engine/tests/exl3_format.rs` | Existing format-vector tests | Update CPU reference vectors to exact f32 sum semantics where scalar Metal `half` operands promote; do not change pack format or Mul1 arithmetic |
| `crates/engine/tests/probe_dequant_a2_algebra.rs` | Existing A2 source transcription test | Correct its scalar-half-add transcription and inverse sabotage; production MSL oracle established that widening is required for exactness |
| `crates/engine/examples/` | Model-free performance probes | Temporary or retained probe for CPU-only, event-chain, and concurrent-split measurements |

Line locations must be refreshed before implementation; current anchors include
`weights.rs:89-245` (shared arena), `weights.rs:1365-1455` (tensor buffers),
`weights.rs:1827-1861` (mmap Metal view), `model.rs:357-435`
(`QuantizedLinear`), `linear.rs:2582-2635` (SK2 raw dispatch), and
`linear_repacked.metal:58-129` (active 3-bpw decode helpers).

## 4. Interfaces

Names are provisional and become concrete in T1/T8.

```rust
struct HybridTileRange {
    first_tile: u32,
    tile_count: u32,
}

struct HybridProjectionPlan {
    family: ProjectionFamily,
    cpu_tiles: HybridTileRange,
    gpu_ranges: [HybridTileRange; 2],
    worker_count: u8,
}

struct HybridStepMetrics {
    cpu_work_ns: u64,
    cpu_wait_ns: u64,
    gpu_wait_ns: u64,
    boundaries: u32,
    fallback: HybridFallback,
}
```

The concrete plan is created at model load from the validated device signature
and fixed per projection family. It cannot change halfway through a token. The
environment switch is explicit and default-off until T12. A diagnostic opt-out
remains after any default promotion.

No on-disk format or cache is introduced. CPU views borrow the existing model
storage and cannot outlive it.

## 5. Measurement design

### 5.1 Exactness before timing

- Exhaustive 65,536-state decoder comparison.
- Production window extraction and tail shapes.
- Raw FP32 split-partial comparison for every output slot.
- Final FP16 comparison and canaries.
- Full-write test using NaN-prefilled outputs.
- Fail-first decoder, address, partition, and output-store sabotages.

No timing result is collected for a candidate that fails any exactness gate.

### 5.2 CPU-only measurements

Use rotating data larger than cache, actual production shapes, fixed core-count
sweeps `{1, 2, 4, 6, 8, 9}`, and aligned tile fractions. Record cold and warmed
runs separately. Include a compute-only decoder control and a copy/read control
so slow CPU results can be attributed to decode, FP accumulation, or memory.

### 5.3 Event-chain measurements

Measure:

- event signal to CPU wake;
- CPU completion signal to GPU continuation;
- one boundary and 60 dependent boundaries;
- idle protocol and realistic shared-buffer writes;
- median, p95, p99, lost wakeups, and timeout behavior;
- UI/terminal responsiveness while the chain runs.

A timeout is a test failure, not a request to increase an unbounded wait.

### 5.4 Concurrent measurements

Interleave GPU-only A, hybrid B, and GPU-only A controls over randomized rotating
buffers. Report absolute time and paired deltas, not only derived GB/s. Measure
GPU degradation while the CPU reads the same unified-memory system. Fractions
are swept; the fastest isolated CPU fraction is not presumed fastest when
concurrent.

### 5.5 End-to-end measurements

Every model run records `scripts/gpuq status`, available memory, global swap,
binary hash, commit, model path, exact prompt fixture, sampler settings, device
signature, selected plan, and fallback status. Use `scripts/gpuq try --`; do not
force a load under the 14 GiB availability gate. Instrumented profiling is used
for attribution and never substituted for uninstrumented acceptance.

## 6. Sequencing and decision gates

```text
T0 evidence ledger
  -> T1 Metal/CPU capability contract
  -> T2 exact CPU decoder
  -> T3 exact CPU row-tile GEMV
  -> T4 CPU throughput gate -------------------------- reject if too slow
  -> T5 60-boundary synchronization gate ------------ reject if too costly
  -> T6 concurrent split sweep ----------------------- reject if <12%/no margin
  -> T7 mission ledger ------------------------------- reject if <13.3 ms
  -> T8 opt-in runtime infrastructure
  -> T9 first winning projection family
  -> T10 additional family only if still needed
  -> T11 512-context acceptance
  -> T12 16k/memory/thermal/responsiveness acceptance
  -> T13 default decision and closure
```

Execution stopped at the T4/R5 rejection and T7/R8 mission bound. T5/T6 were
not run because no CPU share passed T4, and T8-T10 product integration is not
authorized by the evidence gates. The overall 18 tok/s goal remains open on the
GPU-side track; this plan records only the rejected CPU-sharing branch.

Each rejection removes temporary product code before the task is committed.
Harnesses and evidence remain when they prevent the same dead end from being
repeated.

## 7. Risks and fallbacks

| Risk | Detection | Response |
|---|---|---|
| CPU SIMD cannot reproduce Metal FMA/half behavior | T2/T3 raw-bit mismatch | Reject SIMD form; try exact scalar/intrinsic spelling only if it can still pass R5, otherwise close axis |
| CPU is too slow per row | T4 misses 20% margin | Reject that family; do not integrate |
| CPU traffic throttles GPU | T6 GPU A/B slowdown | Reduce fraction only if R7/R8 still pass; otherwise reject |
| Event/wakeup overhead consumes savings | T5 exceeds 3/5 ms | Try sparse layers only if arithmetic ceiling clears 13.3 ms; no GPU spin barrier |
| Worker misses deadline | CPU completion becomes critical path | Reduce fraction/workers or reject; never consume incomplete buffers |
| OS schedules workers on E cores | QoS/trace evidence and p95 tails | Use supported QoS/affinity; if uncontrollable and acceptance fails, reject |
| More CPU power causes throttling | 1,024-token quartile trend | Reduce worker count only if targets remain met; otherwise reject |
| Shared buffer visibility is underspecified | stale-read/event tests | Stop; do not infer correctness from occasional passes |
| Memory footprint or swap rises | `/usr/bin/time -l`, swap watch | Remove duplicate/staging allocation or reject |
| Sparse layers cannot save enough | conservative ledger | Do not integrate sparse mode |
| Unsupported Mac selects hybrid | device-routing tests | Fail closed to GPU-only |

## 8. Requirement-to-task mapping

| Requirement | Tasks |
|---|---|
| R1 benchmark contract | T0, T11, T12 |
| R2 ownership/order | T3, T6, T8-T10 |
| R3 exact CPU decode | T2, T3 |
| R4 fail-first coverage | T2, T3, T5, T6, T8-T10 |
| R5 CPU feasibility | T4 |
| R6 synchronization | T1, T5 |
| R7 concurrent split | T6 |
| R8 mission ledger | T7 |
| R9 integration/fallback | T8-T10 |
| R10 worker behavior | T5, T8, T12 |
| R11 end-to-end targets | T11, T12 |
| R12 greedy non-regression | T11, T12 |
| R13 memory/thermal | T12 |
| R14 promotion/portability | T8, T13 |
