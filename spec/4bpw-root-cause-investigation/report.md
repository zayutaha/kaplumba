# Initial research: Gxma 4 bpw failures

Status: **causal investigation in progress; implementation authorized for proven causes**.
Date: 2026-10-20. Source baseline: `61dc5b28`, compared with isolated branch
`2078f440`. No engine changes, model run, benchmark, or new test in this research.

## Current answer by symptom

| Symptom | What the evidence establishes | What remains unproven |
|---|---|---|
| Incoherent output | An earlier real K4 column-major projection defect was reproduced and corrected. Current whole-model evidence is insufficient. | Whether the freshly verified repack is coherent, and the first wrong operation if it is not. |
| Swap growth | Earlier forced loads grew system swap. Current source-derived 16k budgets leave very little space for the desktop under the existing reserve requirement. Prior duplicate-copy/KV fixes are still present. | A current phase-attributed physical trace and clean-host 16k feasibility under all requirements. |
| Poor speed | K4 colmajor uses the general EXL3 route, many recent optimizations require K3, and repacked loading authenticates all checkpoint files before admission. | The fraction of current latency caused by each mechanism, isolated from paging and stale binaries. |

## 1. The previous swap/page-fault repair is present

The requested history is principally
[`spec/llama-mlock-zero-swap`](../llama-mlock-zero-swap/spec.md), following
[`green-memory-residency`](../green-memory-residency/spec.md) and
[`persistent-green-residency`](../persistent-green-residency/spec.md).
Its notes describe dirty anonymous duplicate weight copies, oversized KV
allocations, page-alignment problems, and a DART GPU page-invalidation crash.
"Dirty" here classifies VM backing; it does not establish wrong tensor bytes.

| Prior repair | Current-source observation |
|---|---|
| Avoid copying packed trellises into anonymous arena storage | `weights.rs:1065-1074` skips trellis copies by default. Explicit `KAPLUMBA_RESIDENT_WEIGHTS` changes this policy and must be captured in any run. |
| Correct 2x KV growth allocation | `gpu_cache.rs:306-318` allocates one FP16-sized buffer per K and V; the extra multiplier is absent. |
| Correct new position-slot initialization | `gpu_cache.rs:363-364` initializes all four bytes of each new position. |
| Remove GPU-page cache-dropping path | No live `MADV_DONTNEED`/`drop_cache` implementation in the current engine search. |
| Use actual host page size for zero-copy views | `weights.rs:2203-2225,2286` uses dynamic page-size rounding. |
| Avoid cache duplication during arena reads | `weights.rs:2134-2138` applies F_NOCACHE, but ignores its return code. Failure is not observed; this is an observability gap. |

Repair commits `becd9c2f` and `373924e0` are ancestors of both current branches.
The current `weights.rs` and `metal.rs` match across those branches. This audit
finds no reintroduced old 2x KV formula or default trellis copy.

The prior spec's [task 7](../llama-mlock-zero-swap/tasks.md) for actual footprint,
green pressure and swap verification is still unchecked. Its opening guarantee
does not demonstrate that today's larger 4/8 bpw configuration fits. The crash
report files named in its postmortem are absent at those paths, so its specific
crash explanation cannot be independently reconstructed from primary logs here.
Older residency specs prescribe different placement policies and describe
different baselines; their claims must be reconciled rather than combined.

## 2. Four-bit weights still consume most of the available budget

The inspected manifest declares:

| Payload | Bytes | GiB |
|---|---:|---:|
| 410 layer trellises, 4 bpw | 14,643,363,840 | 13.638 |
| Vocabulary-head trellis, **8 bpw** | 1,409,286,144 | 1.3125 |
| Total text/head trellis payload | 16,052,649,984 | 14.9502 |
| Logged weight estimate including side tensors/allowances | 16,077,993,060 | 14.9738 |

The complete repack directory's declared 20,074,492,107 B includes embedding,
vision and metadata. It is not a resident-memory number. Manifest identities
were read, not reauthenticated through a full payload scan during this research.

The inspected model has 50 sliding layers and 10 full layers. The admission
formula allows full layers to reach 18,212 slots on the 1.25x ladder when pricing
16,384 positions. Bounded sliding history uses 1,024 slots per sliding layer;
the isolated 4 bpw branch uses the older 2,048-slot geometry. The table below
reconstructs that estimator; runtime has an additional clamp described next.

| Source-derived 16k plan | Main bounded history | Isolated legacy history |
|---|---:|---:|
| Steady KV bytes | 2,331,721,120 | 3,170,786,720 |
| KV replacement/reset peak bytes | 2,451,128,644 | 3,290,194,244 |
| Weight estimate + steady KV | 17.1454 GiB | 17.9268 GiB |
| Admission total including peak KV, 1 GiB driver/scratch allowance and 4.8 GiB headroom | **23.0566 GiB** | **23.8380 GiB** |
| Space left out of 24 GiB under that formula for other non-reclaimable use | **0.9434 GiB** | **0.1620 GiB** |

### Admission capacity mismatch found and corrected

The loaded model sets `max_sequence_len = min(model_positions, requested_context)`
at `model.rs:4686-4689` and passes it to cache growth (`:2048-2052`). Admission
uses `min(model_positions, 32768)` at `admission.rs:275,381`, omitting the
requested-policy clamp. This difference exists in both branches.

Consequently a 16k-loaded model's full caches cannot grow to 18,212 slots;
the runtime clamps them to 16,384. Following the runtime bound gives:

| Source-derived runtime geometry at 16k | Main bounded history | Isolated legacy history |
|---|---:|---:|
| Steady KV bytes | 2,181,898,240 | 3,020,963,840 |
| KV replacement/reset peak bytes | 2,301,305,764 | 3,140,371,364 |
| Weight estimate + steady KV | 17.0058 GiB | 17.7873 GiB |
| Total with the same weight/reserve inputs | **22.9171 GiB** | **23.6985 GiB** |
| Space remaining under that formula | **1.0829 GiB** | **0.3015 GiB** |

The difference was 149,822,880 B (142.882 MiB). T12a
([code commit `deb58be6`](../4bpw-coherence-memory-pressure/tasks.md)) now caps
steady, initial, growth, and reset estimates at the request's effective context,
matching the runtime layer bound. The focused regression failed when the clamp
was removed and passed after restoration; all admission unit tests pass. This
corrects a conservative admission estimate. It does not reclaim physical RAM,
establish why an earlier run swapped, or explain wrong logits. A dynamic
allocation/footprint trace remains necessary to validate physical outcomes.

Both tables are calculations from source and previously logged weight bytes, not
newly measured physical footprints. The 1 GiB allowance already includes
scratch; adding scratch again would double count it. Raw calculation inputs
and results are in [memory-ledger.csv](evidence/memory-ledger.csv).

This explains why a small scratch saving does not make normal admission pass
on a busy desktop. The later scratch/ring changes reduce saturated allocation
arithmetic by 1,025,881,600 B (0.9554 GiB), while the hot weights remain about
15 GiB. Whole-model physical savings and performance were never measured.
Actual source/branch/binary selection determines whether those changes apply.

The older forced source run recorded +2,569 MiB system swap despite zero process
swap-outs; later 4 bpw records show partial required locks. These are historical
observations in [integration notes](../exl3-4bpw-integration/implementation_notes.md)
and [coherence notes](../4bpw-coherence-memory-pressure/implementation_notes.md).
They support an over-budget/paging mechanism, not a current phase attribution.

Apple documents physical locks as constrained by process/system limits and
Metal residency requests as preparatory work that may be deferred under
contention. Thus residency-set membership cannot replace demonstrated physical
capacity. Sources: [Apple mlock](https://developer.apple.com/library/archive/documentation/System/Conceptual/ManPages_iPhoneOS/man2/mlock.2.html),
[Apple requestResidency](https://developer.apple.com/documentation/metal/mtlresidencyset/requestresidency%28%29).

**Feasibility verdict so far:** the stated 16k plan is very tight even with the
new ring. A current 24 GiB zero-swap/20%-headroom success is unproven. Static
arithmetic does not establish an unavoidable OS minimum or an actual clean-host
fit; neither success nor absolute impossibility is claimed.

## 3. The 4 bpw repack does not select the main specialized decode kernel

`linear.rs:1859-1916` looks for production names ending in
`k4_colmajor_contig4` or `k4_colmajor`. The implementation present at
`linear_repacked.metal:5270` ends in `_bench` and is deliberately excluded.
The default aligned K4 column-major path therefore selects the layout-aware
general EXL3 decoder. Source K4 row-major can select its `_w2` kernel.

The distinction is explicit in the existing
[`rate4_colmajor_bit_exact.rs`](../../crates/engine/tests/rate4_colmajor_bit_exact.rs)
reachability checks. Existence of the measurement kernel does not mean the
repacked model executes it. Renaming it would change production routing and
needs its own correctness/performance decision; no rename is made here.

Several newer paths also require rate 3: cross-layer fusion
(`model.rs:1427-1440`), fused MLP (`:2817-2823`), and small-query MRHS
(`linear.rs:4934-4941`). Those route differences are confirmed from code;
their end-to-end cost on the current 4 bpw checkpoint is not measured.

Under an ideal single full trellis sweep per decode token, 16,052,649,984 B at
the machine's specified 273 GB/s takes 58.80 ms: approximately 17.01 tok/s
before attention, transforms, dispatch, sampling or other traffic. This is a
theoretical bandwidth-only estimate, not a measured ceiling or promised speed.
Comparisons with 3 bpw must account for different bytes and routes.

## 4. Integrity inspection contributes real loading work

The source call chain is:

```text
TextModel::load_from_dir
  -> inspect_model_dir
     -> preflight_column_major_manifest
        -> load_and_verify
           -> inventory_files -> hash_file for every checkpoint file
     -> tensor/header/descriptor checks and selected payload probes
  -> host-memory admission
  -> Metal setup / weight loading
```

The verifier streams roughly the full declared 20.07 GB file inventory, including
embedding and vision, before admission can reject the request. Its separate
file opens do not inherit `ShardReader`'s F_NOCACHE setup. That proves scanning
and CPU/I/O work; its incremental cache pressure and swap effect require a trace.
The scan must not be called header-only. The prior interrupted debug test's
elapsed time is not a release load benchmark.

CLI and server each reach this loader. The inspected normal CLI path performs
one full loader call; small label/config reads are not repeated payload scans.
This research has not established a repeated-full-inspection bug in one load.
Integrity checks remain required; optimization proposals must retain their
authentication guarantees.

## 5. Historical numeric defects are relevant, but current coherence is unresolved

The prior coherence work [records](../4bpw-coherence-memory-pressure/implementation_notes.md)
a real K4 column-major q-projection failure: normalized error/RMS 1.132.
Optimized EXL3 kernels indexed row-major tiles while consuming column-major
bytes. Commit `e4614044` corrected the layout-sensitive indexing and dispatch.
That is direct historical evidence of wrong projection math. It is a plausible
explanation for old incoherence, but the exact failing transcript/binary has
not been replayed with the change isolated.

The copied 8 bpw head also needed an explicit row-major metadata override in
the repack (`c32684df`). The runtime `module_descriptor` currently forces
`lm_head` row-major (`model.rs:7281-7285`); the metadata correction alone does
not prove an earlier runtime head computation was wrong.

The newly verified repack's latest attempted load stopped at required-lock
enforcement. No inference ran, so it has no current coherent-output result.
Memory pressure is not automatically a numerical explanation: first compare
weights and operations, then establish whether a race/lifetime issue links them.

The existing full-model harness has material limits:

- Layer taps capture only the final query row; not every operation/position.
- It performs one forward per prompt, not 200-token generation or actual chat.
- Greedy equality is skipped for top-1 margins below 0.25.
- Softcapped-logit error bounds allow numerical differences.
- JSON evidence is written after all assertions, so a failure can lose the
  structured comparison needed for localization.

Also, the real-weight projection test's header claims fp16 equality while its
current assertions use normalized error. These are verification gaps and stale
descriptions, not proof of a new model-math bug.

## 6. Binary and branch identity can invalidate comparisons

The main release binary's mtime is 08:08:54, before the 08:25 scratch fix and
10:52 default-ring commit. Its SHA-256 is recorded in
[inventory.json](evidence/inventory.json), but its build commit/diff is unknown.
Timestamps alone cannot reconstruct its source identity. A later source commit
does not prove this executable contains the change.

The isolated branch also lacks later main-branch attention/cache/model work.
Any run that mixes those binaries or reads the wrong repack can attribute
differences incorrectly. This is a confirmed reproducibility gap; it does not
by itself prove the cause of a specific bad answer.

## 7. Current small GPU checks

On 2026-10-20 at main commit `48d0c30f`, the synthetic colmajor K4 measurement
kernel test ran without loading a model:

- `scripts/gpuq try -- cargo test -p kaplumba-engine --test rate4_colmajor_bit_exact the_four_and_six_bpw_colmajor_kernels_match_the_cpu_reference -- --exact --nocapture`
  failed at `128x1024@4`. The K4 `_bench` kernel differed from its scalar CPU
  reference at 142/1024 fp16 outputs, maximum 1 ULP. Its 3 bpw calibration
  differed at 134/1024, also maximum 1 ULP. The failure came from a separate
  absolute 0.5% differing-output assertion, despite the assertion's message
  attributing the comparison to reference reassociation. This is an
  experimental-kernel test issue, not evidence that the production 4 bpw route
  returns incoherent model output.
- `scripts/gpuq try -- cargo test -p kaplumba-engine --test rate4_colmajor_bit_exact production_route_never_sends_four_bit_column_major_weights_to_row_major_kernel -- --exact --nocapture`
  passed. The tested K4 colmajor route is the layout-aware general EXL3 decoder;
  the `_bench` kernel is not production reachable.
- The focused test executable SHA-256 was
  `957ad518f8b4c1974817bb76a3da70a41efb661909cae4024309d0a67b906a78`.
  These synthetic tests use small buffers and did not load checkpoint weights.
- After both checks, `scripts/gpuq status` reported 1.1 GiB top-unused and
  2865 MiB existing swap. This is below the 14 GiB model-load gate; no model
  run was attempted.

An additional ignored diagnostic compared the unreachable candidate with the
selected production fallback at the real q-projection geometry `5376x8192`,
using synthetic weights/transforms and a scalar CPU reference. Candidate output
had normalized L2 error `3.338e-4` and at most 4 fp16 ULPs from the reference;
the production fallback had normalized L2 `2.475e-2` and up to 466 ULPs. They
differed at 8133/8192 outputs. This is a correctness lead, not proof of
actual-model quality or grounds to change dispatch.

Three interleaved debug-profile kernel timing pairs showed candidate median
872 us (671–1010 us) and fallback median 1119 us (909–1253 us). These are
synthetic-only kernel measurements and do not establish full-model throughput.
The exact setup, command and output are in
[the synthetic A/B record](evidence/runs/2026-10-20-synthetic-k4-route-ab.md).
The first run called the fallback by name; after correcting the real comparison
to call production dispatch, the candidate remained slower on actual weights.

The bounded real-weight comparison has now been run. It used the actual
production `encode_gemv` entry point and resolved to `linear_gemv_exl3_k4_mcg`;
the candidate was invoked by name. On real layer-0 q-projection bytes and real
sign vectors, candidate and production each had normalized L2 error about
`3.39e-4` against the scalar reference and differed from each other at only
12/8192 outputs (maximum 3 ULP). The candidate median was 3.624 ms versus
0.838 ms for production. It offers no quality improvement on this tensor and
was about 4.3x slower in this small run, so production routing is unchanged.

The existing real K4 projection suite also passed for q/k/v/o/gate/up/down and
the alternate full-attention q shape, in row-major and column-major layouts. Its
mean-absolute-error/RMS results were about `1.7e-4`–`1.8e-4`. It does not prove
full-model token equality, and the separate 8 bpw head test was not run. The
full commands and the discarded initial named-kernel control are documented in
[the real projection evidence](evidence/runs/2026-10-20-real-k4-projection-route-ab.md).

The synthetic randomized-weight result remains unexplained: the unreachable
candidate was close to the scalar reference, while the production route had
normalized L2 around `2.48e-2`. Actual checkpoint projections do not reproduce
that gap under the real dispatcher. Do not infer a production defect from
synthetic weights alone; keep this as a bounded follow-up on the test pattern.

The assertion failure should be corrected only if it blocks a scoped
measurement task; it does not authorize routing the experimental kernel into
production. The benchmark route still needs bit-identity and interleaved
performance evidence before production selection.

## Next decisive evidence

1. Freeze the actual failing binary and checkpoint identities, prompt IDs and
   policy; capture a short reproducible failing boundary with an independently
   validated bounded reference.
2. Reconcile the prior page/duplication repairs with the actual runtime placement
   flags, and measure the first phase that adds pressure or system swap.
3. On a safely admitted host, profile source versus repacked K4 routes using
   release builds, then isolate loader scan, paging and kernel costs with
   interleaved controls. No new forced load is authorized.

The new [spec](spec.md), [plan](plan.md), and [tasks](tasks.md) define the full
investigation. These initial findings advance its design but do not close the
three causal questions or the paused implementation goal.
