# Spec: hybrid CPU+GPU decode to 18 tok/s

## Goal

Raise exact, single-user autoregressive decode on the Apple M4 Pro from the
best resource-clean exact-context candidate baseline of **14.863 tok/s** at 512
prefill tokens (and 13.277 tok/s at 16,384) to a median of at least **18.00 tok/s**
after exactly 512 prefetched tokens, while retaining at least **15.50 tok/s**
after exactly 16,384 prefetched tokens. The new axis is cooperative execution of
selected 3-bpw EXL3 GEMVs: the GPU and a persistent CPU worker own disjoint,
complete output rows or tiles, execute concurrently from the existing shared
weight storage, and meet again only at an existing exact intermediate boundary.
This specification is an evidence-gated feasibility program, not a commitment
to ship hybrid execution regardless of its measured cost.

## Non-goals and restrictions

1. No speculative decoding, MTP, draft model, lookahead, n-gram reuse, or text
   cache.
2. No KV-cache quantization and no reduction of the context window.
3. No checkpoint-quality or bit-rate change. Layers remain 3.0 bpw and the LM
   head remains 6.0 bpw.
4. No lookup table, codebook table, new trellis layout, prefetch-pattern work,
   or second on-disk checkpoint copy. This spec does not reopen the rejected
   T10/pattern axis in `spec/decode-alu-rate-18t`.
5. No arithmetic reassociation within an output accumulator. A complete output
   row and each of its existing split-K partials belong to exactly one device.
6. No quality tolerance. Observable intermediate bits, the committed golden
   digest, and greedy output must remain exact; a 1-ULP difference is failure.
7. No Python, C, C++, Accelerate, MLX, or external inference runtime in the
   engine. The implementation remains Rust plus raw Metal. Stable Rust AArch64
   SIMD intrinsics and narrowly justified Rust inline assembly are permitted.
8. No CPU-side duplicate of the checkpoint and no per-token expansion of
   packed weights. CPU work reads the same mapped/shared storage already owned
   by the model.
9. No busy-spin protocol that can deadlock the GPU or monopolize a performance
   core between generations. Synchronization must have a bounded wait and a
   correct GPU-only fallback.
10. No production routing change until every model-free gate passes. The
    hybrid path remains explicit and default-off until the full acceptance
    matrix passes.
11. The optimized target is Apple M4 Pro with 20 GPU cores and 24 GiB unified
    memory. Other devices must automatically retain the GPU-only path.
12. GPU access follows `AGENTS.md` section 10: status before every model run,
    `scripts/gpuq try --`, exit 75 treated as scheduling, one model process,
    and a distinct `CARGO_TARGET_DIR` for every worktree.

## Requirements

### R1 — Fixed benchmark contracts

Primary acceptance uses `Gxma-repacked`, exactly 512 prefetched tokens, 256
generated tokens, temperature 1.0, top-k 64, top-p 0.95, and seed 42. Long
acceptance uses the same settings after exactly 16,384 prefetched tokens.
Greedy (`temperature 0`) is a correctness and non-regression control. Every
throughput claim uses at least five interleaved A/B pairs and reports the
median, range, and paired ratios.

### R2 — Complete-row ownership and unchanged reduction order

The partition unit is a complete production output tile (currently 16 output
rows) and includes all split-K partials required by the active finalizer. CPU
and GPU writes are disjoint. Existing split boundaries, per-partial FMA order,
partial layout, finalizer order, FP16 rounding points, signs, transforms, and
downstream kernels remain unchanged. No result is formed by adding a CPU
partial to a GPU partial.

### R3 — Exact CPU decode primitive

The CPU implementation must reproduce the active 3-bpw state extraction,
`0xCBAC1FED` wrapping multiply, mask/XOR, binary16 reinterpretation and addition,
FP32 conversion, and accumulator update order. Exhaustively compare all 65,536
decoder states and exercise production windows, tails, NaNs/infinities where
the active format can produce them, signed zeros, denormals, and adversarial
activation values. SIMD is accepted only if it matches an independent scalar
reference and the production Metal oracle bit-for-bit.

### R4 — Tests must prove they can fail

Before any exactness or coverage claim is recorded, deliberately corrupt the
candidate decoder, one packed-word address, one partition boundary, and one
output store in separate checks. Each relevant test must fail with a diagnostic
that identifies the violated state, row/tile, or output index. Revert every
sabotage before committing. A candidate-versus-candidate comparison is not an
oracle; at least one side must be the committed production Metal path or an
independently derived scalar reference.

### R5 — CPU-only feasibility gate

Measure scalar and SIMD CPU kernels on production shapes for every family that
passes R2/R3 raw and finalized exactness, using cache-cold rotating packed
buffers and the real 3-bpw layout. Use at most nine performance cores;
efficiency cores and one performance core remain available to the OS/UI. Reject
a projection family if the CPU cannot finish its proposed row share at least
20% faster than the GPU time that share removes. Report bytes/s, decoded
codes/s, rows/s, core count, p50, p95, and thermal state. The LM head is 6 bpw
and remains GPU-only unless measurements, not analogy, prove a useful exact CPU
share. T3 evidence disqualifies the current scalar fused-QKV candidate: it
differs from production both in raw FP32 partials and finalized FP16, so QKV
must remain GPU-only unless a new candidate passes the same exactness gate.

### R6 — Synchronization feasibility gate

Prove the required Metal shared-event or equivalent protocol independently of
GEMV arithmetic. A 60-boundary synthetic chain must complete without lost
wakeups, stale reads, deadlock, event-value reuse, or unbounded spin. Its total
added synchronization/scheduling cost must be below **3.0 ms median** and
**5.0 ms p95 per token**. Also report per-boundary median/p95, CPU wake latency,
and GPU idle time. Failure closes the all-layer form; sparse-layer experiments
may continue only if their arithmetic ceiling can still save at least 13.3 ms
at the 512-token workload.

### R7 — Concurrent split feasibility gate

For each eligible projection family, compare GPU-only A/A, GPU-only baseline,
CPU-only, and concurrent CPU+GPU execution while sweeping aligned CPU ownership
fractions. At minimum test 1/32, 1/16, 1/8, 3/16, and 1/4 of output tiles when
the shape permits. The concurrent arm must:

- match every raw split partial and finalized FP16 output bit-for-bit;
- improve projection latency by at least 12%;
- exceed median absolute A/A variation by at least 3x;
- leave at least 20% margin between CPU completion and the GPU time removed;
- show no unexplained GPU throughput collapse from shared-memory contention.

If no representative split satisfies all five gates, hybrid execution is
rejected before product integration.

### R8 — Mission-level feasibility gate

Before product routing, compose measured projection savings, synchronization,
and unchanged work into a per-token critical-path ledger. Continue only if the
conservative projection saves at least **13.3 ms/token** and predicts at most
**54.0 ms/token** at the 512-token workload. This is calculated from the
resource-clean 14.863 tok/s baseline (67.28 ms/step); a prediction merely equal
to the 55.56 ms target is insufficient because it leaves no integration or
variance margin.

### R9 — Narrow integration and fallback

Integrate one projection family at a time, beginning with the family that wins
R7 rather than assuming Gate/Up wins. Routing is behind an explicit default-off
experimental switch. Unsupported hardware, worker creation failure, event
failure before submission, an ineligible shape, or a disabled option falls
back to the existing GPU-only route. A failure after GPU work has been submitted
must return a diagnostic error; it must not silently reuse partial output.

### R10 — Worker and scheduling behavior

Use a persistent, bounded CPU worker pool created once per model, with at most
nine performance workers. No per-layer thread creation, heap allocation,
checkpoint copy, or dynamic work stealing is allowed on the token hot path.
The partition plan is immutable during a token. The user-facing process must
remain responsive, and p95 token latency may not regress by more than 10%.

### R11 — End-to-end performance and identity

At the 512-token workload, hybrid median `decode_tok_s` must be at least 18.00
over five or more interleaved pairs. At 16,384 it must be at least 15.50. The
same runs report `dp_span_ms_per_step_median`, generated-token count, sampler
route, selected hybrid partitions, CPU completion/wait time, GPU wait time, and
system swap. All greedy text must be byte-identical. Seeded sampled token IDs
and RNG progression must match the GPU-only path exactly.

### R12 — Greedy non-regression

Across the primary and long contexts, greedy median throughput must not be more
than 1% below GPU-only and its generated text must be byte-identical. A sampled
win does not excuse a greedy regression.

### R13 — Memory, residency, and thermal acceptance

Peak physical footprint is measured with `/usr/bin/time -l`, not `ru_maxrss`,
at 512 and 16,384 contexts. System and process swap must not grow. No persistent
buffer may scale with context length or duplicate packed weights. A 1,024-token
soak must show no thermal-collapse trend: compare first and last 256-token
quartiles, and reject if the final quartile is more than 3% slower absent equal
movement in the interleaved control.

### R14 — Default promotion and portability

Default promotion is a separate task after R11-R13 pass. It is permitted only
on the validated M4 Pro device signature; all other devices remain GPU-only.
Retain an opt-out for A/B diagnosis. If the axis fails, remove temporary product
routing and preserve the harness, evidence, and negative conclusion without
relaxing quality, checkpoint, or format constraints.

## Acceptance criteria

The specification is complete only when all of the following are demonstrated:

| Criterion | Required result |
|---|---|
| Primary sampled decode | median **>= 18.00 tok/s**, exactly 512 starting positions, 256 generated tokens |
| Long sampled decode | median **>= 15.50 tok/s**, exactly 16,384 starting positions, 256 generated tokens |
| Greedy identity | byte-identical output and unchanged committed digest |
| Sampled identity | identical token IDs and RNG progression for seed 42 |
| Greedy performance | no median regression greater than 1% at either context |
| Measurement strength | at least five interleaved A/B pairs, median/range/paired ratios |
| Memory | zero process and system swap growth; no packed-weight duplicate; physical footprint reported |
| Responsiveness | p95 token latency regression <= 10%; one P core plus E cores reserved |
| Thermal | last soak quartile no more than 3% below first after control correction |
| Portability | automatic GPU-only fallback outside the validated M4 Pro signature |

Meeting only a microbenchmark gate, reaching 18 tok/s in a single run, or
improving an instrumented/profiled build is not acceptance.

## Evidence-gated status (2026-10-19)

The CPU-sharing axis was rejected at R5 before event or concurrent-split
integration. At the minimum 1/32 share, the measured CPU completion time is
139x–248x the ideal linearly removable GPU work across all eligible projection
families; see T4/T7 in `tasks.md` and the exact source/results in
`implementation_notes.md`. Therefore R8 cannot be met on this axis and T5/T6
were not run. No hybrid runtime path was implemented. This is a no-go for CPU
sharing, not acceptance of the overall 18 tok/s objective; that objective
continues under `spec/decode-18tps-sustained`.

## Open questions

None. The user confirmed all clarification defaults on 2026-10-19.
