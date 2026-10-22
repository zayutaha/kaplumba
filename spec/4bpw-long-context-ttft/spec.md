# 4 bpw long-context decode stability and TTFT

## Goal

For the verified Gxma 4 bpw split-repacked checkpoint on the M4 Pro, preserve
the short-context decode rate at 16k and 32k context without swapping-induced
collapse, while bringing first visible output for a typical short interactive
turn (15–30 newly entered tokens) to 400 ms or less. Keep exact model outputs,
the existing EXL3 weights and FP16 KV representation, and the current short-
context 15.8 tok/s acceptance target. Measure full-prompt TTFT separately from
short-turn TTFT; a 16k or 32k cold prefill is not subject to the 400 ms target.

### Current design status — 2026-10-21

The user requested review of the prior 3 bpw fix and then authorized T5
implementation on 2026-10-21. T5 work may now proceed task by task under the
acceptance gates below. Candidate GPU correctness, speed, and sub-400 ms
feasibility remain unproven. Research evidence is in
`evidence/prefill-feasibility.md`.

## Non-goals and restrictions

- No KV quantization, weight requantization, reduced precision, approximate
  arithmetic, skipped layers, speculative decoding, or output-quality loss.
- No O(L²) score matrix, context-sized scratch pool, extra full-model weight
  copy, or new on-disk weight format.
- Preserve 3 bpw behavior and all current memory-admission, pinning, cache
  ownership, and reset safeguards unless a measured blocker is amended here.
- No performance claim from forced-load runs; forced runs are diagnostic only.
- Single model process at a time, through `scripts/gpuq try --`, with current
  telemetry and A/A controls.
- Production paths must preserve each output's existing FP16 operands, FP32
  MMA accumulator and ascending K accumulation sequence. A forced-only K4 MRHS
  feasibility probe may use scalar FMA to test a different algorithm, but it
  must pass the unchanged bit-for-bit raw FP32, finalized FP16, logits and
  token gates before any further consideration. It may not change default
  routing; any mismatch retires and removes the candidate.
- Do not replace the absolute TTFT goal with a relative speedup criterion.
  A historical 313 ms result on a 3 bpw model does not establish this 4 bpw
  target.
- Do not move input-dependent work before the timer or remove chat-template
  tokens to improve the reported latency.

## Requirements

1. **Reproducible baseline.** Record verified checkpoint identity, source tree
   and binary identity, prompt token counts, sampling settings, TTFT, prefill
   rate, decode rate, context, physical footprint, and system/process swap for
   31/200 short decode and 16k/32k long-context cases.
2. **TTFT accounting.** Define TTFT from completed user submission to first
   visible non-empty output. Report tokenization/render, prefill, first-token
   selection, detokenization, and output/flush costs separately. For 15–30 new
   tokens with a warm resident model and KV history, collect at least 10
   interactive-terminal runs per frozen prompt/history bucket. The median TTFT
   must be ≤400 ms and the maximum must be ≤450 ms. Model load is excluded.
3. **No context-related decode drop.** At both 16k and 32k, the median rate for
   generated tokens 33–200 must be statistically indistinguishable from the
   short-context 33–200 rate under interleaved A/A controls. Report all samples,
   median, range, MAD, and A/A spread. In addition, the long-context median may
   not be below the short-context median by more than 2%; no sample may collapse
   below 90% of the short-context median.
4. **Existing short target remains.** The verified 4 bpw checkpoint must still
   meet the parent spec's 15.8 tok/s short-context median on its fixed 31/200
   greedy benchmark.
5. **Exactness.** Baseline and candidate must produce identical token IDs and
   identical compared raw/final logits for greedy and the default sampler at
   short, 16k, and 32k contexts. Any arithmetic or route change must have a
   fail-first test at the actual production entry point.
6. **No paging collapse.** The normal-admission 16k/32k runs must capture
   `/usr/bin/time -l` physical footprint, `vm.swapusage`, process swap, memory
   pressure, and page-in deltas. A run with new process swap or a decode rate
   below the limit in R3 fails acceptance even if its median passes.
7. **TTFT/decode decomposition.** Establish whether long-context loss is caused
   by memory pressure, KV attention, cache growth/copy, command submission, or
   sampler/streaming overhead before selecting a production change.
8. **Real chat batch size.** The 15–30 token range describes user content.
   Freeze fixtures using the installed tokenizer and production first/next-turn
   renderers; record content count, complete rendered-delta count, and starting
   KV position separately. Exercise rendered counts on both sides of 32.
   Benchmarking only batches that fit a new kernel does not satisfy R2.
9. **Exact small-query candidate.** Qualify K4/MCG column-major small-query
   matrix tiles and K4-specific trellis extraction as separate experiments.
   The existing production dispatcher must reach the selected kernel; tests
   must check actual dispatch identity, raw FP32 bits, finalized FP16 bits,
   packed-buffer offsets, tail rows, and bounds. Unqualified shapes retain
   their current route. Preserve the K8 head and K3 MRHS behavior.
10. **Bounded memory and overhead.** Reuse existing activation/raw/output
    buffers. Only fixed threadgroup staging may be added; it must be sized by
    K-chunk and output columns, never by prompt/context length. Do not build a
    decoded weight cache. Compile and warm selected pipelines before timing;
    report initialization cost separately. No per-turn autotuner or extra GPU
    synchronization on the shipping route.
11. **Qualification before default.** Use isolated exactness probes, deliberate
    shader/route mutations, then a model-shape-weighted interleaved benchmark.
    A candidate must exceed the greater of 5% and measured A/A spread to count
    as useful. This qualifies further investigation, not R2 completion. Enable
    a default only after end-to-end exactness, R2 and regression gates pass.
12. **Honest feasibility.** Treat historical native-MMA fixture rates as
    observations, not a universal hardware ceiling. Report the difficult
    rendered 33–64 row cases and long-history attention separately. If a
    candidate misses 400 ms, record the miss and investigate the remaining
    work; keep R2 and T5 incomplete.
13. **Alternative algorithm feasibility.** A K4 multi-row scalar-FMA probe is
    forced-only and isolated from production defaults. Test actual K4/MCG
    column-major shapes and dispatch. Require fail-first mutation coverage and
    bit-for-bit raw FP32/finalized FP16 output equality; do not proceed to a
    model run unless those gates pass. If exactness fails, delete the probe
    implementation, record the failure, and continue research without
    relaxing R5.
14. **Direct-A K4 tile feasibility.** A forced-only 64x64/8SG candidate may
    load each activation fragment directly from the existing transformed input
    buffer instead of copying it into threadgroup memory. Preserve K4 decode,
    MMA order, output map, and guards bit-for-bit. No additional or
    context-sized scratch; default dispatch remains unchanged unless all
    exactness, speed, full-model and memory gates pass.
15. **Short-batch Direct-A feasibility.** A forced-only 32x64/4SG K4 candidate
    may load its one-use activation fragments directly from the existing
    transformed input buffer. Preserve K4 decode, MMA order, output map and
    guards bit-for-bit, add no buffer or context-sized scratch, and leave
    default dispatch unchanged. Qualify with exactness, fail-first row-stride
    mutation, and interleaved GPU A/B/A on Q=28/29 against the current 32x64/4SG
    route. A useful synthetic gain does not establish the ≤400 ms full-model
    target.
16. **64-row tile short-batch check.** Measure the already exact, forced-only
    64x64/8SG Direct-A route against the current 32x64/4SG route at Q=28/29.
    Keep the same checkpoint-weighted and A/A gates, add no default change, and
    do not claim full-model TTFT from synthetic projection timing.
17. **Cache-distinct benchmark weights.** Weighted synthetic A/B/A probes must
    use a distinct packed-weight buffer for every timed sample so repeated
    samples cannot benchmark one cache-hot tensor. Retain fixed shape, input,
    Q, multiplicity and interleaved controls; report A/A spread. This improves
    the synthetic memory-access test but still does not replace full-model
    acceptance.
18. **Cache-distinct short Direct-A check.** Recheck the forced-only 32x64/4SG
    Direct-A candidate at Q=28/29 using the cache-distinct method in R17. Its
    earlier repeated-fixture result was too noisy to qualify or reject it.
    Preserve raw/final bit equality, row-stride failure injection, and the
    max(5%, A/A spread) gate; no model load/default change.
19. **Cache-distinct baseline-route comparison.** Revalidate the best 32x64/4SG
    K4 route directly against the K4 128x64 baseline using a new packed-weight
    buffer for every timed arm. This determines whether the existing synthetic
    speedup survives a model-sized distinct-weight workload. Preserve exactness,
    actual dispatch identity, checkpoint weighting, and the 5%/A/A gate.
20. **Temporary model A/B control.** A temporary, off-by-default environment
    selector may route eligible K4/MCG column-major prefill through the already
    exact 32x64/4SG candidate for diagnostic model A/B measurements. Baseline
    remains the default, unsupported shapes fall back, selection is reported,
    and the selector is removed after evidence collection. It must not alter
    K3, the K8 head, weights, KV, or arithmetic.
21. **Q36 one-tile comparison.** Compare the existing exact 64x64/8SG
    Direct-A route against 32x64/4SG at rendered Q=36 using cache-distinct
    packed weights and checkpoint-weighted A/B/A timing. Require exact raw and
    finalized output bits and actual dispatch identity. This is diagnostic
    only; the short-batch route and default remain unchanged.
22. **Q36 48-row tile feasibility.** An off-by-default 48x64/6SG Direct-A
    K4 tile may be tested for rendered Q=36. Keep the full K accumulation order,
    FP16 weight/activation operands, FP32 accumulators and existing finalizer;
    use fixed threadgroup staging and no context-sized or decoded-weight cache.
    Compare against the exact 64x64 Direct-A route using cache-distinct weights.
    Remove the candidate if it is not faster by more than max(5%, A/A spread).
23. **Hot-protocol short-query feasibility.** Measure the complete production
    K4 chain with existing exact tiles, using the model-like rotating-weight
    protocol, at rendered row counts that include the actual 24–26-row turns
    and both sides of tile boundaries, including Q=14 observed in a real
    `--chat` first turn. Report checkpoint-weighted timings and
    A/A variation. Keep packed K4 bytes and the full decode/transform/GEMM/
    finalize work; a dense FP16 comparison is excluded because its fourfold
    weight traffic changes the memory regime. Do not load the model, change
    default dispatch, or treat synthetic timings as full-chat acceptance.
24. **Use the measured short K4 route in interactive CLI chat.** For `--chat`
    (including bare interactive `--model` mode), select the already bit-exact
    K4 32x64/4SG route for eligible MCG column-major prefill. Preserve the
    explicit `KAPLUMBA_K4_SMALL_PREFILL` baseline override and existing kernel
    eligibility/fallback gates. Do not change one-shot CLI, server, K3/K8,
    single-token decode, weights, KV, or arithmetic. This scoped improvement
    does not claim the separate ≤400 ms TTFT acceptance.
25. **Reject the 16-row K4 tile for first-turn chat.** Preserve its Q14/Q16
    exactness and dispatch-failure evidence and measurements. Remove the
    experimental kernel, pipeline, variant, and probe because the weighted
    candidate was slower than 32x64/4SG at both query counts. Do not route chat
    through it.
26. **Evaluate a 16x64/four-group K4 tile.** At Q14/Q16 compare a forced-only
    16x64/4SG tile with the exact 32x64/4SG chat route across the eight
    checkpoint projection shapes. Keep full K order, K4 state extraction,
    MCG conversion and output accumulation/finalization order. Require raw and
    final bit equality and actual dispatch identity. Keep the candidate only
    if both query counts clear `max(5%, weighted A/A spread)`; otherwise remove
    it and retain the negative evidence. No full-model run is part of the
    synthetic speed gate.
27. **Reject the 16x128/eight-group K4 tile.** Preserve its corrected
    Q14/Q16 bitwise results, initial indexing failure and two negative weighted
    A/B/A runs. Remove its kernel, pipeline, selector and tests because it was
    slower than the measured 16x64/4SG route at both query counts.
28. **Reject KCHUNK=128 on the 16x64 tile.** Preserve exactness and dispatch
    failure-injection evidence and two weighted timing runs. Remove its kernel,
    pipeline, selector and probe because it was 65–76% slower than KCHUNK64 at
    both Q14 and Q16.
29. **Measure the exact 16x64 tile at ordinary rendered turn sizes.** Permit
    forced-only dispatch through Q32, then compare Q24/Q28/Q32 with the exact
    32x64/4SG chat route across all eight checkpoint projection shapes. Preserve
    K order, raw/final bits, actual dispatch identity, two rotating weight
    buffers and ten interleaved A/B/A samples. Keep it forced-only unless every
    tested Q clears `max(5%, weighted A/A spread)`; a synthetic gain does not
    establish ≤400 ms end-to-end TTFT. No model load or default change.
30. **Test register-resident K4 weight fragments.** Add a forced-only 32x64/4SG
    candidate that constructs the same FP16 weight operands directly in each
    SIMD group's matrix-fragment registers from the packed K4 states, using
    lane shuffles as needed, instead of materializing the 64x64 decoded weight
    tile in threadgroup memory. Preserve packed offsets, K4 extraction, MCG
    conversion, MMA order, FP32 accumulation, finalization and output bits.
    Compare at Q24/Q28/Q32 over all eight checkpoint shapes. Keep it only if
    raw/final exactness passes and both weighted runs clear `max(5%, weighted
    A/A spread)` at each Q. No default routing, extra model-sized copy,
    quantization, or model load. This experiment passed exactness but lost by
    5.8–9.3% in both weighted timing runs; its kernel, selector and tests were
    removed. See `evidence/k4-register-b-results.md`.
31. **Measure short-query tail skipping at Q24.** The existing exact 32x64/4SG
    tail-skip kernel can skip one wholly invalid 8-row fragment when Q=24.
    Compare it with the normal 32x64/4SG route using the eight checkpoint
    shapes, exact raw/final outputs, actual dispatch identity, two rotating
    weight buffers and two ten-sample weighted A/B/A runs. Keep this forced-only
    candidate only if both runs clear `max(5%, weighted A/A spread)`; no model
    load or default change. The two runs lost 3.2–3.3%, so the temporary probe
    was removed and the normal route remains selected. Evidence:
    `evidence/k4-tail-skip-q24.md`.
32. **Evaluate an exact 24-row K4 tile.** At Q24, test a forced-only 24x64
    tile mapped to six SIMD groups (three 8-row groups × two 32-column groups),
    avoiding the current 8-row padded tail without an in-kernel skip branch.
    Preserve K4 extraction, MCG conversion, K accumulation, FP32 output and
    finalization bit-for-bit. Compare against 32x64/4SG across all eight
    checkpoint shapes using two rotating buffers and two ten-sample weighted
    A/B/A runs. Keep only if both clear `max(5%, weighted A/A spread)`; no model
    load/default change and no claim of ≤400 ms full-model TTFT. It passed
    exactness and two weighted runs (+13.85%, +14.02%) but still takes
    510–522 ms for synthetic projections; it remains forced-only pending a
    safe full-model A/B. See `evidence/k4-24x64-q24.md`.
33. **Measure the existing 48x64/6SG Direct-A route at frozen prompt sizes.**
    Compare it with the exact 64x64/8SG Direct-A route at Q33/Q34/Q36/Q38/Q39/
    Q41/Q43/Q44/Q46 over the eight checkpoint shapes. At Q51, confirm it falls
    back since the 48-row selector is ineligible. Keep the complete K4
    accumulation and finalization, use rotating packed buffers, verify raw and
    final bits and dispatch identity, and run two ten-sample weighted A/B/A
    sweeps. The candidate remains forced-only unless each relevant query clears
    `max(5%, weighted A/A spread)`. No model load/default change.

## Acceptance criteria

- 15–30 content-token warm-history chat, including the complete rendered delta:
  at least 10 interactive-terminal runs per frozen prompt-size/history bucket
  have median TTFT ≤400 ms and maximum TTFT ≤450 ms. Record prefill wall time
  as well as first visible output; a GPU-only duration cannot replace this
  measurement.
- 16k and 32k: normal-admission decode rates satisfy R3, with ≥10 interleaved
  runs per context and a stable short-context control.
- Short 31/200 greedy decode median ≥15.8 tok/s.
- Exact output and logit criteria in R5 pass; no new swap or failed admission.
- Focused and regression tests pass, with every changed branch sabotage-tested.
- `tasks.md` and `implementation_notes.md` contain per-task results and commits.
- For the prefill candidate: exact raw FP32 and finalized FP16 projection
  comparisons and full-model logit/token comparisons pass, and K3, K8,
  single-token decode, and large-prefill controls show no regression beyond
  their interleaved A/A spread. A failed 400 ms bucket remains a failed gate.
- A scalar-FMA feasibility candidate is not a shipping change: it must first
  pass exact projection equality and remains forced-only through all later
  gates; failure retires it.
- **SIMD row-transform feasibility.** A forced-only multi-row wrapper may adapt
  the existing SIMD-group Hadamard transform kernels for K4 prefill input and
  finalization. Preserve each row's sign indexing, butterfly operation order,
  FP32 intermediate operations, and FP16 stores bit-for-bit. Add no
  context-sized scratch. Require production-entry dispatch, exact raw/final
  output, guards, boundary coverage, fail-first mutations, and weighted speed
  measurement before any model-level run. Keep the default route unchanged
  unless full-model TTFT and regression gates pass.

## Open questions

The user confirmed the 16k and 32k comparison contexts, then changed the
short-turn TTFT target to 400 ms or less. Verification uses interactive-terminal
chat because that is the path in the user's CLI transcript. Cold long-prompt
TTFT is reported independently because the 400 ms target applies to typical
short turns with resident history.

The verified model's minimum weight-plus-KV traffic puts the 32k upper bound at
13.95 tok/s on 273 GB/s rated bandwidth, before auxiliary traffic or compute.
R3 combined with R4 requires at least 15.484 tok/s. Which threshold should be
revised if implementation reaches the measured hardware limit: the 15.8 short
target, or the ≤2% long-context drop? Until this is resolved, these criteria
cannot jointly be declared complete.

Technical questions for the T5 experiments, to be answered by measurement:

- Which small-query geometry preserves enough independent MMA chains while
  avoiding the 128-row padding cost on the actual eight projection shapes?
- Does a 64-row K4 tile eliminate the repeated packed-weight sweep at rendered
  Q=33–51 without losing more to staging or reduced occupancy?
- Can a fixed 18 KiB ping-pong K4 stage overlap dequantization and MMA enough to
  offset its expected occupancy loss on M4 Pro?
- Does halving K4 KCHUNK reduce staging pressure enough to offset twice as many
  K-stage/barrier cycles for the 32x64/4SG candidate?
- Can a 32x128/8SG K4 tile reduce threadgroup count and activation reloads for
  short rendered batches without losing throughput to register pressure or
  lower scheduling parallelism? The 64-wide K-chunk would exceed the measured
  staging budget, so first test KCHUNK=32 and retire unless it clears the
  existing exactness and weighted-speed gates.
- Does doubling the best 32x64/4SG K4 tile's KCHUNK from 64 to 128 reduce
  barrier and prefetch cycles enough to offset its 26,624 B static
  threadgroup-memory footprint? The candidate is eligible only if the device
  accepts its pipeline within its memory/thread limits; exact K order and
  output bits must remain unchanged.
- Can the exact K4 two-word state extraction avoid 64-bit window assembly and
  shifts by using equivalent 32-bit shifts/ORs? This is an integer-decoder-only
  change; preserve all 16 extracted state bits and MCG half conversion.
- Can the two K4 states produced together be converted with one elementwise
  `half2` addition instead of two scalar half additions, preserving each
  output's FP16 bits and the full MMA accumulation order?
- Does specialization plus a smaller tile meet the required approximately
  5.3x projection improvement? Do one-word-per-lane shuffles help beyond a
  simpler two-word K4 decoder?
- What are the exact rendered sizes for the frozen 15/20/25/30 content-token
  fixtures, and can the 33–64 row cases meet the same absolute target?
- How much does attention over resident 16k/32k history add after the projection
  bottleneck is removed? The current short-history profile does not answer it.

These are unresolved engineering measurements, not reasons to guess a result
or change the user's target. The user has authorized the T5 implementation, but
the measurements and all acceptance gates remain mandatory.
