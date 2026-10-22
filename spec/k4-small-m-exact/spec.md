# Exact small-M K4 native MMA experiment

## Goal

Test whether a K4/MCG column-major native 8x8 MMA work distribution can reduce short interactive prefill enough to advance the <300 ms warm-chat TTFT goal. The experiment must preserve all outputs bit-for-bit and remain forced-only until the parent TTFT acceptance is proven.

## Non-goals / restrictions

- No quantization, precision changes, approximate arithmetic, changed K accumulation order, quality loss, skipped layers, or speculative decoding.
- No changes to model weights, KV representation, cache ownership, default routing, admission, pinning, or one-shot/server paths.
- No context-sized scratch, decoded-weight cache, extra model-sized copy, or input-dependent work moved outside TTFT timing.
- Use existing activation/output buffers and fixed-size threadgroup staging only.
- Do not load the model while `scripts/gpuq status` reports less than 14 GiB available. Synthetic Metal tests must still use `scripts/gpuq try --`.
- Synthetic wins do not prove TTFT. Keep R2 open until end-to-end median TTFT is <300 ms across its required prompt/history buckets and no sample exceeds 350 ms.

## Requirements

1. Candidate is forced-only, eligible only for K4/MCG column-major projection shapes and explicitly tested query counts. All other shapes use the current route.
2. Preserve FP16 activation/weight operands, FP32 accumulators, per-output ascending K accumulation, MCG conversion and output finalization sequence.
3. Before timing, compare candidate against the production route for raw FP32 bits and finalized FP16 bits across all eight checkpoint projection shapes, packed offsets, guards, output bounds, tails, and query boundaries around 8-row/16-row/32-row tile edges.
4. A fail-first mutation at the production test entry point must prove that the intended candidate dispatch is exercised; record the observed and expected variant IDs.
5. Run interleaved, warmed, checkpoint-weighted A/B/A GPU-timestamp comparisons with rotating packed-weight buffers and A/A controls at Q=14,16,24,26,28,29,32. Report per-shape medians, ranges, MAD, weighted totals, actual computed rows, and A/A spread.
6. Candidate advances only if every short-query bucket relevant to the candidate is bit-exact and both independent weighted runs beat `max(5%, weighted A/A spread)`. Otherwise remove its production kernel/selector/timing probe and preserve the evidence.
7. Only after synthetic qualification and healthy memory admission may an end-to-end chat A/B be attempted. It must use the frozen renderer fixtures, resident model/KV history, exact output comparison, unprofiled timing, and the parent spec's 10-run acceptance protocol.

## Acceptance criteria

- Candidate passes all exactness, bounds, offset, tail, dispatch, and fail-first gates.
- Two independent weighted A/B/A runs pass the usefulness gate at every tested Q.
- If it reaches full-model testing, compare at least ten A/B turns per frozen prompt/history bucket and report medians, maximum, A/A spread, and output-token equality.
- This task is complete when the candidate is either removed with decisive negative evidence or retained forced-only with all synthetic gates passed. The parent <300 ms requirement remains open unless its full end-to-end acceptance passes.

## Open questions

None. The existing parent specification supplies the hardware, checkpoint, exactness, TTFT definition, and no-quality-loss constraints.
