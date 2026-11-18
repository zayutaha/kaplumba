Thanks. We'll run the re-read audit. But you skipped the main part of my last message. Please do it now. Read the code;
don't estimate from summaries. Cite file:line for every claim.

## 1. Routed-expert GEMM redesign (the biggest lever: 4.48 s at 4.94 useful TFLOPS, vs ~7.1 for dense)
- Code: `~/.kaplumba/dev/wt-64a/runtime/metal/kernels/shared/moe_gguf.metal`; `runtime/metal/kernels/common/`
  (`moe_expert_slab.h`, `gguf_tile.h`, `gguf_sgmatrix.h`, `sgmatrix.h`, `quant_formats.h`); the dispatch in
  `runtime/ops/MoE.cpp`.
- Data: the `stage` records in
  `spec/ideas-25tps/64-radical-prefill-tests/evidence/x3/trace-optrace.jsonl.gz` give per-dispatch GPU µs, quant,
  live rows, executed rows, N, K and the expert count. Aggregate them yourself.
- Explain, from the code and that data, where m32l loses its ~30% against dense: padding, dequant cost per FLOP,
  occupancy/registers, threadgroup memory, dispatch shape, or memory traffic.
- Give a concrete kernel design that keeps each output's K accumulation order identical to today's m32l, so
  outputs stay bitwise equal:
  - tile shapes;
  - tail handling for the skewed histogram (386-465 experts per layer, up to ~3,800 rows on one expert);
  - dequant reuse;
  - simdgroup layout;
  - the expected TFLOPS, with arithmetic.
- Write the Metal inner loop as real code.

## 2. `moe_expert_load` (0.65 s GPU, paste5k)
What does it do (`runtime/model/ExpertStore.cpp`, `gguf_repack.metal`)? Can it be overlapped, moved to another
queue or a blit, or removed, exactly? How much is saved?

## 3. Whole-job CPU plan in this engine's layer-major order
`runtime/model/QwenTarget.hpp` (addPrefillLayers ~651-695) and `~/.kaplumba/dev/wt-800-p3a/runtime/ops/CpuColumnSplit.cpp`.
- MEASURED: C = 1.65 TFLOPS on whole jobs, with no GPU slowdown (X2).
- Which jobs should the CPU own, where are the sync points, and what is the per-layer timeline?
- What's the saving at C = 1.65?

## 4. A fast small-M exact kernel (follow-up feature)
Commit 1f2b744 in `~/.kaplumba/dev/wt-59-t4i` forces ≤32-row prefill calls onto the big prefill tile (`gguf_tile.h`)
for split invariance. That costs 0.58 → 1.44 ms per Q4K call at M=5.
- Design a kernel with the same per-output K order as the prefill tile but efficient at M = 1-32.
- Is it possible, and at what cost relative to the staged tile?

## 5. ANE
An earlier full investigation measured the ANE as a NO-GO for bitwise exactness: tree accumulation, 44% of
outputs ≥1 ULP off, RMSNorm FP16 overflow, different SiLU/exp tables.
- Either give a specific construction that makes one projection bitwise equal to the GPU's sequential fp32 chain,
  with its exact cost, or drop the idea.

## 6. Forecast
paste5k TTFT after 1+2+3 (+ re-read savings), with the critical path per lane against the 6.0 s storage floor.
