# Follow-up 4: we measured everything you asked; now design the kernels

You have the repo. Measurements: spec/ideas-25tps/64-radical-prefill-tests/ (x1-report.md, evidence/x2/summary.txt, evidence/x3/kernel-time-summary.md, evidence/x3/trace-optrace.jsonl.gz = per-dispatch GPU µs with expert live/executed rows), spec/ideas-25tps/63-fable-experiments/ (e1-report.md, evidence/e3/results.txt), spec/ideas-25tps/59-followup-ttft-300ms/evidence/t4i/. Engine code: the worktree ~/.kaplumba/dev/wt-64a (installed load-62 build + trace), the CPU split code in ~/.kaplumba/dev/wt-800-p3a/runtime/ops/Cpu*, the T4i diff = commit 1f2b744 in ~/.kaplumba/dev/wt-59-t4i. Read the evidence first, then the code. Every claim must
cite a file:line, or a number from evidence/, labelled MEASURED / DERIVED / GUESS.

## What we measured since your last answer (all in evidence/)
- **X1 storage:** lossless compression of the expert tensors reaches only 1.009x (field entropy 7.7-7.9 bits/byte).
  The SSD peaks at 7.71 GB/s (4 MiB requests, 64 threads, F_NOCACHE). 46.3 GB per paste5k → a 6.0 s floor, so
  800 tok/s (5.985 s) is ruled out for a fresh prompt. Your designs A/B/C all fail the storage gate.
- **X3 per-kernel GPU time,** paste5k, each dispatch timed alone: 11.89 s GPU busy.
  - Routed experts: `moe_expert_gguf_m32l_*` 4.48 s, at 4.94 useful TFLOPS.
  - Dense GGUF projections: 4.95 s.
  - `moe_expert_load` slot copy: 0.65 s.
  - Attention 0.61, GDN 0.39, HC 0.39, bf16→f32 conversions 0.17, MoE glue 0.23.
  - Routing is very skewed: per layer, 386-465 distinct experts, max 1,400-3,800 rows/expert in a 6,144-row capture.
- **X2 concurrency (microbench, real weights, 2048 rows):**
  - The production m32l expert GEMMs run at 5.6-5.8 useful TFLOPS, and are unchanged (±0.4%) while the CPU runs
    whole exact jobs.
  - The CPU (cpuMatmulBf16) sustains 1.6-1.75 TFLOPS on whole jobs, at -3..+8% when concurrent.
  - Bitwise CPU == GPU.
- **E3:** placement-sparse mapping works (0.045 ms round trip; Private storage only).
- **T4i (follow-up feature):** a split-invariant prefill (same answer whatever the chunking) now passes bitwise.
  But it forces ≤32-row prefill calls onto the big prefill tile, costing 0.58 → 1.44 ms per Q4K call at M=5, and
  disables tail-only pruning. See commit 1f2b744.

## New target
Exact, fresh paste5k: **~8 s (600 tok/s) as the committed plan**, and as close to 6.0 s (the SSD floor) as you can
justify. Same rules as before: bitwise-identical output; peak memory ≤ baseline + 500 MB; decode not slower; no new
hardware; C++/ObjC++/Metal only.

## What I want
1. **Routed-expert GEMM redesign, concretely** (biggest lever: 4.48 s at 4.94 TFLOPS vs ~7.1 dense).
   - Read `moe_gguf.metal`, `moe_expert_slab.h`, `gguf_tile.h`/`gguf_sgmatrix.h`, `quant_formats.h` and the
     dispatch code in `MoE.cpp`.
   - Explain exactly why m32l loses ~30% vs dense, using the X3 expert-dispatch metadata
     (the `stage` records in evidence/x3/trace-optrace.jsonl.gz: live vs executed rows per dispatch, quant, N, K).
   - Then give a kernel design that keeps each output's K accumulation order identical to today's m32l (so outputs
     stay bitwise equal): tile shapes, how tails are handled for the skewed histogram, dequant reuse, threadgroup
     memory, occupancy. Give its expected TFLOPS with arithmetic, and the Metal kernel code (or close pseudo-code)
     for the inner loop.
2. **The 0.65 s `moe_expert_load`:** what is it doing (`ExpertStore.cpp`, `gguf_repack.metal`)? Can it be overlapped,
   moved to a blit/other queue, or removed while staying exact?
3. **The whole-job CPU plan in this engine's layer-major order** (`QwenTarget.hpp` addPrefillLayers ~651-695,
   `CpuColumnSplit.cpp`).
   - Which jobs should the CPU own (shared expert? whole projections of another chunk?), and where are the sync
     points?
   - How much does it save at C = 1.65 TFLOPS with G unaffected?
   - Give a timeline per layer.
4. **A fast small-M exact kernel** for the follow-up feature: same per-output K order as the prefill tile
   (`gguf_tile.h`), but efficient at M = 1-32 rows. Is that possible, and at what cost vs the staged tile?
5. **A combined forecast:** paste5k TTFT after (1)+(2)+(3), with an overlap budget against the 6.0 s storage floor.
   Then: the next things to try for 6-7 s, and your probability for each.
6. Anything crazy but exact that I've missed, now that you can read the code.
