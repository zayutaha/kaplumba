# Spec 64: tests for the radical 800 design (measure only)

## Goal
Run the cheap kill-tests from Fable's radical answer (spec/prefill-800-implementation/fable-followup-3.md and its
reply). They decide whether a compressed-storage + whole-job CPU/GPU pipeline is worth building. No product change.

## Restrictions
- Measure only. No engine/product code changes; nothing installed. Standalone tools in their own dirs.
- Model files are read-only: never write, move, or rewrite them. Do not create a second model-sized file (disk is
  nearly full). Sample files, at most 4 GB total, go only in the job's own scratch dir and are deleted at the end.
- All runs that read model files at volume, or use the GPU, go through spec/ideas-25tps/bench_common/gpujob.py
  (env flags inside the command). No new hardware. Tool RAM at most 3 GB.
- Numbers labelled MEASURED/DERIVED/GUESS. Medians of at least 5 repeats, with spread.

## X1 Storage assay: compression ratio + real SSD read ceiling
1. **Compression ratio of the real expert tensors.**
   - Find the model the installed splash-chat uses, and its GGUF files.
   - From a stratified sample (every 4th layer, 1-2 GB in total, all three expert quant types: IQ2_S, IQ3_XXS,
     IQ4_NL), measure:
     a. per-field order-0 entropy (grid IDs, sign codes, local scales, base fp16 scale; block layouts as in
        llama.cpp ggml-common.h);
     b. the real lossless ratio with Apple's Compression framework (LZ4, LZFSE, zlib, LZMA) on chunks of 64 KiB, 256 KiB
        and 1 MiB, raw and after a reversible field-split/byte-shuffle;
     c. the expected ratio of an order-0 field-wise entropy coder (rANS/FSE estimate = the entropy plus framing).
   - Report per quant type, plus the paste mixture weighted by the real per-tensor bytes of the routed experts.
   - Round-trip every codec case bitwise (decompress, compare). Sabotage: flip one byte, so the check must fail.
2. **Decode throughput:** GB/s of decompressed output for the best 2 codecs on 1, 4 and 8 CPU threads.
3. **SSD read ceiling** on the model files themselves:
   - Read with F_NOCACHE: pread with 1-64 threads/queue depth, request sizes 64 KiB, 256 KiB, 1 MiB and 4 MiB;
     dispatch_io as well if easy.
   - Use fresh, non-overlapping file regions on every trial, so nothing is served from the page cache. Spread the
     reads over at least 20 GB in total, and check ri_diskio_bytesread so they're physical.
   - Also measure the read ceiling while the CPU decoder runs at the same time.
4. **Verdict** against Fable's gates:
   - Design A: (3.25 + 49.951/c)/S ≤ 5.61 s.
   - Design B/C: ≤ 5.21 s.
   - Raw-only: S ≥ 8.3 GB/s.
   (Here c is the measured expert compression ratio and S the measured read GB/s, both with the decoder running.)
Deliverable: evidence/x1/ + x1-report.md.

## User goal update (2026-11-18)
X1 showed storage alone rules out 800 (46.3 GB / 7.71 GB/s = 6.01 s). The new target is **paste5k TTFT ≤ 6.8 s
(≈700 tok/s)** under the same rules. Storage (≈6.0 s) fits only if the GPU+CPU math fully overlaps the reads, so
the math must fall from 10.9 s to ≈6.5 s. X2 and X3 measure whether that's plausible.

## X2 Whole-job CPU/GPU concurrency (microbenchmark, no model load)
- Measure the useful TFLOPS of the **production routed-expert GEMM kernels** (gate, up, down; real IQ3_XXS/IQ2_S
  gate/up and IQ4_NL down weights, read from one layer of the real GGUF) at 2048 rows with top-10-of-512 routing.
  Use two routing cases: (i) uniform random; (ii) the real per-expert row counts from X3's histogram once it
  exists, otherwise a skewed GUESS case, labelled as such.
- Run: (a) GPU expert GEMMs alone; (b) the CPU (exact CpuMatmul / CPU split code) running whole independent jobs
  alone, namely the shared-expert gate/up/down for the same 2048 rows and one GDN qkv projection 2048×2560→10240;
  (c) (a) and (b) concurrently.
- Report: G = GPU useful TFLOPS concurrent, C = CPU useful TFLOPS concurrent, each alone too. Use ABAB ≥5 with
  medians and spread. The CPU outputs must be bitwise equal to the GPU reference, plus a sabotage that fails.
- DERIVED verdict: Fable's window T = (56.653 + G·U)/(G + C) + 0.15 with U = 0.70 s, compared against 6.8 s. Also
  state the expert-kernel useful TFLOPS against the dense 7.0-7.2.

## X3 Per-kernel-class GPU time trace for paste5k (instrumentation, default off)
- Port the spec 58 op-trace diagnostic (spec/ideas-25tps/58-prefill-800-exact/bench/op_trace.diff: per-dispatch
  kernel name, grid, GPU µs) to the installed load-62 build, behind a flag (e.g. SPLASH_OP_TRACE=path).
- Add per routed-expert dispatch: the stage (gate/up/down or fused), the quant type, the live rows vs executed
  (padded) rows, N, K and the expert count. Add per layer and chunk: the per-expert row histogram (SPLASH_MOE_TRACE
  may already provide routes).
- Run paste5k once traced and once untraced via gpujob, and report the perturbation.
- Emit one sorted table: class + quant + M-bucket → dispatches, GPU time sum, useful TFLOP, executed-tile TFLOP,
  useful/tile TFLOPS, padding fraction. Cover all classes in Fable's partition (routed expert stages, shared
  expert, router, GDN qkv/gate/out/alpha-beta/conv/recurrence, attention q/kv/out/scores, indexer, HC
  down/up/inject/norm-mix, PLE, norms/elementwise, head, copies/other). Also give the time outside any kernel
  (GPU idle within the prefill window).
- The flag-off paste5k md5 must equal 47452f3071195907d4b76af5ab70ec7e. Sum of class times + idle ≈ TTFT within 5%.
- Answers: the routed-expert total (Fable predicts ~4.2 s), the padding fraction, the HC times, and the GPU idle
  time.

## Acceptance
Short reports with numbers and evidence paths; the verdict lines answered.

## User requirement (2026-11-18): scale check
If any build reaches paste5k ≤ 6.8 s (≈700 tok/s), also measure, with the same build and an interleaved baseline:
paste8k, a ~16k-token paste (≤ max context 16,384 including generation; the largest that fits), and the other
ident.py prompts (short, chat4, mid, followup). Report tok/s for each (executed and payload), against the baseline,
and say whether ~700 tok/s holds at 8k and 16k. Expect attention cost to grow with context; report where it bends.
Output identity on all of them is required, as always.
