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

## X2 Whole-job CPU/GPU concurrency (after X1; separate task)
Measure useful TFLOPS of the production routed-expert GEMM kernels on the GPU (real quant types, a real per-expert
row histogram from one paste5k layer), alone vs while the CPU runs whole independent exact jobs (the shared-expert
gate/up/down for the same rows), and the CPU's TFLOPS alone vs alongside. Gate: the joint G+C, and Fable's
normalized compute window ≤ 6.509 s (A) / ≤ 5.925 s (B). Details are written before launch.

## Acceptance
Short reports with numbers and evidence paths; the verdict lines answered.
