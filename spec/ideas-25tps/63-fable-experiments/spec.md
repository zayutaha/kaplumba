# Spec 63: Fable's three prefill experiments (measure only)

## Goal
Measure the three numbers an outside review (Claude Fable, spec/prefill-800-implementation/fable-prompt.md and
fable-followup-1.md) says decide whether 800 tok/s prefill is reachable, then hand them back to it. No optimisation.

## Facts to start from (coordinator, verified in code)
- Prefill is LAYER-MAJOR across chunks: per layer, every chunk's routing, then ONE load of the union of experts any
  chunk routes, then each chunk's routed work (runtime/model/QwenTarget.hpp:651-695, addPrefillLayers;
  SPLASH_PREFILL_EM_PER_CHUNK=1 is a diagnostic per-chunk mode). So each layer's experts are loaded once per prompt,
  not once per chunk. Fable's "three sweeps" byte model assumed otherwise.
- Expert bytes ~1.0-1.1 GB per layer (512 experts x ~2.07 MB, IQ2_S/IQ3_XXS gate/up + IQ4_NL down), ~50 GB for 48
  layers; arena ~4,200 slots (~8.7 GB). RAM 24 GiB.
- Build = installed splash-chat engine: branch agent/load-62 HEAD (8d0524c). Benchmark paste5k (4,788 executed tokens),
  12.1 s TTFT (11.5 s with the accepted CPU split, wt-800-p3a 5d37493, SPLASH_PREFILL_CPU_SPLIT=1).

## Rules
All model/GPU runs via spec/ideas-25tps/bench_common/gpujob.py, with env flags INSIDE the command (`-- env K=V cmd`;
gpujob drops the caller's environment). Instrumentation default off; flag-off output md5 unchanged. Numbers labelled
MEASURED/DERIVED. No product optimisation in this spec. Each agent works only in its own worktree/scratch dir.

## Requirements
- E1 Byte + critical-path ledger for cold-slot paste5k (and a second back-to-back run for page-cache-warm):
  physical bytes read from disk by the process during prefill (proc_pid_rusage ri_diskio_bytesread before/after, and
  per layer if possible); expert slot loads (count, bytes) per layer; bytes served from page cache vs disk where
  attributable; per layer: load issue/complete times vs that layer's GPU compute start/end; achieved SSD read
  throughput; total time the GPU waits for expert loads; the pool shrink/grow. Answer: is prefill bounded by SSD bytes,
  GPU compute, or waits? Fable's thresholds: physical reads >41 GB rejects 800 at 7 GB/s.
- E2 Concurrent exact CPU+GPU matmul throughput on the real dense shapes at 2048 rows (GDN qkv 2560->10240, gate
  2560->6144, out 6144->2560; attn q 2560->12288; HC down 10240->320 / up 320->10240; shared expert 2560->640->2560),
  using the production GPU kernels and the accepted CPU split code: GPU-only vs best split, with and without a
  background memory-copy load (loader-like), useful TFLOPS, bitwise check + sabotage. Threshold: 9.645 TFLOPS
  aggregate needed for 800 even with zero other work.
- E3 Placement-sparse buffer probe (standalone ObjC++, no engine): can a contiguous virtual scratch buffer be mapped
  over three separate 64 MiB regions of one placement heap on this OS/GPU (macOS 26+ API:
  newBufferWithLength:options:placementSparsePageSize:, MTL4CommandQueue updateBufferMappings:heap:operations:count:,
  events for ordering)? Correctness pattern test + 4 sabotages (bad map, bad guard, bad refill, missing event wait),
  mapping round-trip time and sparse-vs-plain kernel speed (ABAB x5). Gate from Fable: round trip + penalty <= 50 ms.

## Acceptance
Three short reports with numbers (MEASURED/DERIVED) and evidence paths; a combined summary for Fable.
