# implementation notes

## Result (code on splash branch agent/k19, wt ~/.kaplumba/dev/wt-k19): KILL, prefetch-distance-2 gives 0%
- Microbench (no model): build/engine-tests/gguf-projection-benchmark build/splash.metallib q80 2560 2560 none 150
  (make build/engine-tests/gguf-projection-benchmark). q80 2560x2560 = 6.97 MB, quiet GPU, 8 rows, staged:
  S2 0.0377 ms, S4 0.0383 ms = ~182 GB/s (67% of 273), ~1.5x the 118 GB/s in the SPLASH_GPU_OP_TIMES dump.
  With another process on the GPU the same case read 0.047-0.065 ms (110-150 GB/s): the dump's 118 GB/s is
  per-dispatch timestamp + contention inflated, not kernel headroom. 22 MB shape (8192x2560): 228-240 GB/s.
- Variant: gguf_staged_steps_pf2 (gguf_staged_tile.h), two payloads in flight per simdgroup; kernels
  gguf_decode_<fmt>_m8_{a,a_pf2_f32,r,g}_pf2; host switch SPLASH_DENSE_PF2=1 (LinearGguf.cpp decodeKernel).
  3 interleaved A/B pairs, quiet GPU, S4: 0.0382/0.0382, 0.0383/0.0393, 0.0382/0.0382. No difference: the tile is
  not limited by outstanding loads; the rest of the gap is launch/ramp/tail of ~7 MB dispatches.
- Not done: T1 MoE byte accounting, T4/T5, T6 ABAB/exactness/sabotage: no speedup to prove, so no model run.
  The gguf-projection correctness test fails to start (missing Metal function test_copy_u32, test metallib not built
  here), so pf2 bit-identity is unverified. Do not enable.
- For the 25 tps goal: profiler per-op GB/s is not a valid headroom signal; per-dispatch overhead (168 q80
  dispatches/cycle, ~6 MB each) is the cost, so fewer/fused dispatches would help, not faster kernels.
