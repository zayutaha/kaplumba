# T116b — Down/O second-trip activation prefetch evaluation

## Candidate
Tested in `crates/engine/tests/fused_mlp_quad_words.rs` against production `linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved`.
The candidate hoists the second K-pair's aligned `half2` activation loads (`xr0b`, `xr1b`) before the first pair's MCG decode and accumulator updates in the unrolled loop, leaving SK2 split boundaries, shuffle reduction trees, and write semantics identical.

## Parity and sabotage verification
```sh
cargo test --release -p kaplumba-engine --test fused_mlp_quad_words colmajor_1col_sk2_second_trip_activation_prefetch
```

1. **Exact raw-f32 output parity:**
   `colmajor_1col_sk2_second_trip_activation_prefetch_matches_raw_outputs` passed at:
   - Boundary shape: K=256, N=256 (0 differences across split partials).
   - Production Down/O shape: K=5376, N=5376 (0 differences across 10,752 split partials).
   - All outputs verified finite from NaN-prefilled memory.

2. **Fail-first sabotage verification:**
   `colmajor_1col_sk2_second_trip_activation_prefetch_sabotage_fails` tested with `corrupt_second_activation = true` (sabotaging the second-pair activation pointer to `tkx + 1u`).
   At K=1024, N=256 (where the unrolled 2-trip SK2 loop executes), the test panicked cleanly:
   `onecol SK2 prefetch raw FP32 mismatch at K=1024, N=256, index=0: candidate=0x4049e478, production=0x408037e4`.
   Sabotage confirmed functional and reverted.

## Microbenchmark measurements
Ran `colmajor_1col_sk2_second_trip_activation_prefetch_streaming_microbenchmark` on Apple M4 Pro (20 GPU cores) at Down/O shape (K=5,376, N=5,376, 672 threadgroups, 4 rotations, 64 reps per sample) with randomized A/B/A order across 20 samples (28 candidate passes, 29 production passes, cold sample 0 excluded).

### Trial 1
- Candidate: median 3.649 ms, mean 3.717 ms, stdev 0.126 ms (190.10 GB/s)
- Production: median 3.657 ms, mean 3.714 ms, stdev 0.144 ms (189.69 GB/s)
- Delta: -0.008 ms (-0.21%), within measurement spread (±0.13 ms).

### Trial 2
- Candidate: median 3.638 ms, mean 3.737 ms, stdev 0.187 ms (190.68 GB/s)
- Production: median 3.636 ms, mean 3.729 ms, stdev 0.173 ms (190.78 GB/s)
- Delta: +0.002 ms (+0.07%), within measurement spread (±0.18 ms).

## Conclusion
The candidate shows no repeatable difference outside same-kernel A/A noise (delta is between -0.21% and +0.07%, well below sample stdev of ~4%). Moving activation loads ahead of MCG decode does not reduce execution time because the kernel's dominant bottleneck on M4 Pro is AGX Integer+Complex ALU throughput for MCG state extraction, not activation memory latency (activations are only 10.75 KB and fit entirely in cache).
Per plan criteria ("Retain only if the candidate's median win exceeds measured spread"), T116b is closed as a null result. Production `linear_repacked.metal` is kept unchanged.
