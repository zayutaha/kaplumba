# T116 — Gate/Up second-trip activation prefetch evaluation

## Candidate
Tested in `crates/engine/tests/fused_mlp_quad_words.rs` against production `linear_gemv_ishizuki_k3_fused2_2col`.
The candidate hoists the second trip's four aligned `half2` activation loads (`xr0b`, `xr1b`) before the first trip's MCG decode and accumulation, overlapping activation load latency with the first trip's integer-heavy MCG operations.

## Parity and sabotage verification
```sh
cargo test --release -p kaplumba-engine --test fused_mlp_quad_words fused2_second_trip_activation_prefetch
```

1. **Exact raw-f32 output parity:**
   `fused2_second_trip_activation_prefetch_matches_raw_outputs` passed at:
   - Boundary shape: K=256, N=256, stride_x=0 (0 differences).
   - Production shape: K=5376, N=21504, stride_x=5376 (0 differences).
   - All outputs verified finite from NaN-prefilled memory.

2. **Fail-first sabotage verification:**
   `fused2_second_trip_activation_prefetch_sabotage_fails` tested with `corrupt_second_activation = true` (sabotaging the hoisted activation pointer offset to `tkx + 1u` instead of `tkx + 0u`).
   At K=512 (where the unrolled 2-trip loop executes), the test panicked cleanly:
   `prefetch Gate raw FP32 mismatch at K=512, N=256, index=0: candidate=0xc021e250, production=0x3f9f31d8`.
   Sabotage confirmed functional and reverted.

## Microbenchmark measurements
Ran `fused2_second_trip_activation_prefetch_streaming_microbenchmark` on Apple M4 Pro (20 GPU cores) using rotating buffers (4 rotations, 32 reps per sample, 1,008 threadgroups) with randomized A/B/A order across 20 samples (30 candidate passes, 30 production passes).

### Trial 1
- Candidate: median 13.379 ms, mean 13.340 ms, stdev 0.212 ms (207.39 GB/s)
- Production: median 13.409 ms, mean 13.324 ms, stdev 0.231 ms (206.94 GB/s)
- Delta: -0.029 ms (-0.22%), within measurement spread (±0.21 ms).

### Trial 2
- Candidate: median 13.398 ms, mean 13.397 ms, stdev 0.186 ms (207.10 GB/s)
- Production: median 13.394 ms, mean 13.310 ms, stdev 0.229 ms (207.16 GB/s)
- Delta: +0.004 ms (+0.03%), within measurement spread (±0.19 ms).

## Conclusion
The candidate shows no repeatable difference outside same-kernel A/A noise (delta is between -0.22% and +0.03%, while sample stdev is ~1.6%). Moving activation loads ahead of MCG decode does not reduce execution time because the kernel's dominant bottleneck on M4 Pro is the AGX Integer+Complex ALU execution (85.31% issue limit), not activation memory latency (activations are only 10.75 KB and fit entirely in cache).
Per plan criteria ("Retain only if the candidate's median win exceeds measured spread"), T116 is closed as a null result. Production `linear_repacked.metal` is kept unchanged.
