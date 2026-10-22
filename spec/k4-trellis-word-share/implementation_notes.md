# Implementation notes

## Initial rationale

- Parent TTFT profile attributes 1,396.736 ms of a 1,433.47 ms first-visible turn to the seven projection families; the prefill kernels dominate.
- T5g40's smaller tile helped only Q14/Q16 and regressed Q24–32. This experiment preserves the measured 32x64/4SG geometry and changes only packed K4 word delivery.
- `linear_gemm_mma_k4_32x64_4sg` loads words at lanes `(lane+31)&31` and `lane` in both initial prefetch and next-chunk prefetch. K4 extraction only uses those two words. A shuffle can replace the neighbor load without changing the state formula.
- `simd_shuffle` is already used in `crates/kernels/src/attention.metal:1376` and `crates/kernels/src/linear_repacked.metal:370–372`.
- Apple primary references: [Creating threads and threadgroups](https://developer.apple.com/documentation/metal/creating-threads-and-threadgroups) documents SIMD-group execution; [Apple Metal Tech Talk 10876](https://developer.apple.com/videos/play/tech-talks/10876/) introduces SIMD shuffle/fill.
- `scripts/gpuq status` on 2026-10-22 reported <1 GiB top-unused and ~4.2 GiB swap. No model load is allowed in this state.

## T1 implementation

Added `linear_gemm_mma_k4_32x64_4sg_word_share` (variant 23), cloned from the
measured 32x64/4SG K4 route. It loads one current trellis word per lane and
reconstructs the preceding lane's word with `simd_shuffle`; extraction, MCG,
staging, MMA sequence, and stores are unchanged. The variant is forced-only,
K4/MCG-gated, Q≤32, and N%64=0. Pipeline construction passed via
`scripts/gpuq try -- cargo test -p kaplumba-kernels --test tile_mma_variants
k4_specialized_decode_dispatches_and_preserves_raw_and_final_bits -- --exact
--nocapture` (1 passed); this test constructs all pipelines.

## T2 exactness and dispatch

Candidate raw FP32 and finalized FP16 bits matched 32x64/4SG for all eight
checkpoint projection shapes at Q=14,16,24,26,28,29,32, with packed offset
32 and output canaries. Forced Q33 and K3 requests fell back to variant 1. A
fail-first mutation changed the selected candidate identity to baseline; the
candidate test failed with `left: 1, right: 23`, then passed after restoration.
The full tile suite passed 19 tests with 12 ignored in 38.43 s. Logs:
`evidence/fail-first.log`, `evidence/exactness.log`, and
`evidence/clean-suite.log`. No model was loaded.
