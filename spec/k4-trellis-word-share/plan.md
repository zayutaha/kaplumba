# Plan: K4 trellis word sharing through SIMD shuffle

## Architecture and data flow

Clone `linear_gemm_mma_k4_32x64_4sg`. In each lane, retain only the current packed word for each `(K tile, 16-column tile)` in the per-thread prefetch array. At decode, obtain the preceding lane's current word with `simd_shuffle(current, ushort((lane + 31) & 31))`, then form the same 64-bit window used by the baseline. Apply the unchanged K4 state extraction, MCG transform, half conversion/add, threadgroup B staging, native MMA, and output stores.

Existing source already uses `simd_shuffle` for cross-lane reads (`crates/kernels/src/attention.metal:1376`; `crates/kernels/src/linear_repacked.metal` also shuffles 64-bit values). Apple's Metal docs describe SIMD groups as lockstep thread groups; the lane count is 32 on Apple GPUs. The wraparound source remains inside each SIMD group.

## File touchpoints

- `crates/kernels/src/linear_prefill_k4.metal`: forced-only clone with one current-word load and a neighbor shuffle.
- `crates/kernels/src/linear.rs`: pipeline, test-only forced variant, K4/MCG and query/output eligibility.
- `crates/kernels/tests/tile_mma_variants.rs`: exactness, dispatch sabotage, weighted A/B/A probe.
- `spec/k4-trellis-word-share/evidence/`: raw logs and summary.

## Sequence

1. Add the candidate kernel and forced-only dispatch; compile it on Metal.
2. Add exactness coverage for all shapes/boundaries/offsets and prove fail-first dispatch.
3. Run the full focused tile suite.
4. Run two separate weighted A/B/A sweeps; keep or remove using the per-Q gate.
5. Only after a synthetic win, attempt full-model A/B if `gpuq status` shows healthy headroom and normal admission succeeds.

## Risks and fallbacks

- SIMD shuffle instruction latency may exceed the saved memory-load issue cost.
- The two baseline lane loads are coalesced and may be cache-hot, so the reduction in instructions may not reduce DRAM bytes or elapsed time.
- Metal lane index width or source-lane behavior could differ from assumptions; validate compilation and edge lane 0/31 exactness.
- Current system state is memory pressured (under 1 GiB top-unused, ~4.2 GiB swap). No model run is safe until that changes.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| Forced-only clone and fallback | T1 |
| Exact bits, offsets, tails, fail-first dispatch | T2 |
| Two-run weighted performance gate and cleanup | T3 |
| Full-model qualification only when safe | T4 |

## Outcome

T3 failed its two-trial weighted performance gate, so T4 was not run. The
forced candidate and its tests were removed. The parent plan's T5g8 direct
32-bit extraction and T5g9 paired half2 conversion are already completed and
rejected; do not repeat them as follow-up experiments.
