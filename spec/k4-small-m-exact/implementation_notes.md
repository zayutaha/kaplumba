# Implementation notes

## Initial evidence

- Existing TTFT profile: `spec/4bpw-long-context-ttft/evidence/forced-prefill-profile.log` attributes 1,396.736 ms across the seven projection families; first-visible was 1,433.47 ms. Setup, token selection, detokenization, and callback/flush are approximately 1 ms combined. The dominant work is projection prefill.
- Existing interactive short-route measurements: T5g23 hot protocol measured 485.697 ms weighted projections at Q14; actual chat candidate turns were 810, 850, and 1,008 ms. This remains above 300 ms.
- Existing T5g34/T5g38 candidate chains remain ~416–428 ms at Q14 and ~483 ms at Q24. T5g39 KCHUNK128 lost 6.165% and 3.406% and was removed.
- `scripts/gpuq status` on 2026-10-22: no active GPU holder, ~0.9 GiB top-unused, ~4,341 MiB swap. Do not load the model under this state.
- No candidate code has been added for this spec yet.

## T1 implementation

Added `linear_gemm_mma_k4_8x32_4sg` (variant 22), forced through the existing
test override only. Four SIMD groups each own one 8-column output fragment;
each group traverses all K chunks in ascending order. The kernel uses an 8x64
activation stage and fixed 64x40 half B stage; no extra buffer or default/env
route was added. Host eligibility requires K4/MCG column-major, Q≤32, N%32=0,
and pipeline capacity ≥128 threads. `scripts/gpuq try -- cargo test -p
kaplumba-kernels --test tile_mma_variants
k4_specialized_decode_dispatches_and_preserves_raw_and_final_bits -- --exact
--nocapture` passed 1/1 and constructed all pipelines including the candidate.
Candidate-specific correctness, dispatch sabotage, and timing remain pending.

## T2 correctness and dispatch

Candidate exactness test compares the 8x32 route against 32x64/4SG at
Q=1,7,8,9,14,16,24,25,31,32 for all eight installed checkpoint K/N shapes.
Raw FP32 and finalized FP16 bits match; packed data starts at byte offset 32,
the harness checks output canaries, and Q33 forced candidate selection falls
back to variant 1. A fail-first mutation changed the candidate's selected
variant ID to baseline; the test failed at its actual dispatch assertion with
`left: 1, right: 22`. After reverting, exactness passed again. The entire
non-ignored `tile_mma_variants` suite passed: 19 passed, 12 ignored, 41.94 s.
Logs: `evidence/fail-first.log`, `evidence/exactness.log`. T3 weighted timing
remains pending.
