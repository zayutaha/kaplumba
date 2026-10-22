# Plan: exact small-M K4 native MMA experiment

## Architecture and data flow

Start from the measured chat route `linear_gemm_mma_k4_32x64_4sg` and the bounded-geometry analysis in `spec/4bpw-long-context-ttft/evidence/prefill-feasibility.md`. Prototype a forced-only kernel that keeps native 8x8x8 half-input/FP32-accumulator MMA and the complete ascending K loop, while changing SIMD-group ownership of independent query/output fragments to lower small-M work and improve active work distribution. Decode K4/MCG operands exactly. Do not split K among groups or reduce partial sums.

Data flow remains: existing transformed activation buffer + packed EXL3 K4 bytes → fixed threadgroup K4 staging → native MMA → existing FP32 output buffer → existing finalizer. Dispatch remains behind a test-only/explicit selector and falls through to the production route outside the tested domain.

## File touchpoints

- `crates/kernels/src/linear_prefill_k4.metal`: candidate kernel, fixed staging, output guards.
- `crates/kernels/src/linear.rs`: pipeline, forced selector, eligible shape/query gate, actual-dispatch test hook.
- `crates/kernels/tests/tile_mma_variants.rs`: exactness, bounds, offsets, tails, failure injection, warmed A/B/A probe.
- `spec/k4-small-m-exact/evidence/`: raw logs and result summary.
- `spec/k4-small-m-exact/tasks.md`, `implementation_notes.md`: task status and handover.

## Sequencing

1. Build a minimal forced-only variant and compile its Metal pipeline. If it exceeds resource limits, record and remove it.
2. Add fail-first dispatch assertion and exactness/bounds coverage; do not time until it passes.
3. Run the focused correctness suite through `scripts/gpuq try --`.
4. Run two independent weighted rotating-buffer A/B/A sweeps through `scripts/gpuq try --`; apply the per-Q usefulness gate.
5. Remove the variant if it fails. If it passes, keep it forced-only and wait for healthy memory before any model test.
6. Run parent-spec full-model A/B only when `gpuq status` indicates sufficient available memory; no forced load.

## Risks and fallbacks

- Small M may not provide enough independent MMA chains; register pressure, staging, or reduced occupancy can erase the saved padded work. The 16x64 experiments already lost, so no tile-size assumption is accepted without measurements.
- K4 extraction or MCG conversion can alter raw bits if operand construction changes. Keep the original half conversion/add sequence exactly and gate raw bits before finalization.
- Toolchain/resource limits may reject a new SIMD layout. Treat compilation failure as a candidate failure, remove incomplete production state, and retain diagnostics.
- System memory currently has under 1 GiB unused and over 4 GiB swap. Model A/B runs are postponed until healthy admission; this does not prevent offline review or bounded synthetic experiments when GPU access is available.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| Forced-only scoped candidate and fallback | T1 |
| Exact bits, bounds, offsets, tails, fail-first dispatch | T2 |
| Weighted synthetic performance gate and candidate removal/retention | T3 |
| Full-model TTFT qualification when safe | T4 |

## Outcome

T5g40's 8x32/4SG candidate was exact and improved Q14/Q16, but lost decisively
for Q24–32. It was removed with its selector and tests. See
`evidence/results.md`. The under-300 ms parent TTFT goal remains unmet.
