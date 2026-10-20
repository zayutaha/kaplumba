# Synthetic K4 column-major route A/B

Status: preliminary diagnostic only. No checkpoint tensor or full model was
loaded. This is not an end-to-end quality or performance result.

## Setup

- Source: main worktree at `48d0c30f090c8e3fa8b2fb81ee47e3fe6e461d6f` plus the
  uncommitted diagnostic test in `crates/engine/tests/rate4_colmajor_bit_exact.rs`.
- Shape: `5376x8192`, integer 4 bpw, column-major packed tile grid.
- Candidate: `linear_gemv_ishizuki_k4_colmajor_contig4_bench`.
- Production route: `linear_gemv_exl3_k4_mcg`, exercised through the actual
  `LinearKernels::encode_gemv` dispatcher (not `encode_gemv_named`).
- Inputs/signs and weights were deterministic synthetic values. The independent
  scalar reference decoded the row-major packed tiles with Rust
  `exl3::decode_tile`, then applied the input/output Hadamard transforms.
- Test command:

  ```bash
  scripts/gpuq try -- cargo test -p kaplumba-engine --test rate4_colmajor_bit_exact synthetic_k4_colmajor_production_fallback_vs_bench_candidate -- --ignored --exact --nocapture
  ```

## Result

```text
candidate vs production output: 8133/8192 differ, max 467 ULP;
  normalized_l2=2.475233e-2, max_abs=2.908707e-5, reference_max_abs=1.473427e-3
shape=5376x8192@4
candidate pairs_us=[671, 872, 1010], median/min/max/MAD=872/671/1010/138
production pairs_us=[1119, 1253, 909], median/min/max/MAD=1119/909/1253/134
CPU reference: candidate 3351/8192 differ, max 4 ULP,
  normalized_l2=3.338271e-4, max_abs=4.768372e-7
CPU reference: production 8138/8192 differ, max 466 ULP,
  normalized_l2=2.475460e-2, max_abs=2.908707e-5
```

The candidate is markedly closer to the scalar reference on this synthetic
case; the candidate and production outputs differ substantially, so this does
not justify switching the production route. The three kernel-only debug-profile
timings were modestly in the candidate's favor, but actual-weight timings did
not reproduce a speedup. Neither set establishes full-model throughput.

## Test behavior and limits

- `the_four_and_six_bpw_colmajor_kernels_match_the_cpu_reference` separately
  failed at synthetic `128x1024@4`: 142/1024 output values differed by at most
  1 ULP, and the K3 comparator differed at 134/1024 by at most 1 ULP. The
  failure was the test's absolute 0.5% differing-output-count assertion; its
  max-ULP assertion passed. This is a calibration/assertion issue to reconcile,
  not evidence of a production defect.
- `production_route_never_sends_four_bit_column_major_weights_to_row_major_kernel`
  passed and resolved the current production route to the layout-aware EXL3
  implementation. The candidate is not reachable by production dispatch.
- `cargo fmt --all -- --check` passed after adding the temporary diagnostic.
- Host status before this run reported 1.9 GiB top-unused and 2825 MiB system
  swap; no model process was running. Only the bounded synthetic buffers were
  allocated. This host observation is not a model-load or swap-causality test.

The follow-up real-weight comparison is recorded in
`2026-10-20-real-k4-projection-route-ab.md`.
