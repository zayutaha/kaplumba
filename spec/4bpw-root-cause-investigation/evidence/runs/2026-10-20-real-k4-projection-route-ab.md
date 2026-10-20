# Real K4 projection route comparison

Status: bounded projection diagnostic, not a full-model or end-to-end quality
result. It read one real tensor and its real input/output sign vectors from the
source 4/8 bpw checkpoint; no model loader, full manifest scan, or full-model
allocation ran.

## Setup

- Checkpoint: `/Users/zayaantaha/.kaplumba/models/Gxma-4-bit-split`.
- Tensor: `model.language_model.layers.0.self_attn.q_proj.trellis`, 5376x8192,
  4 bpw. `.suh` and `.svh` were read from the same safetensors shard.
- The source tile grid was transposed in memory to the exact column-major layout
  consumed by the repacked route. Input activations were deterministic synthetic
  values; real checkpoint weights and transforms were used.
- The candidate ran through `encode_gemv_named` as
  `linear_gemv_ishizuki_k4_colmajor_contig4_bench`. The comparison arm ran
  through production `encode_gemv`, whose resolved route was
  `linear_gemv_exl3_k4_mcg`.
- Independent scalar CPU reference used the original row-major tensor, Rust
  `exl3::decode_tile`, and the same transforms.
- Command:

  ```bash
  KAPLUMBA_TEST_MODEL=/Users/zayaantaha/.kaplumba/models/Gxma-4-bit-split \
    scripts/gpuq try -- cargo test -p kaplumba-engine --test rate4_colmajor_bit_exact \
    real_k4_q_projection_production_fallback_vs_bench_candidate -- --ignored --exact --nocapture
  ```

## Result

```text
production route: linear_gemv_exl3_k4_mcg
candidate vs scalar reference: 3737/8192 fp16 values differ, max 2085 ULP;
  normalized L2=3.392357e-4, max abs=0.001953125, reference max abs=3.1679688
production vs scalar reference: 3737/8192 differ, max 2086 ULP;
  normalized L2=3.392659e-4, max abs=0.001953125
candidate vs production: 12/8192 differ, max 3 ULP;
  normalized L2=4.975247e-6, max abs=0.00024414063
candidate times: median/min/max=3624/1133/3891 us
production times: median/min/max=838/832/1143 us
```

The two routes closely agree on this real projection and the candidate is about
4.3x slower by these medians. These three timings include the first dispatch
sample and are kernel-only debug-profile values, not release performance. This
is enough to reject a production switch on the current evidence; it is not a
whole-model greedy-quality test.

## Existing real-weight route suite

Also ran the existing ignored real projection suite, which covers the real K4
q/k/v/o/gate/up/down tensors, an alternate full-attention q projection, row and
column layouts, and an unaligned q offset. All assertions passed. Its
K4 mean-absolute-error/RMS bounds printed approximately `1.7e-4` to `1.8e-4`.
The test reports large maximum ULP counts for outputs near zero; its stated
metric is mean absolute error normalized by output RMS. This is projection-level
evidence only.

Command:

```bash
KAPLUMBA_TEST_MODEL=/Users/zayaantaha/.kaplumba/models/Gxma-4-bit-split \
  scripts/gpuq try -- cargo test -p kaplumba-engine --test rate4_8_real_weights_bit_exact \
  four_bpw_layers_and_the_eight_bpw_head_decode_real_weights_exactly -- --ignored --exact --nocapture
```

It passed in 95.84 seconds. Seven K4 module shapes were checked in both row and
column-major routes. Despite its function name, this test body does not exercise
the head; the separate ignored 8 bpw head test was not run. No 200-token
generation, full-model coherence, swap, or release-speed claim follows.

## Rejected initial control

An earlier version called `encode_gemv_named` for the EXL3 fallback arm rather
than the production `encode_gemv` entry point. On this real projection that
named-kernel-only arm returned normalized L2 `6.476e-2`, while production
dispatch and the candidate both returned `3.392e-4`. The earlier result is
discarded as a control-path mismatch; it is retained here to explain why
diagnostics must exercise the real dispatcher. The harness was corrected and
rerun before any route conclusion.
