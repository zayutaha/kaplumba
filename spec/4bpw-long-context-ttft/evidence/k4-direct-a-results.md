# K4 direct-A 64x64/8SG results

## Exactness

Command:

```sh
scripts/gpuq try -- cargo test -p kaplumba-kernels --test tile_mma_variants \
  k4_64x64_direct_a_preserves_bits_on_query_and_projection_tails \
  -- --exact --nocapture
```

The forced candidate matched raw FP32 and finalized FP16 output bits over query
tails and all eight model K4 projection shapes at Q=33. The fail-first check
changed the direct activation row stride in both simdgroup loads; comparison
failed at Q=7. Restoring `params.in_features` passed.

## Weighted GPU A/B/A

Command:

```sh
scripts/gpuq try -- cargo test -p kaplumba-kernels --test tile_mma_variants \
  k4_64x64_direct_a_weighted_ab_probe -- --exact --ignored --nocapture
```

Each Q used ten GPU-timestamped interleaved baseline/candidate/baseline samples
on fixed, reused fixtures. Projection multiplicities were used for the weighted
totals. All values are milliseconds; lower is better.

| Q | Baseline | Direct-A | Gain | Worst shape A/A median spread |
|---:|---:|---:|---:|---:|
| 33 | 877.798 | 696.029 | 20.71% | 6.89% |
| 34 | 814.321 | 639.493 | 21.47% | 9.49% |
| 39 | 860.347 | 636.356 | 26.03% | 5.66% |
| 43 | 891.958 | 714.178 | 19.93% | 5.07% |
| 51 | 961.465 | 770.578 | 19.85% | 5.15% |

All shape-level medians improved. This is a synthetic projection benchmark; it
does not include full model orchestration, attention, vocab head, or user-visible
latency. The Q=28/29 short-prompt path is not measured by this kernel. No model
load or default dispatch change was made. GPU status before the run showed
1.4 GiB top-unused and 1741 MiB system swap.
