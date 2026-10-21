# Cache-distinct K4 Direct-A weighted result

Every timed A/B/A arm created a new packed buffer from a new deterministic
seed. Input/sign/output buffers stayed shape-identical; the packed buffer was
shape-identical and used for one timed arm only. CPU fixture generation was
outside GPU timestamps. Each weighted result applies checkpoint projection
multiplicities. No model was loaded.

## Long query batches: 64x64/8SG Direct-A vs 64x64/8SG tail baseline

| Q | Baseline | Direct-A | Gain | Weighted shape A/A mean | Max shape A/A median |
|---:|---:|---:|---:|---:|---:|
| 33 | 3435.198 ms | 2902.905 ms | 15.50% | 4.11% | 12.72% |
| 34 | 3367.618 ms | 2905.457 ms | 13.72% | 2.99% | 10.52% |
| 39 | 3554.321 ms | 2920.332 ms | 17.84% | 4.01% | 14.08% |
| 43 | 3799.849 ms | 3258.260 ms | 14.25% | 4.70% | 29.61% |
| 51 | 4136.007 ms | 3399.104 ms | 17.82% | 5.27% | 10.66% |

The weighted A/A mean is the checkpoint-multiplicity-weighted mean of each
shape's median paired A/A absolute delta. Every Q gain exceeds both 5% and this
weighted spread. One Q43 shape had a noisy 29.61% A/A median; that outlier is
reported above. Per-shape gains were positive. Keep the candidate forced-only
for Q>=33; full model routing remains gated by T5h/T5i.

## Short query batches: 64x64/8SG Direct-A vs 32x64/4SG

| Q | Baseline | Direct-A | Gain | Weighted shape A/A mean | Max shape A/A median |
|---:|---:|---:|---:|---:|---:|
| 28 | 2254.030 ms | 2642.705 ms | -17.24% | 1.70% | 3.17% |
| 29 | 2264.949 ms | 2645.774 ms | -16.81% | 1.69% | 4.15% |

Direct-A loses on the short-batch route and remains ineligible there. The
cache-distinct synthetic totals are materially slower than the previous
cache-hot reused-fixture totals; treat them as a better memory-access probe,
not as a replacement for full-model TTFT or DRAM-bandwidth measurement.
