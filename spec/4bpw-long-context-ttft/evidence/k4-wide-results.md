# T5g3 one-pass 64-row K4 tile

Variant 10 is a forced-only 64x64 tile across eight SIMD groups (four 16-row
partitions × two 32-column partitions). It fuses T5g2's SIMD-group-uniform
tail skips, keeps the same K4 two-word extraction and full-K accumulation
order, and uses 8 KiB A staging plus the unchanged 9 KiB B staging. For
Q=33–51 it dispatches one query tile, avoiding the second full packed-weight
sweep of the 32-row candidate. No default route changed.

Exactness: raw FP32 and finalized FP16 match the 128x64 control for Q=1,7,8,9,
15,16,17,28,29,31,32,33,39,40,41,43,47,48,51,63,64,65; packed offsets; and
all eight projection shapes at Q=33. The Q=65 case exercises a second 64-row
tile. The complete `tile_mma_variants` suite passed: 12 passed, 1 intentionally
ignored. Inverting the live second-fragment predicate failed raw equality at
Q=9; the restored predicate passed. This is fail-first evidence for the
branch, not a qualification for default use.

Timing: `scripts/gpuq try -- cargo run --release -p kaplumba-engine --example k4_wide_probe`.
The probe measured 8 shapes × 12 rendered query counts × 10 reps, alternating
the 32x64/4SG winner and variant 10, with same-arm controls. Initialization
(910.246 ms) was outside timing. Per-rep, each arm's two same-shape samples
were median-combined before multiplicity weighting. Raw rows are
`k4-wide-probe.csv`.

| Q | 32-row ms | 64-row ms | Gain | 64-row range | MAD |
|---:|---:|---:|---:|---:|---:|
| 28 | 500.6 | 765.8 | -34.6% | 753.2–792.1 | 6.9 |
| 29 | 500.9 | 766.3 | -34.6% | 761.9–779.6 | 3.6 |
| 33 | 837.5 | 798.1 | 4.9% | 787.9–828.6 | 4.5 |
| 34 | 841.4 | 814.2 | 3.3% | 802.8–835.0 | 7.8 |
| 36 | 844.2 | 827.3 | 2.0% | 815.2–840.3 | 7.1 |
| 38 | 846.4 | 851.3 | -0.6% | 842.2–863.2 | 7.1 |
| 39 | 844.0 | 853.2 | -1.1% | 844.4–870.3 | 4.8 |
| 41 | 846.7 | 873.0 | -3.0% | 864.8–908.7 | 7.9 |
| 43 | 845.7 | 894.0 | -5.4% | 882.4–940.8 | 10.9 |
| 44 | 845.8 | 904.4 | -6.5% | 884.4–917.8 | 11.1 |
| 46 | 852.9 | 948.7 | -10.1% | 921.4–974.7 | 7.1 |
| 51 | 856.0 | 981.8 | -12.8% | 959.9–996.3 | 12.8 |

Same-arm paired observation median absolute deltas are 0.65% for 32-row and
0.62% for 64-row. The best 4.9% at Q=33 falls just below the 5% usefulness
gate; later sizes lose, and Q=28/29 regress by 34.6%. Retire variant 10 and
retain the 32x64/4SG two-word candidate as the best measured geometry. The
candidate still misses 300 ms by at least 498 ms, so the target remains open.

This synthetic GPU-only projection benchmark is not chat TTFT, full-model
logit/token equivalence, or long-context acceptance. No model was loaded.
