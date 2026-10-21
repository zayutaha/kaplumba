# T5g5 half-size K chunk

The forced-only variant used the 32x64/four-SIMD-group layout with
`KCHUNK=32`: 4,608 B B staging plus 2,048 B A staging, four MMA steps per
chunk, and two weight fragments per SIMD group. It retained the two-word K4
decoder and full K order. Source and variant were removed after measurement.

Raw FP32 and finalized FP16 matched for the 22-query boundary set, packed
offsets, and all eight projection shapes at Q=33. Doubling the K loop increment
made the test fail raw equality at Q=1; restoring it passed. This validates the
transition test for this experimental branch.

The probe covered 8 shapes × 12 query counts × 10 reps with interleaved
same-arm controls. Pipeline build (922.606 ms) was outside timing. Same-arm
median absolute deltas were 0.73% for K64 and 1.01% for K32. Weighted medians
and ranges are below; units are ms.

| Q | K64 ms | K32 ms | K32 time change |
|---:|---:|---:|---:|
| 28 | 508.1 | 523.0 | 2.9% slower |
| 29 | 502.5 | 516.0 | 2.7% slower |
| 33 | 842.3 | 849.5 | 0.9% slower |
| 34 | 838.8 | 848.6 | 1.2% slower |
| 36 | 840.3 | 851.8 | 1.4% slower |
| 38 | 841.0 | 848.4 | 0.9% slower |
| 39 | 837.6 | 847.2 | 1.1% slower |
| 41 | 843.8 | 849.6 | 0.7% slower |
| 43 | 846.0 | 853.2 | 0.9% slower |
| 44 | 846.9 | 846.9 | tied |
| 46 | 845.9 | 861.7 | 1.9% slower |
| 51 | 849.2 | 859.4 | 1.2% slower |

No query size improves by 5%; the extra K-stage/barrier cycles erase the
smaller staging footprint. Retire this variant. The best measured route remains
32x64/4SG with KCHUNK=64, at 0.50 s for Q=28 and 0.84–0.87 s for Q=33–51.
The 300 ms target remains unmet. The probe is GPU-only synthetic projection
data; no model was loaded, and it does not establish full chat TTFT or output
identity.
