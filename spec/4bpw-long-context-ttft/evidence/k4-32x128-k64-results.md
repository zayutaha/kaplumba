# T5g10 K4 32x128/8SG, KCHUNK64

The candidate doubled the 32x64 tile's output width while retaining a 32-row
query tile and KCHUNK64. Metal reported 21,504 B static threadgroup memory
(device limit 32,768 B) and 1,024 maximum threads per threadgroup; the candidate
dispatch uses 256. Pipeline compilation passed. GPU raw FP32 and finalized FP16
outputs matched at 22 query boundaries, packed offsets, and all eight Q=33
projection shapes. Changing the output group mapping from `sgid >> 1` to
`sgid >> 2` failed raw equality at Q=1; restoring it passed.

Ten-rep weighted A/B/A used warmed production `encode_gemm`, GPU timestamps, two
rotating packed buffers, and all eight projection shapes weighted by checkpoint
multiplicity. Units are weighted milliseconds.

| Q | 32x64 A median | 32x128 candidate median | A repeat median | Candidate change vs mean A | Paired A/A delta |
|---:|---:|---:|---:|---:|---:|
| 28 | 522.610 | 542.632 | 522.417 | +3.85% slower | 0.93% |
| 29 | 489.415 | 508.841 | 490.522 | +3.85% slower | 0.54% |
| 33 | 827.001 | 844.011 | 830.423 | +1.85% slower | 0.54% |
| 51 | 832.343 | 854.615 | 831.405 | +2.73% slower | 0.79% |

The wider tile is slower at every measured query count, beyond A/A variation.
Retire it. The best K4 projection chain remains about 0.5 s for the short Q=28/29
fixture and above 0.8 s for Q=33/51, so the <300 ms first-visible target remains
unmet. Raw samples are in `k4-32x128-k64-probe.csv`. This is synthetic
projection evidence only; no model was loaded and it does not prove end-to-end
TTFT or full-model logits/tokens.
