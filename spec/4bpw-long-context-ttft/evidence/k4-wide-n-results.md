# T5g6 wider-N K4 tile

The forced-only 32x128/8SG, KCHUNK=32 candidate was bit exact on the existing
query boundary suite, packed offset guards, and all eight projection shapes at
Q=33. Deliberately changing its output-column base made the raw-bit assertion
fail at Q=1; restoring the mapping passed. Dispatch identity and K4-only
fallback checks passed. Fixed threadgroup staging was 10,752 B and the selected
pipeline accepted 256 threads.

The interleaved weighted probe measured the full production `encode_gemm`
transform/GEMM/finalize chain with GPU timestamps. It used the same preallocated
input/output buffers and two rotating packed-weight buffers for each arm,
prewarmed both routes, and collected ten A/B/A repetitions over all eight
model projection shapes. The totals are weighted by each shape's checkpoint
multiplicity. Units are milliseconds.

| Q | Baseline A median | Candidate median | Baseline A repeat median | Candidate change vs mean A | Median paired A/A delta |
|---:|---:|---:|---:|---:|---:|
| 28 | 542.423 | 562.483 | 536.459 | +4.27% slower | 2.65% |
| 29 | 490.857 | 522.809 | 493.990 | +6.17% slower | 1.03% |
| 33 | 829.355 | 860.830 | 829.874 | +3.76% slower | 0.62% |
| 51 | 831.404 | 879.924 | 833.269 | +5.72% slower | 0.45% |

The candidate loses at all four sizes and clears neither the positive 5% gate
nor the latency target. It was retired; no production default or persistent
kernel/dispatch change remains. Raw samples are in `k4-wide-n-probe.csv`.

This is a synthetic, model-shape-weighted projection measurement. It does not
establish full chat TTFT, model logits/token identity, long-context behavior,
or process memory/swap acceptance. No model was loaded.
