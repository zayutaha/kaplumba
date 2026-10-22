# T5g28: KCHUNK128 on 16x64 rejected

The forced-only 16x64/KCHUNK128 candidate preserved raw FP32 and finalized
FP16 bits against 16x64/KCHUNK64 at Q14/Q16 across all eight checkpoint
projection shapes, with packed offset 32 and guard words. Q17 fell back to the
128x64 baseline. The 22,528 B static threadgroup allocation compiled.

Fail-first changed the reported candidate ID to the baseline ID. The
production-entry test failed at dispatch identity with observed 14 versus
expected 15. The mutation was restored.

Two weighted hot model-like A/B/A runs show a large regression:

| Q | Run | Baseline ms | Candidate ms | Gain | Weighted A/A |
|---:|---:|---:|---:|---:|---:|
| 14 | 1 | 453.508 | 755.290 | -66.544% | 4.563% |
| 16 | 1 | 338.681 | 596.626 | -76.162% | 5.278% |
| 14 | 2 | 451.330 | 744.506 | -64.958% | 3.586% |
| 16 | 2 | 340.499 | 585.717 | -72.017% | 4.048% |

Remove the candidate kernel, pipeline, selector and probe. No model was loaded
and no default changed. Raw logs: `k4-16x64-k128-q14.log`,
`k4-16x64-k128-q14-repeat.log`, and `k4-16x64-k128-fail-first.log`.
