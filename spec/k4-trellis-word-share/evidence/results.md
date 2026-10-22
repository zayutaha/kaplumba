# T5g41 results — one-word SIMD shuffle rejected

The candidate replaced the second lane-local packed-word read with a SIMD
shuffle from the preceding lane. It preserved the existing K4 extraction,
MCG conversion, staging, MMA order, and output path. Correctness passed before
performance measurement: raw FP32 and finalized FP16 bits matched for all eight
checkpoint projection shapes at Q=14,16,24,26,28,29,32 with packed offset and
canaries; Q33 and K3 fell back. Fail-first dispatch checking failed when the
candidate identity was sabotaged. The full pre-cleanup suite passed 19 tests,
12 ignored.

Two weighted A/B/A trials failed the predeclared gate. Values below are
candidate percentage change relative to baseline (negative is slower); the
candidate must improve by at least max(5%, measured A/A spread).

| Q | Trial 1 change | Trial 1 weighted A/A | Trial 2 change | Trial 2 weighted A/A |
|---:|---:|---:|---:|---:|
| 14 | −1.255% | 3.592% | −5.394% | 3.047% |
| 16 | −3.605% | 4.056% | −1.363% | 3.585% |
| 24 | −1.391% | 3.805% | −2.519% | 3.316% |
| 26 | −2.945% | 4.939% | −2.742% | 4.031% |
| 28 | −2.222% | 6.108% | −1.991% | 4.809% |
| 29 | −1.623% | 5.498% | −0.814% | 4.893% |
| 32 | +0.138% | 8.895% | +3.357% | 9.905% |

Q14–29 regressed in both trials. Q32 gains were below noise. The candidate was
removed; there is no default-route change. Post-cleanup focused suite passed 18
tests, with 12 ignored, in 30.88 s (`cleanup-suite.log`). No model was loaded;
`gpuq status` reported 0.8 GiB top-unused and 4237 MiB swap.
