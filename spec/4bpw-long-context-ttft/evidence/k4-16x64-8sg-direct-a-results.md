# T5g44 — Direct-A on 16x64/8SG rejected

The exact forced-only Direct-A clone removed the 2 KiB activation stage and
loaded fragment values with bounds-checked per-lane reads. Raw FP32 and
finalized FP16 bits matched the staged 16x64/8SG route at Q14/Q16 across all
eight projection shapes with packed offsets and guards. Fail-first dispatch
sabotage was caught (`left: 23, right: 22`).

| Q | Run 1 gain | Run 1 A/A | Run 2 gain | Run 2 A/A |
|---:|---:|---:|---:|---:|
| 14 | −26.431% | 5.832% | −25.041% | 4.857% |
| 16 | −22.859% | 6.246% | −22.180% | 7.070% |

Projection totals were 381.351–535.606 ms. The candidate's repeated scalar
activation loads regressed relative to the small staged tile, so the kernel,
dispatch, and probe were removed. The cleaned focused suite passed 18 tests
with 13 ignored in 30.52 s. No model loaded or default route changed.
