# T5g43 — KCHUNK128 on the 16x64/8SG route rejected

The exact forced-only KCHUNK128 clone was compared with KCHUNK64 variant 17.
An initial exactness attempt caught incomplete packed-word prefetch: two
segments populated only half of the 128-value K tile. Expanding to four
segments fixed the defect. Corrected raw FP32 and finalized FP16 outputs matched
at Q14/Q16 across all eight projection shapes with packed offsets and guards.
A fail-first dispatch mutation was caught (`left: 22, right: 21`).

| Q | Run 1 gain | Run 1 A/A | Run 2 gain | Run 2 A/A |
|---:|---:|---:|---:|---:|
| 14 | −18.394% | 2.939% | −20.349% | 3.837% |
| 16 | −19.378% | 6.804% | −20.852% | 5.087% |

Projection totals were 373.746–503.570 ms. The candidate missed the speed gate
and the <300 ms projection gate, so its kernel, dispatch and test were removed.
The cleaned focused suite passed 18 tests with 13 ignored in 30.35 s. No model
was loaded and no default route changed.

Logs: `k4-16x64-8sg-k128-{exactness,fail-first,run1,run2,clean-suite}.log`.
