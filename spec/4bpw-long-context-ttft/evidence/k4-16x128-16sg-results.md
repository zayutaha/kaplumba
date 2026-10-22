# T5g46 — 16x128/16SG tile rejected

Variant 24 preserved exact output bits at Q14/Q16 across all eight model shapes
with packed offsets and guards. Fail-first dispatch sabotage was caught
(`left: 25, right: 24`).

| Q | Run 1 gain | A/A | Run 2 gain | A/A |
|---:|---:|---:|---:|---:|
| 14 | −21.316% | 5.334% | −20.647% | 5.397% |
| 16 | −26.465% | 6.308% | −26.420% | 4.575% |

The larger tile reduced threadgroup count and lost decisively. Candidate kernel,
dispatch, and probe were removed. The cleaned suite passed 18 tests, 13
ignored, in 31.41 s. No model/default route change.
