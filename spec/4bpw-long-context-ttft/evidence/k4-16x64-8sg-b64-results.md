# T5g45 — BSTRIDE64 on 16x64/8SG rejected

The clone reduced B staging from 9,216 to 8,192 bytes, preserving decoded
values and all math. Raw/final bits passed at Q14/Q16 for all eight shapes
with packed offsets and guards. Fail-first dispatch sabotage was caught
(`left: 24, right: 23`).

| Q | Run 1 gain | Run 1 A/A | Run 2 gain | Run 2 A/A | Candidate projection ms |
|---:|---:|---:|---:|---:|---:|
| 14 | +4.754% | 3.949% | +5.661% | 5.964% | 398.598 / 395.530 |
| 16 | +6.925% | 5.699% | +4.079% | 4.146% | 287.802 / 293.735 |

Q14 stayed about 96 ms above the projection budget. Only one Q16 trial cleared
the 5%/noise gate. The candidate was removed. The cleaned focused suite passed
18 tests, 13 ignored, in 31.13 s. No model/default route change.
