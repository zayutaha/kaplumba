# T5g47 — BSTRIDE80 on 16x64/8SG rejected

BSTRIDE80 preserved raw/final bits at Q14/Q16 across all eight model shapes
with packed offsets and guards. Fail-first dispatch mutation was caught
(`left: 25, right: 24`).

| Q | Run 1 gain | Run 1 A/A | Run 2 gain | Run 2 A/A | Candidate projection ms |
|---:|---:|---:|---:|---:|---:|
| 14 | +3.771% | 2.790% | +3.575% | 5.004% | 401.851 / 407.106 |
| 16 | +4.008% | 5.330% | +4.177% | 3.826% | 305.376 / 303.915 |

The candidate missed both the 5%/noise gate and <300 ms projection target. It
was removed. Clean suite: 18 passed, 13 ignored in 31.40 s. No model/default
route change.
