# T4h6 row-0 BF16 difference sizes

Compared the complete flattened row (24 query heads × 256 dimensions = 6,144 BF16 values) produced by a 5-row or 323-row first call against row 0 from the 2,048-row reference call. Differences are exact BF16 value comparisons. Relative difference is `abs(a-b)/max(abs(a),abs(b))` over differing values. ULP distance uses monotonic BF16 bit ordinals.

| First-call rows | Differing values | Max absolute difference | Max relative difference | Max BF16 ULP distance | Max-absolute column | Values (2048-row, split call) |
|---:|---:|---:|---:|---:|---:|---|
| 5 | 5,928 / 6,144 | 0.00314331055 | 2.0 | 30,084 | 33 | -0.00494384766, -0.00180053711 |
| 323 | 6,072 / 6,144 | 0.00364494324 | 1.98086124 | 30,110 | 214 | -0.00352478027, 0.000120162964 |

The max-relative columns are 63 (5 rows) and 3,078 (323 rows); the max-ULP columns are 3,111 and 3,078 respectively. Both values are small in absolute terms because the fixture outputs are near zero, but the relative changes and ULP distances are far beyond last-bit rounding. Rounding is not an adequate explanation.

Raw captures: [`raw/baseline/`](raw/baseline/).
