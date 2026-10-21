# Cache-distinct K4 32x64/4SG versus 128x64 result

Each timed A/B/A arm used a newly generated packed-weight buffer; fixture
generation was outside GPU timestamps. Eight projection shapes were weighted
by checkpoint multiplicity. This is a synthetic projection benchmark, not a
full-model TTFT measurement. No model was loaded.

| Q | 128x64 baseline | 32x64/4SG | Gain | Weighted shape A/A spread | Max shape A/A median |
|---:|---:|---:|---:|---:|---:|
| 28 | 5027.025 ms | 2281.570 ms | 54.61% | 15.18% | 36.77% |
| 29 | 5514.613 ms | 2229.040 ms | 59.58% | 9.01% | 49.49% |
| 33 | 5085.783 ms | 3797.530 ms | 25.33% | 10.53% | 37.53% |
| 34 | 4956.910 ms | 3771.523 ms | 23.91% | 11.40% | 40.64% |
| 39 | 5150.400 ms | 3726.066 ms | 27.65% | 12.16% | 51.78% |
| 43 | 5172.192 ms | 3750.781 ms | 27.48% | 11.58% | 33.70% |
| 51 | 5238.768 ms | 3739.113 ms | 28.63% | 8.00% | 30.09% |

All query sizes clear the probe's usefulness gate of gain greater than
`max(5%, weighted shape A/A spread)`. The A/A spreads are substantial, so these
numbers support further full-model measurement, not a default-route change or
a proportional TTFT claim. Exact raw/final-bit and actual-dispatch tests at
Q28/29 across all eight shapes passed in the focused test. The full kernel test
suite had passed before this probe was added; it should be rerun after the
probe-only addition.
