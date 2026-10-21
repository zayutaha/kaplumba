# K4 direct-A 32x64/4SG results

## Exactness and failure injection

The forced-only clone passed raw FP32 and finalized FP16 bit equality across
the shared query-tail and all-eight-projection-shape fixture. Mutating both
direct-load row strides from `in_features` to `in_features + 1` made the test
fail at Q=7. The clone was removed after failing the repeated speed gate.

## Repeated weighted GPU A/B/A

Each run used ten GPU-timestamped A/B/A samples per shape and Q with reused
fixtures, weighted by model projection multiplicity. Lower is better; units are
milliseconds.

| Run | Q | Baseline | Candidate | Gain | Maximum shape A/A spread | Gate |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 28 | 544.868 | 513.954 | +5.67% | 3.88% | pass in isolation |
| 1 | 29 | 518.866 | 490.310 | +5.50% | 4.47% | pass in isolation |
| 2 | 28 | 560.966 | 564.666 | -0.66% | 7.07% | fail |
| 2 | 29 | 498.506 | 468.649 | +5.99% | 6.59% | fail |

The repeat did not exceed `max(5%, A/A spread)` for either Q. Removed the
candidate and kept baseline routing. No model was loaded.
