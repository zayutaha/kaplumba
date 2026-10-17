# T116b — Down/O second-trip activation prefetch

The source-derived candidate moved only the second K-pair's four aligned
activation half2 reads ahead of first-pair MCG decoding. The kernel's MCG
operations, accumulator expression order, split mapping, tail, reduction, and
barriers were unchanged.

## Exactness and fail-first

`colmajor_1col_sk2_second_activation_prefetch_matches_raw_outputs` compared
every raw FP32 split partial against the shipped interleaved one-column SK2
kernel at K=1,024/N=256 and K/N=5,376. Both variants wrote all NaN-prefilled
outputs and matched bit-for-bit.

The sabotaged candidate used the second pair's first activation index for the
second activation tile. The test failed diagnostically at K=1,024/N=256,
index 0: candidate `0x41a61b1b` (20.763235), production `0x410418de`
(8.256071). Reverting that mutation restored the clean exact-parity pass.

## Isolated timing

The GPU-timestamp benchmark used 20 randomized A/B/A brackets, 672 groups,
64 dispatches per measured variant, four rotating packed-weight buffers, and
same-kernel A/A controls. The first bracket was cold and excluded, leaving 19
usable pairs.

- Median paired candidate delta: **−0.105 GB/s** (candidate slower).
- Median absolute A/A control difference: **1.17 GB/s**.
- Candidate had a positive paired delta in 7/19 usable brackets.
- Measured rates commonly ranged around 183–190 GB/s; both candidates moved
  together with timing variation.

The candidate does not clear the A/A noise floor. Reject it; production Metal
was not changed and no model benchmark was justified. Full samples are in
[`streaming.txt`](streaming.txt).
