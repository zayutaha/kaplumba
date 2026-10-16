# T2u: pair adjacent activation reads

- Production entry: `linear_gemv_ishizuki_k3_fused2_2col`
- Shape: K=5,376; Gate/Up widths=21,504; retained production grid=1,008 groups
- Comparator: two aligned `half2` reads per tile for activation offsets `[0,1]` and `[8,9]`, followed by unchanged float conversion/arithmetic.
- Correctness: raw FP32 parity/full coverage on two rotating packed fixtures. Fail-first `p00`/`p01` swap changed output.
- Timing: ten alternating 64-dispatch rounds; paired median +0.305 GB/s, 6/10 wins. Median absolute A/A 0.323 GB/s; maximum 2.104 GB/s.
- Decision: reject; no production/model/baseline change.
- Raw timing: `streaming.txt`.
