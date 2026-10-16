# T2x: SG6 fused2 Gate/Up

- Production entry: `linear_gemv_ishizuki_k3_fused2_2col`
- Shape: K=5,376; Gate/Up widths=21,504; 1,008 groups
- Comparator: SG=6/192 threads vs production SG=8/256; same output grid.
- Correctness: exact post-accumulation fp16 output/full coverage on two rotating fixtures. Fail-first lane-offset mutation changed output.
- Timing: ten alternating 64-dispatch rounds; paired median +0.052 GB/s, 6/10 wins. Median absolute A/A 0.839 GB/s.
- Decision: reject; retain SG=8. No model/baseline run.
- Raw timing: `streaming.txt`.
