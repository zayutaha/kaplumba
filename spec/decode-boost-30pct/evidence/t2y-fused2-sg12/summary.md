# T2y: SG12 fused2 Gate/Up

- Production entry: `linear_gemv_ishizuki_k3_fused2_2col`
- Shape: K=5,376; Gate/Up widths=21,504; 1,008 groups
- Comparator: SG=12/384 threads vs production SG=8/256; same output grid.
- Correctness: device accepted 384 threads; exact post-accumulation fp16 output/full coverage on two fixtures. Fail-first lane-offset mutation changed output.
- Timing: ten alternating 64-dispatch rounds; candidate lost 10/10, median paired delta -3.5 GB/s.
- Decision: reject; retain SG=8. No model/baseline run.
- Raw timing: `streaming.txt`.
