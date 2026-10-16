# T2w: SG16 fused2 Gate/Up

- Production entry: `linear_gemv_ishizuki_k3_fused2_2col`
- Shape: K=5,376; Gate/Up widths=21,504; 1,008 groups
- Comparator: SG=16/512 threads vs production SG=8/256; same output grid.
- Correctness: device accepted 512 threads; exact post-accumulation fp16 outputs/full coverage on two rotating fixtures. Fail-first lane-offset mutation changed output.
- Timing: ten alternating 64-dispatch rounds; candidate lost 10/10, ~203.8 vs 213.4 GB/s, median paired delta ~-9.5 GB/s.
- Decision: reject; retain SG=8. No model/baseline run.
- Raw timing: `streaming.txt`.
