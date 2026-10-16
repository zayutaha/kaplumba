# T2v: SG4 fused2 Gate/Up

- Production entry: `linear_gemv_ishizuki_k3_fused2_2col`
- Shape: K=5,376; Gate/Up widths=21,504; 1,008 groups
- Comparator: SG=4/128 threads vs production SG=8/256 threads; output grid unchanged.
- Correctness: exact fp16 outputs after K accumulation/full coverage on two rotating fixtures. Fail-first lane-offset mutation changed output.
- Timing: ten alternating 64-dispatch rounds; paired median +0.440 GB/s, 8/10 wins. Median absolute A/A 0.962 GB/s.
- Decision: reject; no production/model/baseline change.
- Raw timing: `streaming.txt`.
