# T2z: Gate/Up split-K dispatch

- Current: `fused2_2col` + `finalize_simd`, 1,008 groups.
- Candidate: `fused2_sk2` + `finalize_simd_sk2`, 5,376 groups.
- Shape: K=5,376; Gate/Up widths=21,504.
- Correctness: exact final fp16 parity/full coverage on two rotating fixture pairs. Fail-first weight binding swap changed output.
- Timing: ten alternating 64-dispatch-pair rounds including finalizers; 2-column ~210.9 GB/s, split-K ~187.7 GB/s, split-K lost 10/10, paired median delta ~-23 GB/s.
- Decision: reject. No production/model/baseline change.
- Raw timing: `streaming.txt`.
