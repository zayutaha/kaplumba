# T30: manual same-mapping four-iteration K unroll

- Production entry: `linear_gemv_ishizuki_k3_fused2_2col`
- Shape: K=5,376; Gate/Up widths=21,504; 1,008 groups.
- Comparator: four copies of the existing two-tile loop body at `tk+n*step`, same per-thread tile and accumulator order; retains original pair remainder and scalar tail.
- Correctness: raw f32 parity/full coverage at K=16/256/592/1,024/5,376. Fail-first packed tile swap in second copy changed output.
- Timing: ten alternating 64-dispatch rounds; paired median -0.425 GB/s, 1/10 wins.
- Decision: reject; no production/model/baseline change.
- Raw timing: `streaming.txt`.
