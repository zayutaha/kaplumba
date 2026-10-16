# T2r: four packed-word loads before dequantization

- Production entry: `linear_gemv_ishizuki_k3_fused3_sk2`
- Shape: K=5,376; Q/K/V widths=8,192/4,096/4,096; split-K=2
- Comparator: same shader with four packed-word quad loads issued before the per-tile activation scalar loads and unchanged extraction/FP update order.
- Correctness: exact raw FP32 equality on four rotating packed fixtures; outputs finite/full. Fail-first tile-2 load redirected to tile 3 and detected.
- Performance: ten alternating 64-dispatch samples. Median paired gain +0.293 GB/s, 6/10 wins. Median absolute same-kernel A/A difference 0.577 GB/s; maximum 2.996 GB/s. Candidate did not clear controls.
- Decision: reject; no production source change, model decode, or inherited baseline rerun.
- Raw timing: `streaming.txt`.
