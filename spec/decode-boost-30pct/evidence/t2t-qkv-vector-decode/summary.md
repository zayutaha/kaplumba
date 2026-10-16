# T2t: vectorized MCG state decode

- Production entry: `linear_gemv_ishizuki_k3_fused3_sk2`
- Shape: K=5,376; Q/K/V widths=8,192/4,096/4,096; split-K=2
- Comparator: replace scalar eight-state MCG extraction with existing `uint4`/half2 helper; all packed loads and accumulation unchanged.
- Correctness: four rotating fixtures had exact post-reduction fp16 outputs. Raw partial max absolute error: 6.68e-6. Fail-first vector state-index shift changed finalized outputs and was detected.
- Timing: ten alternating 64-dispatch rounds; median paired delta -0.550 GB/s; 2/10 wins.
- Decision: reject; no production source/model decode/baseline rerun.
- Raw timing: `streaming.txt`.
