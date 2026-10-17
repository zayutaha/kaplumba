# Technical Plan: Sustained 18.0+ tok/s Decode on Gemma 4 31B

## 1. Architecture & Strategy
To reach $\ge 18.0\text{ tok/s}$ ($\le 55.55\text{ ms/token}$) from the post-T119 baseline ($58.9\text{--}60.1\text{ ms/token}$ GPU time), we must eliminate $4.5\text{--}5.5\text{ ms}$ of GPU kernel execution time per token:

```
[Current Baseline: ~59.5 ms GPU Step]
├── gate_up_gelu (fused2_2col): 25.23 ms (206 GB/s) ────> Target: 21.8 - 22.2 ms (-3.2 ms via MCG ALU bypass)
├── down_proj (sk2_interleaved): 12.93 ms (201 GB/s)
├── qkv_proj (fused3_2col): 8.46 ms (177 GB/s) ────────> Target: 7.6 - 7.8 ms (-0.7 ms via register tuning)
├── o_proj (sk2_interleaved): 6.96 ms (166 GB/s) ──────> Target: 6.2 - 6.4 ms (-0.6 ms)
├── qk_proj (10 full-attn layers): 1.90 ms (142 GB/s)
├── head/gemv: 3.99 ms (262 GB/s, 96% peak bus)
└── decode attention & auxiliary: ~1.5 - 3.5 ms ────────> Target: 1.2 - 1.8 ms (-1.5 ms at 4k ctx via query-head single-pass)
Total GPU Target: <= 54.0 ms (18.5 tok/s raw GPU rate, >= 18.0 tok/s wall clock)
```

## 2. File & Module Touchpoints
1. `crates/kernels/src/linear_repacked.metal`:
   - `extract_v_mcg_32` implementation: evaluate exact 256 KiB L1/L2 lookup table or optimized instruction schedule to eliminate the AGX Integer+Complex multiply stall (`c0 * 0xCBAC1FEDu`).
   - `linear_gemv_ishizuki_k3_fused2_2col`: wire the optimized extractor into Gate/Up.
2. `crates/kernels/src/attention.metal`:
   - Sliding-window decode attention: specialize a single-pass kernel indexed by query-head workgroups (32 threadgroups) for context $65 \le \text{keys} \le 1024/4096$, eliminating split partial buffers and combine kernel dispatches.
3. `crates/kernels/src/attention.rs`:
   - Wire the query-head single-pass pipeline into `encode_decode_single_pass` and update the dispatch gate.
4. `crates/engine/src/model.rs`:
   - Ensure the decode attention routing correctly routes sliding and full attention to the specialized kernel.
5. `crates/engine/tests/`:
   - Integration tests verifying 100% bit-exact output parity and fail-first sabotage checks for each modified kernel.

## 3. Sequencing & Dependencies
- **Task 1**: Re-profile post-T119 baseline under short, medium, and 4k context to lock current per-kernel breakdown.
- **Task 2**: Implement and benchmark MCG table lookup / ALU optimization in `linear_repacked.metal` for `linear_gemv_ishizuki_k3_fused2_2col` (Vector B).
- **Task 3**: Implement and benchmark Query-Head Single-Pass Attention for sliding layers up to 4k context (Vector A).
- **Task 4**: Evaluate QKV and O-projection register allocation / unroll adjustments (Vector C).
- **Task 5**: End-to-end 256-token sustained generation verification across 0 to 4k context at `temperature: 1.0, top_k: 64, top_p: 0.95`.

## 4. Risks & Fallbacks
- **Risk**: 256 KiB MCG lookup table incurs cache misses that outweigh integer multiplication savings.
  - *Fallback*: Revert immediately. Fall back to packed 32-bit bitfield scheduling or MCG vectorization.
- **Risk**: Query-head single-pass attention diverges numerically from split-combine due to floating-point reduction order.
  - *Fallback*: Enforce exact fp16 rounding order matching reference or retain split-combine where bit-exactness fails.
