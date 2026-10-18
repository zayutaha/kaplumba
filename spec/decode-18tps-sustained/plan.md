# Technical Plan: Sustained 18.0+ tok/s Decode on Gemma 4 31B

## 1. Architecture & Strategy
To reach $\ge 18.0\text{ tok/s}$ ($\le 55.55\text{ ms/token}$) from the current measured hardware profile ($61.74\text{ ms}$ GPU own-time post-T8b), we target the physical 3-bpw memory streaming wall via **Track A (Pure Autoregressive Optimization)** to reach $\ge 17.5\text{ tok/s}$ ($\le 57.1\text{ ms/tok}$), saving ~5.0 ms/tok:

```
[Current Hardware Profile: 61.74 ms GPU Own-Time (~15.9 tok/s sustained)]
├── gate_up_gelu: 24.88 ms (209 GB/s) ──────> Retained near bandwidth ceiling (~210 GB/s)
├── down_proj: 12.69 ms (205 GB/s) ──────────> Retained near bandwidth ceiling (~205 GB/s)
├── qkv_proj: 8.50 ms (194 GB/s) ────────────> Target: 7.85 ms (-0.65 ms via T12 audit/tuning)
├── o_proj: 6.10 ms (162 GB/s) ──────────────> Target: 4.83 ms (-1.27 ms via T10 SK/memory audit)
├── non-GEMV transforms: 2.32 ms ───────────> Target: 0.82 ms (-1.50 ms via T11 fusion into GEMVs)
├── head/gemv: 4.02 ms (261 GB/s) ───────────> Retained at 96% peak wire
└── attention & sampler: 3.23 ms ───────────> Retained
Sum of targets: 56.70 ms/tok (~17.63 tok/s), at the physical 3-bpw memory streaming wall.
```

## 2. File & Module Touchpoints
1. `crates/kernels/src/linear_repacked.metal`:
   - `o_proj` kernel: Audit launch geometry, threadgroup tile dimensions, SIMD group configurations, and vector memory tile alignment for $K=8192, N=5376$ and $K=2048, N=5376$.
   - Prologue/epilogue transforms: Implement fused input RMSNorm / residual accumulators into GEMV dispatches to eliminate standalone round-trips.
2. `crates/kernels/src/linear.rs`:
   - Audit and tune dispatch configuration for `o_proj` (SK2 vs SK4 vs 1-col) and `qkv_proj`.
   - Wire fused non-GEMV transforms if applicable.
3. `crates/engine/src/model.rs`:
   - Integrate fused transforms (`post_attn_pre_ffn_dual_transform` and `post_ffn_out`) into GEMV pipelines.
4. `crates/engine/tests/`:
   - Unit tests covering bit-exact output verification and deliberate sabotage failure modes for all newly tuned or fused kernels.

## 3. Sequencing & Dependencies
- **Task 1–8b**: Baseline profiling, LUT rejection, attention scaling audit, GEMV vectorization, SK4/SK2 evaluations, QK grid audit, and T8b regression fix (Completed).
- **Task 10 — Audit and optimize `o_proj` bandwidth bottleneck (162 → 205 GB/s)**:
  - Analyze why `o_proj` ($K=8192, N=5376$) achieves only 162 GB/s while `down_proj` ($K=21504, N=5376$) achieves 205 GB/s.
  - Test threadgroup tile dimensions, Split-K configurations (SK2 vs SK4 vs 1-col), and vector memory tile alignment.
- **Task 11 — Non-GEMV pipeline fusions**:
  - Fuse `post_attn_pre_ffn_dual_transform` (1.28 ms) directly into Gate/Up GEMV prologue.
  - Fuse `post_ffn_out` (1.04 ms) into next layer's QKV prologue, completely bypassing intermediate activation writes to DRAM.
- **Task 12 — Audit and optimize `qkv_proj` bandwidth (194 → 210 GB/s)**:
  - Audit sliding attention ($K=5376, N=16384+2048+2048$) and full attention layer unrolls.
- **Task 13 — Track A End-to-End Acceptance Verification**:
  - Full benchmark at short, 2k, and 4k contexts demonstrating $\ge 17.5\text{ tok/s}$.
  - Bit-exact greedy verification and zero swap verification.
- **Task 9 — Full Spec Acceptance Verification at $\ge 18.0\text{ tok/s}$**:
  - Preserved for end-of-spec completion.
- **Task 14 — Re-profile and resume exact decode optimization after drafter removal**:
  - Build the current release binary, profile a real model decode at short and 2k context, reconcile the measurements with T13 and the newly supplied T9 evidence, then implement only a production-path change with an explicit exactness test and fail-first check. Do not restore MTP or DFlash code. Keep iterating on evidence-backed candidates toward T9's existing 18 tok/s acceptance gate.

## 4. Risks & Fallbacks
- **Risk**: `o_proj` bandwidth lag is caused by hardware memory controller sub-channel partition camping on $K=8192, N=5376$ rather than kernel launch configuration.
  - *Fallback*: If SK and launch configuration changes yield <0.2 ms improvement, preserve current production path and isolate exact memory footprint.
- **Risk**: Fusing RMSNorm into GEMV prologue increases register pressure in Gate/Up GEMV, degrading its 209 GB/s throughput.
  - *Fallback*: Keep RMSNorm in a fused 1D transform kernel if prologue register spilling slows down the main GEMV.

## 5. Requirement Mapping
- Requirement 1 (sustained throughput): T10, T11, T12, T13, T9.
- Requirement 2 (sampling configuration): T13, T9.
- Requirement 3 (attention scaling): T3, T13, T9.
- Requirement 4 (Gate/Up GEMV latency): T5a, T5b, T8b.
- Requirement 5 (auxiliary fusion): T4b, T6a, T6b, T6c.
- Requirement 6 (`o_proj` bandwidth lift): T10.
- Requirement 7 (Non-GEMV pipeline fusions): T11.
- Requirement 8 (`qkv_proj` bandwidth lift): T12.
- Requirement 1's remaining decode headroom after T13: T14 and subsequent numbered tasks.
