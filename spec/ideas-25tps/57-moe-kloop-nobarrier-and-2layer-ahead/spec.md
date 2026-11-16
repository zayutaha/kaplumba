# spec/ideas-25tps/57 — MoE K-Loop Barrier Removal & 2-Layer-Ahead SSD Prefetching

## Goal

Accelerate uncached long-prompt prefill throughput toward the physical GPU ceiling (targeting ≤9.0 s for 4,792 tokens, >530 tok/s) on Apple Silicon (M4 Pro, 20 GPU cores, 273 GB/s, 24 GiB RAM) with **zero quality loss** (100% bit-for-bit greedy token identity) and **flat memory footprint** (≤15.4 GiB) by:
1. Eliminating the intra-simdgroup synchronization barrier inside the K-loop of `moe_pair_steps` across both `gate_up` and `down` expert passes, pushing MoE compute efficiency from 5.1 TFLOPS toward 7.0 TFLOPS.
2. Expanding SSD expert prefetch depth from 1 layer to 2 layers ahead during prefill execution to completely eliminate GPU stalls waiting for SSD disk I/O.

## Non-goals / Restrictions

- **Zero quality loss**: Greedy token outputs must match the base reference engine 100% bit-for-bit across all test prompts (`short`, `chat4`, `mid`, `paste5k`).
- **No expert skipping or pruning**: All routed experts must be computed.
- **No KV cache quantization**: Full unquantized precision preserved.
- **No external hardware**: Local M4 Pro execution only.
- **Strict memory budget**: Peak resident physical footprint must remain ≤ 15.4 GiB.
- **No decode regression**: Multi-turn generation tokens/sec must remain unaffected.

## Requirements

- **R1 (No-Barrier K-Loop in MoE Matmul)**: In `runtime/metal/kernels/shared/moe_gguf.metal`, eliminate the `simdgroup_barrier` inside `moe_pair_steps` loop by privatizing threadgroup staging per simdgroup or using register-based staging, removing pipeline stalls between SIMD lanes that execute in lockstep.
- **R2 (Both Expert Passes Covered)**: Apply the no-barrier K-loop acceleration to both `moe_expert_gguf_m32l_gate_up` (gate and up projections) and `moe_expert_gguf_m32l_a` (down projection).
- **R3 (2-Layer-Ahead SSD Prefetching)**: In `runtime/model/PrefillExpertMajor.hpp` and `ExpertStore.cpp`, extend the prefetch horizon to 2 layers ahead so expert planes are loaded concurrently in the background while the GPU computes the preceding layers.
- **R4 (Sabotage & Acceptance Verification)**: Deliberate sabotage validation per AGENTS.md §3.4, proving 100% test sensitivity, followed by 4/4 exact greedy token identity and interleaved ABAB benchmark.

## Acceptance Criteria

1. **Exact Token Identity**: 4/4 exact md5 match against base engine on standard test prompts (`short`, `chat4`, `mid`, `paste5k`).
2. **Sabotage Confirmed**: Deliberate kernel sabotage detected with 100% sensitivity.
3. **Throughput Acceleration**: 4.7k-token prompt TTFT reduced significantly below the 12.55 s baseline.
4. **Memory Neutrality**: Peak physical footprint remains ≤ 15.4 GiB.
5. **Decode Preserved**: Multi-turn chat turn latency unaffected.

## Open Questions

- None (all clarified and agreed with the user).
