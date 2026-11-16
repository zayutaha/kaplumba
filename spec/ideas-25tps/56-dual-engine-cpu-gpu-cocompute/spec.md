# spec/ideas-25tps/56 — Dual-Engine CPU+GPU Co-Compute for Prefill

## Goal

Accelerate long-prompt prefill throughput toward 800 tok/s on Apple Silicon (M4 Pro, 20 GPU cores, 273 GB/s, 24 GiB RAM) by activating Apple Matrix Coprocessors (SME/AMX via Accelerate/cblas) concurrently alongside Metal GPU execution on dense projection layers, offloading ~12% of dense matrix math to the CPU with zero quality loss and bounded memory footprint.

## Non-goals / Restrictions

- **Zero quality loss**: Greedy token outputs must match the base reference engine 100% bit-for-bit across all test prompts (`short`, `chat4`, `mid`, `paste5k`).
- **No expert skipping or pruning**: All MoE experts remain computed on GPU; CPU handles only dense layers.
- **No KV cache quantization**: KV caches remain at full unquantized precision.
- **No external hardware**: All execution occurs on the local M4 Pro machine.
- **Strict memory cap**: Peak physical footprint must remain ≤ 15.4 GiB (under the 18 GiB safety guard).
- **Zero decode slowdown**: Multi-turn generation latency must remain unaffected.
- **No GPU stalls**: CPU slice must be sized and scheduled so the CPU always finishes before or concurrently with the GPU.

## Requirements

- **R1 (Dense-Only CPU Splitting)**: Co-compute applies only to dense linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, and dense MLP layers). MoE expert computation is excluded from CPU splitting.
- **R2 (Fixed 12% Column Partitioning)**: For qualifying dense layers with rows ≥ 512 and columns ≥ 1024, partition the matrix columns such that GPU computes 88% and CPU computes 12%.
- **R3 (Zero GPU-Side Dequantization Overhead)**: The CPU reads and unpacks its slice directly in host memory or via pre-allocated shared buffer without running a separate GPU dequantization pass that stalls GPU compute.
- **R4 (Pre-allocated Shared Scratch Memory)**: Intermediate CPU buffers are pre-allocated at startup as a single unified memory buffer (128 MB max, `MTLResourceStorageModeShared`), avoiding dynamic allocations during inference.
- **R5 (Automatic Safety Fallback)**: If CPU execution time ever exceeds GPU kernel duration by >5 ms on any layer, the engine automatically falls back to 100% GPU for the remainder of the generation.
- **R6 (Sabotage & Acceptance Verification)**: Enforce deliberate sabotage validation per AGENTS.md §3.4 and prove 4/4 greedy identity match and measured TTFT reduction.

## Acceptance Criteria

1. **Exact Token Identity**: 4/4 exact md5 match against base engine on standard test prompts (`short`, `chat4`, `mid`, `paste5k`).
2. **Sabotage Confirmed**: Corrupted CPU slice or dropped math is detected with 100% sensitivity by `ident.py`.
3. **Throughput Acceleration**: 4.7k-token prompt TTFT decreases from ~12.55 s toward the ≤10.0 s milestone.
4. **Memory Neutrality**: Peak physical memory footprint remains ≤ 15.4 GiB.
5. **Decode Latency Preserved**: Multi-turn decode tokens/sec is completely unimpaired.

## Open Questions

- None (all clarified and confirmed with the user).
