# spec/ideas-25tps/55 — MoE Gather Fusion & CPU SME Matrix Split toward 800 tok/s

## Goal

Accelerate long-prompt prefill throughput from 375 tok/s (12.55 s for 4,699 tokens) past the 465 tok/s milestone (≤10.0 s) toward the 800 tok/s hardware floor. Achieve this with **zero quality loss** (exact greedy token identity on all validation suites) and **flat memory footprint** (≤15.4 GiB peak) by:
1. Sizing and activating a CPU-side matrix coprocessor split (SME/AMX) that runs concurrently with the GPU without GPU dequantization penalties.
2. Defaulting all verified prefill speedups (GPU blit cache offload, paired MoE passes, carried read-ahead, live-last layer) directly in engine code.
3. Streamlining the subset gather and MoE dispatch path.

## Non-goals / Restrictions

- **Zero quality loss**: Greedy token outputs must match the base reference engine 100% bit-for-bit across the standard test suite (`short`, `chat4`, `mid`, `paste5k`).
- **No expert skipping or pruning**: All routed experts must be computed.
- **No persistent memory increase**: Peak physical footprint must not exceed 15.4 GiB.
- **No decode slowdown**: Multi-turn generation must maintain normal steady-state speed.
- **Single-model serialization**: Retain model run file lock.

## Requirements

- **R1 (Default Verified Speedups)**: Hardcode default enablement for `SPLASH_RESIZE_GPU_COPY` (1), `SPLASH_PREFILL_MOE_LIST` (2), `SPLASH_PREFILL_LIVE_LAST` (1), and `SPLASH_PREFILL_CARRY_AHEAD` (1) in `wt-gpufloor` so maximum performance does not depend on external environment variables.
- **R2 (CPU SME Split Redesign)**:
  - Eliminate the GPU-side dequantization kernel (`cpu_split_dequant_*`) that previously wasted 1.61 s of GPU time.
  - Size the CPU column share to ~0.10–0.12 so the CPU computation finishes concurrently before the GPU finishes its slice, eliminating the 1.13 s idle GPU stall observed in spec 51.
- **R3 (Identity Verification & Sabotage Validation)**: Run `ident.py` with greedy token check (4/4 exact matches) and sabotage testing per AGENTS.md §3.4.
- **R4 (End-to-End Speed & Footprint Benchmarks)**: Interleaved ABAB measurements on 4.7k and 7.2k tokens to quantify wall time reduction, tok/s throughput, and memory footprint.

## Acceptance Criteria

1. **Greedy Exactness**: 4/4 exact md5 match on all test prompts.
2. **Sabotage Confirmed**: Corrupted build detected with 100% sensitivity.
3. **Throughput**: 4.7k paste TTFT reduced further below 12.55 s toward the ≤10.0 s target.
4. **Memory Neutrality**: Peak resident memory ≤ 15.4 GiB.
5. **Decode Preserved**: Multi-turn chat turn latency unaffected.

## Open Questions

- None.
