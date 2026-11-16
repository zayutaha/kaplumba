# spec/ideas-25tps/54 — Prefill Cache Offload & Acceleration toward 800 tok/s

## Goal

Accelerate long-prompt prefill processing in the Splash inference engine toward the target of **800 tok/s** (≤6.0 s for a ~4,800-token prompt) with **zero quality loss** and **flat memory footprint** (≤15.3 GiB peak). Achieve this by dynamically offloading/shrinking the expert cache during prefill to provide scratch headroom, accelerating pool shrink/restore via GPU hardware blit copying, and optimizing MoE expert execution (paired tile dequantization and listed pass execution).

## Non-goals / Restrictions

- **No quality loss**: Greedy token outputs on validation benchmarks (`short`, `chat4`, `mid`, `paste5k`) must remain 100% bitwise/md5 identical to the base reference engine.
- **No expert pruning / dropping**: Skipping experts or dynamically zeroing routing slots during prefill is forbidden (empirically proven in spec 53 to alter output text).
- **No KV cache quantization**: Full FP16/BF16 KV precision.
- **No memory increase**: Peak physical footprint during long pastes must not exceed the base engine limit (~15.3 GiB) on the 24 GiB unified memory system.
- **No decode regression**: Normal word-by-word token generation (decoding) speed must remain intact; the expert cache must be fully restored upon completion of prefill.
- **Single-model serialization**: All model execution must respect the process model-run file lock.

## Requirements

1. **R1 (GPU Cache Offload/Resize Blit)**: Formalize and commit the hardware blit-based cache resize (`SPLASH_RESIZE_GPU_COPY=1`) in `MetalBackend` and `ExpertStore`, replacing 8-thread CPU `memcpy` of the 7 GB retained expert arena.
2. **R2 (Configurable Cache Floor / Lending)**: Support aggressive offloading of the expert cache down to a configurable floor (~1.5–3.0 GB) during prefill to accommodate arbitrary context scratch and large SSD staging windows without memory growth.
3. **R3 (MoE Paired-Tile Execution)**: Implement and activate the listed 32-row MoE passes (`moe_expert_gguf_m32l_*`) with work item pairing (`MOE_PASS_ITEM_PAIR`), allowing threadgroups to dequantize weights once across two consecutive tiles of the same expert to eliminate redundant memory bandwidth.
4. **R4 (Gather Fusion)**: Avoid discrete `moe_gather_rows_list` dispatch overhead by integrating activation gathering directly into the expert kernel's input loads where possible.
5. **R5 (End-to-End Verification & Benchmarking)**: Run identity testing (with deliberate sabotage verification) and interleaved ABAB benchmarks measuring TTFT, tokens/sec, and peak footprint on 4.7k and 7.2k prompt pastes.

## Acceptance Criteria

1. **Exact Quality**: 4/4 test prompt suite passes with identical md5 output hashes.
2. **Sabotage Verification**: Sabotaged kernel builds fail identity checks to prove test sensitivity.
3. **Throughput**: Sustained prefill speed exceeding 375 tok/s (>12.5 s for 4.7k tokens) and stepping toward 465+ tok/s and 800 tok/s.
4. **Memory Neutrality**: Peak physical memory footprint ≤ 15.3 GiB.
5. **Decode Speed**: Steady-state decode tokens/sec unchanged within normal run-to-run variance.

## Open Questions

- None (requirements confirmed and clarified with user).
