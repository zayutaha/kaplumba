# Inkling exact MoE projection scheduling experiment

## Goal

Test whether one scheduling or occupancy change in Splash's existing MoE gate/up and down projection kernels can improve Inkling cold-prefill and sampled-decode throughput while preserving exact outputs and staying within the measured memory baseline. The source-matched profile attributes 55.6% of 8K prefill GPU time and 50.3% of short sampled-decode GPU time to this kernel family. This is a bounded experiment, not a claim that 1,000 prompt tokens/s or 100 generated tokens/s is attainable.

## Non-goals / restrictions

- Keep model, exact weight values, BF16 KV values, sampling distribution, context, 8 GiB expert cache, and Studio behavior unchanged.
- No approximate math, changed reduction/rounding order, KV/weight quantization, speculation, extra scratch, or increased resident memory.
- Do not edit the installed service until the isolated candidate passes every gate.
- Do not run more than one model process. Workers may inspect/build/test without loading a model; live model A/B belongs to the coordinator.
- No external hardware, cloud, llama.cpp, or model download.
- Do not claim exactness coverage without sabotaging the relevant test and observing a diagnostic failure.

## Requirements

1. Audit `runtime/metal/kernels/common/moe_gguf_expert_tile.h` and its `moe_gguf.metal` instantiations at the exact served source/build identity. Identify a single scheduling/occupancy candidate and its supported shapes/formats.
2. Preserve each output's K-step reduction and rounding order. If this cannot be guaranteed, stop before implementation.
3. Add focused reference tests for affected M8 and M32 shapes and formats, including boundary and failure cases; prove the test fails under a deliberate candidate-path sabotage.
4. Measure the isolated change with the existing source-matched direct profile. Keep temporary storage fixed-size and prove it does not add scratch or raise resident footprint.
5. If the direct profile wins beyond run-to-run spread and tests pass, coordinator runs interleaved Studio A/B with exact production sampling at sampled decode and cold prefill sizes, one model process at a time.
6. Reject and revert any candidate with changed outputs, memory growth, regression beyond baseline spread, or UI/runtime failure. Record negative results.
7. Keep the active Studio engine untouched until all candidate gates pass; record its build/model/config identity after any accepted installation.

## Acceptance criteria

- Changed kernel outputs match the existing implementation exactly over all supported tested shapes and formats.
- The exactness test fails under sabotage and passes after restoration; relevant kernel tests pass.
- Candidate peak physical footprint at matching lengths is no higher than the measured baseline.
- Interleaved direct profile and Studio A/B show a repeatable improvement beyond baseline spread for the targeted path, with no regressions in the untargeted path.
- Studio still streams and follows up correctly on the same model/build. If no candidate passes, retain the original engine and document the limiting result.

## Open questions

None. The profile selects the kernel family; implementation must stop if no schedule-only candidate preserves exact reduction order.
