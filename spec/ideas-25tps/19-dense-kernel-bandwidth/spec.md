# 19 dense-kernel-bandwidth — bring the decode kernels to near memory peak
## Goal
Profile (agent/gpu01 00ea228, 4aeb52c; evidence/kernel-bandwidth.md there): gguf_decode_q80_m8_a 8.65 ms/cycle at
118 GB/s (43% of 273), gguf_decode_q6k_m8_a 4.31 ms/cycle at 131 GB/s (48%); MoE kernels
(moe_expert_gguf_m8_gate_up_mixed 8.36, _m8_a 5.36, _m8_gate_up 4.39 ms/cycle) have no byte accounting.
Raise them toward ≥80% of peak. Each ms/cycle ≈ 0.7%. Target −8 ms/cycle or more (~+6–10%).
## Restrictions
Exact: greedy output bit-identical to today's kernels on the standard prompts, and per-kernel results identical or
within the existing kernel-test tolerance (state it). No memory increase, no KV quantization, no change of quant
format on disk. New kernels behind env flags until A/B'd. Read AGENTS.md §3 sabotage rule and §7 references
(reference/omlx quantized.h simdgroup layouts) before writing a kernel.
## Requirements
R1 Byte accounting for MoE kernels (addWeightBytes or equivalent) so all top-6 ops report GB/s; verify the 1e-9 tick
scale against wall time on one run. R2 Per-kernel microbench (fixed inputs, no model load) for q80/q6k m8 decode and
the MoE m8 kernels: current GB/s. R3 Improved kernels (tiling, vector width, simdgroup reduction, threadgroup
occupancy) for the worst offenders; kernel unit tests vs reference, sabotage-checked. R4 ABAB x3 end-to-end with
splash-chat env, same prompt; exactness check.
## Acceptance
≥+5% tg/s median ABAB with bit-identical greedy output; committed per kernel, default off until user approves.
