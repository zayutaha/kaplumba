# Spec: Decode $\ge 18.0\text{ tok/s}$ ($\le 4\text{k}$) and $\ge 16.0\text{ tok/s}$ ($16\text{k}$) on Gxma-repacked

## 1. Goal

Deliver sustained single-model autoregressive decode throughput of **$\ge 18.0\text{ tok/s}$** ($\le 55.5\text{ ms/tok}$) at prompt context lengths up to $4,096$ tokens, and **$\ge 16.0\text{ tok/s}$** ($\le 62.5\text{ ms/tok}$) across extended context lengths up to $16,384$ tokens on Apple M4 Pro (20 GPU cores, 273 GB/s peak, 24 GiB unified RAM), under chat sampling settings (`temperature = 1.0, top_k = 64, top_p = 0.95`) and greedy (`temperature = 0.0`) on `Gxma-repacked` without speculative decoding.

## 2. Non-goals & Restrictions

- **Single-model dense decode only:** strictly single-model autoregressive execution of `Gxma-repacked` (EXL3 ~3.0 bpw weights + 6 bpw head, ~12.6 GiB resident memory). No drafter models, no DFlash, no speculative decoding.
- **Zero quality loss & sampling safety:** Sampler distribution and greedy decode remain semantically faithful with coherent output.
- **No KV cache quantization:** FP16/BF16 key-value representations are preserved intact across all 60 layers.
- **No Python in engine or CLI code:** Engine and CLI remain 100% Rust and raw Metal compute shaders.
- **Strict memory budget & zero swap:** Sized within the 24 GiB unified memory limit. Execution at 16k context must strictly exhibit zero macOS swap growth (`sysctl vm.swapusage`). Scratch buffers remain fixed-size and independent of context length.
- **GPU exclusivity:** One model instance loaded at any time; all benchmark executions run via `scripts/gpuq try --`.

## 3. Requirements

1. **R1 (Tier-1 Throughput $\le$ 4k):** Sustained 32-token decode throughput $\ge 18.0\text{ tok/s}$ at prompt lengths up to $4,096$ tokens under `temperature = 1.0, top_k = 64, top_p = 0.95` and `temperature = 0.0`.
2. **R2 (Tier-2 Throughput 4k–16k):** Sustained 32-token decode throughput $\ge 16.0\text{ tok/s}$ at prompt lengths of $8,192$ and $16,384$ tokens under `temperature = 1.0, top_k = 64, top_p = 0.95` and `temperature = 0.0`.
3. **R3 (Indexed Quad Shuffle in Fused2 GEMV):** Implement indexed quad shuffle word sharing in `linear_gemv_ishizuki_k3_fused2_2col` to reduce memory loads from 64 to 32 words per tile in `gate_up` GEMV.
4. **R4 (Active Vocabulary Gating in LM Head):** Implement active vocabulary candidate gating in `encode_lm_head` to avoid projecting 200,000+ inactive vocabulary rows when logit margins are unambiguous.
5. **R5 (Command Buffer Dispatch Consolidation):** Consolidate deferred dispatch buffer rolling to reduce Metal command buffer queue overhead.
6. **R6 (Attention Scalability at Long Contexts):** Ensure full-attention layers scale efficiently at 16k context with online-softmax key reduction without latency spikes.
7. **R7 (Zero Swap Guarantee):** Resident memory footprint remains $\le 13.0\text{ GiB}$ at 16k context with zero macOS swap growth.

## 4. Acceptance Criteria

1. **AC1 (4k Context Performance):** Canonical benchmark on 32 decode tokens at 2,048 and 4,096 context tokens demonstrates $\ge 18.0\text{ tok/s}$ median across repeated runs.
2. **AC2 (16k Context Performance):** Canonical benchmark on 32 decode tokens at 8,192 and 16,384 context tokens demonstrates $\ge 16.0\text{ tok/s}$ median across repeated runs.
3. **AC3 (Sampling & Coherence):** Outputs under `temperature = 1.0, top_k = 64, top_p = 0.95` and `temperature = 0.0` are syntactically and semantically coherent.
4. **AC4 (Zero Swap Verification):** `scripts/gpuq status` and `sysctl vm.swapusage` report zero swap growth before and after 16k context execution.
5. **AC5 (Regression & Sabotage Test Suite):** `fused_bit_exact`, `attention_single_pass_bit_exact`, and `live_kernel_bit_exact` test suites pass with fail-first sabotage verification.

## 5. Open Questions

*(None — all questions clarified and confirmed in the interview phase).*
