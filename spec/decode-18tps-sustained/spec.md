# Specification: Sustained 18.0+ tok/s Decode on Gemma 4 31B

## 1. Goal
Achieve sustained decode throughput of **$\ge 18.0\text{ tok/s}$** ($\le 55.55\text{ ms/token}$) for Gemma 4 31B EXL3 (~12.04 GB weights) on Apple Silicon M4 Pro (20 GPU cores, 273 GB/s unified memory, 24 GiB RAM), sustained over **256 generated tokens** and across conversational contexts up to **4,096 tokens** (with architecture scaling to 32,768 context and verification up to 16,384 context).

## 2. Non-Goals & Restrictions
1. **Zero Quality Loss**: Absolutely no quantization of the KV cache. Greedy output and sampled token distributions must remain bit-exact or mathematically identical to reference.
2. **Pure Rust + Raw Metal**: Zero Python in engine or CLI code. No third-party execution frameworks on the inference path.
3. **No Retained Metal Memory Leaks / Zero Swap Growth**: Memory footprint must remain within the 24 GiB budget. Physical resident pages must not thrash or trigger OS paging/swap.
4. **Single-User Chat**: Dedicated single-user decoding path. No batching overhead or request concurrency on the forward hot path.
5. **No Speculative Skipping Without Verification**: Speculative execution must be strictly gated and bit-identical.

## 3. Requirements
1. **Sustained Throughput**: $\ge 18.0\text{ tok/s}$ across 256 generated tokens at short (initial turn), medium (2,048 ctx), and 4,096 ctx.
2. **Sampling Configuration**: Measured at `temperature: 1.0, top_k: 64, top_p: 0.95` (on-device GPU sampler with pipelined streaming) and verified at greedy `temperature: 0`.
3. **Attention Scaling**: Decode attention must scale smoothly up to 16,384 keys without the severe split+combine launch penalty (currently ~1.7 ms/token at 500+ keys).
4. **Linear GEMV Latency Reduction**: Reduce `linear_gemv_ishizuki_k3_fused2_2col` (Gate/Up) from 25.23 ms to $\le 22.0\text{ ms}$ via MCG integer ALU optimization or table lookup.
5. **Auxiliary Dispatch Elimination**: Maintain the zero-overhead fusion achieved in T117 and T119 (fused O-proj and Down-proj finalizers with RMSNorms and transforms).

## 4. Acceptance Criteria
1. Standard benchmark command:
   ```bash
   scripts/gpuq try -- ./target/release/kaplumba --model ~/.kaplumba/models/Gxma-repacked --prompt "<4k-prompt>" --max-new-tokens 256 --temperature 1.0 --top-k 64 --top-p 0.95 --metrics
   ```
   reports `decode_tok_s >= 18.00`.
2. Interactive 3-turn chat benchmark demonstrates session average $\ge 18.0\text{ tok/s}$.
3. 100% bit-exact parity against reference on greedy 64-token evaluation.
4. Fail-first sabotage verification passes on every newly introduced or modified test.

## 5. Open Questions
- None (clarification complete per AGENTS.md §2).
