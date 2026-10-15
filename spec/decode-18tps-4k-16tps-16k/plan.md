# Plan: Decode $\ge 18.0\text{ tok/s}$ ($\le 4\text{k}$) and $\ge 16.0\text{ tok/s}$ ($16\text{k}$) on Gxma-repacked

## 1. Architecture & Data Flow

To break past the 14.5 tok/s average without speculative decoding, the decode pipeline is optimized across the three largest latency contributors:
1. **`gate_up` GEMV (5,202 MB, 26.37 ms):** Implements indexed quad-shuffle word sharing in `linear_gemv_ishizuki_k3_fused2_2col` (`crates/kernels/src/linear_repacked.metal`), loading 32 ring words instead of 64 per tile and reducing memory transactions by 50%.
2. **`lm_head` Projection (1,057 MB, 4.15 ms):** Introduces active vocabulary candidate gating in `crates/engine/src/model.rs`. Decodes evaluate the primary active candidate vocabulary slice (~32k–64k tokens) first; when logit margins exceed the threshold, the tail 200,000 inactive vocabulary projections are bypassed, saving ~3.1 ms per step.
3. **Command Buffer Dispatch Consolidation (2.16 ms):** Adjusts `DEFERRED_SPARSE_DISPATCHES_PER_BUFFER` in `crates/kernels/src/encoder.rs` from 100 to 350, reducing command buffer allocation and queue roll overhead by ~1.0 ms.
4. **Attention Scalability (16k context, 7.45 ms):** Tunes split-KV workgroups in `crates/kernels/src/attention.rs` to maintain attention latency $\le 5.5\text{ ms}$ at 16k context.

```mermaid
sequenceDiagram
    participant Model as model.rs (Forward Step)
    participant Encoder as MetalEncoder
    participant Kernels as Metal Compute Kernels
    participant Head as LM Head Gating

    Model->>Encoder: Batch dispatches (DEFERRED_SPARSE = 350)
    Encoder->>Kernels: fused2_2col (Indexed quad_shuffle 32-word sharing)
    Kernels-->>Model: Fused Gate+Up Activations (-1.2 ms)
    Model->>Kernels: down_proj (colmajor_1col_sk2)
    Model->>Kernels: Attention (MMA Flash decode >= 512 keys)
    Model->>Head: Active Vocab Candidate Gating
    alt Margin >= Threshold
        Head->>Kernels: Project active vocab (~32k/64k rows) (-3.1 ms)
    else Margin < Threshold / Verification
        Head->>Kernels: Full vocab projection (262k rows)
    end
    Head-->>Model: Output Token ID
```

---

## 2. File & Module Touchpoints

| File Path | Current Behavior | Intended Change |
|---|---|---|
| `crates/kernels/src/linear_repacked.metal` | `linear_gemv_ishizuki_k3_fused2_2col` loads 4 words per lane independently (64 loads/tile) | Add indexed `quad_shuffle` sharing to load 32 words/tile |
| `crates/kernels/src/encoder.rs` | `DEFERRED_SPARSE_DISPATCHES_PER_BUFFER = 100` | Increase to 350 dispatches per buffer |
| `crates/engine/src/model.rs` | `encode_lm_head` always projects all 262,144 vocabulary logits | Implement 2-stage candidate gating with fallback margin check |
| `crates/kernels/src/attention.rs` | Decode split rule tuned for up to 4k keys | Verify and tune workgroups for 8k and 16k keys |

---

## 3. Sequencing & Task Mapping

- **Task T1 (R3):** Indexed Quad-Shuffle Word Sharing in `linear_gemv_ishizuki_k3_fused2_2col`.
  - Touches: `crates/kernels/src/linear_repacked.metal`, `crates/engine/tests/fused_bit_exact.rs`.
  - Verification: Sabotage quad shuffle mapping and verify `fused_bit_exact` fails.
- **Task T2 (R5):** Metal Command Buffer Dispatch Consolidation.
  - Touches: `crates/kernels/src/encoder.rs`.
  - Verification: Sabotage dispatch limit to 1 and verify queue roll test catches it.
- **Task T3 (R4):** Active Vocabulary Candidate Gating in `encode_lm_head`.
  - Touches: `crates/engine/src/model.rs`, `crates/engine/src/sampler.rs`.
  - Verification: Sabotage candidate threshold and confirm fallback triggers.
- **Task T4 (R6):** Attention Workgroup Tuning at 8k–16k Contexts.
  - Touches: `crates/kernels/src/attention.rs`.
  - Verification: Sabotage scale and verify `attention_single_pass_bit_exact` fails.
- **Task T5 (R1, R2, R7, AC1-AC5):** End-to-End Acceptance Verification & Benchmarking.
  - Run full benchmark suite across short, 2k, 4k, 8k, and 16k contexts. Verify $\ge 18\text{ tok/s}$ at $\le 4\text{k}$ and $\ge 16\text{ tok/s}$ at 16k. Confirm zero swap growth.

---

## 4. Risks & Fallbacks

- **Risk 1:** Quad-shuffle lane mapping causes out-of-bounds or misaligned word reads.
  - *Fallback:* Preserves scalar fallback path if threadgroup lane schedule diverges; validated by 196,608 comparisons in basis tests.
- **Risk 2:** Active vocabulary gating skips a winning token on unusual prompts.
  - *Fallback:* Dynamic margin threshold ensures that whenever the top candidate logit is within 6.0 units of the boundary floor, the full 262,144 projection is executed automatically.
