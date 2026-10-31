# T1.1 - IQ3_S Checkpoint Quantization and Kernel Compatibility Audit

## 1. Artifact Identities and Verification

- **Target Checkpoint:** `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` (Release tag: `IQ3_S`)
  - **Shard 1 (`00001-of-00002.gguf`):**
    - Absolute path: `/Users/zayaantaha/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`
    - Symlinked path: `/private/tmp/kaplumba-splash-ggufs/iq3/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`
    - Exact bytes: `54,817,524,224`
    - SHA-256: `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3`
  - **Shard 2 (`00002-of-00002.gguf`):**
    - Absolute path: `/Users/zayaantaha/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf`
    - Symlinked path: `/private/tmp/kaplumba-splash-ggufs/iq3/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf`
    - Hard link source: `/Users/zayaantaha/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf`
    - Exact bytes: `28,800,138,432`
    - SHA-256: `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113`
- **Draft Model:** `incoai/Qwen3.8-Flash-Next-DFlash2`
  - Root: `/Users/zayaantaha/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2`
  - `config.json` digest: `2409575986f9ea24d455343eb469c0e6940def5edab1d1be503bb8eb4cc3b1b9`
  - `model.safetensors` digest: `d6723f2a359eaf33ec0c95f22ae8edda896774020c552296a85e1913b4d3186f`
- **Resolved Target Layout:**
  - Resolved root: `/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`
  - `model.json` digest: `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`
  - GGUF metadata digest: `03f17ed58a17392440c610825ea3f6ece1cb0a78f5f82152417c19a56b47a2f3`

---

## 2. Model Architecture and Geometry from Metadata

- **Architecture:** `qwen4exp`
- **Layers:** 48 blocks (`block_count = 48`)
- **Hidden size:** 2560 (`embedding_length = 2560`)
- **Experts:** 512 total experts per MoE layer (`expert_count = 512`)
- **Active experts per token:** 10 routed experts (`expert_used_count = 10`)
- **Expert intermediate dimension:** 640 (`expert_feed_forward_length = 640`)
- **Shared expert intermediate dimension:** 640 (`expert_shared_feed_forward_length = 640`)
- **Attention interval:** Full attention every 4 layers (`full_attention_interval = 4`)
- **Vocabulary size:** 248,320
- **Context length:** 262,144 (engine served context bounded by `--max-context 8192`)
- **N-gram table (Shard 2):** Single tensor `per_layer_token_embd.weight` with shape `[160, 320001536]` in `IQ4_NL` (28.80 GB).

---

## 3. Mixed Quantization Manifest across 48 Layers

Inspection of all 1,223 tensors in Shard 1 reveals non-uniform mixed quantization:

| Tensor Category | Tensors | Type ID | Quant Type | Block Size / Elements | Metal Kernel Support |
|---|---|---|---|---|---|
| Norms & biases | 292 | 0 | `F32` | 1 / 4 B | `rms_norm.metal`, direct load |
| Misc | 1 | 1 | `F16` | 1 / 2 B | Native |
| Misc | 1 | 8 | `Q8_0` | 32 / 34 B | `quant_formats.h` |
| Attention gate / shared exp | 47 | 12 | `Q4_K` | 256 / 144 B | `quant_formats.h` |
| Attention projections | 35 | 13 | `Q5_K` | 256 / 176 B | `quant_formats.h` |
| Logits & QKV projections | 129 | 14 | `Q6_K` | 256 / 210 B | `quant_formats.h` |
| MoE Gate/Up (17 layers) | 34 | 18 | `IQ3_XXS` | 256 / 98 B | `FmtIQ3XXS`, `moe_gguf.metal` |
| MoE Down (39 layers) & N-gram | 86 | 20 | `IQ4_NL` | 32 / 18 B | `FmtIQ4NL`, `moe_gguf.metal` |
| MoE Gate/Up (10 layers) | 20 | 21 | `IQ3_S` | 256 / 110 B | `FmtIQ3S`, `moe_gguf.metal` |
| MoE Gate/Up (20 layers) | 40 | 22 | `IQ2_S` | 256 / 82 B | `FmtIQ2S`, `moe_gguf.metal` |
| MoE Gate/Up (1 layer) | 2 | 23 | `IQ4_XS` | 256 / 136 B | `FmtIQ4XS`, `moe_gguf.metal` |
| Linear / Hyper / Indexer | 484 | 30 | `BF16` | 1 / 2 B | Native BF16 |
| MoE Down (9 layers) | 9 | 42 | `Q2_0` | 64 / 18 B | `FmtQ2_0`, `moe_gguf.metal` |

### Detailed MoE Expert Projections Distribution (48 Layers)
- **`ffn_down_exps` (48 layers):**
  - 39 layers: `IQ4_NL` (Type 20)
  - 9 layers: `Q2_0` (Type 42)
- **`ffn_gate_exps` & `ffn_up_exps` (48 layers each, perfectly paired):**
  - 20 layers: `IQ2_S` (Type 22)
  - 17 layers: `IQ3_XXS` (Type 18)
  - 10 layers: `IQ3_S` (Type 21)
  - 1 layer: `IQ4_XS` (Type 23)

All formats present in the checkpoint have corresponding decoder definitions in `runtime/metal/kernels/common/quant_formats.h`, `runtime/metal/kernels/shared/gguf_repack.metal`, and `runtime/metal/kernels/shared/moe_gguf.metal`.
No unrecognized or unsupported quant formats were detected.
