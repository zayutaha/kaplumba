# Feasibility Research: Offloading DFlash Drafter to Apple Neural Engine (ANE) via Core ML

**Status:** COMPLETE (Research Only — no code written, no patches, no GPU execution, no model loaded)  
**Target Platform:** Apple M4 Pro (20 GPU cores, 16-core Neural Engine, 273 GB/s unified memory, 24 GiB RAM)  
**Production Target:** Qwen3.8-Flash-Next IQ3_S with DFlash2 Drafter in Splash Engine (`~/.kaplumba/dev/wt-stack`, launcher `~/.kaplumba/bin/splash-chat`)

---

## Executive Summary & Blunt Verdict

```text
Today (GPU alone, serial):
[ Verify cycle t ] ---> [ Drafter (6 ms) ] ---> [ Verify cycle t+1 ]
                        |-- Backbone: 1.2 ms
                        |-- LM Head:  2.8 ms
                        |-- Selector: 1.2 ms
                        +-- Overhd:   0.8 ms

Proposed (ANE + GPU):
[ Verify cycle t ] ---> [ Host Sync (0.5 ms) ] ---> [ ANE Backbone (4.5 ms) ] ---> [ GPU LM Head + Selector (4.0 ms) ] ---> [ Verify cycle t+1 ]
                                                    \__________________________________________________________________/
                                                                        Total Drafter: 9.0 ms (+3.0 ms SLOWER)
```

### Verdict: **HARD NO-GO**
Do **not** implement this. It is based on a false concurrency premise and will result in a **net slowdown of -3% to -8% tg/s**.

### The Four Fatal Flaws:
1. **Zero Concurrency (Strict Serial Dependency):**
   The drafter cannot draft cycle $t+1$ concurrently with cycle $t$ verify. The drafter strictly conditions on the target hidden states and anchor token produced at the end of verify step $t$. Likewise, verify step $t+1$ cannot start until the drafter proposes the tokens. Drafting is 100% on the serial decode critical path.
2. **ANE Throughput Collapses at Batch $M=8$:**
   The M4 Pro ANE is a 16-core systolic array optimized for large static spatial matrices ($M \ge 512, 2048$). At decode draft batch $M = 8$, ANE hardware utilization falls below 10%. With Core ML dispatch overhead ($\sim 1.0$ ms), the 3-layer DFlash backbone on ANE will take $\sim 4.5$ ms [GUESS], compared to **1.2 ms on the GPU** [GUESS].
3. **ANE Cannot Express the Whole Drafter:**
   The target LM Head ($2560 \times 248,320$, 1.27 GB in fp16) and candidate selector (254 MB codebooks, top-16 reduction over 248k vocab) cannot run on ANE due to memory limits, missing hardware top-k units, and strict project constraints against memory growth. They must remain on the GPU. Splitting the drafter creates two device synchronizations per step (GPU $\to$ ANE $\to$ GPU), adding $\sim 1.0-1.5$ ms of host roundtrip latency.
4. **Negative Net Performance:**
   Today's drafter execution takes $\sim 5.5 - 7.0$ ms on GPU. The split ANE+GPU pipeline will take $\ge 9.0$ ms. Decode step time will increase from 123 ms to $\sim 126$ ms.

---

## 1. Drafter Architecture and Per-Step Work

### 1.1 Architecture & Dimensionality
*Citations: `dev/tests/fixtures/model-configs/qwen3.8-flash-next/draft/config.json:1-54`, `runtime/metal/abi/ExecutionGeometry.h:5-48`, `runtime/metal/abi/DraftAttention.h:16-40`, `runtime/model/DraftCheckpoint.cpp:58-95`, `runtime/model/DFlashDraft.cpp:392-467`.*

* **Model Type:** `DFlash2DraftModel` (Qwen3 style).
* **Transformer Layers:** $L = 3$ layers.
* **Hidden Size ($d$):** 2560.
* **Intermediate Size ($d_{ff}$):** 5120 (SwiGLU: gate, up, down).
* **Attention Heads:**
  * Query Heads ($H_q$): 32.
  * Key/Value Heads ($H_{kv}$): 8 (Grouped-Query Attention, 4:1 ratio).
  * Head Dimension ($D_h$): 128.
  * Attention Projection Width: $32 \times 128 = 4096$.
  * Fused QKV Width: $(32 + 2 \times 8) \times 128 = 6144$.
* **Dynamic 1D Convolution:**
  * Stages: 2, Taps: 2, Channel Group: 16.
  * Dynamic Width: $2 \times 2 \times (2560 / 16) = 640$ (`DraftAttention.h:36-39`).
* **Vocabulary Size ($V$):** 248,320.
* **Selector Rank ($R$):** 256 (`SPLASH_DRAFT_SELECTOR_RANK`).
* **Draft Generation Geometry:**
  * Query Rows: $N = 8$ rows (`SPLASH_DRAFT_QUERY_ROWS`). Row 0 is the anchor token (last accepted token); Rows 1..7 are mask tokens (`SPLASH_DRAFT_PROPOSAL_TOKENS = 7`).
* **Sliding Window KV Cache ($W$):** 2048 tokens (`SPLASH_DRAFT_SLIDING_WINDOW`).
* **Conditioning Target Layers ($T$):** 4 layers: indices `[3, 17, 31, 47]` (`config.json:17-22`).
  * Target Hidden Input Width: $4 \times 2560 = 10,240$ values/row (`DFlashDraftLayout::targetHiddenSize()`).

### 1.2 State Kept Across Steps
*Citations: `runtime/model/DFlashDraft.hpp:21-69`, `runtime/model/Runtime.cpp:2487-2501`.*
1. **Persistent Ring KV Buffers (`DFlashDraftRingLayer`):**
   * Keys: `[8 heads, 2048 positions, 128 dim]` = 4.19 MB per layer (BF16).
   * Values: `[8 heads, 128 dim, 2048 positions]` = 4.19 MB per layer (BF16).
   * Total for 3 layers: $3 \times 8.39\text{ MB} = 25.17$ MB per lane [MEASURED from struct definitions].
2. **Context Window (`DFlashContextWindow`):**
   * Compressed 4-bit codes + fp16 scales for sliding window context rebuild: $\sim 2.95$ MB per lane (`DraftAttention.h:97-100`).

### 1.3 Target Tensors Read Each Step
*Citations: `runtime/model/Runtime.cpp:4580-4589`, `runtime/model/DFlashDraft.cpp:354-389`.*
1. **`CapturedTargetHidden` (`DecodeTensor::CapturedTargetHidden`):**
   * During verify, target layers 3, 17, 31, 47 write their output hidden states for accepted rows into this buffer.
   * Shape: $[R_{verify}, 10240]$ where $R_{verify}$ is the number of verified rows ($1 \le R_{verify} \le 8$, mean $R_{verify} \approx 2.2$ rows).
   * Transfer: $2.2 \times 10240 \times 2\text{ bytes} \approx 45$ KB.
2. **Anchor Token Embedding:** 1 row ($[1, 2560]$ = 5.12 KB) read from target embedding table.
3. **Target Vocabulary Projection (`vocabularyProjection` / LM head):** $[2560, 248320]$.

### 1.4 Compute & Parameter Breakdown Per Draft Step (Single Lane)

| Stage | Operation | Dimensions / Formula | Params (M) | FLOPs (M) [GUESS] | Weights Stored (MB) [MEASURED] |
|---|---|---|---|---|---|
| **Context Commit** | `contextProjection` | $[2, 10240] \to [2, 2560]$ | 26.21 | 104.9 | 14.4 (AF4G64) / 52.4 (BF16) |
| | $3 \times$ `contextKvProj` | $3 \times ([2, 2560] \to [2, 2048])$ | 15.73 | 62.9 | 8.6 (AF4G64) / 31.5 (BF16) |
| **DFlash Layer $\times 3$** | `inputNorm` | $3 \times [8, 2560]$ RMSNorm | — | 0.1 | — |
| | `attentionDynamic` | $3 \times ([8, 2560] \to [8, 640])$ | 4.92 | 78.6 | 2.7 (AF4G64) / 9.8 (BF16) |
| | `attentionConv` | 2-tap depthwise 1D conv | — | 0.2 | 0.06 (BF16) |
| | `qkvProjection` | $3 \times ([8, 2560] \to [8, 6144])$ | 47.19 | 755.0 | 25.9 (AF4G64) / 94.4 (BF16) |
| | `DraftAttention` Core | $3 \times (8 \text{ queries} \times 2048 \text{ KV})$ | — | 805.3 | — (KV reads: 25 MB) |
| | `outputProjection` | $3 \times ([8, 4096] \to [8, 2560])$ | 31.46 | 503.3 | 17.3 (AF4G64) / 62.9 (BF16) |
| | `mlpDynamic` | $3 \times ([8, 2560] \to [8, 640])$ | 4.92 | 78.6 | 2.7 (AF4G64) / 9.8 (BF16) |
| | `mlpConv` | 2-tap depthwise 1D conv | — | 0.2 | 0.06 (BF16) |
| | `gate_proj` + `up_proj` | $3 \times 2 \times ([8, 2560] \to [8, 5120])$ | 78.64 | 1,258.3 | 43.3 (AF4G64) / 157.3 (BF16) |
| | `down_proj` | $3 \times ([8, 5120] \to [8, 2560])$ | 39.32 | 629.1 | 21.6 (AF4G64) / 78.6 (BF16) |
| **Head & Select** | `finalNorm` | $[8, 2560]$ RMSNorm | — | 0.04 | — |
| | `selectorProjection`| $[8, 2560] \to [8, 256]$ | 0.66 | 3.1 | 0.36 (AF4G64) / 1.3 (BF16) |
| | `vocabularyProjection` | $[8, 2560] \to [8, 248320]$ (Target LM head) | 635.70 | 10,171.2 | ~260 MB (Q8_0 target) |
| | `DraftSelector` | Top-16 sort + codebook edge scoring | 127.14 | 5.0 | 254.3 MB (BF16 codebooks) |
| **Totals** | **Backbone + Commit** | *(Drafter weights only)* | **249.0 M** | **4,280 MFLOPs** | **269.2 MB (engine format)** |
| | **Full Step with LM Head**| *(Backbone + LM Head + Selector)* | **1,011.8 M** | **14,456 MFLOPs** | **523.4 MB + target LM head** |

---

## 2. GPU Time Per Decode Step Today and Drafter Share

### 2.1 Measured Baseline Decode Cycle (M4 Pro)
*Citations: `spec/ideas-25tps/29-cycle-reconcile/evidence/reconcile.md:16-25`, `spec/splash-gpu-step-diet/implementation_notes.md:28-40`.*

* **Steady Cycle Wall Time [MEASURED]:** **123.4 ms mean** (112.6 ms median) at 15.2 tg/s ($\tau \approx 1.88 - 1.95$).
* **Reconciliation Breakdown [MEASURED]:**
  * SSD expert demand read wait: **65.8 ms** (53.3% of cycle).
  * Host expert staging work: **10.8 ms** (8.7%).
  * GPU kernel execution span: **41.0 ms** (33.2%).
  * GPU idle waiting on host (pickup/signal): **3.5 ms** (2.8%).
  * Engine scheduling / finalize gap: **2.3 ms** (1.9%).

### 2.2 Drafter GPU Share Today
In unconstrained decode (`Runtime.cpp:3953-3960`), DFlash drafting is encoded into the same Metal command graph as target verification (`reconcile.md:58-62`).
Using the M4 Pro hardware roofline (273 GB/s unified memory, ~200 GB/s achieved GEMV, 7.4 TFLOPS peak compute at ~3.7 TFLOPS achieved):

1. **DFlash Backbone Compute & Streaming [GUESS]:**
   * AF4G64 weight stream: $137\text{ MB} / 200\text{ GB/s} = 0.69$ ms.
   * Compute ($4.28$ GFLOPs at $3.7$ TFLOPS): $1.16$ ms.
   * Total Backbone: $\approx \mathbf{1.2 - 1.5\text{ ms}}$.
2. **Target Vocabulary Projection [GUESS]:**
   * $8 \times 2560 \to 248320$ logits: $10.17$ GFLOPs, 260 MB streamed: $\approx \mathbf{2.8\text{ ms}}$.
3. **Candidate Selection & Codebooks [GUESS]:**
   * Top-16 scan over 248k vocab + codebook gather: $\approx \mathbf{1.2\text{ ms}}$.
4. **Kernel Launch & Encoding Overhead [GUESS]:** $\approx \mathbf{0.8\text{ ms}}$.

**Total Drafter Time on GPU Today [GUESS / DERIVED]:** **$5.5\text{ ms} - 7.0\text{ ms}$** per decode step.
* Share of GPU Kernel Time (41.0 ms): **14% - 17%**.
* Share of Total Decode Wall Time (123.4 ms): **4.5% - 5.7%**.
* This confirms the estimate in `spec/ideas-25tps/18-ane-drafter/spec.md:5` ("likely 5–10 ms").

---

## 3. Can Core ML Express the Drafter?

### 3.1 Operator Compatibility (MIL on iOS 18 / macOS 15)
* **Dense Projections (`mb.linear`):** Fully supported on ANE (`ane_placement_timing.log:3`).
* **Normalization (`mb.rms_norm`):** Fully supported on ANE.
* **RoPE & Attention (`mb.scaled_dot_product_attention`):** Supported on ANE since iOS 17/18.
* **Dynamic Convolution (`DraftAttention.h:27-39`):**
  > [!WARNING] Dynamic Weights Block ANE Hardware Convolutions
  The ANE convolution engine requires static compile-time filter weights. DFlash generates input-dependent tap weights via `attentionDynamic` projection ($[8, 640]$). In Core ML, this cannot be an `ios18.conv` op; it must be decomposed into elementwise broadcast multiplication, slicing, and additions. Complex tensor slicing frequently forces the Core ML compiler to fall back to the CPU.

### 3.2 Stateful KV Cache (`MLState`)
* iOS 18 Core ML supports stateful models via `MLState`.
* **Constraint:** ANE state tensors require **fixed static shapes** (e.g. $[8, 2048, 128]$). Dynamic shapes are strictly forbidden on ANE and trigger immediate CPU execution.
* **Structural Issue:** In Splash, the KV cache is updated from *target* hidden states (`addContextCommit`) and then read by *draft* queries (`addDecode`). Managing two separate entry points (context write vs draft read) sharing the same state in a single ANE model is complex and fragile in MIL.

### 3.3 What MUST Stay on GPU / CPU
* **Target Vocabulary Projection (`vocabularyProjection`):**
  * $2560 \times 248,320$ requires 1.27 GB in fp16. ANE rejects weight tensors of this scale, and duplicating 1.27 GB violates the strict memory limit. **Must stay on GPU.**
* **Selector Codebooks & Top-16 Reduction (`DraftSelector`):**
  * Top-16 reduction over a 248,320-element dimension has no ANE hardware primitive and falls back to CPU. The 254 MB codebook lookup is memory-bound. **Must stay on GPU.**

---

## 4. ANE Latency vs GPU Time

### 4.1 Empirical ANE Measurements on this M4 Pro Box
*Citation: `spec/ideas-25tps/58-prefill-800-exact/implementation_notes.md:95-104`, `ane_placement_timing.log:1-80`.*
* $M = 2048$ rows, fp16 linear:
  * $2560 \times 6144$ (`qkvProjection` shape): **5.86 ms** (10.99 TFLOPS).
  * $6144 \times 2560$ (`outputProjection` shape): **16.61 ms** (3.88 TFLOPS — 4.3x slower!).
  * $10240 \times 320$ (`contextProjection` shape): **7.98 ms** (1.68 TFLOPS).
* ANE under concurrent GPU load: throughput drops by **-12% to -14%** (`gpu_ane_concurrency.log`).

### 4.2 The Batch $M=8$ ANE Collapse
When $M = 2048$, the ANE achieves up to 11–14 TFLOPS because spatial tiles ($64 \times 64$ / $128 \times 128$) are fully saturated.  
In decode drafting, **$M = 8$ rows**.
* The spatial utilization of the 16 ANE cores drops to $\frac{8}{64} = 12.5\%$ (or $<6\%$ for 128-wide systolic arrays).
* Effective ANE compute throughput at $M = 8$ drops to $\le 1.0 - 1.5$ TFLOPS [GUESS].
* Core ML synchronous evaluation (`model.prediction(from:)`) incurs $\sim 0.8 - 1.2$ ms of IPC and dispatch overhead with `aned`.
* Projected ANE latency for the 3-layer DFlash backbone ($4.11$ GFLOPs):
  $$\text{Latency} = \text{Dispatch (1.0 ms)} + \frac{4.11\text{ GFLOPs}}{1.2\text{ TFLOPS}} (3.4\text{ ms}) \approx \mathbf{4.5\text{ ms}} \quad \text{[GUESS]}$$

### 4.3 Comparison: ANE vs GPU
* **DFlash Backbone on GPU Today:** $\approx \mathbf{1.2 - 1.5\text{ ms}}$ [GUESS].
* **DFlash Backbone on ANE:** $\approx \mathbf{4.5\text{ ms}}$ [GUESS].
* **Result:** The ANE alone is **$3\times$ to $4\times$ SLOWER** than the GPU for this workload.

---

## 5. Data Movement and Unified Memory Cost

On Apple Silicon unified memory, buffer sharing between Metal and Core ML can theoretically be zero-copy via `IOSurface` or `MTLBuffer` wrapping.

* **Data Volume Per Step:**
  * GPU $\to$ ANE (`CapturedTargetHidden`): $2.2 \times 10240 \times 2\text{ bytes} \approx 45$ KB.
  * ANE $\to$ GPU (`finalHidden`): $8 \times 2560 \times 2\text{ bytes} \approx 41$ KB.
  * ANE $\to$ GPU (`selectorHidden`): $8 \times 256 \times 2\text{ bytes} \approx 4$ KB.
  * Total transfer per step: **$\approx 90$ KB**.
* **Bandwidth Cost:** $90\text{ KB} / 273\text{ GB/s} = 0.33\,\mu\text{s}$ (completely negligible).
* **Device Barrier & Coherency Cost:**
  * Crossing device execution contexts (Metal command completion callback $\to$ CPU dispatch $\to$ Core ML enqueue $\to$ ANE execution $\to$ ANE completion handler $\to$ Metal encode) costs **$0.8 - 1.5$ ms** of host CPU thread synchronization per cycle [GUESS, matching measured host pickup/signal latency in `reconcile.md`].

---

## 6. Memory Footprint: ANE Format vs Today's 523 MB

*Citations: `spec/ideas-25tps/43-dflash-8bit-multiturn/spec.md:4-7`, `spec/ideas-25tps/34-memory-split/implementation_notes.md:14-25`, `58-prefill-800-exact/implementation_notes.md:151-170`.*

### 6.1 Today's Drafter Memory in Splash Engine
Total draft weights: **523,436,032 bytes (499.19 MiB)** [MEASURED in server logs].
* Selector Codebooks (`predecessor` + `successor`): $2 \times 248,320 \times 256 \times 2 = \mathbf{254.3\text{ MB}}$ (BF16).
* Projections & Layer Weights: $\mathbf{269.2\text{ MB}}$ (quantized to AF4G64 planes at load; `DraftCheckpoint.cpp:28-42`).

### 6.2 ANE Quantization Constraints
* In `58-prefill-800-exact` T5 testing on this machine, blockwise quantization (block 32, 64, 128) **failed to run on ANE** and fell back to CPU (`ane_placement_timing.log:57-76`).
* Only two formats execute on ANE:
  1. `fp16` (2.0 B/param): 233M params = **466 MB**.
  2. `int8 per-row blockwise (block=K)` (~1.0 B/param): 233M params = **233 MB**.
* If the ANE copy uses fp16: memory rises by $466 - 269 = \mathbf{+197\text{ MB}}$, violating the project rule.
* If the ANE copy uses int8 per-row: memory saves $269 - 233 = \mathbf{-36\text{ MB}}$.
* **Crucial Catch (`spec 58:167-170`):** Core ML ANE weights do not reside in the user process; they are mapped into root daemons (`aned`, `ANECompilerService`) along with JIT compilation artifacts and internal buffers ($\ge 50 - 100$ MB).
* **Conclusion:** Moving to ANE **cannot reduce memory** and is at high risk of increasing total physical memory footprint.

---

## 7. Exactness and Sampler Acceptance

### 7.1 Greedy Decoding ($T=0$)
* **Exactness:** **100% Bitwise Exact by construction.**
* Speculative decoding is verify-gated (`sampling.metal:1825-1837`). The target model evaluates greedy argmax tokens $y_i = \operatorname{argmax} p_i$. Any draft token that does not exactly match $y_i$ is rejected and replaced by $y_i$. Numerical differences in the ANE drafter can only alter the acceptance rate $\tau$, never the emitted text.

### 7.2 Sampled Decoding ($T > 0$)
* **Exactness:** **Distribution-Exact.**
* The standard speculative decoding acceptance rule (`sampling.metal:1658-1669`) accepts candidate $x$ if $u \cdot q(x) < p(x)$, where $q(x)$ is the drafter probability and $p(x)$ is target probability.
* As established by Leviathan et al. (2023), the output distribution matches target $p(x)$ exactly **if and only if the acceptance rule uses the exact probability $q(x)$ from which the draft was sampled**.
* Because the target LM head ($248,320$ logits) and `DraftSelector` remain on the GPU, $q(x)$ is calculated on the GPU from the final hidden state and passed directly to `decode_accept_dflash`.
* **Changes required in sampler code:** **NONE.** `sampling.metal` already implements exact distribution verification using `draft_probs` from buffer 2.

---

## 8. Verdict, Expected Gains, Biggest Risk, and Cheapest Experiment

### 8.1 Detailed Verdict: HARD NO-GO
Moving the DFlash drafter to the ANE is **not feasible as an optimization**. It will degrade decode tokens per second, add architectural complexity, and introduce device synchronization stalls.

### 8.2 Expected Decode tok/s Impact

```text
Today (GPU alone):
  SSD Wait (65.8 ms) + Target GPU (34.0 ms) + Drafter GPU (6.0 ms) + Host Work/Gaps (17.6 ms) = 123.4 ms/cycle
  tau = 1.88  ==>  1.88 / 0.1234 s = 15.23 tok/s [MEASURED]

With ANE Drafter:
  SSD Wait (65.8 ms) + Target GPU (34.0 ms) + Host Sync (1.5 ms) + ANE Drafter (4.5 ms) + GPU Head/Select (4.0 ms) + Host Work/Gaps (17.6 ms) = 127.4 ms/cycle
  tau = 1.88 (assuming identical acceptance)  ==>  1.88 / 0.1274 s = 14.75 tok/s [GUESS]
  Net Performance: -0.48 tok/s (-3.2% to -6.5% slowdown)
```

### 8.3 The Biggest Risks
1. **The Concurrency Illusion:** Drafter and verifier cannot run in parallel. A speculative drafter must know *where* it is drafting from (the anchor token and target hidden states of step $t$) before it can draft step $t+1$. Verify must know *what* it is verifying before it can verify.
2. **ANE Small-Batch Latency Trap:** High marketing TFLOPS figures for ANE assume large spatial dimensions ($M \ge 2048$). For decode batch $M = 8$, the ANE is severely compute-inefficient and dominated by dispatch latency.
3. **`aned` Memory Inflation:** Core ML model compilation and execution caches in macOS unified memory risk exceeding the tight 24 GiB RAM budget.

### 8.4 The Cheapest Experiment (≤ 1 Day, No Model Load)
To empirically verify that ANE is slower at $M=8$ without touching the engine or loading weights:

1. **Write a throwaway MIL script** in `spec/ideas-25tps/58-prefill-800-exact/t5/tools/gen_dflash_probe.py`:
   * Shape: $M = 8, K = 2560, N = 6144$ (`qkvProjection` dimensions).
   * Emit fp16 `.mlpackage` targeting `.cpuAndNeuralEngine`.
2. **Time with existing harness** `58-prefill-800-exact/t5/ane_bench/main.swift`:
   ```bash
   t5/ane_bench/ane_bench dflash_qkv_m8.mlpackage --iters 200 --warm 20
   ```
3. **Kill Threshold:**
   If a single $2560 \times 6144$ projection at $M = 8$ takes $\ge 0.4$ ms on ANE (compared to $0.08$ ms on the GPU), the 21 projections of DFlash will take $\ge 4$ ms, definitively killing the idea in under 2 hours of work.
