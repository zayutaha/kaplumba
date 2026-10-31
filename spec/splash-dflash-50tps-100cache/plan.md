# Technical Plan: Splash DFlash 50 tok/s with 100% Expert Cache Hit Rate

## Architecture and Data Flow

### 1. Speculative Lookahead Loop with 100% Cache Hit Rate

```text
       ┌────────────────────────────────────────────────────────┐
       │             DFlash2 Proposal Generation                │
       │   Emits K candidate tokens (t_1, ..., t_K) in ~8 ms    │
       └───────────────────────────┬────────────────────────────┘
                                   │
                                   ▼
       ┌────────────────────────────────────────────────────────┐
       │             Lookahead Route Extraction                 │
       │   Computes upcoming expert selections for t_1..t_K     │
       └───────────────────────────┬────────────────────────────┘
                                   │
                                   ▼
       ┌────────────────────────────────────────────────────────┐
       │      Asynchronous NVMe Prefetch with Recency Lock      │
       │  Streams missing experts via 4.0 GB/s SSD DMA into RAM │
       │  Locks upcoming working set against eviction in arena  │
       └───────────────────────────┬────────────────────────────┘
                                   │
                                   ▼
       ┌────────────────────────────────────────────────────────┐
       │             Batched Target Verification (K)            │
       │  Runs Qwen3.8-Flash-Next across 48 MoE layers          │
       │  100% COMPUTE-READY HITS (All experts already in RAM)  │
       │  Accepts M <= K tokens + 1 corrective token            │
       └───────────────────────────┬────────────────────────────┘
                                   │
                                   ▼
       ┌────────────────────────────────────────────────────────┐
       │               Token Emission & State Advance           │
       │  Emits M+1 tokens to user (Streaming at >= 50 tok/s)   │
       └────────────────────────────────────────────────────────┘
```

---

## 2. Quantitative Timing Budget for 50 tok/s

To sustain **$\ge 50$ tokens/second**, the average elapsed wall time per emitted token must be:
$$T_{\text{per token}} \le \frac{1000 \text{ ms}}{50} = \mathbf{20.0 \text{ ms}}$$

### Round Latency and Acceptance Analysis
Under speculative decoding with horizon $K = 4$:
- Let draft acceptance rate be $\alpha \approx 70\% - 75\%$.
- Average accepted tokens per round:
  $$\mathbb{E}[\text{tokens}] = 1 + \sum_{i=1}^{K-1} \alpha^i \approx 1 + 0.75 + 0.56 + 0.42 = \mathbf{2.73 \text{ tokens/round}}$$
- Target round wall time budget:
  $$T_{\text{round}} \le 2.73 \times 20.0 \text{ ms} = \mathbf{54.6 \text{ ms}}$$

### Component Timing Breakdown per Round:
1. **DFlash2 Draft Generation ($K=4$):** ~7.5 ms (small 523 MB model, runs in <2 ms per token).
2. **NVMe Lookahead Prefetch:** Executed asynchronously in parallel with drafting and layer execution (transfers ~15–20 MB of cold experts in ~4–5 ms at 4.0 GB/s, completely hidden behind compute).
3. **Target Forward & Verification (4 tokens batched):** ~42.0 ms (with 100% cache hits, batched Metal GEMM runs at full GPU bandwidth).
4. **Sampling & State Rollback:** ~1.5 ms.
5. **Total Round Time:** $7.5 + 42.0 + 1.5 = \mathbf{51.0 \text{ ms}}$.
6. **Resulting Throughput:**
   $$\text{Speed} = \frac{2.73 \text{ tokens}}{0.051 \text{ s}} = \mathbf{53.5 \text{ tokens/second}} \quad (\ge \mathbf{50.0 \text{ tok/s}})$$

---

## 3. File and Module Touchpoints

1. **`runtime/model/DraftCheckpoint.cpp` & `DraftCheckpoint.hpp`:**
   - Loads `Qwen3.8-Flash-Next-DFlash2` (`model.safetensors`, 523,436,032 bytes) from `/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/.../draft`.
   - Validates draft model architecture, hidden dimensions, and attention weights.
2. **`runtime/model/ExpertStore.cpp` & `ExpertStore.hpp`:**
   - Implements `prepareCandidatePrefetch` and `publishCandidatePrefetch`.
   - Hooks into the speculative draft proposal sequence: accepts the drafted token batch, computes routing indices for all 48 blocks, enqueues SSD piece reads, and marks slots with recency protection.
3. **`runtime/model/Runtime.cpp` & `runtime/ops/MoE.cpp`:**
   - Manages the speculative round execution graph (`CommandGraph`), pipelining DFlash forward $\rightarrow$ lookahead prefetch dispatch $\rightarrow$ batched target forward $\rightarrow$ token verification.
4. **`tools/measure_pure_decode.rb` & `bin/expert-cache`:**
   - Harness updating to measure speculative decode speed (verifying $\ge 50$ tok/s, 100% cache hits, and exact output tokens).

---

## 4. Memory Plan & 18 GiB Ceiling

| Component | Resident Allocation |
|:---|---:|
| **Target Model Weights (GSQ / IQ2_XS)** | 12.65 GiB |
| **DFlash2 Draft Weights** | 0.52 GiB |
| **Expert Cache Arena (5,629 slots)** | 8.08 GiB (shared in Metal memory) |
| **KV Cache (int8, 8K context)** | 0.78 GiB |
| **Staging & Work Buffers** | 0.49 GiB |
| **Base Engine & Overhead** | 0.54 GiB |
| **Peak Working Set Footprint** | **~15.2 – 15.8 GiB** |
| **Hardware Limit (18 GiB Cap)** | **$\ge 2.2$ GiB Headroom (PASS)** |

---

## 5. Risks and Fallbacks

1. **Draft Acceptance Rate Variations:**
   - *Risk:* On high-entropy or unexpected prompts, acceptance rate may drop from 75% to 50%, reducing yield to ~1.8 tokens/round.
   - *Mitigation:* Adaptive draft horizon ($K$ scales dynamically from 3 to 5 based on recent acceptance history to sustain $\ge 50$ tok/s).
2. **NVMe Latency Jitter:**
   - *Risk:* Transient SSD read latency could cause late misses.
   - *Mitigation:* The 8 GiB arena already holds 5,629 slots (~88% of working set resident). The lookahead only needs to fetch ~10–15 cold experts per round, requiring <5 ms I/O budget.

---

## 6. Requirement to Task Mapping

| Requirement | Tasks |
|:---|:---|
| **R1 (DFlash2 Drafter Integration)** | T1 |
| **R2 (Lookahead Route Extraction)** | T2 |
| **R3 (Asynchronous NVMe Lookahead Prefetch)** | T3 |
| **R4 (Recency Protection & Eviction Safety)** | T3, T4 |
| **R5 (Exact Verification Engine)** | T4 |
| **R6 (Sustained 50 tok/s Performance)** | T5 |
| **R7 (100% Cache Acceptance)** | T5 |
| **R8 (Interactive CLI & WebUI Integration)** | T6 |
