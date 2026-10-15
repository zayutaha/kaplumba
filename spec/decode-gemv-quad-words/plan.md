# Plan: Bit-Exact Quad-Shuffle Word Sharing for Decode GEMV Projections

## 1. Technical Mechanism & Architectural Justification

### Instruction Pressure vs. Memory Bandwidth
In rate-3 EXL3 decode GEMVs on Apple Silicon, weights are stored in 24-word rings (`WORDS = 24`). Both the un-shuffled baseline and the quad-shuffle variant access the same 24 unique words per ring, which hit L1/L2 cache lines (128 bytes). 
The physical benefit of quad-shuffle is **not** halving DRAM bandwidth traffic, but **reducing memory instruction issue pressure** in the GPU execution pipeline. As Apple highlights in WWDC 2016 Session 606 (*"Optimizing Metal Performance: Memory and Shaders"*), the load/store unit has a finite instruction issue rate. Issuing 4 separate scalar 32-bit load instructions per lane per unroll step stalls execution pipelines waiting on instruction dispatch slots.
With quad-shuffle:
- Load instructions issued by the execution units are cut by 50% (from 4 loads down to 2 loads per lane in the paired unroll loop).
- Word sharing occurs via SIMD register exchange (`quad_shuffle`), which executes on the ALU crossbar without touching the load/store queue.
- Register pressure will be empirically measured against the baseline via compiler assembly inspection to verify no register spills are introduced.

### Preservation of QKV's Exact Scalar Decoder
In `linear_gemv_ishizuki_k3_fused3_sk2`, live QKV projection calls `extract_v_mcg_32_scalar`. 
**Crucial Invariant:** We must NOT replace `extract_v_mcg_32_scalar` with the vector helper `extract_v_mcg_32`.
As documented in [`spec/alu-decode-tgs-audit/implementation_notes.md:343`](file:///Users/zayaantaha/coding/kaplumba/spec/alu-decode-tgs-audit/implementation_notes.md#L343), substituting the vector MCG helper into `fused2_sk2` previously caused **6,607 out of 24,576 raw FP32 split partial outputs to diverge**, even while finalized FP16 tests masked the drift. Therefore, `extract_v_mcg_32_scalar` must be preserved verbatim. The quad-shuffle loading will assemble `(w0, w1)` pairs and pass them into `extract_v_mcg_32_scalar` without altering any arithmetic expressions.

```mermaid
flowchart TD
    subgraph "Memory Loads (50% Fewer Load Instructions)"
        W23["Load Word 23 (Lane 0)"]
        W0["Load Word 0 (Lane 1)"]
        W1["Load Word 1 (Lane 2)"]
        W2["Load Word 2 (Lane 3)"]
    end

    subgraph "ALU Crossbar Register Exchange"
        L0["Lane 0: own=W23"]
        L1["Lane 1: own=W0"]
        L2["Lane 2: own=W1"]
        L3["Lane 3: own=W2"]

        L0 <-->|quad_shuffle| L1
        L1 <-->|quad_shuffle| L2
        L2 <-->|quad_shuffle| L3
    end

    subgraph "Exact Arithmetic Execution"
        E0["extract_v_mcg_32_scalar (W23, W0)"]
        E1["extract_v_mcg_32_scalar (W0, W1)"]
        E2["extract_v_mcg_32_scalar (W1, W2)"]
        E3["extract_v_mcg_32_scalar (W1, W2)"]
    end

    W23 --> L0
    W0 --> L1
    W1 --> L2
    W2 --> L3

    L0 --> E0
    L1 --> E1
    L2 --> E2
    L3 --> E3
```

---

## 2. File Touchpoints & Kernel Implementations

### A. `linear_gemv_ishizuki_k3_colmajor_1col_sk2`
- **Location:** [`crates/kernels/src/linear_repacked.metal`](file:///Users/zayaantaha/coding/kaplumba/crates/kernels/src/linear_repacked.metal#L2372)
- **Role:** Executes both `down_proj` ($K=21504, N=5376$) and `o_proj` ($K=5376, N=5376$) in decode.
- **Loop Structure:**
  - `step = SG * 2 = 16` tiles.
  - Paired unrolled loop iterates with `tk += 2 * step` (32 tiles = 512 elements per split trip, requiring $K \ge 1024$ to enter).
  - Trailing loop handles leftover tiles `< 2 * step`.
- **Change:**
  In the paired unroll loop: replace 4 separate scalar reads (`t0_0[j0], t0_0[j1]`, `t1_0[j0], t1_0[j1]`) with 2 `quad_shuffle` word loads and crossbar exchanges.
  In the trailing loop: preserve the scalar extraction or implement trailing quad-shuffle with explicit bounds protection.

### B. `linear_gemv_ishizuki_k3_fused3_sk2`
- **Location:** [`crates/kernels/src/linear_repacked.metal`](file:///Users/zayaantaha/coding/kaplumba/crates/kernels/src/linear_repacked.metal#L1647)
- **Role:** Executes `qkv_proj` ($K=5376, N_q=4096, N_k=512, N_v=512$) across 50 sliding window layers.
- **Change:**
  Unroll-4 loop over `tk += step` (where `step = SG * 4 = 32` tiles): load words once per quad, exchange via `quad_shuffle`, and pass `(w0, w1)` directly into `extract_v_mcg_32_scalar`.

---

## 3. Rigorous Test Dimension & Sabotage Strategy

### Why Prior Test Dimensions ($K=16/256/592$) Missed Production Code
In `_1col_sk2`, with $SK = 2$:
- `k_per_split = (K / 16) / 2 = K / 32`.
- `k_unroll_end = (k_per_split / 16) * 16`.
- For `tk + 16 < k_unroll_end` to execute, $k\_per\_split \ge 32$ tiles, which strictly requires **$K \ge 1024$**!
- At $K=16$, $k\_per\_split = 0$ (does 0 iterations).
- At $K=592$, $k\_per\_split = 18$, $k\_unroll\_end = 16$. `tk + 16 < 16` is FALSE! It skips the paired unrolled loop entirely and executes only the trailing loop!

### Correct Test Dimensions
To validate both the paired unrolled loop and trailing handling, test suites will exercise:
1. **$K=1024$:** Exactly 2 trips through the paired unroll loop, 0 trailing tiles ($k\_per\_split = 32$).
2. **$K=1056$:** 2 trips through the paired unroll loop + 1 trailing tile ($k\_per\_split = 33$).
3. **$K=5376$:** Production shape for `o_proj` and `qkv_proj` ($k\_per\_split = 168$).
4. **$K=21504$:** Production shape for `down_proj` ($k\_per\_split = 672$).

### Dual-Loop Sabotage Verification
Before accepting any test pass, we must prove the test catches bugs in both loops:
1. **Paired Unroll Sabotage:** Mutate `quad_target = 0u` in the unrolled loop; verify test fails on $K=1024, 1056, 5376, 21504$.
2. **Trailing Loop Sabotage:** Mutate trailing loop index in $K=1056$; verify test fails specifically on $K=1056$.
3. **Raw FP32 Split Partial Comparison:** Compare every float before final reduction against the pre-change frozen kernel compiled side-by-side.

---

## 4. End-to-End Acceptance Plan

Acceptance requires demonstrating end-to-end decode speedup above measured A/A noise:
1. **Workloads:**
   - Named short context: 31 prompt tokens.
   - Named long contexts: 4,096 and 16,384 prompt tokens.
2. **Protocol:**
   - 5 alternating uninstrumented A/B pairs (A: baseline binary, B: candidate binary).
   - Fixed random seeds and identical sampler configurations (`temperature = 0.0` greedy, and `temperature = 1.0, top_k = 64, top_p = 0.95`).
   - Token-ID parity: 100% identical tokens generated across all runs.
3. **Decision Gate:**
   - Retain the change only if the median paired throughput gain $\Delta > \text{A/A noise}$.
   - Confirm zero swap growth via `sysctl vm.swapusage`.
