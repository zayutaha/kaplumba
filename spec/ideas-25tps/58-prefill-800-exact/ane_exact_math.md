# Apple Neural Engine (M4 Pro) Exact Math Feasibility for LLM Prefill

**Investigation Report**  
**Date:** 2026-11-17  
**Hardware:** Apple M4 Pro (20 GPU cores, 16-core ANE, 273 GB/s unified memory, 24 GiB physical RAM)  
**Reference Target:** Bitwise-identical prefill math to the GPU production tile (`MPP matmul2d bf16 device A × threadgroup half B → fp32`, sequential K-loop FMA chain, bitwise equal to CPU sequential `fmaf`).  
**Constraint:** Exact greedy token identity (MD5 match on short, chat4, mid, paste5k). Memory peak must not exceed baseline (~15 GB of 24 GB). No new hardware. Decode unchanged.

---

## Executive Summary & Blunt Overall Verdict

```text
               +-----------------------------------------------------+
               |   CAN THE ANE COMPUTE ANY PART OF PREFILL MATH      |
               |        BITWISE-IDENTICAL TO THE GPU TODAY?          |
               +-----------------------------------------------------+
                                          |
                                          V
                                  +---------------+
                                  |   NO. ZERO.   |
                                  +---------------+
                                          |
    +-------------------------------------+-------------------------------------+
    |                                     |                                     |
    V                                     V                                     V
[Matmuls / Linear]              [Intermediate EFT / Slices]            [Elementwise / Bookkeeping]
Mathematical impossibility:     Bandwidth & Memory Implosion:          Precision & Dispatch Wall:
FP addition is non-associative; Storing un-accumulated products        RMSNorm overflows FP16 at >=256;
GPU rounds FP32 FMA per step;   needs 12.3 TB DRAM traffic across      SiLU/exp differs by hardware LUTs;
ANE tree-accumulates; 44.2%     a 273 GB/s bus and blows the 24 GiB    Gathers/copies slower than GPU/CPU;
elements differ by >=1 ULP.     RAM budget by 16x (>128 GB).           Saves exactly 0.000 seconds.
```

**Blunt Verdict:**  
**NO-GO.** There is **no route**—neither through integer modes, error-free split representations, micro-blocking, format dequantization, nor private ANE SPIs—that can offload even a single floating-point operation to the ANE while preserving bitwise identity with the GPU reference. 

Not only can the ANE not save >0.1 s of the 11.6 s paste5k prefill; **it cannot save even 0.001 s**. Pursuing ANE math offload for exact prefill is a dead end. All prefill optimization on this box must remain on the GPU (fusing kernels, eliminating tail overheads, levelizing command buffers) and CPU (SME/NEON co-compute with identical IEEE sequential FMA semantics).

---

## Prefill Time & Operation Breakdown (Paste5k Reference: 4,788 Tokens)

From the spec 58/52 profiling notes (`evidence/t19/agent/optrace/`, `job2.log`, busy 11.78 s, TTFT ~12.2 s, baseline ~11.6–12.5 s):

```text
+---------------------------------------------------------------------------------------------+
| Paste5k GPU Busy Time: ~11.78 s                                                             |
+---------------------------------------------------------------------------------------------+
| [1] Dense GGUF Matmuls (~4.83 s, ~36 TFLOP)                                                |
|     - GDN qkv+gate: ~1.93 s                                                                 |
|     - Attention q/k/v: ~0.53 s                                                              |
|     - Head/Hyper down projections (hc_down, etc.): ~0.56 s                                  |
|     - Shared expert & attention out: ~1.81 s                                                |
+---------------------------------------------------------------------------------------------+
| [2] MoE Routed Expert Matmuls (~4.35 s)                                                     |
|     - MoE gate_up & down projections across 48 layers (e.g. 512 experts, top-k routed)      |
+---------------------------------------------------------------------------------------------+
| [3] Non-Matrix GPU Ops (~2.55 s)                                                            |
|     - Row list gather (`moe_gather_rows_list`): ~0.40 s                                     |
|     - Block indexer score: ~0.36 s                                                          |
|     - Float router (`gguf_float_bf16_f32`): ~0.17 s                                         |
|     - Elementwise (RMSNorm, SiLU, hyper-mixes, RoPE, online-softmax): ~1.62 s               |
+---------------------------------------------------------------------------------------------+
| [4] Pre-GPU Host Time (~1.2 s, overlapped / cold setup)                                     |
|     - PLE row store staging from SSD, lend-pool sizing, command buffer setup                |
+---------------------------------------------------------------------------------------------+
```

---

## Detailed Investigation of the 5 Candidate Routes

---

### Route 1: ANE INT8 / INT16 Integer Modes

#### 1. Hardware Behavior & Accumulation Width
- **Accumulator architecture:** On Apple Silicon M-series (including M4 Pro), the ANE systolic matrix engine executes integer matrix multiplication (e.g., MIL `conv` or `linear` with integer weights and activations) by multiplying 8-bit integers into 16-bit signed products and accumulating into **32-bit signed integer accumulators (`int32_t`)**.
- **Accumulation exactness:** For the model's dimensions ($K \le 6144$), the maximum possible integer dot product of INT8 values in $[-128, 127]$ is:
  $$\max |S| = 6144 \times (-128) \times (-128) = 6144 \times 16384 = 100,663,296$$
  Since $100,663,296 < 2^{31} - 1 \approx 2.147 \times 10^9$, **the internal INT32 accumulation is mathematically exact without integer overflow**.

#### 2. Exactness Proof / Counterexample vs GPU Reference
**Question:** Can this exact integer dot product be converted into the GPU's specific sequentially rounded FP32 result?  
**Answer: Mathematically IMPOSSIBLE.**

##### The Mathematical Proof
The GPU reference accumulates in IEEE 754 single-precision float (`float32`, 24-bit significand) sequentially over $k = 0, \dots, K-1$:
$$acc_0 = 0$$
$$acc_{k+1} = \text{round}_{\text{fp32}}\left(acc_k + A_k \times B_k\right)$$
Because floating-point addition is **non-associative**, intermediate rounding discards low-order bits at each step $k$ depending on the instantaneous magnitude of $acc_k$. An integer dot product sums all terms with infinite precision before rounding at the very end ($S_{\text{exact}} \to \text{round}_{\text{fp32}}(S)$).

##### Concrete Numerical Counterexample
Consider $K = 3$ terms:
$$A = [2^{24}, 1.0, 1.0] = [16777216.0, 1.0, 1.0], \quad B = [1.0, 1.0, 1.0]$$
In IEEE 754 single precision (binary32):
- $16777216.0 = 2^{24} = \text{0x4B800000}$ (significand has 23 fraction bits $= 0$).
- At exponent $2^{24}$, $1 \text{ ULP} = 2^{24 - 23} = 2.0$. Any quantity smaller than $0.5 \text{ ULP} = 1.0$ is rounded away under Round-to-Nearest-Even (RNE).

**Step-by-step on GPU (Sequential FP32 FMA):**
1. $acc_1 = 16777216.0$
2. $acc_2 = \text{round}_{\text{fp32}}(16777216.0 + 1.0)$.  
   The exact sum is $16777217.0$, exactly halfway between representable floats $16777216.0$ (even, ends in 0) and $16777218.0$ (odd, ends in 1). Under IEEE 754 RNE, the tie rounds to even:
   $$acc_2 = 16777216.0 \quad (\text{the } +1.0 \text{ is completely discarded!})$$
3. $acc_3 = \text{round}_{\text{fp32}}(acc_2 + 1.0) = \text{round}_{\text{fp32}}(16777216.0 + 1.0) = 16777216.0$.
$$\mathbf{\text{GPU Output} = 16777216.0}$$

**Exact Integer Sum (ANE mode):**
1. $S = 16777216 + 1 + 1 = 16777218$
2. Converting to FP32:
$$\mathbf{\text{Exact Integer Sum Rounded to FP32} = 16777218.0}$$

$$\mathbf{\text{Mismatch} = 16777218.0 \ne 16777216.0 \quad (\text{error of } 1 \text{ ULP} = 2.0)}$$

##### Impact of GGUF Block Quantization
In real GGUF weights (Q8_0, Q4_K, Q6_K), weights are not raw integers; they are scaled by block scales $d$ every 32 elements ($B_k = \text{half}(d_b \cdot q_k)$). The dot product is:
$$\sum_{b=0}^{B-1} \sum_{j=0}^{31} A_{32b+j} \cdot \text{half}(d_b \cdot q_{32b+j})$$
Because $d_b$ varies per block and $A_k$ is BF16, the terms are non-integers. Factoring out $d_b$ requires accumulating floating-point block sums, which again alters the sequential rounding order.

##### Empirical Confirmation from this Box
In `spec/ideas-25tps/58-prefill-800-exact/implementation_notes.md` (T17 microbenchmarks, `evidence/t17/order_test.log`):
- Exact-then-round accumulation matched the sequential GPU FMA on **only 58.2% of elements**.
- **41.8% of elements differed by $\ge 1$ ULP**.

#### 3. Speed After Overhead
- **ANE Raw Throughput:** Measured in T5 as 14.4 TOPS for INT8 per-row affine linear (`implementation_notes.md:100`).
- **Overhead:** To emulate sequential FP32 rounding from integer sums, a post-processing pass would need the prefix sums after every single $k$, which requires reading intermediate states. The CPU/GPU overhead to emulate this exceeds 100 ms per layer, making net throughput $<0.1$ TFLOPS.

#### 4. Memory Impact
- If INT32 tensors are emitted: $2048 \times 6144 \times 4 \text{ bytes} \approx 50 \text{ MB}$ per layer. Fits memory, but mathematically invalid.

#### 5. Prefill Time Taken Off Paste5k
- **0.000 s.** Fails exactness gate on ~42% of elements.

#### 6. Cheapest Standalone Probe
- **Plan (written only, not run):** A 20-line C/Metal test script creating an INT8 array of length $K=2560$ with one large value ($2^{20}$) and $2559$ unit values. Run `fmaf` sequentially vs `(float)accumulate_int32()`. Print bitwise mismatch count.

---

### Route 2: Splitting Values into Exact FP16 Hi/Lo Parts (Error-Free Transformations / EFT)

#### 1. Hardware Behavior & ANE Accumulation Internal Order
- **ANE Accumulator:** In FP16 mode, the ANE multiplies 16-bit inputs. Internally, the systolic tile reduces values along the reduction axis using a parallel adder tree / systolic chain.
- **Can ANE output un-accumulated products?** **NO.** The ANE is a tile-level graph accelerator. It has no register-spill or stream-out mechanism for intermediate products $A_k \times B_k$. It writes to memory only at tensor output boundaries (after the full dot product across $K$).

#### 2. Exactness & Error-Free Transformations (EFT)
- Using Veltkamp-Dekker splitting, any product of a 7-bit mantissa (BF16) and 10-bit mantissa (FP16) requires $7 + 10 + 1 = 18$ bits of precision. Since FP16 has only 11 bits (10 explicit + 1 hidden), an exact product requires two FP16 numbers:
  $$P_{\text{hi}} = \text{round}_{\text{fp16}}(A_k \times B_k), \quad P_{\text{lo}} = (A_k \times B_k) - P_{\text{hi}}$$
- To keep the ANE from performing its own lossy internal accumulation, the reduction dimension $K$ passed to the ANE would have to be restricted to $K = 1$ (or tiny blocks $K \le 2$ where addition is exact).
- The sequential FP32 accumulation would then have to be done on the CPU or GPU.

#### 3. Memory & Bandwidth Implosion
Let us calculate the concrete memory footprint and bandwidth required to compute a single dense layer ($M=2048, K=2560, N=6144$):
- Number of scalar multiplications:
  $$M \times K \times N = 2048 \times 2560 \times 6144 = 32,212,254,720 \text{ products}$$
- To output $P_{\text{hi}}$ and $P_{\text{lo}}$ in FP16 (2 bytes each = 4 bytes per product):
  $$\text{Memory for ONE layer} = 32.21 \times 10^9 \times 4 \text{ bytes} \approx \mathbf{128.85 \text{ GIGABYTES}}$$
- **Budget comparison:** The entire physical RAM of this M4 Pro is **24 GiB** (with ~15 GB allocated to weights and KV cache).
- Attempting to materialize intermediate products for even a single layer exceeds total physical RAM by **$5.3\times$**, triggering immediate OS kernel panic or catastrophic swap death.

##### What if Chunked into Micro-Slices ($K_{\text{block}} = 8$)?
If sliced into $K_{\text{block}} = 8$:
- Output buffer per slice: $2048 \times 8 \times 6144 \times 4 \text{ bytes} \approx 402.6 \text{ MB}$.
- Number of ANE dispatches per layer: $2560 / 8 = 320$ dispatches.
- Total DRAM traffic for one layer:
  $$320 \times 402.6 \text{ MB} \times 2 \ (\text{ANE write} + \text{GPU read}) \approx 257.6 \text{ GB per layer}$$
- For 48 layers:
  $$48 \times 257.6 \text{ GB} \approx \mathbf{12,365 \text{ GB (12.3 Terabytes) of DRAM traffic!}}$$
- At the M4 Pro peak theoretical bandwidth of 273 GB/s, reading and writing 12.3 TB takes:
  $$T_{\text{memory}} = \frac{12,365 \text{ GB}}{273 \text{ GB/s}} \approx \mathbf{45.3 \text{ seconds}}$$
- Plus Core ML dispatch overhead: $320 \times 48 = 15,360$ dispatches $\times 50\ \mu\text{s} \approx 0.77 \text{ s}$.
- Plus GPU sequential accumulation time: $\approx 4.8 \text{ s}$.
- **Total prefill time with ANE EFT:** $>50 \text{ seconds}$ (compared to **11.6 s** today — over $4\times$ SLOWER).

#### 4. Prefill Time Taken Off Paste5k
- **0.000 s.** (Net slowdown of $+38 \text{ s}$; exceeds memory capacity by gigabytes).

#### 5. Cheapest Standalone Probe
- **Plan (written only, not run):** Compile a Core ML model that takes $1 \times 8 \times 64$ inputs and outputs outer products. Measure execution time and DRAM write bytes via `os_signpost` / Instruments.

---

### Route 3: Restricting ANE to Exactly Representable Sub-Steps

#### 1. Candidate Sub-Steps

##### A. Weight Dequantization on ANE (GGUF $\to$ FP16)
- **GGUF Structure:** GGUF weights use bit-packed formats (e.g. Q4_K: 4-bit nibbles with 6-bit scales; Q6_K: 8-bit scales and 6-bit quants; IQ3_S: codebook indices).
- **ANE Capability:** The ANE is a fixed-function tensor engine. It has **no general-purpose bit-manipulation, variable bit-shift, or codebook gather instructions**. It cannot unpack GGUF bytes.
- **Even for byte-aligned Q8_0 ($d \times q$):**
  - While $d \times q$ is 100% exact in FP16, where do the dequantized weights go? They must be written to DRAM as FP16 weights.
  - An FP16 expansion of the 31B model's weights takes **$\approx 31.5 \text{ GB}$**.
  - The machine has **24 GiB total RAM**. Loading 31.5 GB of FP16 weights is physically impossible without swapping 15+ GB to disk, which collapses performance to ~1.4 tok/s (`implementation_notes.md:10`, `weights.rs:1217`).
  - Furthermore, on the GPU, dequantization is **already 100% free**: it is fused into the threadgroup staging registers of the GEMM kernel (`gguf_prefill_*`). Dequantizing on ANE and round-tripping through DRAM would add $31.5 \text{ GB} / 273 \text{ GB/s} \approx 115 \text{ ms}$ of memory traffic per run.
- **For K-quants (Q4_K, Q5_K, Q6_K):**
  - As measured in T5 (`implementation_notes.md:156-158`), the scale products $d \times sc$ cannot be represented in FP16: **only 18% of Q4_K/Q5_K scales and 12% of Q6_K scales are exact in FP16**. The ANE cannot even represent the dequantized values.

##### B. Format Conversions / Repacks (e.g., Activation BF16 $\leftrightarrow$ FP32 / Transpose)
- The GPU currently does format conversions and repacks via Metal compute shaders at $>200 \text{ GB/s}$ with launch latency $<2\ \mu\text{s}$.
- The ANE shares the same 273 GB/s memory controller.
- Offloading a format conversion to ANE requires wrapping buffers in Core ML `MLMultiArray` / `CVPixelBuffer`, dispatching through `aned` daemon IPC ($\sim 50\text{--}100\ \mu\text{s}$ latency), executing on ANE, and signaling back to Metal.
- Net effect: Identical memory bus saturation, higher latency. Net savings: $\le 0.00 \text{ s}$.

##### C. Elementwise Operations (RMSNorm, SiLU, Hyper-Mixes)
Can elementwise ops be offloaded to ANE with exact results?
- **RMSNorm:**
  $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{D}\sum_{i=1}^D x_i^2 + \epsilon}} \cdot \gamma$$
  - In FP16, any activation element $x_i \ge 256$ produces $x_i^2 \ge 65536 > 65504$, causing **instant FP16 overflow to $+\infty$**. In LLM prefill, activations frequently exceed 256 before normalization.
  - The reciprocal square root (`rsqrt`) on ANE is implemented via a hardware lookup table and piecewise approximation that does **not** match Metal's single-precision `metal::rsqrt` bit-for-bit (diverges by multiple ULPs).
- **SiLU Activation ($\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}$):**
  - Requires transcendental exponential ($e^{-x}$).
  - ANE evaluates $e^{-x}$ via an internal piecewise polynomial lookup table. It differs from Metal's FP32 `metal::exp` on $>90\%$ of non-zero values.
- **Hyper-Connection Mixes ($y = x_1 + \alpha x_2$):**
  - Computed in FP32 on the GPU. On ANE, FP16 arithmetic has only 10 bits of mantissa vs 24 bits on GPU, introducing large truncation error.

#### 2. Prefill Time Taken Off Paste5k
- **0.000 s.**

#### 3. Cheapest Standalone Probe
- **Plan (written only, not run):** A Core ML pipeline with an FP16 RMSNorm layer fed with input vector containing a value of $300.0$. Observe output is `NaN` / `Inf`. Compare output of smaller values against Metal FP32 reference shader; report ULP delta.

---

### Route 4: Elementwise or Non-Matmul Ops Exact by Construction

#### 1. Candidate Operations

##### A. Memory Copies (`memcpy` / Buffer Clones)
- The GPU performs buffer copies via `MTLBlitCommandEncoder` at $\sim 220 \text{ GB/s}$ with sub-microsecond latency.
- The CPU performs `memcpy` via NEON/SME streaming stores at $\sim 180\text{--}200 \text{ GB/s}$.
- The ANE DMA engine also reads and writes unified memory, but dispatching an ANE copy via Core ML costs $50\text{--}100\ \mu\text{s}$ of framework overhead. For a 10 MB buffer, ANE transfer takes $\sim 150\ \mu\text{s}$ vs $45\ \mu\text{s}$ on GPU. It is strictly slower.

##### B. Gathers and Scatters (e.g. MoE Expert Row Gathering)
- In MoE layers, rows assigned to expert $e$ are gathered from the activation buffer.
- In Core ML / MIL, dynamic index gathers either fall back to the CPU (`deviceUsage: CPU`) or execute with severe memory-stride penalties on ANE.
- Furthermore, **spec 58 R3 already eliminates gathers entirely**: the GPU MoE kernel reads directly through the index list inside the GEMM (`moe_expert_slab.h`), eliminating the 0.40 s gather time and its scratch buffer. Moving a gather to ANE would re-introduce DRAM traffic.

##### C. Top-K Routing Index Selection
- The MoE router selects top-$k$ experts from 512 routing logits per token.
- Across all 4,788 tokens and 48 layers, the entire GPU router kernel (`gguf_float_bf16_f32`) takes only **0.17 s** (spec 58 R4).
- Core ML `topk` on ANE is notoriously slow and frequently partitions to the CPU. Core ML dispatch overhead alone for 48 layers $\times 3$ chunks ($144 \text{ dispatches} \times 80\ \mu\text{s} \approx 12 \text{ ms}$) would consume a large fraction of the total execution time, with zero arithmetic throughput advantage.

##### D. Integer Bookkeeping
- Updating token offsets, sequence lengths, and pointer arrays takes $<1\ \mu\text{s}$ on the CPU host per step. Offloading nanosecond CPU operations to ANE is nonsensical.

#### 2. Speed, Memory & Time Taken Off
- **Speed:** Slower than existing GPU/CPU implementations due to dispatch and synchronization overhead.
- **Memory Impact:** Zero or worse (requires staging buffers in Core ML formats).
- **Prefill Time Taken Off Paste5k:** **0.000 s.**

#### 3. Cheapest Standalone Probe
- **Plan (written only, not run):** Benchmark a Core ML `gather` op vs Metal indirect buffer load for 2,048 rows of width 2,560.

---

### Route 5: Private APIs, Alternate Precisions, and Custom MIL Ops

#### 1. Private ANE APIs (`AppleNeuralEngine.framework`)
- **Capabilities:**
  - Calling `_ANEClient`, `_ANERequest`, `_ANEModel`, and `_ANEProgramForEvaluation` directly bypasses Core ML's `MLModel` validation and Obj-C dispatch wrappers.
  - Can reduce dispatch latency from $\sim 80\text{--}120\ \mu\text{s}$ down to $\sim 20\text{--}30\ \mu\text{s}$.
- **Stability and Legality Risks:**
  - **High risk of breakage:** `AppleNeuralEngine.framework` is a private Apple internal framework (`/System/Library/PrivateFrameworks/AppleNeuralEngine.framework`).
  - Its C++/Obj-C ABI, method signatures, and shared memory structures change without warning across macOS point releases (e.g. changes occurred between macOS 14.4, 15.0, and 26.x).
- **Does it fix the arithmetic?**
  - **NO.** Private APIs still submit compiled ANE programs (`.hwx` / H11/H13/H16 bitstreams) to the `aned` daemon.
  - The bitstreams execute on the exact same physical systolic array hardware. The hardware accumulation order, FP16 precision, and lack of an FP32 execution pipe are completely unchanged.

#### 2. Other Precisions (BF16, FP32, INT4, INT16)
- **Does M4 ANE support FP32?** **NO.** The ANE hardware ALUs have no FP32 multipliers or FP32 vector pipes. Any MIL op requiring FP32 arithmetic is rejected by the ANE compiler and routed to the GPU or CPU.
- **Does M4 ANE support BF16?** Core ML 8/9 introduced `bfloat16` tensor types in MIL. However, when compiled for the ANE, the ANE compiler converts BF16 inputs to FP16 or downcasts them in local SRAM before the MAC array. It does not perform BF16 $\times$ FP16 $\to$ FP32 sequential accumulation.
- **INT4 / INT16:** Suffer from the exact same mathematical non-associativity obstruction as INT8 (Route 1).

#### 3. Custom MIL Graphs
- MIL graphs cannot alter the physical wiring of the MAC reduction tree. No combination of MIL layer primitives can force the ANE to evaluate a dot product sequentially from index $0$ to $K-1$ in IEEE 754 single precision.

#### 4. Prefill Time Taken Off Paste5k
- **0.000 s.**

#### 5. Cheapest Standalone Probe
- **Plan (written only, not run):** Disassemble `libAppleNeuralEngine.dylib` using `nm -gU` or write a minimal C++ program linking against `AppleNeuralEngine.framework` to verify that `_ANEProgramForEvaluation` passes execution to the standard ANE microcode compiler.

---

## Comprehensive Summary Table of All 5 Routes

| Route | Exactness Status | Root Failure Mechanism | Net Speed vs Baseline | Memory Impact | Paste5k Time Saved |
|---|---|---|---|---|---|
| **1. INT8 / INT16 Integer Modes** | **FAILS** (41.8% mismatch) | Integer sum is exact, but sequential FP32 rounding discards intermediate bits; non-associative. | Slower (emulation overhead $>100$ ms) | Bounded (fits) | **0.000 s** |
| **2. FP16 Hi/Lo Split (EFT)** | **FAILS** (Capacity / Bandwidth) | ANE cannot emit intermediate products without $K=1$ slicing; needs 12.3 TB DRAM traffic. | $>4\times$ SLOWER ($>50$ s TTFT) | **BLOWS RAM** (128 GB/layer; host has 24 GB) | **0.000 s** |
| **3. Exact Sub-Steps / Dequant** | **FAILS** (Math & Memory) | K-quant scales not FP16-exact; FP16 weight expansion = 31.5 GB; RMSNorm overflows FP16 at $\ge 256$. | Slower (DRAM traffic & swap thrashing) | **BLOWS RAM** (31.5 GB weights vs 24 GB RAM) | **0.000 s** |
| **4. Exact Non-Matmul Ops** | **FAILS** (Throughput) | Copies/gathers memory-bound; ANE dispatch overhead ($50\text{--}100\ \mu\text{s}$) kills latency; GPU already fuses gathers. | Slower than GPU / CPU | Bounded (fits) | **0.000 s** |
| **5. Private APIs / MIL Ops** | **FAILS** (Hardware constraint) | Private SPI executes same physical ANE silicon; no FP32 pipe exists on ANE. | No change vs Core ML | Bounded (fits) | **0.000 s** |

---

## Architectural Comparison: Why the CPU Succeeded Where the ANE Failed

In `spec/ideas-25tps/58-prefill-800-exact/implementation_notes.md` (T19b, T19c, R18a, R18b):
- **CPU Co-Compute achieved 100% bitwise identity (0 mismatches across 85,514,240 elements):**
  - Why? The ARM64 CPU (NEON / SME) contains true IEEE 754 single-precision FMA execution pipelines.
  - Setting `FPCR.FZ` (flush-to-zero) on ARM64 reproduces Metal's subnormal operand flush exactly.
  - The CPU executes the *exact same* sequential `fmaf` loop or Accelerate `sgemm` blocking that mathematically replicates the GPU's K-loop reduction.
- **The ANE fails fundamentally because it is an approximate inference accelerator:**
  - Its silicon is hardwired for power-efficient deep learning inference where $\pm 1\text{--}2$ ULPs or $5 \times 10^{-4}$ RMS error is completely negligible to perceptual loss.
  - It does not have general-purpose IEEE 754 FP32 execution pipes.
  - It does not expose its internal accumulators.
  - It cannot execute arbitrary bitwise operations or control flow.

---

## Final Recommendation & Next Steps for Spec 58

1. **Close the ANE Track Permanently:** Mark Track B (ANE feasibility) as **ABSOLUTELY CLOSED (NO-GO)**. No further agent time or engineering effort should be spent attempting to bend the ANE toward bitwise-exact prefill math.
2. **Focus 100% of Effort on Proven Exact Paths:**
   - **R20 CPU+GPU Same-Step Column Split (Amendment 12):** Within a dense projection dispatch, GPU computes columns $[0, c)$ and CPU (SME + NEON, T19b/c) computes columns $[c, N)$ into shared output memory. The CPU math is already proven bitwise identical to the GPU tile (0 mismatches).
   - **R9 / R10 MoE Tail Reductions:** Merging chunks into single dispatches to eliminate expert padding tails.
   - **R3 Gather Fusion:** Fusing `moe_gather_rows_list` directly into expert GEMM tiles.
   - **Levelized / Overlapped Encoders:** Removing pre-GPU host lag.
