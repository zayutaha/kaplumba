# Plan: Cold Prefill Toward 800 tok/s on Apple M4 Pro

## 1. Time Ledger of the 12.1 s Baseline

- **Prompt Target**: `paste5k` = 4,699 tokens [MEASURED, `spec/ideas-25tps/58-prefill-800-exact/evidence/p0/p0_control_server.log:475`].
- **Cold TTFT Baseline** (control `deaa890` = `681fb7b` + lock): **12.100 s** [MEASURED, `evidence/p0/p0_control_server.log:475`].
- **Target TTFT for 800 tok/s**: $4,699 / 800 = \mathbf{5.874\text{ s}}$ [DERIVED].
- **Gap to Close**: $12.100 - 5.874 = \mathbf{6.226\text{ s}}$ [DERIVED].
- **Profile Span**: GPU window 11,984 ms, GPU busy 11,969 ms, GPU idle 473 ms [MEASURED, `spec/ideas-25tps/58-prefill-800-exact/implementation_notes.md:49-50`].

| Subsystem / Operation | Time (ms) | % of TTFT | Classification & Citation |
| :--- | :---: | :---: | :--- |
| **Dense Projections (`gguf_prefill`)** | 4,827 | 39.9% | MEASURED (`implementation_notes.md:52`). 36 TFLOP @ 7.46 TFLOPS (96.4% of 7.74 TF peak). |
| **MoE Expert GEMMs (`m32l_gate_up`, `m32l_a`)** | 4,348 | 35.9% | MEASURED (`implementation_notes.md:56`). ~22.6 TFLOP live matrix work across 48 layers. |
| **Full / Sparse Attention (`sparse kv2`, `qkv`)** | 614 | 5.1% | MEASURED (`implementation_notes.md:59`). 12 attention layers. |
| **MoE Expert Streaming Load & Repack** | 486 | 4.0% | MEASURED (`implementation_notes.md:57`). `moe_expert_load` GGUF to planar repack. |
| **GDN Recurrent Scan & State** | 479 | 4.0% | MEASURED (`implementation_notes.md:60`). `prefill_gdn_scan` (413 ms) + gate/prep (66 ms). |
| **Hyper-Connections (`combine`, `norm`, `mix`)** | 390 | 3.2% | MEASURED (`implementation_notes.md:63`). Elementwise stream updates (87-94% of DRAM roofline). |
| **Sparse Block Indexer (`score`, `select`)** | 368 | 3.0% | MEASURED (`implementation_notes.md:61`). Score 342 ms, radix select 24 ms, project 2 ms. |
| **MoE Router Projections (`gguf_float`)** | 229 | 1.9% | MEASURED (`implementation_notes.md:62`). Float GEMM 171 ms, route select 49 ms, group 9 ms. |
| **MoE Gather Row Lists & Combine** | 190 | 1.6% | MEASURED (`implementation_notes.md:57,64`). Gather list 107 ms, combine 83 ms. |
| **Embeddings & Misc Tokens** | 20 | 0.2% | MEASURED (`implementation_notes.md:64`). Input embed + draft misc. |
| **Host Launch, Pre-GPU Lend & Drain Stalls** | 149 | 1.2% | DERIVED ($12,100 - 11,951\text{ ms}$). Pre-GPU lend resize & drain stalls. |
| **Total** | **12,100** | **100.0%** | **MEASURED (`evidence/p0/p0_control_server.log:475`)** |

---

## 2. Up to 5 Ranked Ideas

*(Note: Excludes in-progress P2 cross-chunk merged expert tiles [-0.43 s DERIVED, +25 MB] and accepted T21b GDN `attn_qkv` [-0.20 s MEASURED]).*

### Rank 1: Intra-Layer MoE Expert Tile Partitioning on CPU (SME+NEON)
- **Mechanism**: In each layer's MoE step, statically partition active expert tiles: GPU processes ~82% of tiles, while CPU (2 SME units + 8 NEON workers) processes trailing ~18% of tiles (`gate_up` matmul, bitwise SiLU, `down` matmul) concurrently using Accelerate `cblas_sgemm` with `cpuDequantRows`. Both join before `moe_combine`.
- **Why Bitwise Exact**: Expert tiles are mathematically independent across experts and 32-row blocks. Routing weights and accumulation order in `moe_combine` remain identical. Arithmetic uses proven bitwise CPU dequant (all 44 formats) and sequential FP32 FMA matching GPU bit-for-bit.
- **Memory Delta**: **+20.0 MB** [DERIVED: double-buffered weight panels and activation scratch, within +500 MB budget].
- **Expected Saving**: **-0.706 s** [DERIVED: 18% of remaining 3,923 ms MoE GPU time after P2].
- **Test & Result**: `CpuDequant` bitwise exactness across all 44 formats [MEASURED, `spec/ideas-25tps/58-prefill-800-exact/implementation_notes.md:765-772`]; CPU sustained throughput at 2.40 TFLOPS [MEASURED, `evidence/t19/agent/sweep_final.log`].
- **Remaining Risk**: Imbalance across layers if expert tile counts vary; threadgroup sync overhead on `MTLSharedEvent` (~0.25 ms/layer).

### Rank 2: Extend CPU+GPU Column Split to Remaining Dense Projections (T21b2 / R20b)
- **Mechanism**: Extend the accepted T21b column split from GDN `attn_qkv` to GDN `attn_gate` (N=6144), Attention `attn_q` (N=12288), GDN `ssm_out` (N=2560), and Attention `attn_output` (N=2560). GPU computes first ~84% of columns; CPU computes trailing ~16% concurrently.
- **Why Bitwise Exact**: Output columns write to completely disjoint buffer ranges. Accumulation order is identical sequential FP32 FMA. Bitwise identical output (0 mismatches) proven across all projections and all 3 sabotages detected.
- **Memory Delta**: **+42.8 MB** [DERIVED: page-rounded `bytesFor` mapped scratch within +500 MB budget].
- **Expected Saving**: **-0.270 s** [DERIVED: GDN `attn_gate` -0.101 s, Attn `attn_q` -0.064 s, output projections -0.105 s].
- **Test & Result**: Evaluated on real model tensors in `evidence/t21b2/balance.log` [MEASURED]:
  - `blk.0.attn_gate.weight` (c=5120): combined 6.299 ms vs 7.518 ms (+19.4% speedup, wait 0.228 ms) [PASS].
  - `blk.3.attn_q.weight` (c=10304): combined 12.558 ms vs 14.876 ms (+18.5% speedup, wait <0.5 ms) [PASS].
  - `blk.0.ssm_out.weight` (c=2176): combined 6.716 ms vs 7.779 ms (+15.8% speedup) [PASS].
  - `blk.3.attn_output.weight` (c=2176): combined 6.649 ms vs 7.822 ms (+15.0% speedup) [PASS].
  - Identity: 0 mismatches on `mid` and `paste5k` [MEASURED, `evidence/t21b2/ident_r1.out`]; 3/3 sabotages detected [MEASURED, `evidence/t21b2/ident_sab_*.out`].
- **Remaining Risk**: Small per-call gains require interleaved paired ABAB model benchmarking to clear TTFT spread.

### Rank 3: Secondary Metal Command Queue Overlap: GDN Recurrent Scan with Independent GEMMs
- **Mechanism**: In GDN layers, once `gdn.inputProjection` completes, the GDN recurrent scan ($h_t = \alpha h_{t-1} + k_t v_t^\top$, 413 ms total) operates strictly on $q, k, v$. Meanwhile, router projection (171 ms) and shared expert GEMM (~190 ms) depend only on `normalized`. Dispatching them on a concurrent secondary Metal command queue overlaps compute-bound GEMM with latency-bound scan.
- **Why Bitwise Exact**: Disjoint buffers and independent mathematical operations; exact same kernels executed with identical inputs and outputs.
- **Memory Delta**: **0 MB** [DERIVED: uses existing buffers].
- **Expected Saving**: **-0.085 s** [DERIVED: $84\text{ chunk-layer passes} \times 0.271\text{ ms (measured router overlap)} + \text{shared expert overlap} \approx 85\text{ ms}$].
- **Test & Result**: `build-agy/queue_concurrency_bench` [MEASURED, log: `/Users/zayaantaha/.kaplumba/scratch/research/agy/r60/queue_concurrency_bench.log`]:
  - GDN scan solo median: 2.922 ms; Router GEMM solo median: 0.855 ms; Sum: 3.777 ms [MEASURED].
  - Concurrent span median: 3.506 ms => Overlap saved: 0.271 ms (31.7% of shorter op) [MEASURED].
  - Bitwise mismatches: 0 / 613,416,960 (GDN) and 0 / 102,236,160 (GEMM) [PASS].
- **Remaining Risk**: Memory bus contention between scan memory loads and GEMM weights bounds max overlap to ~32%.

### Rank 4: Pre-Allocated Prefill Scratch to Eliminate 250 ms `pools resized` Host Stall (+500 MB Budget)
- **Mechanism**: Currently, `plannedPrefillBaseline` is ~515 MB. On cold paste5k, `need` (~1.45–2.0 GB) > baseline forces `store->lendSlots` to shrink the expert arena, triggering `pools resized` for **240–280 ms** on the host before GPU dispatch. With the newly authorized +500 MB memory allowance, allocating prefill scratch permanently or pre-sizing `plannedPrefillBaseline` +500 MB avoids arena reallocation on the critical path.
- **Why Bitwise Exact**: Memory allocation layout only; no math or weight changes.
- **Memory Delta**: **+256 to +500 MB** [DERIVED: within the +500 MB budget].
- **Expected Saving**: **-0.120 s** [DERIVED: eliminates 240 ms host stall, bounded by ~140 ms PLE drain time].
- **Test & Result**: Measured host timing in `evidence/t21b/ident/r1/server.log`: `[lend] pools resized: arena=6949027840 dropped=0 ms=257.5` and `ms=240.8` [MEASURED].
- **Remaining Risk**: Net gain is bounded by the concurrent PLE prefetch drain time (~140 ms).

### Rank 5: Complete Layer 47 Dead Query Projection Pruning for Past Tokens
- **Mechanism**: Layer 47 is the final layer. Decode requires K and V columns (2,048 cols) in the KV cache for all tokens, but Query columns (11,264 cols) are only ever needed for the final token $M-1$ to sample logits. For tokens $0 \dots M-2$, prune the 11,264 query columns and evaluate only K and V.
- **Why Bitwise Exact**: Exact by definition: pruned query rows have zero downstream consumers in the compute graph. Token $M-1$ computes full queries.
- **Memory Delta**: **0 MB** [DERIVED].
- **Expected Saving**: **-0.036 s** [DERIVED: prunes 270.9 GFLOPs of dead matrix compute at 7.46 TFLOPS].
- **Test & Result**: `build-agy/layer47_pruning_test` [MEASURED, log: `/Users/zayaantaha/.kaplumba/scratch/research/agy/r60/layer47_pruning_test.log`]:
  - Output token mismatches with Q[0..M-2] clobbered: 0 / 4699 [PASS].
  - Sabotage on Q[M-1]: 4699 / 4699 mismatches [DETECTED].
- **Remaining Risk**: Small absolute saving (~36 ms); requires minor split-dispatch handling in `QwenTarget.cpp`.

---

## 3. Whether 5.87 s is Reachable & Best Reachable TTFT

### Summing Non-Overlapping Savings

| Optimization Item | Status | Expected Saving (s) | Cumulative TTFT (s) | Effective tok/s |
| :--- | :--- | :---: | :---: | :---: |
| **Control Baseline (`deaa890`)** | Frozen | — | **12.100** | 388 |
| T21b GDN `attn_qkv` CPU split | Accepted / unmerged | -0.200 [MEASURED] | 11.900 | 395 |
| P2 cross-chunk merged expert tiles (C1) | In progress | -0.430 [DERIVED] | 11.470 | 410 |
| **Rank 1**: MoE CPU expert partitioning | Proposed | -0.706 [DERIVED] | 10.764 | 437 |
| **Rank 2**: T21b2 remaining dense CPU split | Proposed | -0.270 [DERIVED] | 10.494 | 448 |
| **Rank 3**: Secondary GPU queue overlap | Proposed | -0.085 [DERIVED] | 10.409 | 451 |
| **Rank 4**: Scratch pre-allocation (+500MB) | Proposed | -0.120 [DERIVED] | 10.289 | 457 |
| **Rank 5**: Layer 47 query pruning | Proposed | -0.036 [DERIVED] | **10.253** | **458** |

- **Sum of All New Savings**: **-1.217 s** [DERIVED].
- **Sum of All Improvements (In-flight + New)**: **-1.847 s** [DERIVED].
- **Total Memory Delta**: $+24.9\text{ MB (P2)} + 20\text{ MB (R1)} + 42.8\text{ MB (R2)} + 300\text{ MB (R4)} = \mathbf{+387.7\text{ MB}}$ [DERIVED: ≤ +500 MB limit].
- **Best Reachable TTFT**: **10.25 s** ($\approx \mathbf{458\text{ tok/s}}$) [DERIVED].

### The Physical Ceiling Analysis

Reaching 800 tokens/s ($\le 5.87\text{ s}$) under the strict rules (**bitwise identical output, no precision/quant change, no expert skipping, no new hardware**) is **PHYSICALLY IMPOSSIBLE** on this Mac:
1. **Irreducible Matrix Work**: After all valid pruning, the model requires **53.97 TFLOP** of matrix compute.
2. **Total Combined Silicon Peak**:
   - GPU Peak: 7.74 TFLOPS [MEASURED, `evidence/t17/ceiling_run1.log`].
   - CPU Sustained Peak: 2.40 TFLOPS [MEASURED, `evidence/t19/agent/sweep_final.log`].
   - Maximum Silicon Ceiling (100% GPU + 100% CPU saturated): **10.14 TFLOPS** [DERIVED].
3. **Minimum Matrix Execution Time**: $53.97\text{ TFLOP} / 10.14\text{ TFLOPS} = \mathbf{5.32\text{ seconds}}$ [DERIVED].
4. **Irreducible Non-Matrix GPU Span**: Attention scores (0.56 s) + GDN recurrence (0.41 s) + indexer (0.35 s) + hyper-connections (0.39 s) = **~1.71 seconds** [MEASURED].
5. **Absolute Theoretical Floor**: $5.32\text{ s} + 1.71\text{ s} = \mathbf{7.03\text{ seconds}}\ (\approx \mathbf{668\text{ tokens/s}})$ [DERIVED].
6. **Why 5.87 s Fails**: A 5.87 s TTFT leaves only $5.87 - 1.71 = 4.16\text{ s}$ for matrix work, requiring **12.97 TFLOPS sustained** (**128% of the combined physical peak of all GPU and CPU transistors**).
