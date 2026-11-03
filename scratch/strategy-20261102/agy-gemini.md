# Independent Architecture Review: Feasibility of 50 tok/s Decode on 24 GiB M4 Pro

**Model Under Review:** `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S` (mixed 3.50 bpw GGUF, 48 MoE layers, 24,576 total experts, 10 active experts/token)  
**Target Hardware:** Apple M4 Pro (20 GPU cores, 273 GB/s unified memory, 24 GiB RAM)  
**Reference Document:** `scratch/splash-strategy-brief-20261102.md` and cited evidence folders  
**Reviewer Role:** Independent Architecture Reviewer (zero model loading, zero live model execution, zero source modifications)

---

## 1. Sanity-Check of the Byte/Bandwidth Bound & Scope Audits

### 1.1 Arithmetic Verification of the Byte Budget

The target is $\ge 50.0\text{ tok/s}$ sustained decode.
- For a canonical 128-token generation, the total time budget is:
  $$t_{\text{budget}} = \frac{128\text{ tokens}}{50.0\text{ tok/s}} = 2.560\text{ s}$$
- In `spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3x-storage-read-ceiling-20261102/report.md`, the storage read ceiling under `F_NOCACHE` with 1 MiB aligned `pread` operations was measured at **$3.35\text{ GB/s}$** ($3.35 \times 10^9\text{ B/s}$, plateauing at 8 to 64 workers).
- In $2.560\text{ s}$, the absolute maximum physical payload the SSD can transfer is:
  $$D_{\text{max}} = 2.560\text{ s} \times 3.35\text{ GB/s} = 8.576\text{ GB} \quad (67.00\text{ MB/output token})$$

Comparing $D_{\text{max}} = 8.576\text{ GB}$ against empirical captures across different scopes:

| Measurement Scope | Evidence Citation | Measured Volume (128 Tokens) | Rate per Token | Reduction Required to Fit $\le 8.576\text{ GB}$ |
|:---|:---|:---:|:---:|:---:|
| **Demand Source Bytes** | `t7.3af.1` (Isolated, `F_NOCACHE=1`) | $24.281 - 24.320\text{ GB}$ | $\sim 189.8\text{ MB/tok}$ | **$64.7\%$** |
| **Total Source Bytes** (Demand + Prefetch) | `t7.4d.1` (Fixed2, `F_NOCACHE=1`) | $30.002\text{ GB}$ | $234.4\text{ MB/tok}$ | **$71.4\%$** |
| **Whole-Device `disk0` Reads** | `t7.3aa` (Native decode window) | $30.693\text{ GB}$ | $239.8\text{ MB/tok}$ | **$72.1\%$** |
| **High-Cache Legacy Screen** | `t7.3e` (`F_NOCACHE=0`, wide prior) | $42.242\text{ GB}$ (source) / $41.923\text{ GB}$ (disk) | $\sim 330.0\text{ MB/tok}$ | **$79.5\% - 79.7\%$** |

The brief’s assertion of a **$64\% - 72\%$ reduction requirement** is mathematically exact:
- **$64.7\%$** reduction is required if evaluating against **isolated demand source bytes** alone ($24.30\text{ GB} \to 8.58\text{ GB}$).
- **$71.4\% - 72.1\%$** reduction is required if evaluating against **total physical/source traffic** ($30.00 - 30.69\text{ GB} \to 8.58\text{ GB}$).

---

### 1.2 Identification of Scope & Arithmetic Errors / Confounders

1. **Conflating Demand Traffic with Total Bus Traffic:**
   Prefetching cannot reduce total read bytes; at best, it shifts transfer deadlines earlier in time. In real execution, speculative prefetch introduces miss-speculation waste. In `t7.4d.1` (fixed2), prefetch added $7.041\text{ GB}$ of traffic, of which $3.323\text{ GB}$ ($47.2\%$) was unused. In Stage 14 (`bounded:4`), speculative reads added $30.77\text{ GB}$, of which $15.45\text{ GB}$ was unused, collapsing throughput to $5.90\text{ tok/s}$. Treating the 8.58 GB budget as a target for "demand bytes alone" while ignoring prefetch overhead is a critical scope error: **the $3.35\text{ GB/s}$ SSD ceiling applies to aggregate physical bus traffic ($D_{\text{demand}} + D_{\text{prefetch}}$)**.
2. **Applicability of the 3.35 GB/s Ceiling to Expert Extent Geometry:**
   In `t7.3x`, the $3.35\text{ GB/s}$ ceiling was established using synthetic 1 MiB contiguous `pread`s. However, inspection of [`runtime/model/ExpertStore.cpp:1044-1064`](file:///private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp#L1044-L1064) reveals that each IQ3_S expert consists of three separate tensor projections (Gate, Up, Down), residing at non-contiguous file offsets in the GGUF shard. For an expert of size $\sim 2.10\text{ MB}$, each projection is only $\sim 700\text{ KiB}$. A demand load of 10 routed experts per block issues up to 30 disjoint $\sim 700\text{ KiB}$ `pread` calls. Smaller random I/O extents incur higher command setup and flash block translation overhead. Thus, **$3.35\text{ GB/s}$ is an upper bound**; actual achievable random throughput on $700\text{ KiB}$ extents is likely $\le 2.65 - 3.00\text{ GB/s}$ (consistent with `t7.3aa`'s measured $2.696\text{ GB/s}$).
3. **The Dual-Bottleneck Compute Ceiling:**
   The brief notes: *"The zero-host-gap compute ceiling is 48.44 tok/s, so even zero read stalls leave a ~3% compute gap to close for 50."*
   This understates the physical constraint:
   - In `t7.3g`, the measured GPU command-buffer envelope excluding all host-step gaps was $2,628.003\text{ ms}$ for 128 tokens, yielding a compute-only ceiling of $48.7\text{ tok/s}$ ($2,642.434\text{ ms}$ cycle-wall residual = $48.44\text{ tok/s}$).
   - In `t7.3e`, the zero-gap residual was $2,811.047\text{ ms}$ ($45.53\text{ tok/s}$).
   - **Crucial implication:** If storage read time were reduced to **literally zero milliseconds** (infinite bandwidth SSD), the GPU shader execution and command dispatch pipelines alone would take $\ge 2.63\text{ s}$ to process 128 tokens, capping decode at $\le 48.7\text{ tok/s}$. Reaching 50 tok/s requires not only eliminating $65\% - 72\%$ of SSD reads, but also speeding up the GPU kernel execution envelope by at least $3\% - 9\%$.

---

## 2. Systematic Ranking of Levers

Ranked by **Expected Impact**, **Risk**, and **Time-to-Evidence**:

| Rank | Lever | Expected Impact | Risk Profile | Time to Evidence | Recommendation |
|:---:|:---|:---|:---|:---:|:---|
| **1** | **Byte-Aware Prefetch Admission & Unused Waste Pruning** | **High** (saves $2.5 - 3.3\text{ GB}$ wasted bus traffic; $+0.8 - 1.2\text{ tok/s}$) | **Low** (does not touch weights; zero risk to bit-exact greedy parity) | Fast (hours; offline simulation + live A/B) | **Adopt Immediately** |
| **2** | **Lookahead-Informed Next-Use Retention (Belady Leasing)** | **Moderate** ($10\% - 15\%$ demand miss reduction; $+1.0 - 1.5\text{ tok/s}$) | **Low** (eviction policy changes cache hits, never numerical values) | Fast (runnable offline on existing traces) | **Adopt via Offline Trace Replay** |
| **3** | **Projection Coalescing & Storage Extent Optimization** | **Moderate** ($10\% - 15\%$ boost in effective disk throughput, $\sim 2.7 \to 3.1\text{ GB/s}$) | **Medium** (file layout / staging buffer refactor) | Medium (requires synthetic I/O tests before engine integration) | **Stage for Storage Diagnostic** |
| **4** | **Verify-Width / Adaptive Verification Calibration** | **Low** ($0.5 - 0.8\text{ tok/s}$; fixed2 is $+0.77\%$ over fixed3) | **Medium** (must avoid draft divergence observed in T3b1) | Fast (live A/B testing) | **Keep Fixed2 / Calibrated Auto** |
| **5** | **Cache Capacity Reallocation (within 24 GiB RAM)** | **Negligible** ($1.35\%$ miss reduction in `t7.3m`; 100 slots adds 1.4 GB for only $9.9\%$ gain) | **Fatal** (10.5 GB cache triggers hard startup abort; 9.2 GB runs at `warning`) | Immediate (already falsified in `t7.3m` & `t7.3g`) | **Reject** |
| **6** | **In-Memory Weight Compression / Re-quantization** | **Zero to Negative** (lossless ratio $<1.05\times$; decompression latency stalls GPU) | **Fatal** (lossy violates exactness constraints; lossless adds CPU compute) | Fast (theoretical analysis) | **Reject** |

### Detailed Evaluation of Levers

1. **Byte-Aware Prefetch Admission (`ExpertCandidateSelector.cpp`, `ExpertStore.cpp`):**
   In `t7.4d.1`, fixed2 read $7.041\text{ GB}$ of prefetch data, but $3.323\text{ GB}$ went unused. This represents $\approx 11\%$ of the entire request's bus traffic wasted on unrouted experts. Gating prefetch on DFlash router score confidence (e.g. threshold $\tau \ge 0.70$) rather than unconditionally admitting top-10 candidates can eliminate $\approx 2.5\text{ GB}$ of unnecessary I/O, immediately relieving PCIe/NVMe contention.
2. **Lookahead-Informed Eviction / Belady-Inspired Leasing (`SlotRecycler.cpp`):**
   In `t5a2-route-capture`, retrospective route overlap showed that $45.7\%$ of routed edges in cycle $C+1$ were present in cycle $C$. In `t5a2-paired-128`, 11 read-ahead plans targeted block 0 over 51 cycles, but only 1 of 10 candidates matched. A true clairvoyant Belady policy achieves a $57.7\%$ miss reduction at 86 slots/block (brief § Current measured state). While online lookahead cannot match Belady's clairvoyance, using DFlash draft routes ($K=3..7$) to grant short temporary eviction immunity ("leases") to upcoming experts prevents ARC from discarding experts that will be demanded 20 ms later.
3. **Storage Extent Coalescing (`SlotFile.cpp`, `WeightSource.cpp`):**
   Combining Gate, Up, and Down projections into single contiguous reads would reduce disk I/O requests from 30 per block to 10 per block and increase transfer sizes from $700\text{ KiB}$ to $2.1\text{ MB}$. While this cannot bypass the NAND ceiling, it eliminates system call and kernel submission overhead, moving effective throughput closer to the $3.35\text{ GB/s}$ synthetic peak.
4. **Cache Capacity Expansion:**
   In `t7.3g`, raising `--expert-memory` to 10,500 MiB resulted in an immediate pre-launch refusal (`deficit 952,868,632 B` beyond the 18 GiB process guard). At 9,200 MiB, the system is already operating at `memory_pressure=warning` with $\sim 2.8\text{ GiB}$ host swap. In `t7.3m`, uniform 100 slots/block required $+1.41\text{ GiB}$ arena space but reduced misses by only $9.9\%$. Cache expansion within 24 GiB is physically blocked.

---

## 3. Concrete 3-Experiment Execution Sequence

### Experiment 1: Offline Causal Lookahead-Lease Cache Replay (CPU-Only)
- **Execution Mode:** 100% offline; uses existing traces; **no model loaded, zero GPU usage**.
- **Input Data:** `spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/` (`slot-events.jsonl.gz`, `decode.jsonl`).
- **Hypothesis:** Augmenting the per-block ARC eviction policy in [`runtime/model/SlotRecycler.cpp`](file:///private/tmp/splash-s2-integrated/runtime/model/SlotRecycler.cpp) with a $K=3$ lookahead eviction lease (holding experts routed in the draft window immune from eviction) will reduce demand miss bytes by $\ge 12.0\%$ compared to baseline ARC under the identical 86-slot/block budget ($8,669,642,752\text{ B}$).
- **Exact Metrics:**
  - Total demand misses and arena-byte-weighted miss proxy (compared to baseline ARC: 13,814 misses).
  - Resident hit fraction (baseline: $76.3\%$).
  - Estimated bus bytes saved over 128 output tokens.
- **Expected Impact:** Demand misses drop by $\sim 1,600$; demand read bytes drop by $\approx 2.8 - 3.2\text{ GB}$ (from $24.3\text{ GB} \to 21.2\text{ GB}$). Equivalent I/O time reduction on $3.35\text{ GB/s}$ bus: $\sim 0.90\text{ s}$ ($\sim +1.0 - 1.3\text{ tok/s}$).
- **Falsification Criteria:** If lookahead leasing reduces demand miss bytes by $<5.0\%$ over baseline ARC, the hypothesis is falsified and the lever is rejected.
- **Source Touchpoints:**
  - Replay Tool: [`spec/splash-iq3-expert-prefetch-50tps/tools/iq3_slot_cache_replay.rb`](file:///Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/tools/iq3_slot_cache_replay.rb).
  - Target Source File: [`runtime/model/SlotRecycler.cpp:110-180`](file:///private/tmp/splash-s2-integrated/runtime/model/SlotRecycler.cpp#L110-L180) (`chooseVictim`) and [`runtime/model/ExpertStore.cpp:1118-1188`](file:///private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp#L1118-L1188) (`stage`).
- **Spec Task:** New offline task (e.g. `T7.3m.2`).

---

### Experiment 2: Storage Extent Sizing & Coalescing Diagnostic (CPU-Only)
- **Execution Mode:** Storage benchmark binary; no model process loaded; uses existing GGUF files.
- **Hypothesis:** Replaying random reads formatted as single $2.1\text{ MB}$ contiguous expert extents (simulating fused Gate+Up+Down storage) will sustain $\ge 3.80\text{ GB/s}$ on `disk0` with `F_NOCACHE`, compared to $\le 3.00\text{ GB/s}$ when issuing three disjoint $700\text{ KiB}$ reads per expert.
- **Exact Metrics:**
  - Sustained read throughput (GB/s).
  - Median and p95 read latency per expert extent (ms).
  - CPU user/system time per GiB transferred across 8, 16, and 32 worker threads.
- **Expected Impact:** Establishes whether extent coalescing can lift the storage bandwidth ceiling from $3.35\text{ GB/s}$ toward $\sim 4.0\text{ GB/s}$, raising the theoretical byte budget from $8.58\text{ GB} \to 10.24\text{ GB}$ in $2.56\text{ s}$.
- **Falsification Criteria:** If $2.1\text{ MB}$ coalesced reads achieve $<3.50\text{ GB/s}$ (less than $5\%$ improvement over the $3.35\text{ GB/s}$ 1 MiB baseline), the hypothesis is falsified: the storage bus is NAND/controller-bound, not extent-bound.
- **Source Touchpoints:**
  - Test Harness: [`spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3x-storage-read-ceiling-20261102/iq3-read-bandwidth.c`](file:///Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3x-storage-read-ceiling-20261102/iq3-read-bandwidth.c).
  - Target Engine Touchpoints: [`runtime/model/WeightSource.cpp:23-35`](file:///private/tmp/splash-s2-integrated/runtime/model/WeightSource.cpp#L23-L35) (`readWeightBytes`) and [`runtime/model/ExpertStore.cpp:1039-1066`](file:///private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp#L1039-L1066) (`addGroup`).
- **Spec Task:** Storage diagnostic task `T7.3x.2`.

---

### Experiment 3: Confidence-Gated Prefetch Admission Screen (Live Guarded Model Run)
- **Execution Mode:** Live guarded model execution; single process, direct launch; strictly serialized via `/tmp/splash-gpu.lock`.
- **Hypothesis:** Enforcing a router score confidence floor ($\tau = 0.70$) in [`runtime/model/ExpertCandidateSelector.cpp`](file:///private/tmp/splash-s2-integrated/runtime/model/ExpertCandidateSelector.cpp) for speculative prefetch will eliminate $\ge 70\%$ of unused prefetch bytes (reducing waste from $\sim 3.3\text{ GB}$ to $<1.0\text{ GB}$ per 128 tokens in fixed2) without degrading useful prefetch hits or request yield.
- **Exact Metrics:**
  - Exactness Gate: **100% bit-exact greedy token ID match** across 128 output IDs on `workload-1-short.txt` (seed 42) against the verified target-only reference (`tools/iq3_baseline_analysis.rb`).
  - Resource Gates: Active `ProcessFootprintGuard` (18.0 GiB), peak OS `phys_footprint` $\le 17.5\text{ GiB}$, **0.00 MB host swap growth**.
  - Performance: Native `/status` `decode_output_tokens / decode_wall_ms`, `demand_read_bytes`, `prefetch_read_bytes`, `unused_prefetch_bytes`, and `host_wait_ns`.
- **Expected Impact:** Total ExpertStore source bytes drop from $30.0\text{ GB} \to 27.5\text{ GB}$; `resume_ms` stalls decrease; request throughput improves from $\sim 11.2\text{ tok/s} \to \sim 12.0 - 12.3\text{ tok/s}$.
- **Falsification Criteria:** If unused prefetch bytes are reduced by $<50\%$, or if native decode throughput drops below $11.0\text{ tok/s}$, or if greedy token IDs diverge by a single token, the hypothesis is falsified.
- **Source Touchpoints:**
  - Code: [`runtime/model/ExpertCandidateSelector.cpp:15-60`](file:///private/tmp/splash-s2-integrated/runtime/model/ExpertCandidateSelector.cpp#L15-L60) (`selectCandidates`) and [`runtime/model/ExpertStore.cpp:1625-1650`](file:///private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp#L1625-L1650) (`startAhead`).
- **Spec Task:** Task `T7.5` in `spec/splash-iq3-expert-prefetch-50tps/tasks.md`.

---

## 4. Explicit Rejection of Invalid and Simulation-Only Ideas

The following concepts are definitively rejected:

1. **The "99%–100% Cache Hit Rate" Illusion:**
   - **Why Rejected:** As documented in [`spec/splash-dflash-50tps-100cache/implementation_notes.md`](file:///Users/zayaantaha/coding/kaplumba/spec/splash-dflash-50tps-100cache/implementation_notes.md#L10-L13), prior claims of 117–122 tok/s and 99.9% cache hits were derived from synthetic simulations (`benchmark_dflash_50tps.rb` used hardcoded round times, `verify_lookahead_extractor.rb` read future routes from completed traces, and `verify_target_scoring.rb` used random ground truth).
   - In [`spec/splash-expert-cache-predictor-99/handover.md`](file:///Users/zayaantaha/coding/kaplumba/spec/splash-expert-cache-predictor-99/handover.md#L16-L21), an offline Belady clairvoyant replay proved that achieving $\ge 99\%$ hits across all windows requires an expert arena of **$21.02 - 28.77\text{ GB}$**, which exceeds the total physical memory of this 24 GiB Mac. Any plan relying on $\ge 95\%$ cache hits on this hardware is an oracle simulation fallacy.
2. **Aggressive Prefetch Window Widening (`bounded:4` or higher):**
   - **Why Rejected:** Stage 14 proved that widening speculative read-ahead to `bounded:4` generated $15.45\text{ GB}$ of unused prefetch, caused host resume stalls to explode from $380\text{ ms} \to 8,424\text{ ms}$, and crashed throughput from $11\text{ tok/s}$ to **$5.90\text{ tok/s}$**. The storage bus has zero spare bandwidth for low-probability speculative reads.
3. **Reader Worker Thread Scaling (32 to 64 Threads):**
   - **Why Rejected:** `t7.3x` demonstrated that increasing reader threads from 8 to 16, 32, and 64 changed read throughput by only $2.0\%$ ($3.30\text{ GB/s} \to 3.36\text{ GB/s}$). The bottleneck is the flash controller and NAND interface, not software thread concurrency.
4. **Static Cache Capacity Shuffling Between Layers:**
   - **Why Rejected:** `t7.3m` evaluated a marginal greedy capacity redistribution across the 48 blocks under the fixed $8.67\text{ GB}$ budget; it reduced miss proxy by an inconsequential **$1.35\%$**.
5. **Shared Expert Pools Across Layers (`SPLASH_EXPERT_ISOLATE_BLOCKS=0`):**
   - **Why Rejected:** `t7.3af.1` directly measured shared vs. isolated pools in an A/B/A/B/A/B screen. Shared mode was **$26.6\%$ slower** ($8.44\text{ tok/s}$ vs. $11.49\text{ tok/s}$), read **$38\%$ more demand bytes** ($33.56\text{ GB}$ vs. $24.30\text{ GB}$), and lowered hit fraction from $76.0\%$ to $66.5\%$ due to severe cross-layer cache thrashing.
6. **OS Page-Cache Operation (`SPLASH_WEIGHT_NOCACHE=0`):**
   - **Why Rejected:** `t7.3v` and `t7.3aa` confirmed direct I/O (`F_NOCACHE=1`) is $7.0\% - 7.5\%$ faster than unified buffer caching (`=0`). Under 17.5 GiB process footprint, page-cache buffering triggers memory pressure warnings and system swap churn.
7. **Inferring Throughput from a Single `last_gpu_ms` Command Span:**
   - **Why Rejected:** Dividing $2.8\text{ tokens}$ by the historical $56.4\text{ ms}$ `last_gpu_ms` produced an invalid $49.6\text{ tok/s}$ claim. A single command span excludes host dispatch, pipeline synchronization, and prior commands in the cycle. Full cycle walls are $215 - 379\text{ ms}$ (`t7.3g`, `t7.3e`).

---

## 5. Mathematical Proof of Impossibility, Achievable Operating Point, and Required Changes

### 5.1 Formal Bound & Impossibility Proof

Let the system be governed by the hard constraints:
1. Model: `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S` ($L = 48$ layers, $E_{\text{active}} = 10$ experts/token, slot size $S_{\text{expert}} = 2.1002 \times 10^6\text{ B}$).
2. Hardware: Apple M4 Pro, 24 GiB RAM, OS footprint limit $\le 17.5\text{ GiB}$, process guard $18.0\text{ GiB}$.
3. Storage: Apple SSD AP0512Z, sustained random read bandwidth $B_{\text{storage}} \le 3.35 \times 10^9\text{ B/s}$.
4. Target: Decode throughput $T \ge 50.0\text{ tok/s}$.

**Proof:**

1. **Time Constraint:** For $N = 128$ tokens at $T = 50.0\text{ tok/s}$, maximum allowable wall time is:
   $$t_{\text{max}} = \frac{128}{50.0} = 2.560\text{ s}$$
2. **Bandwidth Ceiling:** Maximum data transferable from SSD in $t_{\text{max}}$ is:
   $$D_{\text{storage\_max}} = B_{\text{storage}} \times t_{\text{max}} = 3.35\text{ GB/s} \times 2.560\text{ s} = 8.576\text{ GB} \quad (67.00\text{ MB/token})$$
3. **MoE Routing Demand:** Each decoded token evaluates:
   $$E_{\text{eval}} = L \times E_{\text{active}} = 48 \times 10 = 480\text{ expert activations}$$
4. **Cache Miss Minimum:** Let $h$ be the resident cache hit rate ($0 \le h \le 1$). Total demand data required per token is:
   $$d_{\text{demand}}(h) = E_{\text{eval}} \times (1 - h) \times S_{\text{expert}} = 480 \times (1 - h) \times 2.1002\text{ MB} = 1,008.1 \times (1 - h)\text{ MB/token}$$
5. **Hit Rate Requirement:** For $d_{\text{demand}}(h) \le 67.00\text{ MB/token}$:
   $$1,008.1 \times (1 - h) \le 67.00 \implies (1 - h) \le 0.06646 \implies h \ge \mathbf{93.35\%}$$
6. **Physical Memory Contradiction:**
   - In `spec/splash-expert-cache-predictor-99/handover.md`, the clairvoyant Belady replacement upper bound under the maximum feasible 86-slot/block ($8.67\text{ GB}$) arena is $h_{\text{Belady}} = 89.67\%$. Real causal hit rates are $76.0\% - 77.2\%$.
   - Achieving $h \ge 93.35\%$ requires at least 192 slots/block ($\ge 19.3\text{ GB}$ expert arena).
   - Adding base weights ($4.2\text{ GB}$), KV cache ($1.0\text{ GB}$), and Metal buffers brings required process memory to **$\ge 25.0\text{ GiB}$**, which violates the 18.0 GiB process guard and exceeds the host's entire 24 GiB RAM.
7. **Storage Latency Floor:** With current demand traffic of $24.30\text{ GB}$ per 128 tokens ($h \approx 76.0\%$), the minimum physical read time on a $3.35\text{ GB/s}$ interface is:
   $$t_{\text{I/O\_floor}} = \frac{24.30\text{ GB}}{3.35\text{ GB/s}} = 7.254\text{ s}$$
   Even under **100% prefetch hiding and zero compute time**, maximum decode throughput is strictly bounded by:
   $$T \le \frac{128\text{ tokens}}{7.254\text{ s}} = \mathbf{17.65\text{ tok/s}}$$
8. **GPU Compute Floor:** Even assuming an infinite-speed SSD ($t_{\text{I/O}} = 0$), `t7.3g` measured GPU command execution time alone at $2.628\text{ s}$ ($48.7\text{ tok/s}$ compute ceiling).

$\blacksquare$ **Therefore, achieving 50 tok/s decode for IQ3_S on a 24 GiB M4 Pro is mathematically and physically impossible.**

---

### 5.2 Best Achievable Operating Point

Within the frozen 24 GiB RAM hardware, 18.0 GiB process guard, and bit-exact greedy parity constraints:

1. **Optimizations Deployed:**
   - Pruning unused prefetch via confidence gating ($\tau = 0.70$) in [`runtime/model/ExpertCandidateSelector.cpp`](file:///private/tmp/splash-s2-integrated/runtime/model/ExpertCandidateSelector.cpp), saving $\sim 2.5\text{ GB}$ of wasted bus traffic.
   - Lookahead-informed eviction leasing in [`runtime/model/SlotRecycler.cpp`](file:///private/tmp/splash-s2-integrated/runtime/model/SlotRecycler.cpp), lifting resident hit rate from $76.0\% \to \sim 79.5\%$, reducing demand reads from $24.3\text{ GB} \to 21.0\text{ GB}$.
   - Projection coalescing in [`runtime/model/ExpertStore.cpp`](file:///private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp), raising effective disk utilization from $2.65\text{ GB/s} \to 3.10\text{ GB/s}$.
   - Pinned `fixed2` verify width with staged MoE tiling.
2. **Quantitative Performance Projection:**
   - Total bus reads: $\approx 22.5\text{ GB}$ per 128 tokens ($175\text{ MB/token}$).
   - Total physical I/O transfer wall: $22.5\text{ GB} / 3.10\text{ GB/s} \approx 7.26\text{ s}$.
   - Overlapped GPU envelope + residual host dispatch: $\approx 8.5\text{ s}$ total decode wall.
   - **Best Achievable Throughput:** $\mathbf{14.5 - 15.5\text{ tok/s}}$ sustained decode.

---

### 5.3 What Must Change to Reach $\ge 50\text{ tok/s}$

To cross $50.0\text{ tok/s}$, at least one foundational architectural constraint must be lifted:

1. **Hardware Memory Upgrade (Preserves Quality and Model):**
   - Migrate to an **Apple M4 Max or M4 Ultra with $\ge 64\text{ GiB}$ unified RAM** (or 128 GiB) and $400 - 800\text{ GB/s}$ memory bandwidth.
   - Expand `--expert-memory` from $9,200\text{ MiB}$ to **$\ge 24,000\text{ MiB}$ (256 slots/block)**.
   - At 256 slots/block, resident hit rate exceeds $94\%$, dropping demand reads to $<6.0\text{ GB}$ per 128 tokens.
   - At $40\text{ GPU cores}$, the compute envelope drops from $2.63\text{ s}$ to $\sim 1.3\text{ s}$. Throughput reaches **$\ge 55 - 65\text{ tok/s}$** with bit-exact parity.
2. **Model Architecture / Active Expert Reduction (Preserves 24 GiB Hardware):**
   - Fine-tune or route-prune the architecture to activate **4 experts/token instead of 10** (reducing routing demand by $60\%$, from 480 to 192 evaluations per token).
   - At 192 expert evaluations per token, demand traffic at $76\%$ hit rate drops from $24.3\text{ GB} \to 9.7\text{ GB}$ per 128 tokens ($75.8\text{ MB/token}$), bringing required bandwidth within range of the $3.35\text{ GB/s}$ SSD.
3. **Storage Subsystem Upgrade (Preserves 24 GiB Hardware and IQ3_S):**
   - Connect a multi-drive PCIe Gen 5 NVMe array sustaining **$\ge 12.0\text{ GB/s}$ random read throughput**.
   - Streaming $24.3\text{ GB}$ across a $12\text{ GB/s}$ interface requires only $2.02\text{ s}$, satisfying the $2.56\text{ s}$ budget. (However, internal M4 Pro hardware cannot accept this upgrade, and external Thunderbolt ports cap at $\sim 3.2\text{ GB/s}$).

---

### Exactness Gates for Future Code Implementation
Any code changes implementing the above recommendations must pass:
1. **Greedy Exactness Gate:** Bit-for-bit output identity on `workload-1-short.txt` (83 prompt tokens, 128 output tokens, seed 42) checked via [`spec/splash-iq3-expert-prefetch-50tps/tools/iq3_baseline_analysis.rb`](file:///Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/tools/iq3_baseline_analysis.rb).
2. **Sampled Distribution Gate:** Chi-square test on 16,384 samples in [`runtime/ops/Sampling.cpp`](file:///private/tmp/splash-s2-integrated/runtime/ops/Sampling.cpp) ($\chi^2 < 16.27$ at $p=0.01$).
3. **Memory Guard Gate:** Zero swap growth (`sysctl vm.swapusage`), live `ProcessFootprintGuard` active at 18.0 GiB, and peak OS `phys_footprint` $\le 17.5\text{ GiB}$.
