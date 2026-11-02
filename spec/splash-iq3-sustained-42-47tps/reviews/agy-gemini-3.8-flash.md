# Independent Hardware/Performance Review: `spec/splash-iq3-sustained-42-47tps`

**Verdict on Feasibility:**
- **42.0 tok/s Floor: CONDITIONAL & HIGH RISK.** At 5.0 GB/s with 60/3,400 slots, theoretical demand wall is 2.946 s (leaving only 102 ms / 3.3% wall-time margin for host gaps, scheduling, and compute). At the spec's [G0 device pass gate of 4.85 GB/s](file:///Users/zayaantaha/coding/kaplumba/spec/splash-iq3-sustained-42-47tps/spec.md#L104), read time balloons to 3.037 s, leaving an unviable **0.35% margin (10.6 ms)**. It is completely unachievable on the internal SSD (~4.1 GB/s at 2.1 MB $\to$ max 35.6 tok/s).
- **47.0 tok/s Target: UNREALISTIC / UNPROVEN.** Even at 5.0 GB/s, 60/3,584 requires $\le 2.0\%$ unhidden overhead; at 4.85 GB/s, read wall alone is 2.747 s (**46.59 tok/s** before compute/overhead). Furthermore, the claimed 3,500-slot + "80/70 predictor" path to 47 tok/s is based on a **factual data misattribution** in the spec.

---

## P0 Blockers

### 1. Factual Data Misattribution & Invalid 47 tok/s Path
- **File Reference:** [`spec.md#L52`](file:///Users/zayaantaha/coding/kaplumba/spec/splash-iq3-sustained-42-47tps/spec.md#L52), [`plan.md#L22`](file:///Users/zayaantaha/coding/kaplumba/spec/splash-iq3-sustained-42-47tps/plan.md#L22), [`implementation_notes.md#L26`](file:///Users/zayaantaha/coding/kaplumba/spec/splash-iq3-sustained-42-47tps/implementation_notes.md#L26) vs [`scratch/lookahead-47-results.jsonl#L4`](file:///Users/zayaantaha/coding/kaplumba/scratch/lookahead-47-results.jsonl#L4).
- **Finding:** The spec claims that 60/3,584 achieves **12.82 GB demand** with an *"80/70 predictor"*. In the source data, `12.8205 GB` (6,105 misses) was produced with **90% coverage and 80% precision** (`coverage: 0.9, precision: 0.8`), not 80/70.
- **Impact:** Running an actual 80/70 predictor at 3,584 slots yields **12.944 GB** (6,164 misses; [`scratch/lookahead-3584-predictor.jsonl#L1`](file:///Users/zayaantaha/coding/kaplumba/scratch/lookahead-3584-predictor.jsonl#L1)). At 3,500 slots, 80/70 yields **13.862 GB** (6,601 misses; [`scratch/lookahead-l2-results.jsonl#L6`](file:///Users/zayaantaha/coding/kaplumba/scratch/lookahead-l2-results.jsonl#L6)), which corresponds to **46.17 tok/s at 5.0 GB/s** before any overhead. The claim that an 80/70 predictor enables the 3,500-slot profile to reach 47 tok/s is mathematically false.

### 2. The G0 Extent Gate (4.85 GB/s) Fails Both Targets
- **File Reference:** [`spec.md#L39-L43`](file:///Users/zayaantaha/coding/kaplumba/spec/splash-iq3-sustained-42-47tps/spec.md#L39-L43), [`spec.md#L104`](file:///Users/zayaantaha/coding/kaplumba/spec/splash-iq3-sustained-42-47tps/spec.md#L104).
- **Finding:** At 4.85 GB/s (the pass threshold for G0):
  - **42.0 tok/s (128 outputs budget = 3.0476 s):** Demand at 60/3,400 is 14.7294 GB. Read time $= 14.7294 / 4.85 = \mathbf{3.0370\text{ s}}$. This leaves only **10.6 ms (0.35%)** of total allowable overhead and compute-exposure across 128 outputs.
  - **47.0 tok/s (128 outputs budget = 2.7234 s):** Demand at 60/3,584 is 13.3245 GB. Read time $= 13.3245 / 4.85 = \mathbf{2.7473\text{ s}} \implies \mathbf{46.59\text{ tok/s}}$ before accounting for compute, latency, or host gaps.
- **Verdict:** Passing G0 at 4.85 GB/s guarantees that 47.0 tok/s is physically unreachable. G0 must require $\ge 5.05\text{ GB/s}$ sustained at 2.1 MB.

### 3. Engine Hard Budget Refusal at Startup
- **File Reference:** [`t7.3g-cache-headroom/report.md#L42`](file:///Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3g-cache-headroom/report.md#L42), [`MemoryPlan.cpp#L720-L730`](file:///private/tmp/splash-s2-integrated/runtime/engine/MemoryPlan.cpp#L720-L730).
- **Finding:** The engine's internal `MemoryGovernor` derives `hard_budget_bytes` as `recommended_working_set_bytes - 1 GiB = 17,995,923,456` bytes (**16.76 GiB / 17.996 GB**), not 18.0 GiB (19.327 GB). In `t7.3g`, configuring 10,500 MiB cache caused startup failure with a 952.8 MB deficit before prefill.
- **Impact:** Setting an expert arena of 13.188–13.574 GB at startup with `shared_prefill_bytes = 1,988,165,632` yields `fixed_runtime_bytes > 21.0\text{ GB}`, exceeding the engine's hard budget by $>3.0\text{ GB}$. The process will immediately abort on launch. Post-prefill dynamic expansion cannot work unless `MemoryPlan` and `MemoryGovernor` are refactored to validate prefill and decode phases separately.

### 4. Memory Arithmetic Deficit for 60/3,400 and Extreme 60/3,584 Fragility
- **File Reference:** [`spec.md#L64-L85`](file:///Users/zayaantaha/coding/kaplumba/spec/splash-iq3-sustained-42-47tps/spec.md#L64-L85).
- **Finding:**
  - With the observed high base of 17.447 GB, 60/3,400 requires 19.000 GB before 8k context. Adding 0.200 GB for 8k KV/state gives **19.200 GB**.
  - To fit within 17.5 GiB (18.7905 GB), required reclamation is:
    $$19.200\text{ GB} - 18.7905\text{ GB} = \mathbf{0.4095\text{ GB (410 MB)}}.$$
  - The spec states $\ge 0.40\text{ GB}$ reclamation is required, leaving the process **~10 MB over the 17.5 GiB cap**.
  - For 60/3,584 at high base + 8k context: peak footprint is $19.587\text{ GB}$. Required reclamation is $19.587 - 18.7905 = \mathbf{0.7965\text{ GB (797 MB)}}$.
  - Reclaiming 0.90 GB targets 97.4% of all available runtime reserves (`pipeline_reserve` 268 MB + `runtime_overhead_reserve` 537 MB + `state_staging` 119 MB = 924 MB). If any reserve buffer is actually touched during decode at 8k context, it will trigger an OOM kill by `ProcessFootprintGuard`.

### 5. Synthetic Predictor Oracle Does Not Charge Speculative I/O
- **File Reference:** [`scratch/lookahead_cache.rb#L78-L90`](file:///Users/zayaantaha/coding/kaplumba/scratch/lookahead_cache.rb#L78-L90), [`#L119-L129`](file:///Users/zayaantaha/coding/kaplumba/scratch/lookahead_cache.rb#L119-L129).
- **Finding:** `lookahead_cache.rb` samples directly from `sets[[req, block, cycle + 1]]` (future trace ground truth) and injects random non-routed IDs. Crucially, **speculative reads are never issued over the SSD interface in the simulation**. Only actual demand misses increment `ssd_demand_misses`.
- **Impact:** At 54.75% precision, 45.25% of predicted prefetch requests are wrong. In a live system, issuing speculative reads over the SSD consumes physical bandwidth. If not cancelled with sub-millisecond latency, these false-positive reads will increase physical SSD traffic far above 13.32 GB / 14.73 GB, collapsing throughput.

---

## P1 Should-Fix

### 1. Inherent Unviability of Grouped Repack (Stage B)
- **File Reference:** [`spec.md#L210-L219`](file:///Users/zayaantaha/coding/kaplumba/spec/splash-iq3-sustained-42-47tps/spec.md#L210-L219), [`scratch/spatial-locality.json#L7-L35`](file:///Users/zayaantaha/coding/kaplumba/scratch/spatial-locality.json#L7-L35).
- **Finding:**
  - Base demand at 60/3,584 is 13.325 GB. At the spec's target read amplification of $1.20\times$, total read bytes $= 13.325 \times 1.20 = \mathbf{15.99\text{ GB}}$.
  - At 5.0 GB/s, reading 15.99 GB takes **3.198 s**, which caps decode speed at **40.02 tok/s**—failing both 42.0 and 47.0.
  - Furthermore, reading a 5.0 MB padded group for two 2.1 MB experts yields an amplification of $\le 1.20$ only if the co-routed partner is useful:
    $$\frac{5.0\text{ MB}}{2.1\text{ MB} \times (1 + p)} \le 1.20 \implies p \ge \mathbf{98.4\%}.$$
  - Co-occurrence density in `spatial-locality.json` is only **4.8%** (adjacent neighbor fraction 8.5%). Achieving 98.4% co-routing across dynamic conversational queries is impossible. The grouped repack is an economic anti-pattern.

### 2. C3 Matrix Violates Context Limit of Engine
- **File Reference:** [`spec.md#L241-L242`](file:///Users/zayaantaha/coding/kaplumba/spec/splash-iq3-sustained-42-47tps/spec.md#L241-L242), [`AGENTS.md#L245`](file:///Users/zayaantaha/coding/kaplumba/AGENTS.md#L245).
- **Finding:** Cell C3/C3s specifies **8,192 prompt tokens** and **$\ge 1,024$ generated tokens**. Total sequence length is $8,192 + 1,024 = \mathbf{9,216\text{ tokens}}$.
- **Impact:** `AGENTS.md §10.2 #7` documents that prompts exceeding 8,192 total tokens are rejected *before loading* with `"prompt plus generation exceeds context limit 8192"`. Testing C3 requires reducing the prompt to 7,168 tokens or explicitly lifting the 8,192 engine limit (which requires recalculating the KV cache memory budget).

### 3. GPU Repack and Single-Buffer Metal Limit for Global Arena
- **File Reference:** [`ExpertStore.cpp#L293-L298`](file:///private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp#L293-L298), [`ExpertStore.cpp#L2299-L2321`](file:///private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp#L2299-L2321), [`MoE.cpp#L434-L439`](file:///private/tmp/splash-s2-integrated/runtime/ops/MoE.cpp#L434-L439).
- **Finding:**
  - SSD misses read contiguous extents into `staging`, followed by `MoE::addExpertLoad` launching `moe_expert_load` on the GPU to scatter rows into projection planes. Promoting from L2 to L1 avoids this copy, but **SSD misses still require staging and GPU repack**.
  - In `t73g-a1-status-after.json`, `max_buffer_length_bytes` is **14,302,248,960 bytes (14.30 GB)**.
  - A 60/3,584 global arena requires **13.574 GB** (94.9% of the hardware maximum single-allocation limit). Any minor increase in alignment or slots will trigger `MTLDevice newBufferWithLength` exhaustion.
  - Concurrently repacking SSD reads into the global arena while preceding MoE blocks execute GPU compute requires explicit command-buffer hazard barriers to prevent reading un-repacked plane memory.

### 4. Overlap Timing and Causal Route Availability
- **File Reference:** [`spec.md#L200-L204`](file:///Users/zayaantaha/coding/kaplumba/spec/splash-iq3-sustained-42-47tps/spec.md#L200-L204).
- **Finding:** R6 mandates issuing *"the next cycle's demand and predicted reads while the current cycle's GPU work runs"*.
- **Impact:** Next-cycle demand routes are **not causally known** until the target router runs. During current GPU execution, *only* speculative predicted reads can be dispatched. True demand reads cannot overlap the current cycle; they can only be overlapped across inter-block pipelines. The spec conflates speculative lookahead with causal demand.

---

## P2 Nice-to-Have

1. **Short Sustained Window (24 Seconds):** Over 1,024 tokens at 42 tok/s, run duration is only 24.4 seconds. M.2 USB4 controllers generally begin thermal throttling after 60–120 seconds. Acceptance should include a 4,096-token continuous burn.
2. **True ARC Eviction in Replay:** `lookahead_cache.rb` prototypes used plain LRU for L2 eviction, whereas the engine uses ARC. L2 hit rates should be revalidated against an ARC trace.
3. **Queue Depth Contention:** Standalone random read benchmarks (T0.2) do not reflect read latency when the GPU is saturating the unified memory bus.

---

## Feasibility Comparison

| Target | Required Read Wall (128 Tok) | Projected Demand (128 Tok) | Required Bandwidth (Zero Overhead) | Margin at 5.0 GB/s | Margin at 4.85 GB/s (G0) | Feasibility Verdict |
|---|---:|---:|---:|---:|---:|---|
| **42.0 tok/s** | 3.048 s | 14.73 GB (60/3,400 + T4) | 4.83 GB/s | +3.3% (102 ms) | +0.35% (10.6 ms) | **Narrow / Fragile** (needs $\ge 5.0$ GB/s & 410 MB reclaim) |
| **47.0 tok/s** | 2.723 s | 13.32 GB (60/3,584 + T4) | 4.89 GB/s | +2.1% (58 ms) | **−0.88% (−24 ms)** | **Unrealistic** (fails G0; 80/70 data is invalid) |
| **47.0 tok/s (Internal)** | 2.723 s | 13.32 GB | 4.89 GB/s | N/A (~4.1 GB/s max) | N/A | **Impossible** (caps at ~39.4 tok/s) |

---

## Smallest Set of Changes to Make the Spec Credible

1. **Revise the 47 tok/s Claims and Retire 3,500 + 80/70:** Correct the data misattribution: acknowledge that 12.82 GB requires a 90/80 predictor. Explicitly mark 47 tok/s as a conditional research stretch, leaving 42.0 tok/s as the sole committed acceptance floor.
2. **Tighten G0 Extent Gate to $\ge 5.05\text{ GB/s}$:** Acknowledge that 4.85 GB/s leaves less than 11 ms of headroom for 42 tok/s and mathematically fails 47 tok/s.
3. **Fix Memory Reclamation Thresholds & Decouple `MemoryPlan`:**
   - Change 60/3,400 reclaim from $\ge 0.40\text{ GB}$ to **$\ge 0.45\text{ GB}$** to guarantee safety against the 410 MB deficit at high base.
   - Refactor `MemoryGovernor` to validate prefill and decode budgets separately, bypassing the 17.996 GB startup barrier.
4. **Drop Grouped Repack (Stage B):** Eliminate the 4.2 MB repack sidecar. At $\ge 1.2\times$ read amplification, it degrades effective bandwidth below 4.17 GB/s and makes 42 tok/s impossible.
5. **Correct C3 Context Bounds:** Change Cell C3/C3s from 8,192 prompt tokens to **7,168 prompt tokens** so that $7,168 + 1,024 = 8,192$, respecting the engine's hard context limit.
6. **Implement Real Deadline-Aware Speculative Replay:** Replace `lookahead_cache.rb` with a simulator that charges physical SSD bytes for false-positive prefetch reads and enforces read cancellation deadlines.
