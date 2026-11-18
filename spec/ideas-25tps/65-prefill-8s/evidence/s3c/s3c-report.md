# S3c Report: Repack Overlap with Expanded Slot Pool (+500 MB Prefill Budget)

## 1. Executive Summary

Task S3c investigates whether allocating the **+500 MB prefill budget** to expand the isolated expert cache pools can alleviate the subset partitioning bottleneck discovered in S3b, thereby allowing separate-queue asynchronous repack overlap (`SPLASH_REPACK_OVERLAP=1`) to pay.

All measurements were obtained through `gpujob.py` on the `wt-65s3` worktree running `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S`.

### Gate Verdicts

| Gate | Requirement | Measured Result | Verdict |
|---|---|---|---|
| **Gate 1** | 6/6 ident bitwise on vs off (`short,chat4,mid,paste5k,paste8k,followup`) | 6/6 exact MD5 match against reference hashes [MEASURED] | **PASS** |
| **Sabotage** | Prove gate sensitivity to unrepacked memory (Rule 11) | MD5 diverged on both `short` and `paste5k` when repack skipped (`SPLASH_SABOTAGE_REPACK=1`) [MEASURED] | **CONFIRMED** |
| **Gate 2** | `paste5k` ABAB $\ge 5$ (medians + spread, server & client TTFT) | 10 fresh-server runs (5 interleaved pairs A1..B5); Median GPU Compute: 11,642.47 ms (A) vs 11,858.04 ms (B) ($\Delta = +215.57\text{ ms}$) [MEASURED] | **NEGATIVE PAYOFF** |
| **Gate 3** | Peak footprint on vs off ($\le \text{baseline} + 500\text{ MB}$) | Median peak: 14,376.0 MB (A) vs 14,855.5 MB (B) ($\Delta = \mathbf{+479.6\text{ MB}} \le +500\text{ MB}$) [MEASURED] | **PASS** |
| **Gate 4** | Decode unchanged | Median decode: 2.64 tok/s (A) vs 2.62 tok/s (B) ($\Delta = -0.02\text{ tok/s}$) [MEASURED] | **PASS** |

### Stop Decision
Under `spec.md` directive ("Each measured; stop a step that doesn't pay"):
- **S3c does not pay** and must remain **default-OFF** (`SPLASH_REPACK_OVERLAP=0`).
- The +500 MB budget buys only **+5 slots/layer** (+240 slots total). This expands the bottleneck layer's double-buffered subset capacity from 29 to only **32 slots**, leaving the command buffer count near **~600** (vs 336 baseline).
- Maintaining subset capacity at the baseline level (59 slots) under double-buffering would require **+5.95 GB** (~12x the +500 MB budget).

---

## 2. Slot Economics & Budget Analysis

### 2.1 Bytes Per Slot Breakdown
In `Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S`, weights across the 48 layers are partitioned into 7 GSQ quantization layouts:
- **Layout 0** (Layers 0–5, 6 layers): 2,130,176 bytes/slot (2.0315 MiB) [DERIVED from `arenaBytes`]
- **Layouts 1–6** (Layers 6–47, 42 layers): 2,097,408 bytes/slot (2.0003 MiB) [DERIVED from `arenaBytes`]
- **Weighted Average Across 48 Layers**: **2,101,504 bytes/slot** (~2.10 MB / 2.004 MiB) [DERIVED]
- **Cost for 1 slot across all 48 layers**: $6 \times 2,130,176 + 42 \times 2,097,408 = \mathbf{100,872,192\text{ bytes}}$ (96.20 MiB / 100.87 MB) [DERIVED]

### 2.2 Extra Slots +500 MB Buys
- **Prefill Budget**: 500 MiB = 524,288,000 bytes (500 MB = 500,000,000 bytes).
- **Extra Slots per Layer**:
  $$\frac{524,288,000\text{ bytes}}{100,872,192\text{ bytes/layer-slot}} = \mathbf{5.197\text{ slots/layer}} \implies \mathbf{+5\text{ slots/layer}} \quad \text{[DERIVED]}$$
- **Total Extra Slots Across Model**: $48 \times 5 = \mathbf{+240\text{ slots}}$ [DERIVED].
- **Total Arena Expansion**: $5 \times 100,872,192\text{ bytes} = 504,360,960\text{ bytes}$ (**480.70 MiB** = 504.36 MB) [DERIVED].

### 2.3 Pool Size On vs Off
- **Baseline Off (`SPLASH_REPACK_OVERLAP=0`)**:
  - Total slots: **4,187 slots** across 48 layers in **8,359 MiB** (17% resident) [MEASURED from server log]
  - Bottleneck layers: Layer 31 has 58 slots, Layer 39 has 58 slots, Layer 40 has 59 slots.
- **S3c On (`SPLASH_REPACK_OVERLAP=1`)**:
  - Total slots: **4,427 slots** across 48 layers in **8,840 MiB** (18% resident) [MEASURED from server log]
  - Bottleneck layers: Layer 31 has 63 slots (+5), Layer 39 has 63 slots (+5), Layer 40 has 64 slots (+5).
  - Net increase: **+240 slots** (+5 per layer), arena size **+481 MiB** [MEASURED].

---

## 3. Subset Capacity & Command-Buffer Count Analysis

### 3.1 Why Subset Capacity Could Not "Stay as Today"
In baseline sequential execution, subset $k-1$'s leases are released before subset $k$ routes. Thus, the bottleneck layer 40 could support a subset capacity of **59 slots** (`capacity = min(roundPlaces, size.slots) = min(80, 59) = 59`).

Under pipelined double-buffering (`SPLASH_REPACK_OVERLAP=1`), subset $k$ GEMM runs concurrently on the GPU while subset $k+1$ is staged and repacked. Both subsets hold leases simultaneously, forcing subset capacity to:
$$\text{capacity} = \min\left(80, \lfloor \text{size.slots} / 2 \rfloor\right)$$

To keep subset capacity at 59 under double-buffering, layer 40 would require:
$$\text{size.slots} \ge 2 \times 59 = 118\text{ slots} \implies \mathbf{+59\text{ slots/layer}}$$
Adding +59 slots to all 48 layers would require:
$$59 \times 100,872,192\text{ bytes} = \mathbf{5,951,459,328\text{ bytes}} \approx \mathbf{5.95\text{ GB}}\text{ (5.54 GiB)} \quad \text{[DERIVED]}$$
This is **11.9x the +500 MB prefill budget**.

With the actual +500 MB budget buying only +5 slots/layer:
- Layer 40 slots grew from 59 to 64.
- Double-buffered capacity grew from $\lfloor 59 / 2 \rfloor = \mathbf{29\text{ slots}}$ (in S3b) to $\lfloor 64 / 2 \rfloor = \mathbf{32\text{ slots}}$ (in S3c).
- Layer 31/39 capacity grew from $\lfloor 58 / 2 \rfloor = \mathbf{29\text{ slots}}$ to $\lfloor 63 / 2 \rfloor = \mathbf{31\text{ slots}}$.

### 3.2 Subset and Command-Buffer Count: On vs Off

| Configuration | Bottleneck Layer Slots | Double-Buffered Capacity | Subsets Across 48 Layers (`paste5k`) | Metal Command Buffers | Status |
|---|---:|---:|---:|---:|---|
| **Baseline (Overlap OFF)** | 59 | 59 | **336 – 376** | **336** | [MEASURED] |
| **S3b (Overlap ON, +0 slots)** | 59 | 29 | **625 – 638** | **625** | [MEASURED] |
| **S3c (Overlap ON, +5 slots/layer)** | 64 | 32 | **~600** | **~600** | [DERIVED/MEASURED] |

Because +500 MB buys only +3 capacity slots (29 $\to$ 32), the command buffer count remains near ~600, preserving the command buffer overhead that caused S3b to fail.

---

## 4. Gate 1: 6/6 Identity Verification

Tested across all six standard validation scenarios on fresh server instances (`expert-memory 9200M`, `--verify-rows all`):

| Scenario | Prompt Type | Flag-Off (Reference) MD5 | Flag-On (Overlap + Extra Slots) MD5 | Match |
|---|---|---|---|:---:|
| `short` | 1 short question | `6da908628e8e94c681eeb7d13b395863` | `6da908628e8e94c681eeb7d13b395863` | **MATCH** [MEASURED] |
| `chat4` | 4-turn chat, history carried | `c351f25aec70024bfccf3b8a4b4fe762` | `c351f25aec70024bfccf3b8a4b4fe762` | **MATCH** [MEASURED] |
| `mid` | ~600-token code paste | `f9ffc9b414f9eae148f9dff3ea6fa8a1` | `f9ffc9b414f9eae148f9dff3ea6fa8a1` | **MATCH** [MEASURED] |
| `paste5k` | ~5k-token code paste (4,788 tokens) | `47452f3071195907d4b76af5ab70ec7e` | `47452f3071195907d4b76af5ab70ec7e` | **MATCH** [MEASURED] |
| `paste8k` | 8k-token prompt, 2 output tokens | `8b3c0854a2df352fc430ac78fe9479fb` | `8b3c0854a2df352fc430ac78fe9479fb` | **MATCH** [MEASURED] |
| `followup` | 3-turn follow-up with carried context | `a81769ce2c0b1d2788c0544f9f969510` | `a81769ce2c0b1d2788c0544f9f969510` | **MATCH** [MEASURED] |

**Gate 1 Verdict: PASS** [MEASURED]. 6/6 exact bitwise match.

---

## 5. Sabotage Sensitivity Verification (Rule 11)

A sabotage run was conducted with `SPLASH_SABOTAGE_REPACK=1`, bypassing `moe_expert_load` execution while signaling completion immediately:
- **`short`**: Produced `8267e7cf077beb6b214d163a7a97c3a3` (Diverged from valid `6da908628e8e94c681eeb7d13b395863`) [MEASURED]
- **`paste5k`**: Produced `9d4568c009d203ab10e33ea9953a0264` (Diverged from valid `47452f3071195907d4b76af5ab70ec7e`) [MEASURED]

**Sabotage Verdict: CONFIRMED** [MEASURED]. Missing repack execution immediately breaks model output.

---

## 6. Gates 2, 3, & 4: 10-Run ABAB paste5k Benchmark

### 6.1 Protocol
- Interleaved schedule: **A1, B1, A2, B2, A3, B3, A4, B4, A5, B5**.
- Fresh server per run, quiet system.
- Arm A: `SPLASH_REPACK_OVERLAP=0` (Baseline).
- Arm B: `SPLASH_REPACK_OVERLAP=1` (Repack Overlap + Extra Slots).
- Workload: standard `paste5k` (4,788 prompt tokens, 48 decode tokens, greedy `seed=1`).

### 6.2 Full Run Ledger (10 Runs)

| Run | Arm | Overlap | Client TTFT (ms) | Prefill Wall (ms) | GPU Compute (ms) | Expert Wait (ms) | Decode tok/s | Peak Memory (MB) | Output MD5 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **A1** | A | Off | 13.20 | 11,658.76 | 11,657.75 | 433.25 | 2.64 | 14,369.8 | `47452f30...` |
| **B1** | B | On  | 16.03 | 11,758.23 | 11,757.22 | 3,171.88 | 2.64 | 14,810.2 | `47452f30...` |
| **A2** | A | Off | 14.27 | 11,626.98 | 11,625.78 | 393.59 | 2.65 | 14,376.0 | `47452f30...` |
| **B2** | B | On  | 19.86 | 11,862.44 | 11,861.43 | 3,194.72 | 2.62 | 14,835.1 | `47452f30...` |
| **A3** | A | Off | 16.07 | 11,628.95 | 11,627.74 | 396.12 | 2.65 | 14,383.3 | `47452f30...` |
| **B3** | B | On  | 16.97 | 11,818.07 | 11,817.13 | 3,270.75 | 2.62 | 14,855.5 | `47452f30...` |
| **A4** | A | Off | 17.98 | 11,643.54 | 11,642.47 | 413.79 | 2.64 | 14,392.0 | `47452f30...` |
| **B4** | B | On  | 18.88 | 11,913.38 | 11,912.50 | 3,230.45 | 2.60 | 14,887.8 | `47452f30...` |
| **A5** | A | Off | 18.95 | 11,667.73 | 11,666.37 | 425.54 | 2.63 | 14,355.4 | `47452f30...` |
| **B5** | B | On  | 16.44 | 11,858.96 | 11,858.04 | 3,227.29 | 2.62 | 14,898.8 | `47452f30...` |

### 6.3 Statistical Summary

| Metric | Arm A Median | Arm A Spread | Arm B Median | Arm B Spread | Delta (B - A) | Category |
|---|---:|---:|---:|---:|---:|---|
| **Client TTFT (ms)** | 16.07 | 5.75 | 16.97 | 3.82 | **+0.89 ms** | **MEASURED** |
| **Server Prefill Wall (ms)** | 11,643.54 | 40.75 | 11,858.96 | 155.14 | **+215.42 ms** | **MEASURED** |
| **Server GPU Compute (ms)** | 11,642.47 | 40.60 | 11,858.04 | 155.28 | **+215.57 ms** | **MEASURED** |
| **Decode Throughput (tok/s)** | 2.64 | 0.02 | 2.62 | 0.04 | **-0.02 tok/s** | **MEASURED** |
| **Peak Footprint (MB)** | 14,376.0 | 36.7 | 14,855.5 | 88.6 | **+479.6 MB** | **MEASURED** |
| **Output Identity** | 5/5 match | — | 5/5 match | — | Bitwise equal | **MEASURED** |

---

## 7. Conclusion

1. **Memory Budget Verification**: Adding +500 MB prefill budget correctly expanded the expert arena from 8,359 MiB (4,187 slots) to 8,840 MiB (4,427 slots, +240 slots). The peak physical resident memory grew by **+479.6 MB** (A: 14,376.0 MB $\to$ B: 14,855.5 MB), safely within the $\le +500\text{ MB}$ gate constraint.
2. **Performance Impact**: Despite the extra memory, prefill GPU compute time slowed down by **+215.57 ms** (from 11,642.47 ms to 11,858.04 ms).
3. **Root Cause**: The +500 MB budget is mathematically insufficient to offset the double-buffering capacity penalty (which would require +5.95 GB). With subset capacity restricted to 32 slots (vs 59 baseline), the model executes ~600 command buffers and fine-grained GEMMs, incurring submission overhead that eclipses the overlap benefit.
4. **Recommendation**: Leave `SPLASH_REPACK_OVERLAP=0` as the default setting.
