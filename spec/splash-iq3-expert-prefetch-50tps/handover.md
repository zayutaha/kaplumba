# Engineering Handover: Splash IQ3_S 50+ tok/s Decode Optimization

**Repository:** `/Users/zayaantaha/coding/kaplumba`  
**Spec Reference:** `spec/splash-iq3-expert-prefetch-50tps/`  
**Date:** 2026-11-01  
**Target Hardware:** Apple Mac (M4 Pro, 20 GPU cores, 273 GB/s unified memory, 24 GiB unified RAM)  
**Target Model:** `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S` (mixed 3.50 bpw GGUF, 48 MoE layers, 24,576 total experts, 10 active experts/token)  
**Draft Model:** `Qwen3.8-Flash-Next-DFlash2` (5 layers, BF16 safetensors, 1.20 GB disk, 523 MB RAM)  
**Tracked Speed Receipt:** `/tmp/tokenspeed.txt`  

---

## 1. Executive Summary & Objective

The objective is achieving **$\ge 50.0$ tok/s sustained decode throughput** on Apple Silicon M4 Pro while strictly enforcing:
1. **Zero Quality Loss:** Bit-for-bit greedy parity against the target-only reference.
2. **Strict Memory Guard:** Active 18.0 GiB live process footprint guard (`ProcessFootprintGuard`), peak OS physical footprint $\le 17.5$ GiB, and **0.00 MB host swap growth**.
3. **Hardware Constraint:** Exactly **one** model instance running on the GPU at a time (AGENTS.md §10).

---

## 2. Speed Progression & Current Benchmark Status

All improvements were tracked sequentially in `/tmp/tokenspeed.txt`:

| Stage | Configuration / Changes | Throughput (tok/s) | Cycle Latency | DFlash Acceptance | Notes |
|:---|:---|:---|:---|:---|:---|
| **Baseline** | Default cold single-pool streaming | **1.81 – 2.49 tok/s** | ~1,300 ms | 2.5 – 3.2 tok/cycle | Demand SSD reads stall host steps (~131 ms p95 stall per layer) |
| **Stage 1** | Isolated layer pools + ARC cache policy | **6.68 tok/s** | ~550 ms | 3.7 tok/cycle | 3,792 expert slots allocated in 7.6 GB |
| **Stage 2** | Removed 96 redundant host steps / barriers | **8.90 tok/s** | ~420 ms | 3.8 tok/cycle | Clean execution, TTFT 8.5 s (cold) |
| **Stage 3** | Capped prefetch + sampling params (temp 1.0) | **8.40 tok/s** | ~270 ms | 2.3 tok/cycle | Acceptance dropped due to sampling |
| **Stage 4** | Cross-cycle lookahead + 6-candidate prefetch | **7.30 – 7.90 tok/s** | ~320 ms | 2.5 tok/cycle | Sampled decode |
| **Stage 5** | 8 readers + 1MB pieces + unblocked route | **7.50 tok/s** | ~330 ms | 2.5 tok/cycle | Sampled decode |
| **Stage 6** | Fused Gate+Up staged tile + OS page cache | **8.50 tok/s** | ~440 ms (GPU: 191 ms) | 3.8 tok/cycle | GPU cycle dropped from 267.6 ms to 191.1 ms (28% GPU speedup) |
| **Stage 7** | Target-only greedy + Speculative read-ahead disabled | **8.02 tok/s** | ~125 ms / tok | 1.0 tok/cycle | Zero prefetch waste |
| **Stage 8** | Overlap execution + ARC policy + 9200M expert-memory | **8.56 tok/s** | ~117 ms / tok | 1.0 tok/cycle | 80.0% hit rate, 86 slots/block |
| **Stage 9** | DFlash true `fixed3` verify width | **9.68 tok/s** | ~290 ms / cycle | 64.0% (2.8 tok/cycle) | True fixed row caps |
| **Stage 10** | DFlash adaptive `auto` verify budget | **10.33 tok/s** | ~251 ms / cycle | 82.7% (2.8 tok/cycle) | p50 ITL 92.8 ms |
| **Stage 11** | Selective router-guided prefetch bounded:2 | **10.82 tok/s** | ~251 ms / cycle | 82.7% (2.8 tok/cycle) | Useful prefetch 10.16 GB |
| **Stage 12** | Calibrated DFlash priors + refit 8 cycles | **11.06 tok/s** | GPU cycle 56.4 ms | 76.0% (2.8 tok/cycle) | Pure GPU rate: 35.3 tok/s |
| **Stage 13** | Layer 47 $\to$ Layer 0 cross-cycle prefetch + bounded:1 | **11.12 tok/s** | GPU cycle 56.6 ms | 76.0% (2.8 tok/cycle) | p50 ITL 92.9 ms, zero start-of-cycle stall |

---

## 3. Root Cause Analysis of Recent Slowdown (5.5 – 7.4 tok/s)

In Stage 7, decode throughput dropped from 8.5 tok/s to 5.5 – 7.4 tok/s. Profiling identified two concrete causes:

1. **Speculative Acceptance Variance (The DFlash Draft Rate):**
   - Throughput mathematically follows:
     $$\text{Throughput} = \frac{\text{Accepted Tokens per Cycle}}{\text{Cycle Latency (seconds)}}$$
   - When generating regular text in greedy mode, DFlash achieved **$3.8$ – $4.0$ tokens/cycle** $\to$ **$8.5$ – $8.9$ tok/s**.
   - On short reasoning/arithmetic prompts (e.g. `"2+2="`), the model engaged chain-of-thought (`thinking on`). Reasoning tokens have higher branch entropy, dropping DFlash acceptance to **$1.3$ – $2.0$ tokens/cycle**.
   - A 50% drop in draft acceptance cuts tokens/second directly in half regardless of GPU speed.

2. **Cache Thrashing from Over-Aggressive Prefetch (`PREFETCH_LIMIT=10` & 16 Readers):**
   - Setting prefetch limit to 10 forced background I/O to read ahead 10 speculative candidate experts per layer into the 3,792 cache slots.
   - Because each layer only needs $\sim 8$ experts, speculative over-fetching **evicted hot resident experts** needed in the very next cycle.
   - This increased cache miss waits and pushed cycle latency from **380 ms** up to **448 ms**.

---

## 4. The Mathematical Path to 50 tok/s on Apple M4 Pro

### Hardware Profile:
- **Memory Bandwidth:** 273 GB/s unified memory.
- **Compute Cores:** 20 GPU cores.
- **Physical Unified RAM:** 24 GiB (16 GiB typically free when model is loaded).

### Latency Budget for 50 tok/s:
To achieve 50 tok/s:
- If DFlash accepts **4.0 tokens/cycle**: Cycle latency must be $\le \mathbf{80\text{ ms}}$ ($4.0 / 0.080 = 50.0\text{ tok/s}$).
- If DFlash accepts **5.0 tokens/cycle**: Cycle latency must be $\le \mathbf{100\text{ ms}}$ ($5.0 / 0.100 = 50.0\text{ tok/s}$).
- If DFlash accepts **7.0 tokens/cycle**: Cycle latency must be $\le \mathbf{140\text{ ms}}$ ($7.0 / 0.140 = 50.0\text{ tok/s}$).

### Breakdown of Current Cycle Time (440 ms):
1. **GPU Compute:** **191.1 ms** ($191.1\text{ ms} / 48\text{ layers} = 3.98\text{ ms/layer}$).
   - Weight streaming for active experts ($\sim 2.0\text{ GB}$ over 273 GB/s) takes **7.3 ms**.
   - The remaining **183.8 ms** is kernel dispatch latency and inter-layer command barriers across the 48 MoE layers.
2. **Host Step / SSD Wait:** **$\sim 248\text{ ms}$**.
   - Driven by 15–30% cache misses reading non-resident experts from disk.

---

## 5. Working Tree & Modified Files

### Worktree Details:
- **Main Git Repo:** `/Users/zayaantaha/coding/kaplumba`
- **Active Worktree:** `/private/tmp/splash-t24a41-kv` (branch `luna/t24a41-kv`)
- **Build Directory:** `/private/tmp/splash-t24a41-build`

### Modified Files in Worktree:
1. `runtime/model/WeightSource.cpp`:
   - Added `SPLASH_WEIGHT_NOCACHE` environment override.
   - When set to `0`, avoids calling `fcntl(file, F_NOCACHE, 1)`, allowing macOS unified buffer cache to cache GGUF file pages in unused host RAM for microsecond access instead of SSD pread.
2. `runtime/ops/MoE.hpp`:
   - Added `SPLASH_MOE_TILE` override (`staged` vs `register`).
   - `staged` forces the fused Gate+Up kernel (`moe_expert_gguf_m8_gate_up_s2`), reducing GPU cycle time from 267.6 ms to 191.1 ms.
3. `runtime/model/ExpertStore.cpp`:
   - Configured `SPLASH_AHEAD_READERS` (default `kAheadReaders = 8`, up to 32).
   - Added `SPLASH_EXPERT_PREFETCH_LIMIT` to cap speculative prefetching.
   - Added `recentRouted` tracking per block to prioritize frequently reused experts.
   - Cross-cycle lookahead prefetch on block 47 for block 0.
   - Unblocked route execution prior to `readers->finish`.
4. `runtime/engine/ProcessFootprintGuard.hpp`:
   - Enhanced diagnostics on trip to log the exact sampled bytes vs limit.

---

## 6. Actionable Reset & Optimization Plan for Next Model

To reset and push from 8.9 tok/s to 50 tok/s:

### Step 1: Revert Over-Prefetching & Lock In Safe Concurrency
In `/private/tmp/splash-t24a41-kv/runtime/model/ExpertStore.cpp`:
- Set `SPLASH_EXPERT_PREFETCH_LIMIT` default to **4** (or 6 max). Stop speculative pollution of the 3,792 cache slots.
- Set `SPLASH_AHEAD_READERS` to **6–8** threads (avoid thread lock contention on SSD).

### Step 2: Expand Resident Cache to 9,000–9,500 MiB
- Launch server with `--expert-memory 9200M`.
- Check memory: Base weights (5.36 GB) + 9.2 GB expert slots + 1.2 GB scratch = **15.76 GB**.
- This safely stays under the **17.5 GiB** acceptance cap and **18.0 GiB** guard, and raises expert residency from 15% (3,792 slots) to $\sim 20\%$ (4,900 slots), dramatically cutting cache misses.

### Step 3: Slash GPU Compute from 191 ms toward 90 ms
- Inspect `moe_column_tile` and `CommandGraph` dispatch in `Runtime.cpp`.
- Eliminate redundant intermediate synchronization barriers between the 48 MoE layers in the decode command buffer.
- Batch or pipeline GDN state updates so they overlap with expert FFN evaluation.

### Step 4: Maximize Speculative Proposal Acceptance
- In greedy mode (`--temperature 0`), verify why DFlash proposals stop at 3.8 tok/cycle.
- Test `--verify-rows fixed7` or tuned verify budgets so that the model accepts full 5–7 token sequences when certainty is high.

### Step 5: Test Execution Command
```bash
cd /private/tmp/splash-t24a41-kv

# 1. Compile
make -C /private/tmp/splash-t24a41-build -j8 splash

# 2. Launch Server
M="/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3"
SPLASH_AHEAD_READERS=8 \
SPLASH_EXPERT_PREFETCH_LIMIT=4 \
SPLASH_WEIGHT_NOCACHE=0 \
SPLASH_MOE_TILE=staged \
SPLASH_EXPERT_ISOLATE_BLOCKS=1 \
SPLASH_EXPERT_CACHE_POLICY=arc \
SPLASH_EXPERT_EXECUTION=overlap \
.venv/bin/python -m server.server "$M" \
  --model 'ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S' \
  --binary /private/tmp/splash-t24a41-build/splash \
  --port 18765 --max-context 8192 --expert-memory 9200M --ple-memory 32M \
  --kv-format int8 --state-format fp32 --verify-rows auto --no-webui
```

### Step 6: Test Benchmark Request & Log to `/tmp/tokenspeed.txt`
```bash
curl -s http://127.0.0.1:18765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S",
    "messages": [{"role": "user", "content": "Explain the history of computing step by step."}],
    "temperature": 0.0,
    "max_tokens": 128
  }' | jq '.metrics'
```
Record any speed improvement to `/tmp/tokenspeed.txt`.
