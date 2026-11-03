# Engineering Handover: Splash IQ3_S 50+ tok/s Decode Optimization

**Repository:** `/Users/zayaantaha/coding/kaplumba`  
**Active Worktree:** `/private/tmp/splash-s2-integrated` (branch `experiment/s2-integrated`)  
**Production Binary:** `/private/tmp/splash-s2-integrated-build/splash`  
**Spec Reference:** `spec/splash-iq3-expert-prefetch-50tps/`  
**Date:** 2026-11-01 (Updated 21:45 UTC+5:30)  
**Target Hardware:** Apple Mac (M4 Pro, 20 GPU cores, 273 GB/s unified memory, 24 GiB RAM)  
**Target Model:** `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S` (mixed 3.50 bpw GGUF, 48 MoE layers, 24,576 total experts, 10 active experts/token)  
**Draft Model:** `Qwen3.8-Flash-Next-DFlash2` (5 layers, BF16 safetensors, 1.20 GB disk, 523 MB RAM)  
**Tracked Receipts File:** `/tmp/tokenspeed.txt`  

---

## 1. Executive Summary & Objective

The objective is achieving **$\ge 50.0$ tok/s sustained decode throughput** on Apple Silicon M4 Pro while strictly enforcing:
1. **Zero Quality Loss:** Bit-for-bit greedy parity against the target-only reference.
2. **Strict Memory Guard:** Active 18.0 GiB live process footprint guard (`ProcessFootprintGuard`), peak OS physical footprint $\le 17.5$ GiB, and **0.00 MB host swap growth**.
3. **GPU Serialization:** Exactly **one** model instance active on the GPU at any time (AGENTS.md §10). Bypassing `gpuq` queueing is mandatory; binaries run directly, serialized by engine file lock (`/tmp/splash-gpu.lock`).

---

## 2. Speed Progression Record (from `/tmp/tokenspeed.txt`)

All benchmark captures conducted on `workload-1-short.txt` (83 prompt tokens, 128 generated tokens, greedy, seed 42):

| Stage | Commit / Flag Configuration | Throughput | Cycle Latency | DFlash Yield | Key Profiling Insight |
|:---|:---|:---|:---|:---|:---|
| **Baseline** | Default cold single-pool streaming | **1.81 – 2.49 tok/s** | ~1,300 ms | 2.5 tok/cycle | Demand SSD reads stall host steps (~131 ms p95 stall per layer) |
| **Stage 1** | Isolated layer pools + ARC cache policy | **6.68 tok/s** | ~550 ms | 3.7 tok/cycle | 3,792 expert slots allocated in 7.6 GB |
| **Stage 2** | Removed 96 redundant host steps / barriers | **8.90 tok/s** | ~420 ms | 3.8 tok/cycle | Clean execution, TTFT 8.5 s (cold) |
| **Stage 6** | Fused Gate+Up staged tile + OS page cache | **8.50 tok/s** | GPU cycle: 191 ms | 3.8 tok/cycle | GPU cycle dropped from 267.6 ms to 191.1 ms (28% GPU speedup) |
| **Stage 7** | Target-only greedy + Speculative read-ahead disabled | **8.02 tok/s** | ~125 ms / tok | 1.0 tok/cycle | 0 prefetch waste bytes |
| **Stage 8** | Overlap execution + ARC + 9200M expert-memory | **8.56 tok/s** | ~117 ms / tok | 1.0 tok/cycle | 80.0% hit rate, 86 slots/block, peak memory 15.78 GiB |
| **Stage 9** | DFlash true `fixed3` verify width | **9.68 tok/s** | ~290 ms / cycle | 64.0% (2.8 tok/cycle) | True fixed row caps |
| **Stage 10** | DFlash adaptive `auto` verify budget | **10.33 tok/s** | ~251 ms / cycle | 82.7% (2.8 tok/cycle) | p50 ITL 92.8 ms |
| **Stage 11** | Selective router-guided prefetch `bounded:2` | **10.82 tok/s** | ~251 ms / cycle | 82.7% (2.8 tok/cycle) | Removed recentRouted & unnormalized score pollution |
| **Stage 12** | Calibrated DFlash priors + refit 8 cycles | **11.06 tok/s** | `last_gpu_ms`: 56.4 ms (one command, not full cycle) | Historical `76% / 2.8` label unverified | Single-command timing does not establish throughput |
| **Stage 13** | Layer 47 $\to$ Layer 0 cross-cycle prefetch + `bounded:1` | **11.12 tok/s** | `last_gpu_ms`: 56.6 ms (one command, not full cycle) | Historical `76% / 2.8` label unverified | Zero start-of-cycle demand stall not established by complete-cycle trace |
| **Stage 14** | `bounded:4` and `limit:4` (experimental) | **5.90 tok/s** | historical cycle attribution unavailable | Historical acceptance label unverified | Negative throughput result; 15.45 GB prefetch bytes were unused, causality not isolated |
| **Stage 15** | Elevated reader QoS to `USER_INTERACTIVE` + `F_RDAHEAD` | **11.12+ tok/s** | `last_gpu_ms`: 56.5 ms (one command) | Historical acceptance label unverified | QoS does not guarantee P-core placement |

---

## 3. Mathematical Attribution & Bottleneck Analysis

### 3.1 Corrected native-cycle measurement
The old calculation treated `last_gpu_ms` (one most-recent command span) as the duration of a complete decode cycle, and treated output yield as if it were constant across those spans. That arithmetic is not a measured request rate. A fresh native trace reconciled 128 output IDs across 54 complete cycles in **11.616 s**, or **11.019 tok/s**. Mean complete-cycle wall was **215.110 ms**; at the observed 128/54 output yield, 50 tok/s requires **47.407 ms/cycle**. The independently measured zero-host-gap residual below is 48.440 tok/s, close to the old compute-side estimate but derived from the whole native request trace.

The trace summed 11.602 s from first GPU-command-buffer start through last completion, including 8.974 s of measured gaps between buffers around host steps. Source computes each host gap as `after.GPUStartTime - before.GPUEndTime`; subtracting the gaps leaves 2.628 s of GPU-command-buffer envelope, equivalent to 48.706 tok/s for these 128 output IDs. Subtracting the same gaps from complete request-cycle wall leaves 2.642 s, or a **48.440 tok/s zero-host-gap ceiling**. This is a counterfactual, not measured throughput or shader-only time; non-host gaps and GPU scheduling remain. The separate `/status` counter reports 73 retained accepted draft tokens from 104 drafted; the trace's 98 raw acceptance selections are not committed accepted tokens.

### 3.2 What the evidence says about storage
One instrumented 128-output request recorded 38.073 GB of ExpertStore demand source bytes and 4.169 GB of prefetch source bytes. The whole-device read counter is system-wide and includes unrelated/kernel activity. These measurements make expert streaming a plausible major cost, but they do not prove all remaining cycle time is SSD wait or that eliminating SSD waits alone reaches 50 tok/s. Cache growth above 9,200 MiB was refused by the runtime memory budget; 9,200 MiB controls reported memory-pressure warnings. Any storage hypothesis needs an interleaved trace-off timing comparison and separately scoped byte evidence.
### 3.3 The `bounded:4` screen
Stage 14 measured 5.90 tok/s and 15.45 GB of unused prefetch reads. This establishes a negative result for that configuration. The capture did not isolate NVMe queue contention as the cause, so the previous claim that prefetch saturated the controller and blocked demand reads is withdrawn. Keep bounded:1 as the current best measured policy, not as a proven hardware rule. A separate T7.3h OFF screen was directionally slower than bounded:1, under memory-pressure warnings.

---

## 4. Code Changes Completed in `/private/tmp/splash-s2-integrated`

All commits exist on branch `experiment/s2-integrated`:

1. **`7b58bc8` - runtime/model/ExpertStore: remove recentRouted and score pollution from prefetch**
   - Removed arbitrary fallback loop that padded speculative prefetch lists with unrelated `recentRouted` history.
   - Removed CPU scoring loop that scanned 512 raw unnormalized router scores to add 16 unselected candidates. Prefetch strictly requests top-10 router-selected experts (`predictionRoutes`).

2. **`6c00cfa` - runtime/model/VerifyBudget: add SPLASH_VERIFY_PRIOR and SPLASH_VERIFY_REFIT_CYCLES controls**
   - Added environment controls `SPLASH_VERIFY_PRIOR=dflash|wide|fixed_high` and `SPLASH_VERIFY_REFIT_CYCLES`.
   - `SPLASH_VERIFY_PRIOR=dflash` sets calibrated intercepts `{0.6F, 0.5F, 0.4F, 0.3F, 0.2F, 0.1F, 0.0F}`, avoiding premature termination at row 2 on confident tokens.
   - `SPLASH_VERIFY_REFIT_CYCLES=8` allows online learning within the first 8 cycles instead of waiting 64 cycles.

3. **`9e073e4` - runtime/model/ExpertStore: add Layer 47 $\to$ Layer 0 cross-cycle prefetch**
   - At block 47, the experimental background path requests missing Layer 0 experts based on `recentRouted[0]`.
   - T5a.2 paired traces later found only 1 of 10 candidates with a following cycle appeared in that next cycle's block-0 routes. The prior claim that this eliminates the start-of-cycle demand stall is withdrawn; usefulness is rare and the trace does not show a general stall elimination.

4. **`48c38bc` - runtime/model: elevate SsdReaders to USER_INTERACTIVE and enable F_RDAHEAD on page-cache sources**
   - Elevated worker thread QoS from `QOS_CLASS_USER_INITIATED` to `QOS_CLASS_USER_INTERACTIVE` in `SsdReaders.cpp:245`; this does not guarantee placement on Apple M4 Performance cores.
   - Added `fcntl(file, F_RDAHEAD, 1)` in `WeightSource.cpp:55` when `SPLASH_WEIGHT_NOCACHE=0`, allowing the XNU kernel to prefetch unified buffer cache pages.

---

## 5. Exact Execution Commands

### 5.1 Build the Production Binary
```bash
cd /private/tmp/splash-s2-integrated
make -j12 BUILD=/private/tmp/splash-s2-integrated-build /private/tmp/splash-s2-integrated-build/splash
```

### 5.2 Run CPU Unit Test Suite (Verification)
```bash
cd /private/tmp/splash-s2-integrated
make -j12 test-engine-cpu
```
*(All CPU tests must pass 100% green before any model run).*

### 5.3 Launch Server (Recommended Stage 13+ Profile)
```bash
cd /private/tmp/splash-s2-integrated

SPLASH_VERIFY_PRIOR=dflash \
SPLASH_VERIFY_REFIT_CYCLES=8 \
SPLASH_VERIFY_ROWS=auto \
SPLASH_DECODE_MODE=dflash \
SPLASH_EXPERT_EXECUTION=overlap \
SPLASH_EXPERT_CACHE_POLICY=arc \
SPLASH_EXPERT_READ_AHEAD=bounded:1 \
SPLASH_EXPERT_PREFETCH_LIMIT=1 \
SPLASH_FORCE_LOAD=1 \
SPLASH_EXPERT_ISOLATE_BLOCKS=1 \
SPLASH_AHEAD_READERS=8 \
SPLASH_WEIGHT_NOCACHE=0 \
SPLASH_MOE_TILE=staged \
/private/tmp/splash-t3b1-worktree/.venv/bin/python -m server.server \
  "$HOME/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3" \
  --model 'ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S' \
  --binary /private/tmp/splash-s2-integrated-build/splash \
  --port 18765 \
  --max-context 8192 \
  --expert-memory 9200M \
  --ple-memory 32M \
  --kv-format int8 \
  --state-format fp32 \
  --no-webui
```

### 5.4 Execute Benchmark Capture
```bash
rm -f /tmp/raw-test.json /tmp/receipt-test.json
ruby /Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/tools/iq3_chat_capture.rb \
  --url http://127.0.0.1:18765/v1/chat/completions \
  --model 'ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S' \
  --prompt-file /Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/prompts/workload-1-short.txt \
  --workload short \
  --mode greedy \
  --replicate r1 \
  --raw /tmp/raw-test.json \
  --receipt /tmp/receipt-test.json \
  --campaign /tmp/campaign-test.jsonl \
  --max-tokens 128 \
  --temperature 0 \
  --seed 42 \
  --storage-device none
```

---

## 6. Concrete Architectural Path to 50 tok/s

The observed request currently measures **11.019 tok/s** end to end; its zero-host-gap ceiling is **48.440 tok/s**. At the observed output yield, reaching 50 allows 47.407 ms/cycle, versus the 48.934 ms/cycle zero-gap residual. Reaching the goal therefore requires hiding/reducing almost all measured host-step gaps and reducing the residual by another ~3.1%. The measurements do not establish that prefill scratch can be reclaimed, that additional cache fits the guard, or that read-ahead alone closes the gap. Treat cache/streaming and adaptive verification width as hypotheses to test against complete-cycle latency, exact output parity, resource limits and sampled-correctness requirements:

### Next tests
- Keep cache fixed at the guarded 9,200 MiB configuration: the 10,500 MiB trial failed readiness, and memory-pressure warnings were present at 9,200 MiB.
- First derive and measure a safe adaptive verification width against the current DFlash and target-only controls. The open spec task requires choosing before candidate draws unless an exact joint proposal/stopping-law derivation supports another policy. Record complete-cycle timing and exact greedy parity; sampled correctness remains a separate gate.
- For storage/prefetch changes, measure trace-off A/B/A request throughput and collect separately scoped ExpertStore bytes, system-wide device bytes, and readiness/pressure. Do not turn predicted cache-hit changes, logical read bytes, or contained host waits into a speed claim without an end-to-end result.
- The old reclaim-prefill-arena and two-layer-lookahead ideas are unvalidated proposals. In particular, the asserted cache-hit increase, halving of demand reads, and elimination of late predictions have not been demonstrated and must not guide implementation as facts.

### Lever 3: Update Receipt File After Every Win
- Remember the standing user directive:
  *"After every token jump (that you think is an improvement I need you to write it to a file `/tmp/tokenspeed.txt` so that I can check that ifle to see current tg/s? ok? keep going"*
- Append every measured speed jump directly to `/tmp/tokenspeed.txt`.
