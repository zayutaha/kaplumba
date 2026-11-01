# Engineering Handover: Splash IQ3_S 50+ tok/s Decode Optimization

**Repository:** `/Users/zayaantaha/coding/kaplumba`  
**Active Worktree:** `/private/tmp/splash-s2-integrated` (branch `experiment/s2-integrated`)  
**Production Binary:** `/private/tmp/splash-s2-integrated-build/splash`  
**Spec Reference:** `spec/splash-iq3-expert-prefetch-50tps/`  
**Date:** 2026-11-01 (native high-cache measurements added; see T7.3e evidence)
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

| Stage | Commit / Flag Configuration | Throughput | Reported Timing Scope | Reported Yield | Interpretation / Notes |
|:---|:---|:---|:---|:---|:---|
| **Baseline** | Default cold single-pool streaming | **1.81 – 2.49 tok/s** | ~1,300 ms | 2.5 tok/cycle | Demand SSD reads stall host steps (~131 ms p95 stall per layer) |
| **Stage 1** | Isolated layer pools + ARC cache policy | **6.68 tok/s** | ~550 ms | 3.7 tok/cycle | 3,792 expert slots allocated in 7.6 GB |
| **Stage 2** | Removed 96 redundant host steps / barriers | **8.90 tok/s** | ~420 ms | 3.8 tok/cycle | Clean execution, TTFT 8.5 s (cold) |
| **Stage 6** | Fused Gate+Up staged tile (captured with OS page-cache mode) | **8.50 tok/s** | GPU cycle: 191 ms | 3.8 tok/cycle | GPU cycle dropped from 267.6 ms to 191.1 ms (28% GPU speedup); this historical bundled result does not establish a benefit from page caching. T7.3v later measured `F_NOCACHE` faster on the current profile. |
| **Stage 7** | Target-only greedy + Speculative read-ahead disabled | **8.02 tok/s** | ~125 ms / tok | 1.0 tok/cycle | 0 prefetch waste bytes |
| **Stage 8** | Overlap execution + ARC + 9200M expert-memory | **8.56 tok/s** | ~117 ms / tok | 1.0 tok/cycle | 80.0% hit rate, 86 slots/block, peak memory 15.78 GiB |
| **Stage 9** | DFlash true `fixed3` verify width | **9.68 tok/s** | ~290 ms / cycle | 64.0% (2.8 tok/cycle) | True fixed row caps |
| **Stage 10** | DFlash adaptive `auto` verify budget | **10.33 tok/s** | ~251 ms / cycle | 82.7% (2.8 tok/cycle) | p50 ITL 92.8 ms |
| **Stage 11** | Selective router-guided prefetch `bounded:2` | **10.82 tok/s** | ~251 ms / cycle | 82.7% (2.8 tok/cycle) | Removed recentRouted & unnormalized score pollution |
| **Stage 12** | Calibrated DFlash priors + refit 8 cycles | **11.06 tok/s** | `last_gpu_ms`: 56.4 ms (one command) | ~2.8 output/cycle in status | The command span is not a complete cycle or shader-only time; no 35–50 tok/s GPU claim follows. |
| **Stage 13** | Layer 47 $\to$ Layer 0 cross-cycle prefetch + `bounded:1` | **11.12 tok/s** | `last_gpu_ms`: 56.6 ms (one command) | ~2.8 output/cycle in status | Historical SSE receipt; no native cycle trace or binary hash. A later paired native trace of this source emitted 11 block-0 plans over 51 cycles, and only 1 of 10 candidates appeared in the next cycle's block-0 routes; the claimed eliminated start-of-cycle stall is unproven. |
| **Stage 14** | `bounded:4` and `limit:4` (experimental) | **5.90 tok/s** | ~450 ms/cycle (reported) | 75.3% (~2.8 output/cycle) | Negative run: 15.4 GB unused ExpertStore source reads and high resume waits; physical queue contention was not isolated. |
| **Stage 15** | Wide verify prior test | **10.075 tok/s** (warm receipt) | `last_gpu_ms`: 56.5 ms (one command) | ~2.8 output/cycle reported | The warm SSE receipt is not a full-cycle trace; current high-cache native reproductions measure 5.08–9.01 tok/s with memory warning. |

---

## 3. Mathematical Attribution & Bottleneck Analysis

### 3.1 A Last GPU Command Is Not a Decode-Cycle Rate
The historical `last_gpu_ms=56.4` value is one last-command span, not the complete repeated decode cycle and not a shader-only measurement. The 9.2 GiB native-traced reproduction emitted 128 IDs over 43 complete cycles and 15.835 seconds of summed cycle wall (8.08 tok/s); median/p95 cycle wall was 379/622 ms. At 2.977 output IDs per cycle, 50 tok/s requires a mean complete cycle no longer than 59.54 ms. The 56.4 ms last-command observation cannot be multiplied by the average output yield to claim 49.6 tok/s.

### 3.2 Measured High-Cache Read Volume
In the same 9.2 GiB reproduction, ExpertStore counters recorded 42.24 GB of expert-source reads for 128 outputs: 38.07 GB demand and 4.17 GB prefetch. A whole-device `disk0` counter recorded 43.05 GB system-wide reads during the request (41.92 GB from first output through completion). The physical counter includes background and kernel I/O, including swap, and is not process-attributed; its close agreement with ExpertStore bytes indicates expert streaming is the main read source in this run without proving every physical byte belongs to the model.

The complete-cycle trace contained 13.02 seconds of host waits in 15.81 seconds of GPU-command spans (82.3%). These counters overlap; they do not split shader time. The server was in `memory_pressure=warning`, and the one-request rate was 8.08 tok/s. At 330 MB of expert-source bytes per output, 50 tok/s would require about 16.5 GB/s at unchanged read volume. At the observed 2.64 GB/s whole-device rate, source bytes per output must fall by about 84%; even at 5 GB/s sustained, they must fall by about 70%. This is a byte budget, not a measured maximum SSD specification.

### 3.3 The Core Failure of Aggressive Prefetch (`bounded:4`)
- When `readAheadPolicy.maxSpeculativeGroups` was raised to 4 (Stage 14):
  - ExpertStore speculative prefetch source reads reached **30.77 GB**, of which **15.45 GB was unused**.
  - `resume_ms.total` exploded from **380 ms to 8,424 ms** (max single resume stall: 581 ms).
  - Throughput was **5.9 tok/s** in that run. The source-byte and resume counters are consistent with over-prefetching, but physical queue contention was not isolated as the cause.
  - Keep `bounded:1` as the current measured control. Do not claim a particular SSD queue mechanism without a matched device-counter experiment.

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
   - At block 47, the code may issue a background Layer 0 read from nonresident entries in `recentRouted[0]`.
   - Paired native traces show this was not a dependable fix: block-0 plans occurred in 11/51 decode cycles and only 1/10 candidates was routed in the following cycle. It does not eliminate the start-of-cycle demand stall. See `evidence/t5a2-route-capture/report.md` and `evidence/t5a2-paired-128/`.

4. **`48c38bc` - runtime/model: elevate SsdReaders to USER_INTERACTIVE and enable F_RDAHEAD on page-cache sources**
   - Elevated worker thread QoS from `QOS_CLASS_USER_INITIATED` to `QOS_CLASS_USER_INTERACTIVE` in `SsdReaders.cpp:245`, ensuring worker threads run on Apple M4 Performance cores.
   - Added `fcntl(file, F_RDAHEAD, 1)` in `WeightSource.cpp:55` when `SPLASH_WEIGHT_NOCACHE=0`, allowing the XNU kernel to prefetch unified buffer cache pages. A matched current-profile screen found the `=0` mode 7.0–7.5% slower than `=1`; the benchmark recipe below explicitly uses `=1` until a broader workload/resource test says otherwise.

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
SPLASH_WEIGHT_NOCACHE=1 \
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

## 6. Measured Route Toward 50 tok/s

The current 9.2 GiB candidate is far from the target: it read 42.24 GB of expert sources for 128 outputs, while its cache held 16.8% of routed experts by count and had a 77.2% routed-hit rate in the measured request. Raising cache memory alone is not yet a valid plan: the server reached Ready with `memory_pressure=warning` and swap growth on this 24 GiB host.

T7.3v corrects the prior launch assumption that page-cache mode (`SPLASH_WEIGHT_NOCACHE=0`) improves streamed reads. In serial 0/1/0/1 native-counter runs, warm medians were 10.434/11.168 tok/s; a matched 584-token natural-EOS run measured 10.706/11.511 tok/s. Output text matched, and adjacent expert host-step sums fell about 7.7% at `=1` while source-byte counts stayed similar. This is an approximately 7% improvement, not the 50 tok/s solution. The launch command above now pins `=1`; the page-cache rationale remains unproven on other prompts or resource states.

The first measurable target is demand bytes/output. At the observed whole-device rate, a 50 tok/s operating point requires about 52.8 MB of expert-source traffic per output (about 6.8 GB per 128 outputs), versus 330 MB/output now. A sustained 5 GB/s device rate would allow at most 100 MB/output (12.8 GB per 128 outputs), still requiring about 70% fewer bytes. These budgets assume the observed byte mix remains representative; they are not a throughput guarantee.

Next, capture causal per-layer routes, cache leases, and read readiness, then use the existing realistic service/cache model to test whether retention redistribution or prediction can reduce demand bytes by 70–84% without exceeding the live footprint/swap limits or changing output IDs. A wider prefetch policy alone cannot do this: in the service-timed request, 4.17 GB were speculative and 2.03 GB were unused, only about 4.8% of total ExpertStore bytes. Keep full-cycle native timing and device reads as separate measurements. No implementation has yet demonstrated 50 tok/s.

### Lever 3: Update Receipt File After Every Win
- Remember the standing user directive:
  *"After every token jump (that you think is an improvement I need you to write it to a file `/tmp/tokenspeed.txt` so that I can check that ifle to see current tg/s? ok? keep going"*
- Append every measured speed jump directly to `/tmp/tokenspeed.txt`.
