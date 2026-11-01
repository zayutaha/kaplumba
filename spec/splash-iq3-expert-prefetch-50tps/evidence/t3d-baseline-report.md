# T3d Fresh Chat Baseline Matrix Report

**Date:** 2026-11-01  
**Model:** `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S`  
**Resolved Root:** `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`  
**Binary:** `/private/tmp/splash-t24a41-build/splash` (Splash commit `7149245`)  
**Server Flags:** `--port 18765 --max-context 8192 --expert-memory 5500M --ple-memory 32M --kv-format int8 --state-format fp32 --verify-rows all --no-webui`  
**Campaign File:** `spec/splash-iq3-expert-prefetch-50tps/evidence/t3d-baseline-campaign.jsonl`

---

## 1. Resource and Environmental Accounting

- **Host Hardware:** Apple M4 Pro (20 GPU cores, 24 GiB unified memory, 273 GB/s peak bandwidth, internal SSD AP0512Z `disk0`).
- **Memory Footprint:** Peak physical footprint ~13.8 GiB (well under the 17.5 GiB cap and live 18.0 GiB `ProcessFootprintGuard`).
- **Host Swap Usage:**
  - Before matrix: `total = 3072.00M used = 2737.50M free = 334.50M`
  - After matrix: `total = 3072.00M used = 2607.81M free = 464.19M`
  - Net swap delta: **−129.69 MB** (Zero swap growth gate strictly satisfied; macOS compressor released pages).

---

## 2. Complete 12-Run Execution Matrix

| Replicate ID | Workload | Mode | Prompt Tok | Compl Tok | TTFT (ms) | Gen Time (s) | Decode Tok/s | disk0 Read Delta (GB; system-wide) | Raw SSE SHA-256 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `t3d-short-greedy-uninstrumented` | Short (83 tok) | Greedy | 83 | 128 | 2,810.2 | 51.41 | **2.49** | N/A | `21bfa99b...` |
| `t3d-short-greedy-instrumented` | Short (83 tok) | Greedy | 83 | 128 | 2,926.5 | 51.78 | **2.47** | 144.17 | `9e54a3be...` |
| `t3d-short-sampled-uninstrumented` | Short (83 tok) | Sampled | 83 | 128 | 2,851.4 | 70.82 | **1.81** | N/A | `0bb7f9c2...` |
| `t3d-short-sampled-instrumented` | Short (83 tok) | Sampled | 83 | 128 | 3,249.0 | 68.04 | **1.88** | 167.33 | `9ca31a06...` |
| `t3d-medium-greedy-uninstrumented` | Medium (901 tok) | Greedy | 901 | 128 | 134,132.1 | 65.98 | **1.94** | N/A | `7c708170...` |
| `t3d-medium-greedy-instrumented` | Medium (901 tok) | Greedy | 901 | 128 | 990.0* | 68.80 | **1.86** | 180.49 | `f1a8eec7...` |
| `t3d-medium-sampled-uninstrumented`| Medium (901 tok) | Sampled | 901 | 128 | 933.0* | 68.08 | **1.88** | N/A | `6f712f51...` |
| `t3d-medium-sampled-instrumented` | Medium (901 tok) | Sampled | 901 | 128 | 1,057.3* | 67.33 | **1.90** | 180.51 | `ec2c32cf...` |
| `t3d-long-greedy-uninstrumented` | Long (1,546 tok) | Greedy | 1546 | 128 | 228,605.6 | 61.95 | **2.07** | N/A | `62599977...` |
| `t3d-long-greedy-instrumented` | Long (1,546 tok) | Greedy | 1546 | 128 | 1,811.1* | 60.10 | **2.13** | 169.19 | `4630a91a...` |
| `t3d-long-sampled-uninstrumented` | Long (1,546 tok) | Sampled | 1546 | 128 | 1,755.0* | 53.94 | **2.37** | N/A | `e5c44116...` |
| `t3d-long-sampled-instrumented` | Long (1,546 tok) | Sampled | 1546 | 128 | 1,754.8* | 53.99 | **2.37** | 153.36 | `f401cca2...` |

*\*Note on TTFT:* Runs marked with `*` hit the server's KV prefix cache on prompt tokens (e.g. 896 tokens cached on Medium, 1,536 tokens cached on Long), dropping TTFT from ~134–228 s to 0.9–1.8 s.

---

## 3. Results and Evidence Limits

- The 12 runs measured **1.81–2.49 output tok/s** with `--expert-memory 5500M`, INT8 KV, FP32 state and `--verify-rows all`. Historical sampled settings were temperature 0.7, top-k 20, top-p 0.8; these differ from the user's current acceptance settings (temperature 1.0, top-k 2, top-p 0.95).
- The six instrumented request-wide deltas are **144.17–180.51 GB** on the whole internal disk. They include prefill, background/kernel activity and non-atomic sample boundaries; they are not process-attributed expert bytes. The corresponding first-output-to-completion interval deltas are 137.26, 160.60, 178.18, 178.03, 164.83 and 148.98 GB, also whole-device observations. The counter cannot establish that the model caused these reads.
- From the uninstrumented SSE receipts, output tokens/cycle were 2.46–3.28, while accepted draft tokens/cycle were only 1.46–2.26. The earlier summary that called 2.5–3.2 “accepted tokens/cycle” was incorrect.
- These receipts contain no native per-cycle GPU timings, no decode trace, no `/status` before/after counters, and no request-attributed SSD measurements. Therefore the prior claims of 131 ms p95 host-step stall, 191.1 ms IQ3_S GPU compute/cycle, and a 60–75 ms compute-only cycle are **unsupported** and must not be used to project throughput. A 2.5–3.2 output-token/cycle quotient from request wall time is about 1.07–1.48 seconds/cycle, not 60–75 ms.
- The one instrumented/uninstrumented pair per workload/mode differs by −4.11% to +4.27% in measured throughput. This small sample does not establish negligible observer overhead or a stable treatment effect.

The measurements establish a low-throughput baseline and simultaneous whole-device read activity. They do **not** yet show whether expert cache misses, GPU compute, draft verification or another factor dominates decode. T7.1 measures cold-versus-hot cache behavior with native status deltas and a fresh KV salt before choosing an optimization.

## 4. Conditional Bandwidth Bound

The mean decode-window device-counter delta is about **1.260 GB/output token**. If all of that activity were caused by the model, then 50 tok/s would require about **63 GB/s** of device reads. At an assumed 4 GB/s sustained SSD rate, staying within bandwidth would require no more than 80 MB/output, a 93.7% reduction from that observed counter delta. Since the counter includes background and kernel I/O, this is a conditional bound—not a measured model traffic floor or proof that cache alone is sufficient.
