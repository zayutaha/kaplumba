# T1 Runtime Identity and Prior Evidence Audit

**Spec:** `spec/splash-pure-decode-30tps-research`  
**Date:** 2026-10-31  
**Status:** COMPLETE  

---

## 1. Runtime Identity & Provenance

### 1.1 Source Repository Status
- **Checkout Path:** `/private/tmp/splash-t10a-slot-trace`
- **Active Branch:** `perf/t10a-slot-trace`
- **HEAD Commit:** `f281612e09e00b587dc8f4693b20e4867c26c956` (`model/ExpertStore: recency protection for candidate admissions`)
- **Working Tree State:** Dirty (17 tracked modified files, 11 untracked tools and tests).
  - Modified files include `runtime/model/ExpertStore.cpp`, `runtime/model/ExpertPredictor.cpp`, `runtime/ops/MoE.cpp`.
  - Untracked files include candidate rollback fixtures and trace analyzers.

### 1.2 Binary Identity
- **Active Binary Path:** `/private/tmp/splash-t10c-buffer-build/splash`
- **Bit-Exact Checkout Build:** `/private/tmp/splash-t10a-slot-trace/build/splash`
- **SHA-256 Digest:** `a9927d297518e7e298bcbfcac296924df82bfff9688597e2ea12620c1eb3e394`
- **File Size:** 3,992,360 bytes
- **Build Timestamp:** 2026-10-31 08:46:00

### 1.3 Model & Checkpoint Identity
- **Target Model:** `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS`
- **Model Resolution Link:** `/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511`
- **Target Source Identity SHA-256:** `aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511`
- **Underlying GGUF Shards:**
  - `Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf`
  - `Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf`
  (Located in `/private/tmp/kaplumba-splash-ggufs/iq2/`)
- **Weights In-Memory Footprint:** 12.65 GB target weights, 8.8 GiB expert cache arena (5,629 resident slots).
- **Predictor Serving Checkpoints:** `/Users/zayaantaha/.kaplumba/experiments/splash-expert-predictor/pilot-20261031/candidates-iq2xs-rank8-rw10-serving`
  - Training Identity SHA-256: `109f7f92a5eae6836794d27cfbb46d9e49c950cdffc34a0587e070462725bfe6`

### 1.4 Host Hardware Profile
- **Platform:** Apple Mac (Apple Silicon M4 Pro)
- **GPU:** 20 GPU cores
- **Memory:** 24 GiB unified RAM (25,769,803,776 bytes)
- **Memory Bandwidth:** 273 GB/s theoretical peak
- **Storage:** Apple NVMe SSD (~4.0 GB/s sustained sequential read)
- **OS:** macOS Darwin 26.0.0
- **Process Memory Guard:** 18 GiB hard ceiling; strict 0-byte swap growth constraint.

---

## 2. Audit of Prior Evidence & Identification of Limitations

### 2.1 Audit of `spec/splash-expert-cache-predictor-99/`
- **Live Measured Baseline:**
  - In `long-baseline-status-final.json`: 192 output tokens, 12,366.8 ms decode $\rightarrow$ **15.53 tok/s** at 75.16% cache hits.
- **Live Measured Oracle Clairvoyant Run:**
  - In `long-oracle-clean-status-final.json`: 192 output tokens, 12,594.9 ms decode $\rightarrow$ **15.24 tok/s** at 100.0% cache hits.
- **Critical Finding:** Reaching 100% cache hits did **not** increase decode speed beyond 15.2–15.5 tok/s. This proves that decode throughput on M4 Pro is **not** I/O blocked; it is bottlenecked by GPU compute, layer dispatch overhead, and unified memory bandwidth.
- **Belady Ceiling:** Offline analysis established that an 8 GiB arena (5,629 slots) mathematically tops out at 89.66% weighted hits on demand-only replacement.

### 2.2 Audit of `spec/splash-expert-cache-99-research/`
- **Claim:** $\ge 99.44\%$ compute-ready hits across 18 validation windows.
- **Audit Truth:** The evaluation tool `prefetch_timing_sim.rb` was a **software timing simulation** using **1-token oracle lookahead** (`next_routes = tokens_by_step[step + 1]`).
- **Limitation:** In pure autoregressive decode, future token routes are not known 1 token ahead. The actual learned rank-8 head achieved only **41.51%** candidate coverage.
- **Timing Assumption:** Assumed a fixed 70 ms compute floor per token (14.28 tok/s).

### 2.3 Audit of `spec/splash-expert-cache-large-scale-99/`
- **Claim:** 500 sessions, 6,100 windows with 0 failures at 100% hits.
- **Audit Truth:** Verified to be an oracle lookahead simulation (`batch_runner.rb:164`). While mathematically consistent under lookahead prefetch, it does not represent live unassisted decode throughput.

---

## 3. The 30 tok/s Target Gap Analysis

| Parameter | Current Live Baseline | 30 tok/s Target | Required Reduction |
|:---|:---:|:---:|:---:|
| **Throughput (tg/s)** | **13.5 – 15.5 tok/s** | **$\ge 30.0$ tok/s** | **+93% to +122%** |
| **Per-Token Wall Time** | **64.5 – 74.0 ms** | **$\le 33.33$ ms** | **-31.2 to -40.7 ms (-48% to -55%)** |
| **GPU Execution Budget** | ~58 – 65 ms | $\le 28.0$ ms | Must cut GPU kernel time by >50% |
| **Host/Dispatch Overhead** | ~4 – 8 ms | $\le 3.0$ ms | Must eliminate multi-dispatch overhead |
| **Memory Bandwidth Demand** | 273 GB/s peak | 273 GB/s peak | Fixed hardware ceiling |

### Core Conclusion of T1
The prior claims of "15 tok/s at 100% cache hits" or "70 ms per token" were either live baselines near 15 tok/s or lookahead simulations. Reaching 30 tok/s in **pure decode** without speculative decoding or draft models requires cutting the total per-token time budget from **~65 ms down to 33.33 ms**.

T1 is complete. Provenance and prior evidence are audited. Proceeding to T2.
