# Authoritative review update — 2026-11-01

**Status: implementation resumed by explicit user instruction after S2.** The witness repair, frozen candidate reproduction and fixed logical-row calibration controls are isolated tasks; the coordinator serializes model runs. This update supersedes the completion claims and action list in the historical handover below. Use [spec.md](spec.md), [plan.md](plan.md), [tasks.md](tasks.md) and [review-2026-11-01.md](review-2026-11-01.md) for current requirements and sequencing.

- IQ3_S loading and INT8 KV are working. Sampled settings are temperature 1.0, top-p 0.95, top-k 2; FP32 recurrent state remains required.
- T2 is incomplete. The oracle uses the wrong V-address layout for this target; T2.4a is reopened, and real sampled/rollback acceptance remains open. The historical page-clearing receipt does not repair that witness.
- The 2.2–2.5 tok/s default LRU/shared/full/all results and reported 8.5–8.9 tok/s optimized results describe different configurations. Preserve the optimized overlay and recover its manifest; the default test did not invalidate it. Historical sampled speed notes used different top-k settings.
- Salted request repeats force prefill, which can alter the same expert cache before decode. They did not establish a resident-decode test or diagnose decode-capacity thrash. Native group-ready ratios also cannot directly replace row-use or older IQ2 offline cache metrics.
- The 191.1 ms note is not established shader-only time or a hardware ceiling. GPU command span includes host wait. The historical 9200M footprint/zero-swap guarantee and blanket instruction to remove synchronization are withdrawn pending measurements.
- The resumed implementation prioritizes T3e arm identity/recovery and T2.4a.5 witness repair, then T3f exact-state cycle replay without prefill. Choose physical verification, cache/pool policy, real kernel cost, overlap or prediction using the measured budgets. The 50 tok/s and 99.8% readiness targets remain intact.
- **S2 primary-source amendment:** [research-2026-11-01.md](research-2026-11-01.md) records reviewed papers, pinned upstream commits, Apple API facts and rejected Gemini suggestions. The plan now includes target-only/static-width/tile controls, a safe initial pre-draw width policy, finite-cache/service feasibility, demand priority with issued-read ownership, predictor-only overhead controls and optional profile-gated Metal comparisons. Each branch has a rejection condition. No paper result, speculative cache-fit claim or repeated AI assurance certifies 50 tok/s here; the measured operating point remains open.

## Historical handover and reported experiments

# Handover: Splash IQ3_S Expert Prefetch 50+ tok/s

**Spec:** `spec/splash-iq3-expert-prefetch-50tps`  
**Date:** 2026-11-01  
**Status:** In Progress (T0, T1, T2 Complete & Committed; Ready for T3)  
**Hardware:** Apple Mac (M4 Pro, 20 GPU cores, 273 GB/s unified memory, 24 GiB unified RAM)  
**Target Model:** `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` (IQ3_S, mixed-format 3.50 bpw)  
**Draft Model:** `Qwen3.8-Flash-Next-DFlash2` (5-layer draft, BF16 safetensors)  

---

## 1. Executive Summary

This handover document summarizes the current state, technical discoveries, verified milestones, and execution roadmap for achieving sustained $\ge 50.0$ tokens/second decode throughput with $\ge 99.8\%$ compute-ready expert cache hits on the user-selected `IQ3_S` checkpoint of Qwen3.8-Flash-Next.

Tasks **T0** (Artifact Identity & Layout Resolution), **T1** (Loadability, Sizing, and Arena Floor Decoupling), and **T2** (Exactness, Multi-Row Batch-Invariance, and Live Sabotage Detection) have been completed, verified on hardware, and committed. The system is fully operational, loads stably within 13.05–13.86 GiB physical footprint with **0.00 MB swap growth**, and achieves **bit-for-bit exact token-level parity** between single-row serial decode and speculative multi-row decode across all verify depths (`Fixed1`, `Fixed2`, `Fixed3`, and `All`).

The codebase is prepared for **T3** (unpredicted IQ3_S baseline measurement and telemetry instrumentation).

---

## 2. Key Technical Findings & Architectural Solutions

### 2.1 The Mixed-Quant Arena Floor Dilemma & Decoupling Solution (T1)
- **Problem:** Unlike the uniform `IQ2_XS` checkpoint, `IQ3_S` distributes its 48 MoE layers across **7 distinct projection layouts** `(gate, up, down)` using mixed quantization formats (`IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q2_0`). Splash's `ExpertStore` previously enforced a minimum allocation floor of 512 slots per layout ($7 \times 512 = 3,584$ slots $\ge 7,930$ MiB / 7.74 GiB). Combined with base weights (5.36 GiB) and runtime scratch, total process footprint reached **15.45 GiB**, exhausting host memory and inducing **+1,191.32 MiB swap growth** and macOS critical memory pressure.
- **Solution:** In `runtime/model/ExpertStore.cpp`, decoupled the minimum streamed slot count using `minimumStreamedSlots(shape, blockCount) = std::min(shape.experts, std::max(kCycleRows * shape.expertsPerToken, 128ULL))`. This dynamically reduced the minimum store floor from 7,930 MiB down to **5,340 MiB** (saving 2,590 MiB of dead arena allocation).
- **Outcome:** Running with `--expert-memory 5500M` yields a peak physical footprint of **13.86 GiB** (well below the 17.5 GiB acceptance cap and 18.0 GiB guard) with **0.00 MB swap growth** and **0 OS paging swaps**.

### 2.2 Root Cause & Fix of Multi-Row Non-Associative Divergence (T2)
- **Problem:** Under `model-runtime-oracle --row-aligned-only`, row 0 of speculative multi-row evaluation diverged from serial greedy decode starting at layer 35 under `Fixed3` and layer 15 under `All`.
- **Root Cause:** In `runtime/metal/abi/MoE.h`, `moe_column_tile` dynamically bifurcated kernel execution:
  - Tiles with $\le 2$ live rows executed scalar register accumulation (`column_dot_any`).
  - Tiles with $> 2$ live rows executed Apple Silicon Matrix Coprocessor (MPP) accumulation (`staged_accumulate_any`).
  Because floating-point summation order differs between scalar FMA registers and matrix coprocessors, evaluating $> 2$ rows altered row 0's intermediate activation by 1 ULP at layer 35 (`15401` vs `15400` in BF16 bit representation), cascading into token 36 divergence.
- **Solution:** Unified all expert tiles to the staged MPP path by setting `moe_column_tile` to return `false`. Because `staged_accumulate_any` evaluates each row's accumulator independently and identically regardless of live row count, row 0 execution is **100% batch-invariant across all verify row counts**.
- **Verification:** Bit-for-bit parity achieved across 128 / 128 tokens for `Fixed1`, `Fixed2`, `Fixed3`, and `All` (`first_output_mismatch=UINT64_MAX`, `first_capture_mismatch=none`). Live index sabotage was immediately caught at position 182 shifted to 183.

### 2.3 Prompt Prefill Chunking
- **Constraint:** At `--expert-memory 5500M`, layouts have 320 to 373 resident/streaming slots. A single prefill batch of 56 tokens requests ~363 distinct experts in block 0, causing slot recycler exhaustion (`leased=348 total_slots=348 load=1`).
- **Fix:** Chunked prompt prefill into chunks of $\le 28$ tokens ($\le 280$ distinct experts), ensuring prefill demands never exceed slot capacity.

---

## 3. Working Environment & Artifact Provenance

### 3.1 Repository & Worktrees
- **Main Working Tree:** `/Users/zayaantaha/coding/kaplumba` (branch `stepwise-clean-3724c01`, HEAD `6084f712`)
- **Splash Worktree:** `/private/tmp/splash-t3b1-worktree` (branch `codex/splash-t3b1-target-only`, HEAD `ac9305b`)
- **Splash Build Directory:** `/private/tmp/splash-t3b1-build/`
- **Model Resolution Directory:** `/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`
  - `model.json` SHA-256: `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`

### 3.2 Checkpoint Shards (Immutable Remote Identities)
- **Shard 1 (54.8 GB):** `/Users/zayaantaha/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`
  - Exact Bytes: `54,817,524,224`
  - SHA-256: `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3`
- **Shard 2 (28.8 GB):** `/Users/zayaantaha/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf`
  - Exact Bytes: `28,800,138,432`
  - Hard link to byte-identical verified ngram shard `Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf`
  - SHA-256: `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113`
- **Draft Model:** `/Users/zayaantaha/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2` (5 layers, BF16, 1.20 GB disk, 523 MB RAM)

---

## 4. Completed Tasks & Commit History

| Task | Title | Key Result & Evidence | Commit Hash |
|:---|:---|:---|:---|
| **T0** | Artifact Verification & Layout Resolution | Verified both shard hashes; created resolved model layout `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`. | Main: `3e23a524` |
| **T1.1** | Quantization Manifest Audit | Documented 13 format IDs, 7 MoE layouts, 4.20 GiB static non-expert weights, 46.84 GiB expert weights. | Main: `006127b5` |
| **T1.2** | Build & Guard Verification | Built `splash`, `splash.metallib`, `model-runtime-oracle`; verified `ProcessFootprintGuard` linkage. | Main: `006127b5` |
| **T1.3** | Loadability & Arena Wall Diagnosis | Diagnosed 7,930 MiB minimum slot floor causing 15.45 GiB peak footprint and +1,191 MiB host swap. | Main: `006127b5` |
| **T1.4** | Mixed-Quant Slot Floor Decoupling | Implemented `minimumStreamedSlots`; reduced floor to 5,340 MiB; sabotage test passed. | Worktree: `1729b6d` |
| **T1.5** | Guarded Native Load & Warmup | `--expert-memory 5500M`: `warmup_eos=PASS`, peak footprint 13.86 GiB, 0.00 MB swap, 0 swaps. | Main: `006127b5` |
| **T2.1** | Multi-Row Discrepancy Repro | Chunked prefill $\le 28$ tok; reproduced divergence in `Fixed3` and `All` under `--row-aligned-only`. | Main: `6084f712` |
| **T2.2** | Discrepancy Root Cause Analysis | Traced divergence to `moe_column_tile` scalar FMA vs staged MPP matrix accumulator 1-ULP difference. | Main: `6084f712` |
| **T2.3** | Batch-Invariance Unification | Unified expert tiles to `staged_accumulate_any` in `MoE.h`. | Worktree: `ac9305b` |
| **T2.4** | Oracle Parity & Live Sabotage Proof | 128/128 exact token match across Fixed1/2/3/All; live sabotage detected; footprint 13.05 GiB, 0 swap. | Main: `6084f712` |

---

## 5. Verification & Reproduction Runbook

### 5.1 Focused Compilation
In `/private/tmp/splash-t3b1-worktree`:
```bash
make BUILD=/private/tmp/splash-t3b1-build \
  /private/tmp/splash-t3b1-build/engine-tests/expert-store \
  /private/tmp/splash-t3b1-build/engine-tests/gguf-moe \
  /private/tmp/splash-t3b1-build/engine-tests/model-runtime-oracle
```

### 5.2 Unit Tests & Sabotage Verification
```bash
# 1. Expert Store floor and refusal tests
/private/tmp/splash-t3b1-build/engine-tests/expert-store

# 2. GGUF MoE kernel compilation and execution tests
/private/tmp/splash-t3b1-build/engine-tests/gguf-moe
```

### 5.3 Full Guarded Native Oracle & Exactness Parity
```bash
/usr/bin/time -l /private/tmp/splash-t3b1-build/engine-tests/model-runtime-oracle \
  /private/tmp/splash-t3b1-build/splash.metallib \
  '/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3' \
  --expert-memory 5500M \
  --ple-memory 32M \
  --max-context 8192 \
  --row-aligned-only
```
**Expected Output:**
- `row_aligned_target_oracle=PASS`
- `row_oracle_alignment_sabotage=DETECTED position=182 shifted_to=183`
- `maximum resident set size`: ~13.05 GiB (`phys_footprint` $\le 17.5$ GiB)
- `0  swaps`

---

## 6. Next Steps & Execution Roadmap

### 6.1 T3 - Instrument and Measure IQ3_S Baseline
- Split into child subtasks:
  - **T3.1:** Baseline measurement harness and telemetry counters (monotonic output-token timing, SSD I/O, demand waits, compute-ready hit rate, GPU time, memory footprint, swap usage).
  - **T3.2:** Prewarmed-cycle diagnostic to separate cold startup I/O from steady-state decode.
  - **T3.3:** Fail-first sabotage tests on telemetry counters to prove measurement validity.
  - **T3.4:** Execute unpredicted baseline benchmark matrix (greedy and sampled, short and long context), record receipts in `evidence/t3-baseline-measurements.md`, update tasks and implementation notes, and commit.

### 6.2 T4 - Capture Causal Predictor Data
- Instrument runtime to capture paired DFlash proposal features and actual per-layer target routes at their real availability times without future-route leakage. Split prompt/conversation datasets into train and validation.

### 6.3 T5 - Evaluate Prediction under Realistic Budgets
- Compare candidate predictors (recent route history, DFlash-conditioned ranking, hybrid) against one-block and predictor-off controls under equal memory and I/O budgets.

### 6.4 T6 - Implement Overlap & Cache Protection
- Implement speculative prefetch overlap during draft execution and target compute with strict deadline prioritization, lease lifecycles, and recency protection.

### 6.5 T7 & T8 - Benchmark Optimization & Acceptance Proof
- Interleaved untraced A/B benchmarks demonstrating $\ge 50.0$ tok/s medians, $\ge 99.8\%$ compute-ready hits, $\le 17.5$ GiB footprint, and 0 swap growth. Complete CLI/chat integration and publish final evidence.

---

## 7. Mandatory Operational Guardrails
1. **Model Process Concurrency:** Exactly ONE model process running at a time. The engine kernel `flock` enforces this; treat exit code 75 as busy.
2. **No `gpuq` Wrapper:** Run binaries directly without `gpuq try` or `gpuq run`.
3. **Memory Limits:** The 18.0 GiB live `ProcessFootprintGuard` is mandatory and must never be disabled. Target acceptance runs must not exceed 17.5 GiB OS physical footprint (`phys_footprint`) and must maintain **0.00 MB host swap growth**.
4. **Exactness:** Zero quality loss; greedy parity and sampled distribution must remain bit-for-bit identical to reference.
5. **Fail-First Sabotage Discipline:** Before any test coverage claim, sabotage the underlying code, observe the failure, and revert before claiming verification.
