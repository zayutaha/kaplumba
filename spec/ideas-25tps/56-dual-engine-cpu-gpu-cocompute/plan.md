# Plan — spec/ideas-25tps/56

## Architecture and Data Flow

```text
[Incoming Prompt Tokens (Rows M ≥ 512)]
                   │
                   ▼
       ┌───────────────────────┐
       │ Dense Linear Dispatch │
       │  (N columns total)    │
       └───────────┬───────────┘
                   │
       ┌───────────┴──────────────────────────┐
       ▼ (88% columns)                        ▼ (12% columns)
┌──────────────────────────────┐       ┌──────────────────────────────┐
│       GPU Metal Pipeline     │       │     CPU SME Coprocessor      │
│  - gguf_prefill_* kernels    │       │  - Accelerate cblas_sgemm    │
│  - 7.7 TFLOPS peak           │       │  - 3.2 TFLOPS peak           │
│  - Outputs into GPU buffer   │       │  - Outputs into Shared buffer│
└──────────────┬───────────────┘       └──────────────┬───────────────┘
               │                                      │
               └───────────────────┬──────────────────┘
                                   ▼
                       [Fused Layer Activation]
```

### Module Touchpoints

1. **`runtime/ops/CpuPrefillSplit.{hpp,cpp}`**:
   - Manages pre-allocated 128 MB `MTLResourceStorageModeShared` scratch buffer.
   - Schedules CPU blockwise GEMM via `cblas_sgemm` across 2 worker threads (saturating the 2 SME clusters on M4 Pro without overloading host cores).
   - Monitors execution latency; triggers fallback flag if CPU lags GPU by >5 ms.

2. **`runtime/ops/LinearGguf.cpp`**:
   - Checks qualifying dense layers (`M >= 512`, `N >= 1024`, `EpNone` or `EpResidual`).
   - Computes column partition: `gpuCols = floor(N * 0.88 / 64) * 64`, `cpuCols = N - gpuCols`.
   - Submits GPU command buffer for leading columns while enqueuing CPU task for trailing columns.

3. **`runtime/model/Runtime.cpp` & `RuntimeResources.mm`**:
   - Pre-allocates fixed 128 MB shared buffer on initialization.
   - Cleans up cleanly on destruction.

### Sequencing and Dependencies

1. **Task 1**: Port and integrate `CpuPrefillSplit` with fixed 12% split and pre-allocated shared buffer into `wt-gpufloor`.
2. **Task 2**: Clean build & 4/4 exact greedy token identity test with `ident.py`.
3. **Task 3**: Deliberate sabotage test (corrupt CPU output slice by 1 epsilon and confirm 100% test failure per AGENTS.md §3.4).
4. **Task 4**: Interleaved ABAB benchmark comparing baseline (pure GPU 12.55 s) vs Dual-Engine (CPU+GPU) on 4.7k and 7.2k prompts, measuring TTFT, throughput, and memory footprint.

### Risks and Fallbacks

- **Risk**: CPU GEMM taking longer than GPU slice due to OS scheduling.
  - **Mitigation**: 12% slice requires only ~38% of the GPU compute time window. If CPU duration ever exceeds GPU duration by >5 ms, dynamic fallback to pure GPU engages immediately.
- **Risk**: Memory footprint exceeding 15.4 GiB.
  - **Mitigation**: Fixed 128 MB buffer allocated via `mmap` / `MTLResourceStorageModeShared` at startup; no dynamic heap allocations.

### Requirement Mapping

- R1 (Dense only) $\to$ Task 1 (`LinearGguf.cpp`)
- R2 (12% split) $\to$ Task 1 (`CpuPrefillSplit.cpp`)
- R3 (Zero GPU dequant penalty) $\to$ Task 1 (`CpuPrefillSplit.cpp`)
- R4 (128 MB pre-allocation) $\to$ Task 1 (`RuntimeResources.mm`)
- R5 (Automatic fallback) $\to$ Task 1 (`CpuPrefillSplit.cpp`)
- R6 (Sabotage & Benchmarking) $\to$ Task 2, 3, 4
