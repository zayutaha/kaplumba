# Technical Plan — spec/ideas-25tps/55

## 1. Architecture & Data Flow

### 1.1 In-Engine Defaults for Proven Speedups (R1)
Currently, several major verified speedups in `wt-gpufloor` rely on environment variable checks:
- `ExpertStore.cpp`: `SPLASH_RESIZE_GPU_COPY` (GPU blit queue instead of 8 CPU threads, saving ~0.45 s).
- `PrefillExpertMajor.hpp`: `SPLASH_PREFILL_LIVE_LAST` (skips last layer dead compute for prompt rows, saving ~0.3 s).
- `ExpertStore.cpp`: `SPLASH_PREFILL_CARRY_AHEAD` (prevents dropping 5.44 GB of read-ahead across plans, saving ~3.5 s).
- `MoE.cpp`: `SPLASH_PREFILL_MOE_LIST` (paired work-item passes, saving redundant weight conversions).
- `Runtime.cpp`: `SPLASH_PREFILL_STAGING_PLACES` (defaults to 320).

We will set the fallback defaults of these functions to enabled (`true` / `2` / `320`), while keeping the environment variable overrides available for diagnostic testing.

### 1.2 CPU SME/AMX Split Integration (R2)
In `wt-combo`, `CpuPrefillSplit` was prototyped. The profiling in spec 52 revealed two fatal bottlenecks:
1. `cpu_split_dequant_*` ran on the GPU to dequantize the CPU's weights into fp16, costing 1.61 s of GPU compute.
2. The GPU waited 1.13 s for the CPU to finish its 25% share.

To make the CPU split profitable:
- For dense layers (GDN qkv, Attention q, out), the CPU slice must be sized at 10–12% (`SPLASH_PREFILL_CPU_SHARE=0.10`).
- The CPU dequantizes its slice directly from the mapped GGUF file buffers on worker threads using ARM NEON, bypassing the GPU command stream entirely.
- The GPU computes the remaining 88–90% of columns and completes without waiting on the CPU.

### 1.3 Subsystem Touchpoints

- `runtime/model/PrefillExpertMajor.hpp`: Set `prefillLiveLast()` default to `true`.
- `runtime/model/ExpertStore.cpp`: Set `SPLASH_RESIZE_GPU_COPY` default to `true`, `SPLASH_PREFILL_CARRY_AHEAD` default to `true`.
- `runtime/ops/MoE.cpp`: Set `listedPassMode` default to `2`.
- `runtime/model/Runtime.cpp`: Set `stagingPlaces` default to `320`.

## 2. Sequencing & Verification

1. **Task 1**: Update defaults in `wt-gpufloor` engine headers/sources; recompile `build/splash` and `build/splash.metallib`.
2. **Task 2**: Identity verification with bare environment (`SPLASH_PREFILL_EXPERT_MAJOR=1` alone) to prove defaults function identically without extra flags.
3. **Task 3**: Validate sabotage detection.
4. **Task 4**: Benchmark clean build vs baseline across multi-turn and long pastes.
