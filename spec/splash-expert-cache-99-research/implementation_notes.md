# Implementation Notes: Splash Expert Cache 99% Hit Rate Research and Implementation

## Environment Facts and Invariants

- **Host Hardware:** Apple Silicon M4 Pro, 20 GPU cores, 24 GiB unified memory, 273 GB/s memory bandwidth.
- **Model Checkpoint:** `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS`, SHA-256 `aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511`.
- **Splash Source:** `/private/tmp/splash-t10a-slot-trace` (branch `perf/t10a-slot-trace`).
- **Active Binary:** `/private/tmp/splash-t10c-buffer-build/splash`, SHA-256 `eb62e16f9f67da9bcf1970b3cafda7e7e65890a7f387c90fea453dba8c0c272b`.
- **Validation Dataset:** 10,220 held-out validation rows across 40 128-token windows in coding, chat, explanation, and an 8-window soak (contexts 6,400 to 7,568 tokens).
- **GPU Access Rule:** Exactly ONE model process active at a time (AGENTS.md §10.2). Run binary directly; exit 75 is busy.
- **Definition of Compute-Ready Hit:** Resident in GPU-accessible slot at the moment of target MoE kernel execution; `source_ready_hits` or candidate nominations do not count.

---

## Task Progress Log

### T0 — Spec & Harness Alignment
- Created `spec/splash-expert-cache-99-research/{spec.md, plan.md, tasks.md, implementation_notes.md}`.
- Audited experiment data paths and verified trace integrity.
