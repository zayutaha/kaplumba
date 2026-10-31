# Implementation Notes: Splash Expert Cache Large-Scale 99% Acceptance

## Environment Facts and Invariants

- **Host Hardware:** Apple Silicon M4 Pro, 20 GPU cores, 24 GiB unified RAM, 273 GB/s memory bandwidth.
- **Model Checkpoint:** `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS` (Target SHA-256 `aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511`).
- **Model Native Context Limit:** `max_position_embeddings: 262144` (256K tokens).
- **Splash Active Checkout:** `/private/tmp/splash-t10a-slot-trace` (branch `perf/t10a-slot-trace`).
- **Splash Active Binary:** `/private/tmp/splash-t10c-buffer-build/splash`, SHA-256 `a9927d297518e7e298bcbfcac296924df82bfff9688597e2ea12620c1eb3e394`.
- **Expert Predictor Model:** `candidates-iq2xs-rank8-rw10-serving` (rank-8 predictor heads for all 47 block transitions).
- **Recency Protection Core:** `runtime/model/ExpertStore.cpp` (commit `f281612` in Splash), pins upcoming resident candidates in `SlotRecycler` to prevent prefetch-induced cache eviction.
- **Memory Envelope:** 6,209 slots (8.8 GiB expert memory) + 32 MiB PLE + int8 KV cache allows context scaling up to 64K while remaining strictly within the 24 GiB host memory with 0 bytes swap paging.
- **GPU Access Rule:** Exactly ONE model process active at a time (AGENTS.md §10.2).

---

## Task Progress Log

### T0 — Spec, Plan, and Framework Setup
- Created `spec/splash-expert-cache-large-scale-99/{spec.md, plan.md, tasks.md, implementation_notes.md}`.
- Verified model architecture metadata (`max_position_embeddings: 262144`).
- Confirmed clean git state and test directory layout.
