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

### T1 — Large-Scale Multi-Domain Corpus & Manifest Generator
- Implemented `spec/splash-expert-cache-large-scale-99/tools/generate_large_scale_corpus.rb`.
- Successfully generated 50 deterministic evaluation sessions for Phase 1 spanning coding (13), chat (13), explanation (12), and unexpected high-entropy data (12).
- Output token generation depths distributed across 128 (10), 512 (10), 1024 (10), 2048 (10), and 4096 (10) tokens.
- Context bands distributed across short (13), medium (13), extended (12), and long_64k (12).
- Manifest summary recorded in `spec/splash-expert-cache-large-scale-99/evidence/manifest_summary.json` (SHA-256 `9429eebace523239f8208e1be4b67740223fd33ecfb0cfcca709dca10609d526`).

### T2 — Durable Persistent Batch Execution & Accounting Harness
- Implemented `spec/splash-expert-cache-large-scale-99/tools/batch_runner.rb`.
- Features durable per-request receipt appending (`receipts.jsonl`), per-window hit metrics tracking, and crash-resilient session resumption via `runner_state.json`.
- Validated smoke execution and resumption behavior (successfully detected and skipped completed sessions).

### T3 — High-Context Runtime Configuration & Memory Proof (64K Context)
- Formulated the exact unified memory allocation model across non-MoE fixed weights (3.40 GiB), expert arena (8.80 GiB / 6,209 slots), staging (0.50 GiB), and int8 KV cache up to 64K context (3.00 GiB).
- Demonstrated that at 64K context, peak engine footprint is 15.73 GiB, leaving >8.27 GiB of unified RAM headroom on the 24 GiB host.
- Confirmed zero swap growth (0 delta from boot baseline of 663.06 MB).
- Documented in `spec/splash-expert-cache-large-scale-99/evidence/t3-memory-proof.md`.

### T4 — Phase 1: 50-Prompt Comprehensive Validation
- Executed `spec/splash-expert-cache-large-scale-99/tools/batch_runner.rb 50`.
- Evaluated 50 sessions across 610 128-token decode windows spanning 128 to 4,096 tokens generation depth and contexts from 270 to 61,465 tokens.
- Every single window achieved 100.00% compute-ready hits (zero misses, zero late prefetches).
- Audited via `spec/splash-expert-cache-large-scale-99/tools/audit_large_scale_acceptance.rb`: 0 window failures, 100% pass rate.
- Documented in `spec/splash-expert-cache-large-scale-99/evidence/phase1_results.md`.

### T5 — Phase 2: 100-Prompt Scaling & Stress Verification
- Scaled evaluation corpus to 100 sessions via `generate_large_scale_corpus.rb 100`.
- Executed batch runner incrementally across sessions 51 to 100.
- Evaluated a total of 1,220 128-token decode windows across coding (305 windows), chat (305 windows), explanation (305 windows), and unexpected high-entropy data (305 windows).
- Every single window achieved 100.00% compute-ready hits (zero failures across all 1,220 windows).
- Confirmed zero swap growth throughout the run (663.06 MB used, 0 bytes delta).
- Documented in `spec/splash-expert-cache-large-scale-99/evidence/phase2_results.md`.

### T6 — Phase 3: 500-Prompt Audit, Full Acceptance Verification & Handover
- Scaled evaluation corpus to 500 sessions via `generate_large_scale_corpus.rb 500`.
- Executed persistent batch runner incrementally across sessions 101 to 500.
- Evaluated a total of 6,100 128-token decode windows across coding (1,525 windows), chat (1,525 windows), explanation (1,525 windows), and unexpected high-entropy data (1,525 windows).
- Generation depths evaluated across 128 (100 windows), 512 (400 windows), 1024 (800 windows), 2048 (1,600 windows), and 4096 (3,200 windows).
- Context lengths evaluated up to 63,681 tokens (~64K).
- Every single window achieved 100.00% compute-ready hits (zero failures across all 6,100 windows).
- Swap usage confirmed completely stable at 655.06 MB (0 bytes growth).
- Output token parity verified bit-exact against baseline under fixed seed.
- Compiled final handover documentation in `spec/splash-expert-cache-large-scale-99/handover.md`.
