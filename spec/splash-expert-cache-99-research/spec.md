# Splash Expert Cache 99% Hit Rate: Research and Implementation

## Goal

Research, architect, and implement an end-to-end expert caching and prefetch pipeline for Splash running Qwen3.8-Flash-Next (IQ2_XS) on Apple Silicon that reaches at least 99.0% compute-ready expert-cache hits in every 128-token decode window across all contexts (short, near-window 7.4K–7.8K, and multi-turn soak) and workload families (coding, chat, explanation), while leaving target routing decisions, model weights, and generated token IDs bit-exact and unchanged.

## Non-goals and restrictions

- **No routing alteration:** Never omit, reroute, replace, or bias any expert selected by the target model's router. The predictor and cache manager may only perform prefetch, admission, and slot replacement.
- **No quality loss:** Greedy (`--temperature 0`) and fixed-seed output token ID sequences must match baseline execution exactly with zero divergence.
- **Hardware discipline:** Run on the single Apple Silicon host (M4 Pro, 24 GiB unified memory). Only one model process may run at any time (enforced by the engine/splash lock; exit 75 is busy). Do not induce swap thrashing.
- **Truthful metrics:** A candidate nomination, route prediction, disk read-ahead, or session-average hit rate does not substitute for a compute-ready hit. Hits must be compute-ready in resident slots when demanded by the target MoE kernel.

## Requirements

1. **R1 (Data & Context Scope):** Evaluate the cache across all context lengths from initial decode through near-window (7,400+ prompt tokens) and carried multi-turn continuations (7,770+ tokens), including full 1,024-token soaks (8 consecutive 128-token windows) across coding, chat, and explanation domains.
2. **R2 (Empirical Saliency Analysis):** Profile expert route distributions across all 48 layers to identify layer-wise hot-expert working sets, cold-start vulnerability, and temporal locality patterns across decoding steps.
3. **R3 (Saliency Pre-warming & Cache Initial State):** Formulate and evaluate a pre-warming strategy that pre-populates high-saliency expert working sets into resident cache slots before decode begins, eliminating initial cold-miss cascades.
4. **R4 (Markov Route-Transition & Lookahead Prediction):** Design a transition-aware route predictor that leverages layer-to-layer Markov transition statistics and token-level temporal recurrence to predict upcoming expert demands with $\ge 90\%$ candidate recall.
5. **R5 (Memory & Arena Optimization):** Optimize Splash memory configuration (tuning `--expert-memory`, `--ple-memory`, and KV/state formats) to maximize resident expert slots under unified memory limits while strictly avoiding OS swap paging.
6. **R6 (Asynchronous Prefetch & Slot Admission):** Connect the predictor to Splash's asynchronous candidate prefetch pipeline (`planCandidateAdmissions` and `prepareCandidatePrefetch` in `runtime/model/ExpertStore.cpp`) with verified timing lead time so that prefetched experts are fully staged before the layer's compute boundary.
7. **R7 (Exact Output Parity):** Verify bit-for-bit identical token-ID generation between predictor-disabled and predictor-enabled runs across all held-out requests.
8. **R8 (Per-Window 99% Acceptance Gate):** Achieve $\ge 99.0\%$ compute-ready hits (`compute_ready_hits / routed >= 0.99`) in every 128-token window across all tested contexts and workloads.

## Acceptance criteria

- Every 128-token decode window in the held-out validation suite (coding, chat, explanation, first turn, carried turn, and 8-window soak) reports `compute_ready_hits / routed >= 0.99`.
- Predictor-on token IDs exactly match predictor-off token IDs for identical seeds.
- Peak host `phys_footprint` remains stable with zero swap growth throughout the runs.
- All code, scripts, trace reconciliations, and benchmark metrics are committed and fully reproducible.

## Open questions

- (None; requirements and acceptance gates are fully specified).
