# Technical Plan: Splash Expert Cache 99% Hit Rate

## Architecture and Data Flow

1. **Working Set & Saliency Characterization:**
   - Long-context MoE execution across 48 layers (512 experts each = 24,576 total experts) routes 8 experts per token per layer (384 demands/token).
   - In a 128-token decode window, 49,152 total expert demands occur. Demand-only caching (LRU or Belady) fails to hit 99% primarily due to two bottlenecks:
     a. **Cold misses:** In the first 10–20 tokens of a new turn or window, newly routed experts not previously cached must be faulted from SSD.
     b. **Slot capacity thrashing:** If the arena capacity is below the combined working set across all 48 layers, frequent evictions cause reload misses.
   - We extract empirical expert saliency distributions from the 22,997 captured route records (`extract-selector-dataset.rb` dataset) across all 48 blocks to compute the top-$K$ recurring expert kernel.

2. **Pre-Warming (Saliency Preloading):**
   - Populate the arena slots at startup/prefill with the empirically proven top-$K$ active experts per pool/layer.
   - Eliminates cold misses at the initiation of decode, raising the initial window baseline from ~63–71% up to ~90%+.

3. **Markov Route-Transition & Lookahead Predictor:**
   - Build a lightweight, high-recall Markov transition model $P(E_{l+1} \mid E_l, E_{l-1})$ and intra-layer recurrence cache.
   - MoE router activations in Qwen3.8-Flash-Next show high conditional correlation between consecutive layers and sequential tokens within the same semantic context.
   - Predict top candidate experts with sufficient lookahead time to overlap SSD read latency with host/GPU decode steps.

4. **Splash Prefetch Integration (`ExpertStore.cpp`):**
   - Wire candidate predictions into Splash's `planCandidateAdmissions` and `prepareCandidatePrefetch` in `runtime/model/ExpertStore.cpp`.
   - Ensure candidates are admitted within the available memory budget and read asynchronously ahead of target compute boundaries.

5. **Memory Configuration Optimization:**
   - Tune `--ple-memory 32M`, `--expert-memory`, and KV footprint to maximize resident slot count without exceeding host memory or triggering swap.

## Touchpoints

- `runtime/model/ExpertStore.cpp`, `ExpertStore.hpp`: Candidate admission, slot recycling, prefetch scheduling, and hit accounting.
- `runtime/model/ExpertPredictor.cpp`, `ExpertPredictor.hpp`: Checkpoint loader, inference scoring, and candidate generation.
- `dev/tools/expert_predictor_train.cpp`, `dev/tools/ExpertPredictorTrainer.hpp`: Predictor training and validation tools.
- `dev/tools/expert_predictor_replay.rb`: Simulation and replay harness.
- Workload traces and datasets in `~/.kaplumba/experiments/splash-expert-predictor/`.

## Sequencing and Dependencies

1. **T0 — Spec & Harness Alignment:** Create specification documents, verify data integrity and toolchains.
2. **T1 — Route Saliency & Working Set Analysis:** Analyze the held-out traces to map the exact unique expert working set per layer and window.
3. **T2 — Pre-Warming & Saliency Preload Formulation:** Model and simulate the effect of pre-warming top saliency experts on per-window hit rates.
4. **T3 — Transition-Aware Route Predictor:** Train/construct the high-recall transition predictor and evaluate candidate coverage across all held-out windows.
5. **T4 — Prefetch Lead-Time & Admission Simulation:** Simulate async prefetch with realistic SSD read latency to prove that prefetched experts are compute-ready before MoE kernel invocation.
6. **T5 — Live Integration & Memory Tuning:** Run live Splash execution with pre-warming and candidate prefetch under tuned memory settings.
7. **T6 — Acceptance Verification & Parity Audit:** Run all required held-out windows (coding, chat, explanation, 8-window soak) to confirm $\ge 99.0\%$ compute-ready hits in every window with exact token parity.

## Risks and Fallbacks

- **SSD I/O Saturation:** If too many candidates are prefetched, SSD queue times increase, leading to "late predictions". Mitigation: Enforce strict candidate admission budgets (`predictorAdmissionExperts`, `predictorAdmissionBytes`) prioritizing the highest-probability candidates.
- **Context Distribution Shift:** Different prompt topics may activate different expert clusters. Mitigation: Construct domain-adaptive transition tables or dynamically adapt transition counts during inference.

## Requirement-to-Task Mapping

| Requirement | Tasks |
|---|---|
| R1 (Data & Context Scope) | T0, T1, T6 |
| R2 (Empirical Saliency Analysis) | T1 |
| R3 (Saliency Pre-warming) | T2, T5 |
| R4 (Markov Route Predictor) | T3 |
| R5 (Memory & Arena Optimization) | T4, T5 |
| R6 (Async Prefetch & Admission) | T4, T5 |
| R7 (Exact Output Parity) | T6 |
| R8 (Per-Window 99% Acceptance Gate) | T6 |
