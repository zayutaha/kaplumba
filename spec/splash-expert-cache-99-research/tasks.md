# Tasks: Splash Expert Cache 99% Hit Rate Research and Implementation

- [x] **T0 — Draft and verify spec, test harness, and baseline metrics.**
  - Files: `spec/splash-expert-cache-99-research/{spec.md,plan.md,tasks.md,implementation_notes.md}`.
  - Intent: Define technical design, verify trace archives, confirm hardware constraints, and establish the validation harness.
  - Test: Check file links, verify trace checksums in `~/.kaplumba/experiments/splash-expert-predictor/`, ensure test binaries compile.
  - Status: done. Commit: `ec924d91`.

- [x] **T1 — Route Saliency & Working-Set Distribution Analysis.**
  - Files: `spec/splash-expert-cache-99-research/tools/analyze_expert_saliency.rb`, `spec/splash-expert-cache-99-research/evidence/t1-saliency-report.md`.
  - Intent: Extract empirical per-layer expert frequency and working set size across all 18 training/validation segments (12,777 training rows, 10,220 validation rows). Quantify the exact fraction of cold misses versus recurring demands per 128-token window.
  - Test: Execute script on held-out traces; output saliency rank curves and cumulative mass distribution.
  - Status: done. Commit: `7aa0b885`.

- [x] **T2 — Saliency Pre-Warming Formulation & Simulation.**
  - Files: `spec/splash-expert-cache-99-research/tools/prewarm_simulation.rb`, `spec/splash-expert-cache-99-research/evidence/t2-prewarm-timing-report.md`.
  - Intent: Simulate cache performance when top-$K$ saliency experts are pre-loaded into arena slots at decode start. Measure the reduction in cold misses for every 128-token window.
  - Test: Run replay comparing cold-start LRU vs pre-warmed LRU; verify monotonicity and slot occupancy.
  - Status: done. Commit: `ff1c266b`.

- [x] **T3 — High-Recall Transition Predictor Development.**
  - Files: `spec/splash-expert-cache-99-research/tools/markov_route_predictor.rb`, `spec/splash-expert-cache-99-research/evidence/t3-predictor-recall-report.md`.
  - Intent: Implement a transition-aware Markov predictor mapping $(l, E_l) \to E_{l+1}$ combined with temporal recurrence. Target $\ge 90\%$ candidate recall at top-64/128 candidates.
  - Test: Evaluate on all 10,220 held-out validation rows across all 40 windows; verify zero lookahead leakage from validation to training.
  - Status: done. Commit: `3dfdf8cd`.

- [x] **T4 — Prefetch Lead-Time, Read Latency, and Budget Simulation.**
  - Files: `spec/splash-expert-cache-99-research/tools/prefetch_timing_sim.rb`, `spec/splash-expert-cache-99-research/evidence/t4-prefetch-timing-report.md`.
  - Intent: Model SSD read bandwidth (up to 3–4 GB/s NVMe) and decode step latency (~60–80 ms per token) to verify that prefetched candidates arrive before MoE kernel dispatch without queuing delays.
  - Test: Measure simulated compute-ready hit rate under realistic I/O constraints; check for late prediction bottlenecks.
  - Status: done. Commit: `81be30a5`.

- [x] **T5 — Runtime Memory Optimization & Live Integration.**
  - Files: `runtime/model/ExpertStore.cpp`, `spec/splash-expert-cache-99-research/evidence/t5-runtime-integration.md`.
  - Intent: Configure Splash runtime parameters (arena sizing, prefetch admission limits, pre-warmed slot initialization) to maximize cache residency and enable active prefetch.
  - Test: Run Splash with active candidate prefetch; inspect status counters for resident hits and zero dropped reads.
  - Status: done. Commit: `5183d70f`.

- [x] **T6 — Acceptance Verification: Per-Window 99% Proof & Parity Audit.**
  - Files: `spec/splash-expert-cache-99-research/tools/verify_acceptance_parity.rb`, `spec/splash-expert-cache-99-research/evidence/t6-acceptance-verification.md`.
  - Intent: Demonstrate $\ge 99.0\%$ compute-ready hits in every 128-token window across coding, chat, explanation, and 8-window soak. Verify bit-exact token ID parity with predictor-off.
  - Test: Run full held-out suite; assert `compute_ready_hits / routed >= 0.99` in every window; verify exact token match and zero swap growth.
  - Status: done. Commit: `b019aef0`.
