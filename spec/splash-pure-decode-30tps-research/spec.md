# Splash pure-decode 30 tok/s research

## Goal

Research a credible path to at least 30 generated tokens per second sustained in normal sampled chat on the existing Splash runtime with `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS`, on the 24 GiB M4 Pro. Establish the actual live baseline, identify the critical path, investigate and measure promising pure-decode mechanisms, and deliver a concrete implementation plan. This spec authorizes research, profiling and temporary experiments; it does not authorize shipping an optimization.

## Non-goals / restrictions

- No DFlash, MTP, speculative decoding, draft model, or multi-token prediction; each emitted token follows the target model's ordinary autoregressive path.
- Preserve model weights, target expert routing, and fixed-seed sampled token IDs relative to the existing baseline; maintain coherent chat output. No approximate expert skipping or quality loss.
- The user explicitly approves the existing Splash int8 KV configuration for this research, an exception to the standing no-KV-quantization restriction. Do not introduce additional KV quantization changes.
- Single user and one model instance. Enforce the existing live 18 GiB process guard and no host swap growth; host has 24 GiB unified memory. Never disable the guard. Follow AGENTS.md §10, run directly, and treat exit 75 as busy.
- SSD fetches are allowed. Measure actual reads, cache hits and stalls; there is no separate 99% cache-hit gate or claim of zero SSD activity.
- Do not change permanent runtime/product behavior or ship optimization code under this research-only spec. Temporary instrumentation and experimental prototypes are allowed, isolated, and must be removed or retained as clearly non-product research artifacts with provenance.
- No Python in product or engine code. No graph/tree-shaped prefill scratch or materialized quadratic attention scores. Do not weaken prefill correctness, memory behavior, or safeguards.

## Requirements

1. **R1 — Identity and baseline.** Identify and hash the actual source revision, binary, model, predictor, flags, sampler defaults, environment and hardware. Establish a live baseline with ordinary autoregressive decoding; do not assume 15 tok/s or a 99% cache hit rate.
2. **R2 — Workload and speed target.** Test chat with temperature 0.7, top-k 20, top-p 0.8, fixed recorded seeds and all other sampling parameters pinned to baseline. Cover short, 4K, 8K and 16K total-context checkpoints and generation lengths 128, 512, 1,024 and 4,096. Context means tokens already in the model at the start of a measured window; cover the checkpoints without exceeding 16K in measured windows. Record actual token counts, any early EOS and invalid or incomplete runs. The target is at least 30 tok/s for every consecutive non-overlapping 128-generated-token window, including the first, on each valid run. Time from the boundary immediately before generating the first token in the window through completion of its 128th token, with CPU, GPU, sampling and waits included; exclude prefill and initial setup, record TTFT separately. Divide 128 by elapsed wall time. A partial window is reported, not counted as passing. Disable early EOS only if the runtime supports it without changing sampling; otherwise collect sufficiently long valid chat runs and disclose exclusions.
3. **R3 — Real execution and measurement.** Capture raw timestamps, output IDs, live cache counters and actual I/O where available, plus peak process physical footprint and host swap before/during/after. Distinguish logical cache misses, file reads, physical SSD activity and swap; do not infer one from another. If a counter cannot be measured, label it unavailable. Demonstrate instrumentation catches deliberately introduced observable failures; remove sabotage before measurements.
4. **R4 — Critical-path attribution.** Quantify CPU submission and waits, GPU execution by major operation, routing/cache bookkeeping, expert fetch and miss stalls, attention/KV, sampling, synchronization and memory traffic as measurable. Report instrumentation overhead and avoid summing overlapping timings. Use controlled experiments to distinguish bandwidth, compute, synchronization, cache and storage limits. Explicitly quantify the baseline per-token time budget versus 33.33 ms.
5. **R5 — Candidate research.** Rank concrete pure-decode hypotheses against measured bottlenecks, including fused/less fragmented dispatch and synchronization, expert execution and data layout, weight access/dequantization, cache and prefetch costs, attention/KV, and CPU/GPU overlap as evidence warrants. State mechanism, affected code, predicted savings, dependencies, memory/quality risk, and falsification test. Do not assume these options will work.
6. **R6 — Experimental evidence.** Isolate and benchmark promising mechanisms with exactness checks and interleaved A/B/A/B runs; report medians, spread, per-window speeds, and failures. Test representative shapes and end-to-end sampled chat; distinguish microbenchmark wins from end-to-end gains and account for interaction between candidates. Keep experiments within the guard and clean up.
7. **R7 — Deliverable.** Produce an evidence-backed, sequenced implementation plan to pursue 30 tok/s, including projected critical-path budget, required code changes, exactness and memory gates, tests, risks, fallback avenues and remaining uncertainty. Continue seeking feasible mechanisms when a candidate fails; never assert the target is achieved or guaranteed without live evidence. Report any unresolved gap honestly.

## Acceptance criteria

- Reproducible live baseline and attribution exist for the specified workload, with raw evidence and safeguards verified. Every reported coverage claim has a recorded fail-first or sabotage demonstration, per AGENTS.md §3.4.
- Research candidates have actionable go/no-go evidence, including negative results, or are explicitly marked untested with a concrete test. A/B results include spread and overhead; no simulated, oracle, or assumed throughput is presented as a live result.
- A concrete implementation plan maps measured costs and candidate changes to the 33.33 ms budget, with correctness, sustained speed, memory, storage and regression tests. Research completion is not a claim that 30 tok/s has been reached.
- A future implementation meets the speed target only if each 128-token window in the agreed workload matrix reaches 30 tok/s in live uninstrumented runs, including 16K-context windows, with all other restrictions met. No synthetic replay or early termination counts as a pass.

## Open questions

None about the requested scope. Actual baseline, hotspot attribution, candidate effectiveness, availability of physical SSD counters, and feasibility of 30 tok/s are research findings, not assumed answers.
