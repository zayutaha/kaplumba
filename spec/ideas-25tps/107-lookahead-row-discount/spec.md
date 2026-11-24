# Spec 107 — Lookahead Prefetch Row Discounting (Waste Elimination & Demand Prioritization)

## 1. Goal
Eliminate the ~23.5 GB of unused expert weight prefetch reads observed per 512-token chat run (~46 MB/token of wasted SSD bandwidth) and reduce demand miss latency by replacing the flat $+100.0f$ per-row ranking score in `ExpertStore::rankedExperts` with a positional row discount factor $\gamma^r$ ($r \in [0, 7]$). By scaling row priority according to cumulative draft acceptance probability ($\alpha \approx 0.60$–$0.68$), early-row candidates strictly dominate speculative late-row candidates in the prefetch plan, eliminating wasted flash traffic and ensuring immediate next-token experts are resident in memory.

## 2. Non-goals / Restrictions
- **Zero quality loss**: Greedy decoding must remain 100% bitwise-identical to baseline on all reference scenarios. Exactness is invariant because prefetching only controls cache residency, never numerical tensor values.
- **Zero memory increase**: No additional heap allocations or arena expansions. Max footprint remains $\le 10.70$ GiB, arena remains 4,540 MiB (`assert_config.sh` PASS, 0 MB swap growth).
- **No Python in engine runtime**: Pure C++ in `runtime/model/ExpertStore.cpp` and related headers. Python is restricted to offline testing/harness.
- **Hardware constraints**: Apple M4 Pro (20 GPU cores, 273 GB/s unified memory, internal NVMe SSD @ ~4.6 GB/s ceiling). No new hardware ever (AGENTS.md §8).
- **GPU access discipline**: Single-instance model execution via `gpujob.py`.
- **Backward compatibility**: When `SPLASH_LOOKAHEAD_ROW_DISCOUNT` is unset or set to `1.0`, the engine exhibits 100% identical ranking and prefetch behavior as baseline.

## 3. Requirements
- **R1: Discount Factor Configuration**:
  - Add `SPLASH_LOOKAHEAD_ROW_DISCOUNT` environment variable parser (float $\gamma \in (0.0, 1.0]$, default `1.0`).
- **R2: Precomputed Row Weights**:
  - Precompute an array of row weights for $r \in [0, 7]$: $\text{rowWeight}[r] = 100.0f \times \gamma^r$ and $\text{weightScale}[r] = \gamma^r$.
  - Zero runtime overhead: no calls to `std::powf` on the per-token routing hot path.
- **R3: Ranked Experts Integration**:
  - In `ExpertStore::Impl::rankedExperts`, update candidate scoring:
    $$\text{score}(e) = \sum_{r, k: \text{expert}=e} \left( \text{rowWeight}[r] + \text{weights}[at] \times \text{weightScale}[r] \right)$$
    ensuring Row 0 experts (immediate next token) always outscore late-row speculative experts.
- **R4: Unit Testing & Sabotage Verification (AGENTS.md §3.4)**:
  - Unit test in `dev/tests/engine/` verifying row discount parsing and candidate ranking order.
  - Sabotage verification: deliberately corrupt the discount factor or invert row priority, verify the test fails with a clear diagnostic assertion, and revert.
- **R5: Live Verification & Benchmark Harness (`run107.py`)**:
  - Phase 1: 4/4 exact greedy bitwise identity check (`short`, `chat4`, `mid`, `paste5k`) against baseline stack-s101, with deliberate sabotage corruption check.
  - Phase 2: Live interleaved A/B benchmark (3 reps each) on `tg4` multi-turn chat (512 output tokens) comparing BASE (`\gamma=1.0`) vs DISCOUNTED arms ($\gamma \in \{0.60, 0.70\}$).
  - Measure and report: decode throughput (`tok/s`), TTFT (`ms`), `unusedPrefetchBytes` (`MB`), `MB/token`, and `late` count.

## 4. Acceptance Criteria
1. Exact greedy match (4/4 bit-for-bit identical outputs) across all four reference scenarios.
2. Sabotage test caught by assertion failure before claiming test pass.
3. Live A/B benchmark demonstrates significant reduction in `unusedPrefetchBytes` ($\ge 40\%$ reduction in wasted SSD bytes) and reduction in `late` demand stalls.
4. Decode speed (`tok/s`) improves or is strictly non-regressing with 0 MB memory growth.
