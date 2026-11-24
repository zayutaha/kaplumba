# Spec 107 Technical Plan — Lookahead Prefetch Row Discounting

## 1. Architecture & Data Flow

### Current Architecture & Flaw
```text
Today (Flat +100.0f per row):
[Row 0: prob ~1.00] expert A (w=0.1) -> score = 100.1
[Row 7: prob ~0.05] expert B (w=0.9) -> score = 100.9  <-- SCORES HIGHER!

Prefetcher selects: Expert B (Row 7) into limited prefetch budget!
Result:
  - Row 0 runs immediately: Expert A is MISSING -> STALLS ON DEMAND READ!
  - Speculation fails at Row 2: Row 7 NEVER RUNS -> Expert B is WASTED!
  - Measured live loss: 23.5 GB of unused SSD reads per 512 tokens (~46 MB/tok wasted).
```

### Proposed Architecture (Positional Row Discounting)
```text
Proposed (Discount factor gamma ~ 0.60):
[Row 0: prob ~1.00] expert A (w=0.1) -> score = 100.0 + 0.1 = 100.10
[Row 1: prob ~0.60] expert C (w=0.5) -> score =  60.0 + 0.3 =  60.30
[Row 2: prob ~0.36] expert D (w=0.5) -> score =  36.0 + 0.18 = 36.18
...
[Row 7: prob ~0.05] expert B (w=0.9) -> score =   2.8 + 0.03 =   2.83

Prefetcher selects:
  1. Expert A (Row 0)
  2. Expert C (Row 1)
  3. Expert D (Row 2)
Result:
  - Row 0 executes: Cache hit! Zero demand stall!
  - Row 1 executes: Cache hit! Zero demand stall!
  - Row 7 expert B was NOT prefetched: Zero wasted flash reads!
```

## 2. File & Module Touchpoints

1. `runtime/model/ExpertLookahead.hpp`:
   - Add getter `lookaheadRowDiscount()` parsing `SPLASH_LOOKAHEAD_ROW_DISCOUNT` (default `1.0f`, clamped to `(0.0f, 1.0f]`).
   - Define `LookaheadDiscountTable` struct holding `std::array<float, 8> rowWeights` and `std::array<float, 8> weightScales`.

2. `runtime/model/ExpertStore.cpp`:
   - In `ExpertStore::Impl::rankedExperts`:
     Use precomputed `rowWeights[row % SPLASH_TARGET_VERIFY_ROWS]` and `weightScales[row % SPLASH_TARGET_VERIFY_ROWS]` instead of flat `100.0f`.
   - Ensure clean bounds and zero per-token allocation or floating-point transcendental calls (`powf`).

3. `dev/tests/engine/expert_lookahead_test.cpp`:
   - Add unit test verifying row discount parser, table computation, and `rankedExperts` order.
   - Sabotage test: Invert the discount factor ($\gamma > 1$ or reverse row order) and verify diagnostic test failure.

4. `spec/ideas-25tps/107-lookahead-row-discount/bench/run107.py`:
   - Automated evaluation harness executing Phase 1 (identity) and Phase 2 (A/B benchmark).

## 3. Interfaces & Environment Knobs

- `SPLASH_LOOKAHEAD_ROW_DISCOUNT`:
  - Type: Float string (e.g. `"0.65"`).
  - Bounds: `0.0 < discount <= 1.0`.
  - Default: `1.0` (preserves today's flat $+100.0f$ behavior).

## 4. Sequencing & Task Mapping

| Task | Name | Target File(s) | Requirement Satisfied |
|---|---|---|---|
| **T01** | Create isolated worktree `wt-107-row-discount` | `~/.kaplumba/dev/wt-107-row-discount` | Worktree isolation (§6) |
| **T02** | Implement `lookaheadRowDiscount()` & table | `runtime/model/ExpertLookahead.hpp` | R1, R2 |
| **T03** | Integrate row discount in `rankedExperts` | `runtime/model/ExpertStore.cpp` | R3 |
| **T04** | Unit tests & sabotage verification | `dev/tests/engine/expert_lookahead_test.cpp` | R4, AGENTS.md §3.4 |
| **T05** | Build release binary `build-107/splash` | `Makefile` | Release build |
| **T06** | Create test & benchmark harness `run107.py` | `bench/run107.py` | R5 |
| **T07** | Execute evaluation suite via `gpujob.py` | `evidence/run107_results.json` | R5, Acceptance |
| **T08** | Analyze results & document handover | `implementation_notes.md` | §5, Handover |

## 5. Risks & Fallbacks

- **Risk**: Setting $\gamma$ too low (e.g. 0.3) could starve Row 2/3 prefetch even when draft confidence is exceptionally high.
  - **Mitigation**: Sweep $\gamma \in \{0.60, 0.70\}$ and compare directly against $\gamma = 1.0$ (baseline).
- **Risk**: Default regression if environment variable is not set.
  - **Mitigation**: When unset or set to `1.0`, `rowWeights` is identically `100.0f` and `weightScales` is identically `1.0f`, producing bit-for-bit identical floating point scores.
