# Spec 106 Technical Plan — Greedy Verify Rows Cap & Dynamic Optimization

## 1. Architecture and Data Flow

### 1.1 Current Verify Rows Flow
In `Runtime.cpp::encodeDraftBatchGraph`:
1. `maximumRows[lane]` is passed from the step planner (representing token retention limit, up to `SPLASH_TARGET_VERIFY_ROWS = 8`).
2. `selectorMaximumRows` is copied from `maximumRows`.
3. If `fixedRows` is non-zero, `selectorMaximumRows[lane] = std::min(selectorMaximumRows[lane], fixedRows)`.
   Currently:
   ```cpp
   switch (verifyRowsConfig) {
   case VerifyRows::Auto:
   case VerifyRows::All:
     break;
   case VerifyRows::Fixed1: fixedRows = 1; break;
   case VerifyRows::Fixed2: fixedRows = 2; break;
   case VerifyRows::Fixed3: fixedRows = 3; break;
   }
   ```
   Values 4, 5, 6 are unsupported and throw `UsageError` at startup.
4. If `sampledBatch` is true and `adaptiveSampled` is active:
   `selectorMaximumRows[lane] = std::min(selectorMaximumRows[lane], verifyBudget->sampledMaxRows());`
   (which defaults to 4).
   Under greedy decode (`sampledBatch == false`), this clamp is completely skipped!
5. `ops::DraftSelector::addVerifyRows` is called with `selectorMaximumRows`.
6. Metal kernel `draft_verify_rows` ranks survival probabilities up to `params.maximum[lane] = selectorMaximumRows[lane]`.
7. `ExpertStore` routes and prefetches experts based on `verifyRows`.

### 1.2 Proposed Changes
1. **Extend `enum class VerifyRows`:**
   Add `Fixed4`, `Fixed5`, `Fixed6` in `runtime/model/ModelFactory.hpp`.
2. **Parser Updates:**
   In `runtime/engine/NativeArguments.cpp`, accept `"fixed4"`, `"fixed5"`, `"fixed6"`.
3. **Engine Clamp:**
   In `Runtime.cpp`:
   - Extend `switch (verifyRowsConfig)` with `Fixed4 (4)`, `Fixed5 (5)`, `Fixed6 (6)`.
   - In greedy mode (`!sampledBatch`), if `SPLASH_VERIFY_GREEDY_MAX_ROWS` is set, clamp `selectorMaximumRows[lane] = std::min(selectorMaximumRows[lane], greedyMaxRows)`.
4. **Environment Knob:**
   In `runtime/model/VerifyBudget.hpp`:
   Add `uint32_t greedyMaxRows() const noexcept` parsed from `SPLASH_VERIFY_GREEDY_MAX_ROWS` (default 8, valid 1–8).

## 2. File / Module Touchpoints
| Path | Current Behavior | Intended Change |
|---|---|---|
| `runtime/model/ModelFactory.hpp` | `VerifyRows` has `Auto, Fixed1, Fixed2, Fixed3, All` | Add `Fixed4, Fixed5, Fixed6` |
| `runtime/engine/NativeArguments.cpp` | `parseVerifyRows` accepts 1..3 only | Accept `"fixed4"`, `"fixed5"`, `"fixed6"` |
| `runtime/model/VerifyBudget.hpp` | Only `sampledMaxRows_` parsed | Add `greedyMaxRows_` and getter |
| `runtime/model/VerifyBudget.cpp` | `parseSampledMaxRows` | Add `parseGreedyMaxRows` from `SPLASH_VERIFY_GREEDY_MAX_ROWS` |
| `runtime/model/Runtime.cpp` | Clamps only on 1..3 and only on sampled | Handle 4..6, and clamp `selectorMaximumRows` in greedy mode |
| `dev/tests/engine/native_arguments_test.cpp` | Tests up to `fixed3` | Test `fixed4`, `fixed5`, `fixed6` and error handling |

## 3. Risks & Fallbacks
- **Risk:** Capping greedy rows could reduce tokens accepted per cycle ($\tau$), negating the SSD byte reduction.
  - *Mitigation:* We measure both $\tau$ and cycle time. If $K=4$ or $K=5$ improves throughput, we find the empirical sweet spot. If it regresses, the knobs remain default-off (8), ensuring zero regression.
- **Risk:** Exactness divergence between K-row prefixes.
  - *Mitigation:* Under greedy speculative decoding, token verification is mathematically bitwise identical. We verify 4/4 scenarios with MD5 hashing and intentional sabotage detection.

## 4. Requirement Mapping
- R1 (Parsing) $\to$ `ModelFactory.hpp`, `NativeArguments.cpp`, `native_arguments_test.cpp`
- R2 (Runtime clamp) $\to$ `Runtime.cpp`, `VerifyBudget.hpp`, `VerifyBudget.cpp`
- R3 (Unit test & Sabotage) $\to$ `native_arguments_test.cpp`
- R4 (Exactness Proof) $\to$ `bench/run106.py` Phase 1
- R5 (A/B Benchmark) $\to$ `bench/run106.py` Phase 2
