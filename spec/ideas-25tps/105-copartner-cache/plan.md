# Spec 105 Plan — Co-Partner Cache Affinity Architecture & Touchpoints

## 1. Technical Design

### Offline Table Generation (`build_copartners.py`)
- Reads `sc1.routes.jsonl` and `sc2.routes.jsonl`.
- For each layer $L \in [0, 47]$:
  - Builds $512 \times 512$ co-activation matrix $C[e_1, e_2] = \sum_{\text{cycles}} \mathbf{1}(e_1 \in \text{selected} \land e_2 \in \text{selected})$.
  - Diagonal $C[e, e]$ set to -1 (an expert is not its own co-partner).
  - Finds the top $K=8$ indices with highest count for each expert $e$.
  - Writes binary file `copartners.bin`:
    - Layout: `48 layers × 512 experts × 8 uint16_t` IDs.
    - Size: $48 \times 512 \times 8 \times 2 = 393,216\text{ bytes}$ (exactly 384 KiB).

### Engine Runtime Integration
1. **Header & Data Structure (`runtime/model/ExpertCopartners.hpp`)**:
   - `struct ExpertCopartners`:
     - `uint16_t partners[48][512][8];`
     - Static singleton or loaded in `ExpertStore`.
     - `loadFromFile(const std::string &path)`.
     - `hasCopartners()` query.
2. **Scoring in `SlotRecycler` (`runtime/model/SlotRecycler.cpp`)**:
   - During `lowestScore(load)`:
     - The store supplies the set of currently routed experts `x[10]` for this block.
     - For each slot $s$ considered for eviction:
       - Query $e = \text{key}_s \& 0\text{xFFFF}$.
       - Count how many of $e$'s 8 top partners are in `x`.
       - Boost `effectivePotential = potential + boost * matchCount`.
     - Candidate with lowest `effectivePotential` is evicted.
3. **Control & Flag**:
   - `SPLASH_EXPERT_COPARTNER=1`: enables the table load and scoring.
   - `SPLASH_EXPERT_COPARTNER_TABLE=<path>`: optional path override (defaults to `~/.kaplumba/data/copartners.bin`).
   - `SPLASH_EXPERT_COPARTNER_BOOST=<float>`: boost weight (default calibrated from offline validation).

## 2. Touchpoints
- `runtime/model/ExpertCopartners.hpp` (new header)
- `runtime/model/SlotRecycler.hpp` (add routed context / affinity hook to `lowestScore`)
- `runtime/model/SlotRecycler.cpp` (integrate affinity check in `lowestScore`)
- `runtime/model/ExpertStore.cpp` (pass currently routed expert IDs to `size.recycling`)
- `dev/tests/engine/copartner_cache_test.cpp` (new unit + sabotage test)
- `spec/ideas-25tps/105-copartner-cache/bench/build_copartners.py` (offline extractor)

## 3. Risks & Fallbacks
- **Risk:** Table file missing or corrupted.
  **Fallback:** Engine logs a warning and falls back to standard LRFU without failing the load or aborting execution.
- **Risk:** CPU overhead during eviction.
  **Mitigation:** $K=8$ integer comparisons over $\le 45$ resident slots takes $< 100\text{ ns}$ per block on M4 Pro ($< 5\text{ µs}$ per cycle). Zero heap allocation.
