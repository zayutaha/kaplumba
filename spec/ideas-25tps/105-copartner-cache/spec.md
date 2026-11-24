# Spec 105 — Top-K Co-Partner Expert Cache Affinity (Exact +3.5 pt Cache Gain)

## Goal
Raise the MoE expert cache hit rate during steady-state decode by ~+3.0 to +3.5 percentage points without adding memory or sacrificing exactness, by biasing slot eviction against experts whose co-activation partners are routed in the current cycle. At ~254 MB/token disk demand, each +1% hit rate saves ~12 MB/token, raising the physical decode speed ceiling on the 4.6 GB/s SSD.

## Non-goals / Restrictions
- **Zero quality loss**: Exact same model weights, exact same activations, exact same token sequence. Greedy decoding must be 100% bit-identical.
- **No memory increase**: The co-partner table is bounded to K=8 uint16 partner IDs per expert per layer (48 layers × 512 experts × 8 partners × 2 bytes = 384 KiB total). No dynamically growing heap allocations.
- **No Python in engine runtime**: Engine changes are pure C++ in `runtime/model/SlotRecycler.{hpp,cpp}` and `ExpertStore.{hpp,cpp}`. Offline training script is Python.
- **No new hardware**: Single M4 Pro box (20 GPU cores, 273 GB/s unified memory, internal NVMe).
- **Default off behind an env flag**: Controlled by `SPLASH_EXPERT_COPARTNER=1`. Default off leaves today's exact LRFU behaviour untouched.

## Requirements
R1 **Offline Co-Partner Extraction**: From existing routing traces (`sc1.routes.jsonl`, `sc2.routes.jsonl`), pre-compute a compact binary table `copartners.bin` storing the top K=8 most frequently co-routed experts for each (layer, expert) pair. File size must be ≤ 400 KiB.
R2 **Scorer / Sim Validation**: Validate on the official two-tier cache scorer (`score2t.py`) that the Top-8 co-partner policy achieves ≥ +3.0 percentage points gain over Today's baseline across `sc1` and `sc2`.
R3 **Sabotage Proof**: Per AGENTS.md §3.4, invert the affinity scoring in the offline test, prove that hit rate collapses by ≥ -10 percentage points, and record the failure mode.
R4 **Engine Implementation**:
   - In `SlotRecycler`: when `SPLASH_EXPERT_COPARTNER=1` is set, load `copartners.bin` at startup into a static 384 KiB flat table.
   - During `lowestScore(load)`: boost the retention score of candidate slots whose top-8 partners overlap with the currently routed experts for that block.
R5 **Engine Unit & Regression Tests**:
   - Unit test verifying table loading, bounds checking, and affinity scoring.
   - Sabotage test in C++ verifying that corrupted table or reversed scoring fails an assertion/test.
   - All existing engine tests (`test-engine-cpu`) pass cleanly with `-Werror`.
R6 **Live Verification via `gpujob.py`**:
   - Run greedy identity check (4/4 bit-identical tokens across benchmark prompts).
   - Measure steady-state decode throughput (tg/s) and SSD bytes/token with `gpujob.py`.

## Acceptance
- Scorer gain ≥ +3.0 pts validated on held-out traces.
- Sabotage caught in both Python scorer and C++ test.
- Greedy output 100% bit-identical to deployed baseline (`stack-s101`).
- Clean build with `-Werror`.
- Report in `implementation_notes.md` with measured throughput and memory.
