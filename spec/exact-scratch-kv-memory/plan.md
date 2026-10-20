# Technical plan

## Architecture and data flow

Baseline: `TextModel` owns `ForwardScratch`, a persistent forward queue, and one GPU cache per layer. Scratch grows to prefill chunk size and stays allocated. Full caches use a 1.25x growth ladder. Sliding caches reserve history plus incoming chunk before attention; current `sliding_capacity_needed` returns `min(position, window) + tokens`. At steady 1024-row chunks this can retain 2048 slots per sliding layer.

Proposed sequence:

1. Establish a truthful allocation census and matched baseline.
2. Size auxiliary decode accumulators from consumer geometry without changing their kernels.
3. Audit scratch lifetimes; implement only isolated savings that preserve queue ordering and speed.
4. Prototype a sliding history ring plus direct current-scratch reads in attention. For logical end `end` and baseline capacity `C`, slot `i` represents `i` when `end <= C`, otherwise the latest `p < end` with `p % C == i`; active key count remains `min(end, C)`. The unchanged key loop derives that position, selects current `scratch.k/v` for current-chunk positions and history slot `position % window` otherwise, then applies the same causal/window mask before any K/V load. Keep the old loop, tile boundaries, reductions, and updates. Commit only the last `min(tokens, window)` current rows to history after attention readers are ordered. T6 compares output bits; T11 gates the added index work against speed.
5. Audit full-cache allocation and migration independently. Keep existing growth unless a candidate proves an improvement.
6. Reconcile admission and lifecycle accounting; validate combined behavior.

The sliding proposal is not yet a proven implementation. Existing kernels can traverse physical ring order, so chronological access is not automatically bitwise equivalent. The prototype must reproduce baseline visitation/padding/reduction ordering, including tile boundaries and masked lanes, or stop. Separate attention passes followed by a softmax merge are not an acceptable shortcut.

## Source touchpoints

| File | Current role | Intended work |
|---|---|---|
| `crates/engine/src/model.rs` | Scratch allocation/accounting, decode consumers, prefill queue, reset | Complete census, bounded auxiliary accumulators, one-row head output, lifetime analysis, sliding staging integration |
| `crates/engine/src/gpu_cache.rs` | FP16 buffers, positions, 1.25x full growth, sliding growth | Logical history ownership, exact migration/commit lifecycle, measured capacity improvements |
| `crates/engine/src/admission.rs` | Cache size and transition simulation | Match actual proposed geometry and queue-retained overlap |
| `crates/kernels/src/linear.rs` | Fused decode dispatch and scratch consumption | Consumer capacity calculations/checks; preserve selected kernels |
| `crates/kernels/src/attention.rs`, `attention.metal` | Attention dispatch and existing GQA recurrence | Add gated two-source prefill/decode entry points for the supported sliding shape; leave baseline pipelines unchanged |
| `crates/kernels/src/elements.rs`, `elements.metal` | Norm/RoPE and cache append | Add bounded tail append only if required by chunks larger than the sliding window |
| `crates/engine/tests/` | Numeric, lifecycle, and physical-memory checks | Focused fail-first tests and serialized real-model comparisons |
| `spec/exact-scratch-kv-memory/` | Work record | Evidence, tasks, and notes updated per step |

Before kernel work, read applicable present references under `reference/omlx` and record exact path:line citations. Locate any other reference checkout before using it. References inform the design but cannot replace parity against this engine's baseline. No reference files are edited.

## Interfaces and formats

- No public API, checkpoint, or on-disk KV format changes.
- Add an internal checked scratch geometry calculation based on output widths, maximum active split count, alignment, and route needs. Avoid magic 1 MiB limits; that was an estimate, not a verified bound.
- Keep separate `history_capacity` (physical ring allocation) and `baseline_capacity` (old growth ladder's logical scan capacity). The history ring grows only to `min(end, window)`; baseline capacity still grows exactly as before from `min(position, window) + tokens`, and `key_count=min(end, baseline_capacity)`. The accessor derives each scanned slot's latest absolute position, selects current-chunk or history bytes, and uses the position to preserve the baseline mask. If `current_count > window`, attention reads all current rows from scratch and post-attention append stores only the final `window` rows. No score, softmax, or value reduction is split or reordered.
- Integration is opt-in through `KAPLUMBA_SLIDING_HISTORY=1`; default dispatch and storage remain on the baseline. The candidate rejects non-scalar or non-256/2 sliding routes at layer construction. Current engine rollback call sites use exactly one token; a two-token rollback after wrap has been shown to need restoration storage and is an open blocker to default selection.
- Census records include allocation identity, logical owner, byte size, phase, and retained-until boundary. Summarize unique allocations rather than summing aliases.
- Store evidence with binary/source identity, checkpoint/layout, input IDs, seed, environment flags, capacities, per-route identity, mismatch location, timing samples, and memory telemetry. Do not save full prompts containing private user data.

## Expected savings and units

- `raw_b` and `raw_c` previously each allocated `max(rows * 21504, 262144) * 4` bytes for this model. At 1024 rows that was 84 MiB each. T2 now sizes each to `max(q_max, inter) * 2 * 4 = 172032` B (168 KiB), covering two split-K partial vectors; ordinary fused fallback uses one vector. The committed allocation reduction is 175,816,704 B = 167.6 MiB.
- `last_hidden` is a one-row destination: `model.rs` copies `final_hidden[tokens - 1]` into it with `encode_copy_last_row`, then final norm and vocabulary GEMV consume one row. Its current `max_tokens × hidden` allocation can be one row; at 1024 rows that removes 10,999,296 B (10.49 MiB) before metadata/alignment.
- Removing 1024 excess sliding slots across 50 layers would remove `50 * 1024 * (16 * 256 * 4 + 4) = 839065600` bytes (800.2 MiB), before allocator effects.
- Combined current scratch saving plus the sliding-KV target is 1,025,881,600 B (977.9 MiB, 0.956 GiB, 1.026 GB) if the exact accessor passes and requires no replacement cache storage. Neither this estimate nor the previously discussed 17 GiB subtotal is a physical-footprint acceptance result.
- Byte accounting may improve without equivalent resident-memory improvement when untouched pages were never resident. Measure both.

## Sequencing and dependencies

T1 freezes source/checkpoint/route identities and corrects static allocation accounting. Collect safe-system A/A runtime baselines in T11 before making performance claims. T2 scratch geometry → T3 scratch lifetime audit → T4 right-size the proven head output and consider further bounded reuse. T5 sliding order audit → T6 kernel prototype → T7 cache integration follow the corrected baseline. T8 audits full growth independently after T1. T9 reconciles admission/lifecycle after accepted T2/T4/T7/T8 changes. T10 correctness and T11 physical/performance acceptance close the work. Split any implementation task further if its audited diff cannot be independently verified and reverted.

## Risks and fallbacks

- **Bitwise reduction mismatch:** retain existing sliding path; record first divergent operation and do not replace exactness with tolerance.
- **Per-key source selection slows attention:** reject the candidate, including if memory improves. Preserve chunk size and baseline route for A/B.
- **Full-KV slack versus resize work:** do not change the 1.25x full-cache ladder based on arithmetic alone. Smaller rungs reduce spare capacity but add migrations, host copies, and queue drains during prefill; exact-per-token growth is unsuitable for decode. Keep the measured policy until transition-inclusive model A/B passes.
- **Aliasing changes hazards or overlaps pipelined decode:** keep separate tracked buffers. Do not add synchronization unless the full performance gate passes.
- **Releasing prefill scratch worsens next-turn TTFT:** keep it resident or use proven lifetime reuse; idle savings alone do not satisfy the speed requirement.
- **Smaller full-KV rungs increase copies:** keep the existing 1.25x ladder unless transition-inclusive evidence favors the candidate.
- **Baseline coherence/admission blocked:** use small synthetic tests for development, but leave full-model acceptance pending. `spec/4bpw-coherence-memory-pressure` retains ownership of its unresolved coherence and admission gates.
- **Host memory unavailable:** obey `gpuq`; do useful non-model work. Do not terminate unrelated processes or force unsafe acceptance runs.
- **Dirty working tree:** freeze relevant source state; preserve unrelated edits and stage only owned files. Worktrees use separate `CARGO_TARGET_DIR`.

## Requirement mapping

| Requirement | Tasks |
|---|---|
| R1 accounting/baseline | T1, T9, T11 |
| R2 decode scratch | T2, T10 |
| R3 scratch reuse | T3, T4, T10, T11 |
| R4 sliding KV | T5, T6, T7, T10, T11 |
| R5 full KV | T8, T9, T10, T11 |
| R6 lifecycle/admission | T7, T8, T9, T10 |
| R7 exactness | T2–T10 |
| R8 memory | T1, T9, T11 |
| R9 performance | T1, T4, T7, T8, T11 |
| R10 discipline | All tasks |
