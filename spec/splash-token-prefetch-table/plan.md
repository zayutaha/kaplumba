# plan: token-keyed prefetch table

## Data (offline gate)
Loader joins decode cycle records (input tokens, verified, retained) with per-block route records (selected[row*11+k], 10 routed + shared marker) per (request,cycle). bench/token_table_load.py, bench/token_table_replay.py (copies; originals in the engine worktree dev/tools/). Per-layer 93-slot LRU, table learns from all verified rows (rejected-draft rows are fine: L0-2 routes are token-determined; measured better than accepted-only, recall .367 vs .351), looks up all verified rows (anchor-only lookup loses 2/3 of recall: .119).
Result (evidence/replay-gate.txt): prose-like chat/explanation families recall .33-.35 / precision .78-.80 over L0-2; L0 alone .40-.43/.86-.88; run1 single-session .32/.78; table with 1024 entries/layer loses ~10% of unbounded recall; 256 entries loses 25%.

## Engine touchpoints (worktree wt-token-table, branch agent/token-table)
- runtime/model/TokenExpertTable.hpp (new, header-only): R1.
- runtime/ops/MoE.hpp: MoeBuffers gets `metal::MetalBuffer inputTokens` (uint32 per row, host-visible, filled by the cycle's embedding input) - diagnostic-style optional, empty for non-Qwen paths.
- runtime/model/QwenTarget.{hpp,cpp}: QwenTargetVerifyBuffers.inputTokens set from Runtime encodeTargetVerifyBatchForward (DecodeTensor::InputTokens), copied into MoeBuffers for each block; cycle-start hook before layer 0.
- runtime/model/ExpertStore.cpp: PartTiles carries selectedExperts + inputTokens; Impl::load learns (R2); candidates helper used by the post-stage plan (line ~2596) and the `early` path (~1713) (R3); new Impl::tokenCycleStart host step (R4); counters (R6); flag parsing (R5).
- runtime/ops/MoE.hpp MoeExpertStream gets a virtual addCycleStart(graph, buffers) (default no-op), implemented by ExpertStore.

## Sequencing
T1 replay gate -> T2 table class + unit tests + C++/Python parity -> T3 plumbing of tokens/selected into the store (no behaviour change, flag off) -> T4 learning + counters (flag on, no prefetch yet; measures precision/recall online) -> T5 block 1..K-1 use -> T6 block 0 cycle-start use -> T7 real-model identity + ABAB -> T8 footprint + notes. Each independently committed.

## Memory
Table = layers * entries * 32 B (3 layers * 1024 * 32 B = 96 KB; 8 layers = 256 KB), allocated once at store construction. Offset: the recentRouted rings (48*32*4 B = 6 KB) are removed under the flag and the per-block `predictionCandidates`/scratch reserves are untouched; the net is measured, not assumed (T8). Footprint noise on this box is ~MB, so the claim is "<= 0.3 MB, not distinguishable from the baseline; peak footprint compared on/off".

## Risks
- L0 lead time is only the L0 mixer (the draft's tokens exist only after the draft ran in the same graph): benefit at L0 may be small; anchor-only prefetch is not worth it (recall .12).
- Extra host step per cycle (command-buffer split). Fallback: ship only the block 1..K-1 use.
- Speculative bytes may delay demand reads: reuse existing priority + halt; measure wasted MB.
- Learned entries could go stale across topic shifts: counts halve at 15; LRU within set.

## Requirement -> task map
R1 T2; R2 T4; R3 T5; R4 T6; R5 T3/T4; R6 T4; A1 T1; A2 T2; A3 T7; A4 T7/T8; A5 T8.
