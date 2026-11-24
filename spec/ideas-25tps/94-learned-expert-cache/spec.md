# spec 94 — learned expert-cache eviction

## Goal
User 2026-11-24: shrink the expert cache and make it more efficient; "train a model that makes it perfect, fast to
train". Offline (implementation_notes.md): a 15-feature linear model of "will this expert be used at this layer in
the next cycle" evicts better than the engine's LRFU: +1.5–2.2 pt hit rate at 2–4.5 GB per layer-slot count
(≈ +3% tg at equal memory, or ≈ −0.25 GB at equal tg). Implement it as a cache policy in the engine.

## Non-goals / restrictions
- Timing-only: output bitwise identical (eviction never changes values). No memory increase beyond small per-(layer,
  expert) feature arrays (48 x 512 x ~12 floats ≈ 1.2 MB).
- Eviction decision cost must stay negligible (< 20 µs per block on the host).
- Default off: SPLASH_EXPERT_CACHE_POLICY=learned selects it; weights compiled in from linear_weights.json
  (SPLASH_EXPERT_LEARNED_WEIGHTS=path optional override for fast iteration).
- No Python in engine code. Worker does not load the model.

## Requirements
R1. Per (block, expert) feature state updated once per decode cycle at that block's route: last-use cycle, lifetime
    use count / cycles, decayed counts (rates 0.5, 0.8, 0.95), and this cycle's per-row stats over LIVE verify rows:
    rows picking it, sum of routing weights, picked by row 0; decayed weight sums (0.5, 0.85). Prefill features are 0
    weight (coef ≈ 0) — may be omitted. Feature definitions must match learn.py features() exactly (doc each).
R2. Score = intercept + Σ coef_i · (x_i − mean_i) / scale_i (linear_weights.json). Evict the lowest score among
    evictable slots (same eligibility rules as LRFU: never a slot the current job holds/protects).
R3. Wire as a SlotRecycler policy alongside lru/lrfu (ExpertStore.cpp ~1137 lrfuHalfLife, ~4214 SlotRecycler).
R4. Tests: unit test of the feature update + scoring against a tiny hand-computed case; a test that the policy
    evicts the expected slot; a test that protected/in-use slots are never evicted (sabotage: drop the protection ⇒
    fails). Existing expert-store tests pass with the policy selected.
R5. Optional host log line per N cycles: mean eviction-decision µs.
R6. Clean -Werror build.

## Acceptance
Coordinator: greedy identity 4/4 + quick tg A/B at 4540M and 4040M vs LRFU.

## Open questions
None.
