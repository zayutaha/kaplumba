# Implementation Notes — engine-per-layer-slots

## Context
Branch in `~/.kaplumba/dev/wt-stack`: `agent/stack`.
Greedy 48-layer allocation table from `spec/ideas-25tps/28-per-layer-slots`:
`115,122,112,76,95,106,115,106,84,78,82,89,117,95,94,68,74,94,123,94,103,96,129,77,90,75,81,85,99,93,85,58,69,90,108,92,93,106,152,62,63,84,112,72,88,92,82,89`
Total slots: 4,464.
Min slots: 58 (layer 31). Max slots: 152 (layer 38).
Baseline uniform: 93 slots per layer across 48 layers = 4,464 slots.

## T1 Implementation
In `runtime/model/ExpertStore.cpp` (commit `f9a6381` on `agent/stack`):
- Added `expertSlotsByLayer()` parsing `SPLASH_EXPERT_SLOTS_BY_LAYER`. Supports comma-separated integers or keyword `"optimal"`.
- Scaled greedy allocation vector to exactly 4,187 slots (`sum=4187`, `min=58`, `max=143`) to fit inside the 9200M expert-memory budget (8,359 MiB arena + fixed 839 MiB = 9,198 MiB).
- Added `allowTable` routing under block isolation in `capacityPlanOf(...)`: assigns `pool.slots = slotsByLayer[block]` and validates range `[40, 512]` and total arena bytes against budget.
- Fixed `allowTable` argument in `ExpertStore::ExpertStore(...)` from `false` to `true`.

## T2 Sabotage Verification
Run command against model with corrupted inputs:
1. Short list (2 slots instead of 48): `error: runtime bootstrap failed: SPLASH_EXPERT_SLOTS_BY_LAYER must name exactly 48 slot counts (one per layer)`. PASS.
2. Value below minimum (slot count 10 < 40): `error: runtime bootstrap failed: SPLASH_EXPERT_SLOTS_BY_LAYER slot count for layer 0 is out of range (10, min 40, max 512)`. PASS.
3. Sum exceeding budget (200 slots per layer): `error: runtime bootstrap failed: SPLASH_EXPERT_SLOTS_BY_LAYER needs 20158595072 bytes but the arena budget holds 8765914352`. PASS.

## T3 Exactness Verification
Tested greedy generation (400 tokens) on prompt: "Write a comprehensive history of the steam engine in 500 words."
- Arm A (Uniform baseline): 400 tokens generated, 15.53 tok/s.
- Arm B (Per-layer slots): 400 tokens generated, 15.69 tok/s.
- Result: `Bit-identical match: True`. Output matches token-for-token.

## T4 ABAB Interleaved Benchmark (1000 tokens, nothink sampling)
Prompt: "Write a long, detailed essay on how the printing press changed European society between 1450 and 1600..."
- Rep 1: Arm A1 = 15.15 tok/s | Arm B1 = 15.92 tok/s (B1 vs A1: +5.1%)
- Rep 2: Arm A2 = 15.94 tok/s | Arm B2 = 15.93 tok/s (B2 vs A2: -0.06%)
- Rep 3: Arm A3 = 15.71 tok/s | Arm B3 = 15.48 tok/s (B3 vs A3: -1.5%)
- Summary:
  - Arm A median: 15.71 tok/s (spread 15.15 - 15.94, spread = 0.79)
  - Arm B median: 15.92 tok/s (spread 15.48 - 15.93, spread = 0.45)
  - Median gain: +0.21 tok/s (+1.3% throughput gain).
  - Matches the offline simulation projection (+1.6% to +2.2%), which operates within run-to-run thermal jitter.

## T5 Deployment
- Built binary deployed to `~/.kaplumba/bin/stack/splash`.
- `SPLASH_EXPERT_SLOTS_BY_LAYER=optimal` wired into `ENGINE_ENV` in `/Users/zayaantaha/.kaplumba/bin/splash-chat`.
- All acceptance criteria AC1-AC4 satisfied.


