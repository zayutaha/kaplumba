# Spec 88 — single-lane expert slot floor + demand-sized format pools

## Goal
Cut decode SSD bytes ~10% at the same 10.7 GB by letting splash-chat (single user, 1 lane) size its 7 expert format
pools by demand instead of a 4-lane floor. Targets tg/s (tg4 multi-turn sampled), exact output, memory unchanged.

## Background (MEASURED / DERIVED, see spec 87 implementation_notes + sim/)
- Every streamed format pool is floored at `minimumStreamedSlots` = max(kCycleRows·top_k, 128|64) = 320 slots
  (`runtime/model/ExpertStore.cpp:581-588`). `kCycleRows` = maximumBatchWidth (4 lanes) × targetVerifyRows (8)
  (`ExpertStore.cpp:346`), but splash-chat runs ONE lane (`SPLASH_EXPERT_STAGING_LANES=1`, `stagingCycleRows()`
  `ExpertStore.cpp:353`). With one lane a decode cycle routes ≤ 8·10 = 80 experts per block.
- Shipped split 368/320/394/320/320/320/320: pools 5 and 6 serve ONE block each (21, 47) yet hold 1.53 GB (31%) for 4.5%
  of demand (spec 73 r2-a).
- Sim (spec 87 `sim/sim8.py`, P0 trace, LRFU engine formula, page cache LRU 2.5 GB): shipped 619.5 demand MB/cycle;
  floors 128 / 80 (1-block) and slots ∝ access^2.0 = [703,235,813,162,310,83,82] → 553.5 MB/cycle (−10.7%). DERIVED
  tok/s on P0 ledger ≈ 12.2 → 13.1.

## Non-goals / restrictions
- Exact output: greedy bitwise-identical tokens; sampled distribution-exact (placement only; no kernel/format change).
- Steady phys_footprint ≤ 10.70 GB, swap growth 0, `assert_config.sh` PASS, same `--expert-memory 4950M`.
- No multi-lane behaviour change: with the flag off, or lanes > 1, the floor stays exactly as today.
- No new hardware; no drafter retraining; no Python in engine code.

## Requirements
- R1 New flag `SPLASH_EXPERT_FLOOR_LANES=1` (default off/unset): `minimumStreamedSlots` uses `stagingCycleRows()`
  instead of `kCycleRows` when set, everywhere the floor is computed (plan, minimumBytes, SLOTS_BY_LAYOUT validation).
  Unset ⇒ byte-identical plan and behaviour to today.
- R2 The demand table is supplied via the existing `SPLASH_EXPERT_SLOTS_BY_LAYOUT` (one count per layout, in pool
  order); it must fit the arena budget. If the computed table does not fit exactly, scale it to fit and record it.
- R3 Prefill and decode never deadlock or fail for lack of slots with the smaller pools (a route must always find
  free/evictable slots); TTFT measured and reported (no regression larger than the spread is acceptable without note).
- R4 Identity: `75-integrate-p10-p29/test_integration.py` PASS flag on vs off; sabotage run that must fail.
- R5 Speed: run69.py tg4 ABAB ≥ 5 (A = shipped, B = flag + table), medians + spread, footprint, swap.
- R6 KEEP only if B median − A median > spread; else KILL. Record numbers either way.

## Acceptance criteria
- R1–R5 done with evidence under `~/.kaplumba/dev/wt-85-ssd/out/s88/`; verdict KEEP/KILL in implementation_notes.md.

## Open questions
- Whether prefill needs more than 80 slots in a 1-block pool (R3 answers it; if it does, use floor 128 for all pools
  and the sim's next-best table, or 1-block floor = whatever prefill needs).
