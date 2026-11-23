# Spec 88 — plan
1. Read `ExpertStore.cpp:340-360, 560-760` (floor, minimumBytesOf, capacityPlanOf, SLOTS_BY_LAYOUT validation) and how
   prefill routes acquire slots (route_begin rows up to 2048; lease/claim in ExpertStore / GlobalSlotPool / SlotRecycler).
2. Add `expertFloorLanesEnabled()` (env read like `stagingCycleRows`) and route `minimumStreamedSlots` through
   `floorCycleRows()` = flag ? stagingCycleRows() : kCycleRows. No other change.
3. Unit/plan check: print the capacity plan (pool slots/bytes) flag off vs on; flag off must equal today's 2362-slot
   plan [368,320,394,320,320,320,320].
4. Compute the table: pool slot bytes from pool_init (2,176,045 / 1,510,400 / 1,971,278 / 1,715,200 / 2,585,600 /
   2,124,800 / 2,662,400), target [703,235,813,162,310,83,82]; check Σ arenaBytes(layout, slots) ≤ arena budget
   using the engine's own arenaBytes (alignment); shrink pool 2 then 0 by a few slots if needed.
5. Build `make BUILD=build-wt85`, greedy identity, sabotage (e.g. table with pool counts permuted must still be
   identical — that is NOT a sabotage; use a deliberate wrong-expert or skip-one-expert patch in a scratch build, or the
   test's own sabotage mode), then ABAB tg4 ×5 via gpujob.py with server.log assert_config.
Risks: prefill slot starvation in 80-slot pools (fallback floor 128); LRFU half-life tuned for big pools (keep 512 first).
Mapping: R1→2,3; R2→4; R3→5 (TTFT + prefill logs); R4→5; R5→5; R6→verdict.
