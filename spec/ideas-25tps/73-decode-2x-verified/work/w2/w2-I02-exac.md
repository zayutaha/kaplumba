verdict: SURVIVES

killing fact (if KILL): N/A — no exactness-breaking mechanism found. I02 is byte-placement + read-coalescing + repack source-offset deinterleave only; every engine path that decides tokens/distribution (router, verify-row choice, repack numerics, combine order, sampler) is invariant to on-disk layout and read order.

recomputed gain (physics angle): contiguous read only helps if it lifts effective R. FACTS §Frame: wall=G+B(1-f)/R, G=32.73 ms, f=0.301, B=472.6 MB/tok × τ 2.055 = 971 MB/cycle. At R=4.84: SSD=971×0.699/4.84=140.2 ms → wall=172.9 ms → 2.055/0.1729 = 11.89 tok/s (model BASE). At capped R=6.69: SSD=971×0.699/6.69=101.5 ms → wall=134.2 ms → 2.055/0.1342 = 15.31 tok/s (+3.42 vs model BASE, +3.1 vs measured 12.19). Byte-neutral co-activation layout (R unchanged) stays ~11.9 — rate gain requires the contiguous file actually reaching R=6.69. — DERIVED from FACTS.md:131-145

what would prove it offline (if SURVIVES/UNSURE):
1. SHA256 each (layer,expert,projection) native block in old packed .bin vs rebuilt gapless/co-activation file; assert all identical.
2. Replay moe_expert_load (gguf_repack.metal:224-240) over routes.jsonl with old vs deinterleaved source offsets; assert arena slot images byte-identical.
3. Assert route_rows/routing_weights unchanged across layouts and moe_combine accumulates in route-slot order (moe.metal:465-474).

notes:
- Slot and repack source keyed by expert ID, not read order: jobSlots[job]=blocks[index].slot[expert], jobSources[3*job+z]=expertAt(group,k,z) (ExpertStore.cpp:1954-1955). Coalescing/reordering reads cannot change which weights load or where they land.
- moe_combine sums in fixed route-slot order via route_rows[route+slot] (moe.metal:465-474); on-disk/read order never enters the fp accumulation, so no summation-order change.
- Repack is integer bit manipulation only (#pragma fp reassociate(off), gguf_repack.metal:1,38-210): identical native bytes → identical MDGG planes → identical matvec.
- Verify row chooser is a prefix stopping rule, exact under rejection sampling: "the rows chosen never change the output distribution" (VerifyBudget.hpp:44-46). The a+b·R timing fit can shift row count, which is still exact.
- Direct evidence: merge A/B identical hashes 96b1babdabe7 in both reps (merge-seq-ab.md:5-6,10). No quant change, no skipped work; sampler, stop tokens, presence state, RRS residuals and KV/GDN commits untouched.
- HISTORY hand-off to history killer: shipped SPLASH_PACKED_MERGE (padding) is dead with 3 measured kills; GE-04's changed condition is gapless rebuild + repack deinterleave claiming bytes stay ≈472.6 (vs padding +14% to 317 MB/tok) — coordinator must judge whether that clears the kill.
