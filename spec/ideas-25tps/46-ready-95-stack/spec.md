# 46 — 95%-ready stack (prefetch trim, global slot pool, late-read rescue)

## Goal
User's core goal: >=95% of routed expert uses ready when compute needs them, with kept-hit pushed toward Belady 87.5%.
Live today (spec 38, confirmed by agy r45/m5 on cap4): resident 81.1, source-ready 5.4, predicted-late 7.9,
unpredicted 5.6 => 86.6% ready. agy r45/m5+m2 (sim, partly GUESS) project +23-27% from four zero-memory pieces.
Verify each live, stack the survivors. Target metric: multi-turn sampled tg/s; report ready% and kept% every run.

## Non-goals / restrictions
No memory increase (footprint bytes). No quality loss (greedy token-identical). No extra slots. Must keep spec 42's
SPLASH_PREFILL_SLOT_MARGIN=8. Spec 45 owns ExpertStore.cpp / SlotRecycler.* until it finishes — R0/R1 below need no
edits there; R2+ start only after the coordinator says spec 45 released them.

## Requirements
R0 (env only, now) Live ABAB SPLASH_EXPERT_PREFETCH_LIMIT 4 vs 10 (and 6), production env, multi-turn bench.
R1 (offline, now) Verify agy r45/m5 claims with numbers from spec 36 t3-trace / r38 caps:
   (a) late reads are delayed by queue order (SsdReaders.hpp:259 ScheduledPriorityOrder — establish the real service
       order: is it a priority_queue with this comparator, and which is served first?);
   (b) layer-0 unscored recentRouted fallback (ExpertStore.cpp ~3211) is ~96% waste, ~9 MB/cycle;
   (c) lead time p50 1.86 ms from depth-1 prediction to need; how much more lead would depth-2 give and what precision.
R2 Flag SPLASH_PREFETCH_L0_FALLBACK=0 to drop the unscored layer-0 fallback if R1(b) holds. ABAB.
R3 Global two-tier slot pool: per-layer floor F (default off), shared remainder evicted by global LRFU, same total slots
   and bytes (layers have different expert sizes: pool by layout so bytes are identical). Sim r40-s5: +0.97 pt vs
   per-layer LRFU. Flag SPLASH_EXPERT_GLOBAL_POOL_FLOOR=F; ABAB F=70 vs off.
R4 Late-read rescue chosen by R1(a)/(c): e.g. reserve readers / deadline order for next-layer predicted reads, or
   depth-2 prediction for high-confidence experts only. Flag-gated. ABAB.
R5 Stack all keepers; final ABAB vs deployed baseline.
Tests for every code change: unit test + sabotage (break it, see the test fail), greedy identity on/off.
## Acceptance
Each piece kept only if ABAB median >= +2% non-overlapping (pieces), final stack >= +5% non-overlapping, footprint not
higher, identity PASS. Deploy final stack default-on with backup. Report ready% and kept% before/after.
## Open questions
None.
