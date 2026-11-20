# Assignment T4–T6 — Phase 1 disk-pipeline levers (R3/R4)

ONLY START THIS TASK if R2 (worker T1–T3) says KEEP Phase 1 (SSD busy < 90% of decode wall).
Check /Users/zayaantaha/.kaplumba/dev/wt-70-t1/out/R2-verdict.md before starting.

Goal: keep the SSD busy more of each decode cycle and measure the tok/s gain. Each lever is
independently flag-gated, default off, and measured alone (ABAB ×2 pairs minimum) before stacking.

## Read first
- Spec R3/R4, plan.md Phase 1 steps 3, tasks.md T4–T6.
- Code map (from recon; verify in your worktree): `ExpertStore.cpp` `Impl::load` L3306-3560,
  `Impl::stage` L1945-2215, `Impl::readPiece` L1872-1937, `ExpertStore::addLoad` L4018-4140,
  `MoE::addExpertLoad` (MoE.cpp:704-710, dispatch `moe_expert_load`), expert matmul
  `MoE::addRouted` L507-616, `moe_combine` L611-615 (kernel moe.metal:451-476, fixed `slot` summation
  order), next-block router prediction at ExpertStore.cpp:4072-4074.
- Phase 1 trace in wt-70-t1 (if available) identifies where the idle gaps are; read its R2 verdict
  and analysis to choose which lever to try first.

## Steps (work ONLY inside your worktree)
1. Lever (a) `SPLASH_PHASE1_PER_ARRIVAL=1`: when an expert's read completes, encode that expert's
   gate/up/down GPU work immediately instead of waiting for the layer's last read. Use a small
   per-arrival command buffer or shared-event signal; keep the combine accumulation in the fixed
   `slot` order so greedy output is BIT-IDENTICAL to flag off. If a full implementation is too large,
   implement the smallest correct subset (e.g. only demand reads, one round) and say so explicitly.
2. Lever (b) `SPLASH_PHASE1_EARLY_LOOKAHEAD=1`: issue layer L+1's lookahead reads at router L+1
   prediction time rather than after layer L's MoE. Measure wasted bytes from /status; gate: must
   not grow >10% vs off.
3. Lever (c): re-sweep SPLASH_SSD_READERS 8/12/16 on the best of (a)/(b), ABAB ×2 pairs minimum each.
4. Build: `make BUILD=build-wt-70-t4 -j<N>`. All model runs via gpujob.py with run69.py harness at the
   10.7 GB config (EXPM=4950M, shared pool, scenario tg4); compare to installed baseline binary
   ~/.kaplumba/bin/stack/splash and to your own flag-off binary. ABAB ×2 minimum, medians + spread.
5. Bit-identity: greedy ident suite with flag on vs off (spec 58 bench/ident.py, `--verify auto`,
   one model at a time through gpujob). Coverage claim requires a sabotage run that fails (e.g.
   deliberately change the combine summation order and show ident fails); record its message.
6. Write ./out/phase1-result.md (R4): table of busy %, tok/s, wasted bytes, gain vs spread, and which
   levers are KEPT (gain > spread). Label MEASURED / DERIVED.

## Hard rules
- Only your worktree. No installed binary changes, no model changes, no quantisation change, no KV
  quantisation, no memory increase, no Python in engine code, no new/external hardware ideas.
- Do not touch SlotRecycler or the carry-over files. Do not git add/commit.
- Finish with a short summary: levers implemented, ABAB numbers, kept/killed levers, sabotage message.
