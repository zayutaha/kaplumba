# h2-host-gpu: what the GPU does while the host waits on SSD (research only, no runs, no builds)

Code read from `~/.kaplumba/dev/wt-packed/runtime` (`~/.kaplumba/dev/wt-stack` does not exist; wt-packed is the
tree the existing notes cite). Paths below are relative to that runtime dir. Cycle = 100 ms: SSD wait 50, GPU 38,
host 7.5, signal 3.5, encode 1.3 (brief). The GPU-time figure is disputed (see Open measurement at end).

## Verified structure (default and shipping modes)
- Default `SPLASH_EXPERT_EXECUTION` is `full` (`model/ExpertExecution.hpp:52`). Shipping launcher sets `overlap`
  per `scratch/research/verify-r2-gpu.md:86` (not re-checked; launcher file not in this repo).
- Verify layer order (`model/QwenTarget.cpp:449-462`, `ops/MoE.cpp:260-270`): norm, mixer (attention/GDN), router,
  `moe_group_routes`, then `MoE::add` = addRouting, addLoad (host step), addRouted.
- `ops/MoE.cpp:362-381`: in `full`, one `addExperts(... MoeTileExecutionAll)` runs after the host wait. In split
  modes, gate/up for missing tiles, then down for ALL tiles, after the wait. Resident gate/up is the only work
  that can sit in the window, and only in `overlap` (`model/ExpertStore.cpp:2950-2956`).
- The wait is per batch, not per expert: `readers->finish(*demand)` at `model/ExpertStore.cpp:1724`, then a retry
  pass for expired reads (`:1726-1737`), then the check loop (`:1738+`). The GPU cannot start any gate/up of a
  missed expert until the whole batch of that layer has landed.
- Down cannot move into the window on the Register tile: `moe_prepare_table16` rewrites `groupedInput` in place
  (`ops/MoE.cpp:200`, comment at `:376-378`). Staged tile allows it (per `verify-r3-staged-io.md`).
- Per layer the critical path is: mixer(L) -> router(L) -> [wait for misses of L] -> experts(L) -> combine(L)
  -> mixer(L+1). Nothing in layer L+1 can start before combine(L), so the only GPU work that can hide the wait
  is work whose inputs are already known: resident experts of L (overlap mode already does gate/up), the shared
  expert of L (killed, see below), or work based on a *prediction* of L+1 (idea 1).

## Idea 1 (best ceiling): provisional-output lookahead in the wait window (N1 from `scratch/research/fable-r28.md`, "New idea N1")
- Mechanism: while L's misses are in flight, the GPU already holds resident gate/up of L. Finish resident down
  into a provisional buffer, combine with the shared expert, run mixer(L+1) + router(L+1) on that provisional
  state, and issue prefetch for L+1 from those routes. Provisional values are discarded; the exact pass is
  unchanged, so output stays bit-exact. Only the prefetch decisions change.
- Why it is not the dead list: the dead "shadow" pass (idea 05) was resident-only over the whole stack, so its
  error compounded (idea 04: 9-17% median output error per block). N1 re-anchors every layer on the same token's
  real routes and only one layer of error is in play. Still close to 05, so the difference must be shown, not assumed.
- Arithmetic: engine-measured bound, perfect 1-layer prefetch, same arena: 13.7 -> 18.44 tok/s (+34%,
  `fable-r28.md` E1, from `bogus0/oracle3_run.sh`). Simulator at precision .9 / recall .85: 153 -> 133.9 ms (+14%)
  (sim has known bias toward precision gains; learned reranker predicted +7.7%, measured 0). GUESS: +5-10% real.
- Cost: one extra mixer+router pass per layer that has misses, about 0.4-0.5 ms each (fable-r28 estimate),
  placed in the window. Window per layer is ~1.5 ms average host work (`idea-hoststep-overhead.md` section 2),
  so it fits only if the resident down is also in the window (staged tile), or it runs after the provisional
  down and eats the window. This is the first thing to check.
- What could fail: recall of routes from a provisional state; "correct but late" misses (124 of 216/cycle even with
  perfect 1-layer prefetch, E2) mean lead time is short in burst layers L0-2, L12, L22, L38.
- Cheapest test: logging-only run (no prefetch change) that records provisional-route precision and recall against
  actual routes per layer. Kill if recall < 0.7 or precision < 0.8 (fable-r28 gate). Needs the model, so it is
  deferred until drafter training finishes. No offline proxy exists: provisional routes need hidden states.

## Idea 2: per-expert completion signal inside the demand wait (exact, small)
- Mechanism: instead of one ranEvent per layer batch (`ExpertStore.cpp:1724`), publish each expert's readiness
  (all three planes landed) through a counter the GPU polls or an event per group of experts. Then gate/up of
  the experts that landed first runs during the rest of the batch. Combine order is fixed by `route_rows` in
  `moe_combine` (`ops/MoE.cpp:465` (moe_combine)), so a different compute order is bit-exact.
- Why not dead: per-projection split of demand reads was tried on the `wt-learned` branch and closed with no
  gain (`spec/splash-sampled-tgs/evidence/demand-pieces-ab.md`, cited in `verify-r3-staged-io.md`). That split
  changed bytes, not the completion granularity used here. Wait granularity itself is not in the dead list.
- Arithmetic: gain per layer = min(gate/up time of early-landed experts, arrival spread within the batch).
  Gate/up for missed experts is perhaps half of expert compute. GUESS: 1-3 ms per cycle (1-3%). Small.
- What could fail: arrival spread may be < 0.5 ms (the gate in `verify-r3-staged-io.md` line 146: GO if median
  gap >= 0.5 ms, NO-GO if < 0.2 ms). Retry path (`:1726-1737`) can add a full serial round trip on expiry.
- Cheapest test: per-piece completion timestamps from one traced run (not present today; only totals in
  `SPLASH_EXPERT_SERVICE_TIMING`). Offline: none. Needs a run.

## Idea 3 (smaller, exact): in-window down for resident experts on the staged tile
- Mechanism: give resident down its own scratch and run it in the window with `MoeTileExecutionResident`
  (`ops/MoE.cpp:104-106` (oneGateUpPass), `:181-190` (table16)), so only missed-expert down remains after the wait.
- Evidence it is mostly done: REG flag A/B, median 14.67 vs 14.32 tok/s with overlapping ranges (noise)
  (`verify-r2-gpu.md:143`). Gain upper bound ~0.9-1.9 ms per cycle (`idea-intralayer-overlap.md:35`).
- Verdict: KILL unless idea 1 needs the down in the window anyway. Then it is a prerequisite, not a gain.

## Already killed or measured flat (do not re-propose)
- Shared expert in the window: NO-GO, residual 1-2 ms (`verify-r3-structure.md` #1). Shared tiles already carry
  `resident=1` (`scratch/research/idea-intralayer-overlap.md` section 2).
- Overlap vs full: about equal (T7.3ae 11.33 vs 11.12-11.55; qfn 17.09 vs ~16.75, +2%).
- Wavefront verify / row-split early start: 0.4-1.9 ms/cycle ceiling (dead idea 13).
- Launch and handoff plumbing: pickup 1.8 + resume 3.1 ms/cycle, dead ("launch plumbing ~5%").
- Spin removal (`SPLASH_EXPERT_DECODE_HOST_STEP_GPU=idle`, `model/ExpertExecution.hpp:15-25`): arithmetic says ~0 ms
  (`idea-hoststep-overhead.md`). Zero-code A/B only if someone wants the number; low priority.
- Dense kernel bandwidth / GPU kernel work: GPU is idle-waiting, so kernel speed is worth ~half face value while
  SSD-bound (`fable-r28.md` E8: GPU -20% = -7 ms wall).

## Open measurement (decides all of the above)
- GPU time per cycle: brief says 38 ms; `scratch/research/cycle-gap-trace.md` says 7.8 ms (span minus spin);
  `idea-hoststep-overhead.md` says the 37.6 ms "spin beyond window" is real layer compute overlapped by the spin;
  `fable-r28.md` says ~58 ms resident + 16 ms gap. These cannot all hold. Until one per-layer timeline exists
  (host window vs GPU start/end per step), idea sizes above are arithmetic on contested numbers.
- Cheapest settle: one traced run with per-step GPU start/end and host window (needs the model, after training).

## Status
- No code, builds, or model runs. No repo edits other than this file. tasks.md not touched (coordinator merges).
- Not committed.
