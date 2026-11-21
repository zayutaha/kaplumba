# L22 — GPU-side event waits, command buffers, host sync points (stance: archaeologist)

## What the source actually contains (inventory, read-only)

The shipped binary already carries a sophisticated, mostly-complete event/sync stack — this lens is **not** greenfield:

- `SPLASH_EXPERT_EXECUTION=overlap` is **set in the shipped config** (`~/.kaplumba/bin/splash-chat:26`) and selects `ResidentSplitOverlap` (`ExpertExecution.hpp:42-43`; default is `full`, `:52`). In that mode `ExpertStore::addLoad` does `graph.hostDeferred(load…)`, then `addRoutedResident` (GPU gather + gate/up on resident experts) runs in the "middle" buffer while the SSD read host-step runs, then `graph.resume()` (`ExpertStore.cpp:4093-4127`). The `LOOKAHEAD_PARTIAL` path additionally runs resident **down + combine** inside the same deferred window (`ExpertStore.cpp:4101-4106`, `MoE.cpp:665-677`) — gated on `executionMode == ResidentSplitOverlap` (`ExpertStore.cpp:4032-4034`). So "overlap fixed GPU work under reads" is **already built and ON**.
- `SPLASH_EXPERT_DECODE_HOST_STEP_GPU=awake` is the default (`ExpertExecution.hpp:18-21`); the shipped config does not override it, so it is ON. It enables the host-step runner's 5 ms spin (`MetalBackend.mm:716,723-733`, pickup 26 vs 70 µs, claimed 4% faster) and the GPU-side `host_step_wait` spin kernel (`runtime/metal/kernels/host_step.metal:22-32`) in a dedicated command buffer (`MetalBackend.mm:1224-1234,1251-1257,1299-1304`).
- `SPLASH_EXPERT_DEFER_AHEAD_WAIT=1` (shipped, `splash-chat:32`) starts demand reads first and waits for in-flight ahead reads afterwards (`ExpertStore.cpp:1994-1997,2024-2031`).
- Command buffers split at **every** event signal / host step / resume (`MetalBackend.mm:1662-1710`); queue cap is 512 (`:156,2096`). Awake host steps add one extra buffer each (`:171-173`).

**Conclusion of the archaeology:** the headline mechanisms of L22 are shipped, not half-built. The remaining half-built items are all on the dead list (see "Bound" below). The one genuinely open mechanism is Idea 1.

---

### IDEA 1 — Overlap the host expert read-plan build with the in-flight SSD batch
- lens / stance: L22 (host sync points / command-buffer structure) — archaeologist; the only L22 item with no kill verdict (`w0-F8b-b.md:41`, `w0-F8a-a.md:101`).
- mechanism: In `ExpertStore::Impl::stage/load`, all host work for step L happens strictly after L-1's reads complete: clear state → build groups/pieces (`addGroup` `ExpertStore.cpp:1714`, `splitReadPieces` `:1741`) → write job tables → dispatch reads → wait (`ExpertStore.cpp:2092-2148`). The piece list depends only on the expert's route and staging place, **not on any read completing**, so the L+1 plan can be built on the CPU while L's batch is still in flight. This puts CPU work into the SSD read window (raises the `h`/SSD-busy factor in FACTS §Frame; today `h≈0`, `G=32.73 ms/cycle` fixed, FACTS:133). It uses the existing `startAhead` hook (`ExpertStore.cpp:4090`) and needs no new buffer.
- exact because: identical reads into identical staging spans, identical group/job tables; only the *order* of host computations changes. No kernel, weight, route, quantisation or sampling change (same argument as `60-decode-speed-freebuff/ideas.md:102`).
- memory delta: **0 MB** — the same per-step vectors, built one step earlier; no new Metal or host allocation (`:105`). Total stays at 10.7 GB.
- gain arithmetic: ceiling = all of host staging, MEASURED 10.78 ms/cycle @15 GB (`FACTS.md:45`, `60…/ideas.md:100`) = 8.7% of the 123.41 ms @15 GB cycle (DERIVED). At 10.7 GB there is **no per-bucket ledger** (`FACTS.md:48`), so assume ~10.8 ms/cycle (GUESS). `completeStaged` (`:1391`) must still wait for job slots; spec 60 GUESSes one third is non-overlappable → 3–5 ms/cycle realisable. From BASE 168.2 ms/cycle (`FACTS.md:15`): −4 ms → 164.2 ms → τ 2.055 / 0.1642 = **12.52 tok/s (+2.7%, DERIVED)**. Full 10.78 ms removed → 157.4 ms → 13.05 tok/s (+7.1%, DERIVED). nowhere near 24.4.
- dead-list check: closest kills are (a) "early spec submit before deferred wait" (spec 39) — KILL, MEASURED −0.5% (`w0-F8a-a.md:101`, `39-submit-before-deferred-wait/implementation_notes.md:17-18`), and (b) "per-expert arrival gating" — KILL, each extra host step ≈3.5 ms/cycle (`w0-F8c-b.md:12`, `70/ideas/LOG.md:15-17`). **Changed condition / distinction:** (a) moved *read submission* earlier, this moves the *host plan build* of the next block — explicitly untried (`60/ideas.md:107`, `w0-F8b-b.md:41`); (b) *adds* host steps, this one overlaps existing ones and adds none. Also distinct from `SPLASH_EXPERT_EARLY_AHEAD` (shipped, `splash-chat:30`) which starts already-built ahead reads, not the plan build.
- cheapest offline test: Python over saved `69…/t3/oracle/routes.jsonl` (`FACTS.md:101`) replaying, per cycle, the number of groups/pieces and the fraction of `stage()` work whose inputs are all known before the previous batch completes — bounds the overlappable share with no model load. Add host timestamps around `ExpertStore.cpp:1714/1741/2092-2148` for a real number in the implementation phase. Sabotage: in the replay script, make the L+1 plan depend on an L read completion and confirm the overlap estimate collapses to 0 (proves the script can fail).
- confidence: **med-low** — mechanism and exactness are clean, ceiling is only 8.7%, realisable share is a GUESS and has never been measured; at 10.7 GB it cannot exceed ~+7%.

---

## Bound: why L22 cannot reach 24.4 (negative result, useful to the coordinator)

FACTS §Frame: even **h = 1** (hide *all* fixed GPU+host work under SSD reads) gives only **14.7 tok/s** (`FACTS.md:138`); 24.4 needs bytes/token cuts or τ, not overlap. L22's own mechanisms are already shipped or killed:

| L22 sub-mechanism | status | evidence |
|---|---|---|
| GPU-side event waits / one command buffer / monolithic decode graph | **KILL / PARKED** — T1b correct (0 stale reads, 100,032 boundaries) but ~1.5 ms/cycle (~1%), B case no gain, T1's 5.73 ms *withdrawn*; reopen only with ≥4 ms/cycle timing | `61/tasks.md:9-16`, `61/feasibility.md:90-96`, `w0-F8b-b.md:36` |
| 48 → 1 host-step command-buffer boundaries | **KILL (ceiling)** ≤+0.45 tok/s, high risk, timing claim withdrawn | `69/research-agents/implementation_notes.md:4-6`, `w0-F8c-a.md:63` |
| Host-step GPU awake (spin) vs idle | **DONE / shipped** — MEASURED awake 14.74 (13.93–14.96) vs idle 13.61 tok/s, outside spread; "the 37.6 ms of spin is not removable by idling" | `spec/splash-sampled-tgs/implementation_notes.md:219-222` (spin 37.6 ms at `:215-216`, @15 GB) |
| Early spec submit before deferred wait | **KILL** ceiling 8.22 ms → MEASURED −0.5% | `39/implementation_notes.md:17-18` |
| Merge / sequence host steps | **KILL** MEASURED −27% / −35% | `w0-F8e-b.md:66` |
| Per-expert arrival compute / gating (extra host steps) | **KILL** each extra host step ~3.5 ms/cycle; whole MoE GPU bucket only 16.68 ms | `w0-F8c-b.md:12`, `70/ideas/LOG.md:15-17` |
| Finalize→submit gap off critical path (2.28 ms/cycle) | open but MEASURED only 1.85%; monolithic-graph test showed no clear timing gain | `60/ideas.md:115-121`, `w0-F8b-a.md:38` |

**L22 realistic contribution to the stack: ≤+3% (Idea 1), already-shipped overlap and spin contribute 0 additional.** It is a minor stackable item, not a 2x path.

## Archaeology notes worth carrying forward
- The GPU spin kernel uses a private Metal feature (`#pragma METAL internals : enable`, `thread_scope = 3` system scope, `MetalBackend.mm:157-169`, `host_step.metal:1-26`). All validation comments cite **M5 Max, M5 Pro, M3 Max, M6 — not M4 Pro** (the target). `checkHostStepSpin` self-tests once on the first awake command (`MetalBackend.mm:1384-1401`); if it fails, awake steps silently fall back to plain ones and the GPU idles 75–80 µs per step. No measurement of this self-test's result on M4 Pro was found (NOT FOUND). The spin library `host-step.metallib` **is** present in `build-wt-59-t4i/` and the current server log has no "without keeping the GPU awake" warning, so the shipped binary is probably in the good state — but old data at 7.7 tok/s ran degraded (`splash-sampled-tgs/implementation_notes.md:15-16`), so do not calibrate R2 on it.
- Tuning constants are from the 15–16 GB config and are stale-looking at 10.7 GB: `kHostStepSpin = 5 ms` (`:716`), `kHostStepWaitLoads = 1<<18` = 60–190 ms spin bound (`:157-159`), `kHostStepSpinRecheck = 10 s` (`:169`). `SPLASH_LOOKAHEAD_WAIT_US` has a **stale comment** claiming a 4000 µs default (`ExpertStore.cpp:2358-2360`) while the code uses 1,000,000 µs (`:2361`); shipped config does not set it. None of these is a throughput gain; they are measurement/trap notes.
- All citations above are from read-only source/spec files; no model was loaded, no build, no file edited outside this report, per `WORKER-RULES.md`.
