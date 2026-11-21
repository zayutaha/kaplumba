# L18 (archaeologist) — per-arrival expert compute, at 10.7 GB

## Archaeology verdict first

The engine already *has* per-arrival compute and it is ON in the shipped config:
`SPLASH_EXPERT_EXECUTION=overlap` (`splash-chat:26`) → `MoeStreamExecution::ResidentSplitOverlap`
(`ExpertExecution.hpp:36-53`). In round 0 it issues the layer's reads in a **deferred host step**,
runs the **resident gate/up** on the GPU inside that window, then `resume()`s and repacks the
missing experts; the down pass and combine run once over all tiles afterwards
(`ExpertStore.cpp:4093-4128`, `MoE.cpp:657-663,521-525,611-615`). `LOOKAHEAD_PARTIAL=1` +
`REUSE_DOWN=1` (`splash-chat:39,37`) additionally run the resident **down** + combine in that
same window for the provisional 1-layer chain (`MoE.cpp:665-677`, `ExpertLookahead.hpp:147-155`).
So the resident half of per-arrival compute is fully built and shipped.

Its measured worth is small: **overlap ≈ full** (11.330 vs 11.331 tok/s at 9.2 GiB,
`splash-overlap-expert-wait/implementation_notes.md:51`; +6% only in a different config, :52).
The wait is batch-level, not per-expert: one `readers->finish(*demand)` per layer
(`ExpertStore.cpp:2172`, after `startScheduled` at :2124). All *missing* expert compute therefore
starts only after the whole batch lands (`26-haiku-idea-sweep/out/h2-host-gpu.md:15-23`).

**Ceiling of this lens at 10.7 GB:** MoE op-timer 16.68 ms/cycle @15 GB (`FACTS.md:43`), of which
the resident part is already hidden. Missing fraction = 1 − 0.52 = 0.48 (`FACTS.md:14`), so the
remaining hideable tail ≈ 0.48 × 16.68 = **8.0 ms/cycle** [DERIVED; the 15 GB op-timer is a proxy
for 10.7 GB, so the proxy is a GUESS]. That is 4.8% of the 168.2 ms/cycle (`FACTS.md:15`):
168.2 − 8.0 = 160.2 ms → **12.83 tok/s**. 24.4 tok/s needs 84.3 ms/cycle (`FACTS.md:32`), i.e.
an 83.9 ms/cycle cut; L18 covers at most 9.5% of it. **This lens cannot deliver 2x.** It is a
stackable ~5% at best, and only if arrival spread permits.

---

### IDEA per-expert arrival gating of MISSING tiles (D2), repriced at 10.7 GB
- lens / stance: L18 / archaeologist (unbuilt extension of a shipped half-mechanism).
- mechanism: Replace the single batch barrier `readers->finish(*demand)` (`ExpertStore.cpp:2172`)
  with a small number of **group completion counters** (say 2–4 per layer, not one per expert —
  the grouping keeps the extra host-step count bounded between today's 48/layer-batch and the
  killed per-expert design). Between two completions, dispatch gate/up for the tiles whose three
  planes have landed, using the existing `graph.hostDeferred(...)/graph.resume()` primitive
  (`ExpertStore.cpp:4093-4098,4117`) already used for resident gate/up. On the shipped `staged`
  tile (`splash-chat:27`) also try the tile's down immediately after its gate/up; the Register
  tile cannot, because `moe_prepare_table16` rewrites `groupedInput` in place
  (`h2-host-gpu.md:18-19`, `MoE.cpp:521-525`).  No flag exists today — this is a new flag, but
  every primitive it needs is already in the tree.
- exact because: gate/up writes each expert's own staging slot, so computing it early changes no
  value. `moe_combine` sums by `routeRows`/`routingWeights` in a **fixed slot/route order**
  (`MoE.cpp:611-615`; also `h2-host-gpu.md:50`), so a different *compute* order is bit-identical.
  Every provisional value stays in scratch; the exact pass is otherwise unchanged.
- memory delta: 0 net — reuses the existing arena slots, staging places and `expertOutput` tile
  slots. A few counters (<1 MB). Does not touch Cached Files / wired / swap.
- gain arithmetic: missing fraction 0.48 (`FACTS.md:14`) × MoE op-timer 16.68 ms/cycle
  (`FACTS.md:43`) = 8.0 ms/cycle hideable [DERIVED; proxy GUESS]. 168.2 − 8.0 = 160.2 ms/cycle
  → τ/0.1602 = **12.83 tok/s, +5.2%** [DERIVED]. At 15 GB the same tail was 0.186 × 17.35 =
  3.2 ms/cycle (`splash-overlap-expert-wait/implementation_notes.md:48,54`) → **×2.5 at 10.7 GB**,
  which is the changed condition. Hard gate from the source: gain per layer is
  `min(gate/up time of early-landed experts, arrival spread within the batch)`
  (`h2-host-gpu.md:54`); if median spread <0.5 ms/cycle the idea dies (:57).
- dead-list check: closest kill is **"67: release cold experts to GPU as reads finish (per-arrival
  compute)" KILL** — "whole MoE GPU bucket only 16.7 ms; each extra host step ~3.5 ms/cycle"
  (`w0-F8c-b.md:12`), also "70: per-arrival expert compute (T4) KILL (prior negatives)"
  (`w0-F8c-a.md:98`). Two things changed: (1) that kill's world was 18.6% miss / 3.2 ms tail
  (`splash-overlap-expert-wait/implementation_notes.md:48`); at 10.7 GB it is 48% miss / ~8.0 ms
  [DERIVED] and read window ~140 ms/cycle [DERIVED: 472.6 MB/tok × 2.055 = 971 MB × 0.699 /
  4.84 GB/s = 140.2, from `FACTS.md:14,15,131-133`] vs 33–66 ms @15 GB
  (`splash-overlap-expert-wait/implementation_notes.md:41-43`). (2) The kill's cost objection was
  *extra host steps*; the design above reuses the existing per-layer deferred window and groups
  completions, so it adds ≤1 extra host step per layer, not one per expert. Not a re-proposal of
  `SPLASH_PACKED_MERGE` (killed, `w0-F8c-b.md:27`) — no bytes change.
- cheapest offline test: (a) `routes.jsonl` (`FACTS.md:101-103`) — for each cycle×layer count
  `inverse == kNoSlot` routes and the 8-row spread; multiply the per-layer missing-tile count by
  16.68 ms / (tiles per layer) to check the ~8 ms/cycle bound (no model, minutes). (b) Arrival
  spread is **NOT FOUND** offline: it needs `SPLASH_EXPERT_SERVICE_TIMING` /
  `SPLASH_EXPERT_SLOT_TRACE` per-expert `read_start/finish` (`FACTS.md:148-149`,
  `ExpertStore.cpp:100`), which requires one guarded model run. Gate: kill if spread <0.5 ms.
- confidence: **low-med** — arithmetic and exactness are solid, but the decisive arrival-spread
  number is not on disk and the absolute gain is only ~5% even in the best case.

---

### IDEA move pre-read host planning into the previous layer's deferred window (D1)
- lens / stance: L18 / archaeologist (the deferred window exists and is used for GPU work; the
  host planner was left in front of the reads when the window was short at 15 GB).
- mechanism: `Impl::load` does staging/group/job planning at `ExpertStore.cpp:3306-3405` *before*
  `startScheduled` (`:2124`) issues the demand reads; the batch then blocks at `finish` (`:2172`).
  Move that pre-read planning into the preceding layer's `hostDeferred` window
  (`ExpertStore.cpp:4093-4098`), so this layer's reads are submitted at the moment its router
  output is ready instead of after the plan. Note the *early-ahead* planning (`:2144-2171`) is
  already inside the read window — only the staging-plan prefix moves. Pure host reordering.
- exact because: no GPU dispatch order, no buffer contents, no route changes; the same reads are
  issued with the same destinations and the same fixed combine order (`MoE.cpp:611-615`).
- memory delta: 0 (no new buffers).
- gain arithmetic: host staging non-read 10.78 ms/cycle @15 GB (`FACTS.md:45`,
  `splash-overlap-expert-wait/implementation_notes.md:16`). If fully hidden under the 10.7 GB
  ~140 ms/cycle read window [DERIVED above]: 168.2 − 10.78 = 157.4 ms → **13.06 tok/s, +7.1%**
  [DERIVED]. Stacked with the idea above: 168.2 − 8.0 − 10.78 = 149.4 ms → **13.75 tok/s,
  +12.8%** — still 44% short of 24.4. Changed condition: @15 GB the window was only 33–66 ms
  and this 10.78 ms competed with resident GPU work; at 10.7 GB the window is ~140 ms [DERIVED].
- dead-list check: closest is **"67: early submit before deferred wait KILL — 8.22 ms ceiling →
  MEASURED −0.5%"** (`w0-F8c-b.md:19`) and **"early submit before deferred wait KILL"**
  (`splash-overlap-expert-wait/implementation_notes.md:71`). That moved *GPU* submission before
  the wait on a short, contested window; this moves *read issue* earlier and only because the
  window tripled. D1 was explicitly left open, not killed: "needs ≥6.2 ms/cycle movable; reopen
  after one timing run splits host staging into pre-read/post-read"
  (`splash-overlap-expert-wait/implementation_notes.md:8-9,66-67`). 10.78 > 6.2 so the gate is
  cleared on paper; the timing split is still missing.
- cheapest offline test: instrument-free source audit — measure the exact instruction span
  `ExpertStore.cpp:3316` → `:2124` (the pre-read planning body) and prove by static dependency
  analysis that none of its inputs depend on this layer's demand reads. A guarded timing run is
  needed to confirm the 10.78 ms is actually pre-read rather than post-read.
- confidence: **low** — plausible size, but the same family measured −0.5% before and the
  pre-read/post-read split is unmeasured (`splash-overlap-expert-wait/implementation_notes.md:74,76`).

---

## Disposition of the rest of this archaeology dig (do not re-propose)

| mechanism | state at 10.7 GB | source |
|---|---|---|
| `SPLASH_EXPERT_EXECUTION=overlap` (resident gate/up in window) | already shipped; ≈0% vs full @9.2 GiB, +6% in one other config | `splash-chat:26`; `ExpertStore.cpp:4093-4128`; `splash-overlap-expert-wait/implementation_notes.md:51-52` |
| `SPLASH_LOOKAHEAD_REUSE_DOWN=1` (resident down in window) | already shipped; in-window down KILL/at best a prerequisite | `ExpertLookahead.hpp:147-155`; `h2-host-gpu.md:61-66` |
| `SPLASH_EXPERT_DECODE_HOST_STEP_GPU=idle` (spin removal) | default awake (`ExpertExecution.hpp:18-21`); arithmetic ~0 ms, free A/B only | `h2-host-gpu.md:74-75` |
| `SPLASH_PACKED_MERGE=1` (one read per expert) | OFF; ABAB 11.95/11.52 < control; −35% in another test | `PackedMerge.hpp:11-21`; `w0-F8c-b.md:27`; `w0-F8e-c.md:175` |
| `SPLASH_LOOKAHEAD_DEPTH>1`, `DEEP_LIMIT`, `DEEP_INFLIGHT`, `CHAIN=full` | built, default depth 1 / router; each extra depth −1.2 tok/s and +8–10 MB/tok — toxic at the ≤185 MB/tok target | `ExpertLookahead.hpp:20-32,120-133`; `splash-deep-lookahead-default/implementation_notes.md:4-9`; `w0-F8c-b.md:18` |
| `SPLASH_LOOKAHEAD_ROWS<8`, `CHAIN_MOE=0` | diagnostic cost knobs for provisional work; exact but tiny and change prefetch quality | `ExpertLookahead.hpp:31-36,104-117` |
| shared expert into the window | NO-GO, ≤1–2 ms; shared tiles already carry resident=1 | `h2-host-gpu.md:68-70` |
| device-side acceptance kernel / persistent kernel + reader events | unbuilt, +3–5% projected ceiling; would be the enabler for true per-expert completion | `w0-F8c-b.md:58,60` |

**Bottom line for the coordinator:** L18's one re-openable item is per-expert arrival gating of
*missing* tiles, worth ~5% (~12.8 tok/s) at 10.7 GB because the miss rate doubled vs the 15 GB
kill. Even stacked with host-planning overlap it reaches ~13.8 tok/s. It cannot be the 2x path;
treat it as a cheap stackable stage only after bytes/token work.
