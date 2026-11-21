# w1-L20-inte — L20 cross-layer pipelining, stance `integrator`

Read: WORKER-RULES, LENSES, FACTS, spec.md, splash-chat:25-45, ExpertLookahead.hpp,
Qwen4ExpTarget.cpp:626-757, CommandGraph.hpp, MoE.hpp, ExpertStore.cpp:4060-4140 & 1980-2054,
MoE.cpp, model/frame.py, splash-overlap-expert-wait/implementation_notes.md, w0-F8e-b/c, w0-F8c-b,
splash-ssd-read-ceiling/implementation_notes.md. No model run, no build, no edits outside this file.

## Integrator finding first (the pair and the blocker)

The pair that can **multiply** is L20 (hide fixed GPU/host work under SSD reads, `h` in
`model/frame.py:7`) × a byte lever (L01/L02/L04): `wall = (1-h)G + max(hG, B(1-f)/R)`.
`h` is inert while I/O dominates — at BASE `B·(1-f)/R ≈ 140 ms/cycle ≫ G = 32.73 ms/cycle`, so
even `h=1` gives only 14.65 tok/s (MEASURED-run of `model/frame.py`, DERIVED from its constants
`frame.py:9`; FACTS.md:131-133,141). `h` starts to matter only once bytes are cut to `x ≲ 284`
MB/token (`x_needed(h=1)=284`, `x_needed(h=0)=174` — DERIVED via `frame.py:19-24`, matches
FACTS.md:144-145). So L20 is a **post-byte-cut multiplier**, never a first lever.

**What the shipped stack already does that blocks this lens:** three of L20's four mechanisms ship
and are flag-gated ON: `SPLASH_EXPERT_EXECUTION=overlap` (`splash-chat:26`), early-ahead two-block
read pipeline (`:30`, ExpertStore.cpp:1076-1082,3452-3463), and the 1-layer lookahead partial-sum
chain (`:39`, ExpertLookahead.hpp:3-36, Qwen4ExpTarget.cpp:649-656). These already overlap the
resident expert tiles + next-layer front-half with the demand read (`hostDeferred`/`resume`,
CommandGraph.hpp:106-113; ExpertStore.cpp:4092-4117). The blocker is the **exact dependency
chain**: layer l+1's exact router input is layer l's exact MoE output, available only after
`finish(demand)` and the arena repack, so l+1's exact dense/combine work cannot enter l's read
window. The provisional lookahead output is explicitly thrown away and rewritten before the
exact pass reads it (`ExpertLookahead.hpp:6-8`, `Qwen4ExpTarget.cpp:708-710`) — reusing it
exactly is impossible because the *input* differs even when the routes match. The whole
realisable movable budget is 3.2 ms missing-tile tail + ~2 ms shared slices + 0.18 ms measured
pre-read host planning (`splash-overlap-expert-wait/implementation_notes.md:54-58`,
`w0-F8e-b.md:35`), i.e. `h_real ≈ (3.2+2.0+0.18)/32.73 = 0.164` (DERIVED), and shipped overlap
measures ~0% over full (11.330 vs 11.331 tok/s, `splash-overlap-expert-wait/implementation_notes.md:50-52`).
Ideal "all 41 ms GPU under reads" (+50%) is unreachable: 73% of demand loads unpredicted
(`splash-overlap-expert-wait/implementation_notes.md:59`, overlap-audit Q2).

---

### IDEA 1 — Close the residual h-budget: shared-slice + missing-tail tiles in the same-layer deferred window
- lens / stance: C (L20) × D (L18 per-arrival compute), integrator.
- mechanism: In `ExpertStore::addLoad` (ExpertStore.cpp:4092-4117) the shipped `hostDeferred`
  window already runs `addRoutedResident` + the lookahead chain while the host issues/waits for
  demand reads. Two GPU pieces still run **after** `resume()`, in `MoE::add` → `addRouted`
  (MoE.cpp:411; audit `splash-overlap-expert-wait/implementation_notes.md:17,21`): (a) the
  missing-tile down tail (≤3.2 ms/cycle, notes:54) and (b) the shared expert's gate/up/down tiles
  (≤~2 ms/cycle, notes:55; placement UNVERIFIED at notes:34,75). Add a flag-gated path where
  `addRouting` emits the shared-slice tile descriptors into the same descriptor list
  `addRoutedResident` consumes, so those tiles dispatch in the deferred interval. Keep the
  combine's fixed route order (shared summed after routed; `MoE.hpp:45-50,98-103`,
  `MoE.cpp:143-174,275-303`) and do **not** add per-expert host steps (each costs pickup+signal
  ≈1.8+1.7 ms/cycle, notes:18,69).
- exact because: identical kernels, inputs, tile descriptors and slot writes; only the dispatch
  position (before vs after the read wait) changes. The shared segment is a separate projection
  summed in a fixed order after routed experts (`MoE.hpp:98-103`); no route, weight, quantisation
  or reduction-order change. Same guarantee the shipped lookahead relies on.
- memory delta: 0 MB (reuses existing `MoeScratch.tileDescriptors`/`tileCount`, `MoE.hpp:200-219`).
- gain arithmetic: `h += (3.2+2.0)/32.7255 = 0.159` (DERIVED from notes:54-55 and FACTS.md:131).
  Run of `model/frame.py`: at `x=253.8` (Belady, FACTS.md:36-38) → 19.98 vs 19.02 tok/s (+5.0%,
  DERIVED); at BASE `x=472.6` → 12.26 vs 11.88 (+3.2%, inside the 12.19±spread measurement,
  FACTS.md:12). `x_needed@24.4` falls 174→191 (DERIVED). This is a multiplier only; alone it
  cannot reach 24.4. If `h` is capped at the 3.2 ms tail only (shared already resident), gain
  ≈+3.2% at Belady (DERIVED).
- dead-list check: closest is "Overlap-expert-wait / D2+D3" KILL (`splash-overlap-expert-wait/
  implementation_notes.md:7,54-56`; FACTS.md §Dead:119; `w0-F8e-b.md:32`). Changed condition:
  that kill applied a 5%-standalone gate on a 123 ms @15 GB cycle and left D3's placement
  unverified (notes:34,75); this idea claims **no standalone 5%** — it is explicitly sequenced
  after a byte cut (`x≲284`, where `h` is in the active `max` term) and first verifies placement.
  D2's per-expert host steps are *not* re-proposed (notes:69).
- cheapest offline test: read-only audit of `MoE.cpp:143-174,275-303,411` to see whether shared
  tiles already run in `addRoutedResident`; then replay the spec-36 piece timestamps
  (`36-late-read-trace/implementation_notes.md:14`) to bound real movable ms/cycle and feed that
  `h` to `model/frame.py`. No model run. Sabotage: set `h=0` and confirm the Belady gain vanishes.
- confidence: low — gain ≤5% and inside spread at BASE; shared placement unverified; cannot
  approach 24.4 alone.

### IDEA 2 — Freeze the shipped overlap stack; gate any L20 stage behind a byte cut
- lens / stance: C (L20) × A/B (L01/L02/L04 byte levers), integrator (ordering result).
- mechanism: A concrete PLAN-2X change, not an engine change. Treat the shipped cross-layer trio
  (`SPLASH_EXPERT_EXECUTION=overlap`, `SPLASH_EXPERT_EARLY_AHEAD=1`,
  `SPLASH_LOOKAHEAD_PARTIAL=1+REUSE_DOWN`, `splash-chat:26,30,39`) as frozen and already
  exactness-proven. Do not spend a stage on reader count, prefetch limit, lookahead depth, early
  spec submit or deeper chains — all killed (FACTS.md §Dead:114-115; `w0-F8c-b.md:18-19`;
  `w0-F8e-c.md:107,115-116,124`; depth-2 = −8% and +11 MB/token). Only after a byte lever proves
  `x≲284 MB/token` offline, re-evaluate IDEA 1 with the frame model and fund it iff its forecast
  clears the 70% pilot gate (`spec.md:66`).
- exact because: no engine change; the frozen flags are the shipped, identity-tested stack
  (FACTS.md:73-80, `splash-chat:35-39`). Exactness cannot regress.
- memory delta: 0 MB.
- gain arithmetic: at the largest realisable `h=0.164`, 24.4 tok/s needs `x=192` vs `x=174`
  at `h=0` (DERIVED via `frame.py:19-24`); at the unreachable `h=1`, `x=284`. So L20 relaxes
  the byte requirement by only 4–10% (DERIVED), i.e. it multiplies a byte win but cannot
  substitute for one. Belady (`x=253.8`) + realisable `h=0.159` = 19.98 tok/s (DERIVED), still
  short of 24.4.
- dead-list check: closest are the killed re-tunes of this same stack (prefetch/prediction
  05/11/14/36/38/39/46/72 D30, FACTS.md:114; deeper lookahead, :115). This idea does **not**
  re-propose any — it freezes them and changes only stage ordering, so no kill is invalidated.
  The "+10-15% pipelining ≥2 layer-sets" number (`w0-F8e-c.md:109`,
  `splash-ssd-read-ceiling/implementation_notes.md:36,39`) is an SSD-only harness result already
  realised in the shipped readers (SSD_READERS=8/AHEAD_READERS=6, `splash-chat:31`), not a new gain.
- cheapest offline test: run `model/frame.py` with (a) BASE, (b) Belady `x=253.8`, (c) `h` from
  IDEA 1; show 11.88/19.02/19.98 and `x_needed=174/191`. Sabotage: set `h=0` and confirm the
  gate flips to `x=174`, proving the ordering claim.
- confidence: high — follows algebraically from the calibrated frame model (FACTS.md:128-133)
  and the consolidated dead list; makes no new speed claim.
