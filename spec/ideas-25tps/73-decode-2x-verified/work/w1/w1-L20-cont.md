# w1-L20-cont — Lens L20 (cross-layer pipelining), stance contrarian

## Frame attack (the contrarian answer)

**What must be true for L20 to reach 24.4:** the frame's `h` (fraction of the fixed GPU+host
time `G` hidden under SSD reads) must move from ~0 toward 1. `model/frame.py` (coordinator-run,
BASE check 11.88 vs measured 12.19) gives: `h=0` → 11.88 tok/s; `h=1` alone → 14.65;
`h=1 + SSD 6.69 + −12.4% bytes` → **23.12 tok/s**, still below 24.4 (frame.py:37-40; FACTS.md:138-143).
It also relaxes the byte target from `x ≤174 MB/token` at `h=0` to `x ≤392` at `h=1, R=6.69`
(frame.py output; FACTS.md:144-145). So `h` is the biggest *single* lever in the model — but even
its physical maximum misses 24.4.

**The number that kills it as a standalone path:** the shipped stack ALREADY does this lens.
`splash-chat` ships `SPLASH_EXPERT_EXECUTION=overlap`, `SPLASH_EXPERT_EARLY_AHEAD=1`,
`SPLASH_LOOKAHEAD_PARTIAL=1`, `SPLASH_LOOKAHEAD_REUSE_DOWN=1`
(`~/.kaplumba/bin/splash-chat:26,30,39`), including 1-layer resident-only lookahead chained through
the next layer's front half + router and 2 blocks of reads in flight (`ExpertLookahead.hpp:3-8`,
`ExpertStore.cpp:1076-1082`). Its measured value over full/serial is **~0%** (overlap 11.330 vs
full 11.331 tok/s, `splash-overlap-expert-wait/implementation_notes.md:51`); the GPU-side headroom
*beyond* shipped is bounded at **2.7–4.2% (< the 5% gate)** (`...:53-58`). More of the same is
byte-negative: depth-2 lookahead measured **−8% and +11 MB/token** (FACTS.md:115; `w0-F8b-a.md:14`),
and the lookahead chain itself puts **+25 ms/cycle GPU on the critical path** before REUSE_DOWN
(`ExpertLookahead.hpp:120-126`, `splash-overlap-audit/report.md:30`). Because 73% of demand loads
are *unpredicted* (scheduling bound) and only 27% predicted-but-late (overlap-audit/report.md:35-37),
the residual dependency — layer l+1's router needs layer l's fully-combined output — means there is
no exact way to issue l+1's reads earlier. Cross-layer pipelining's natural mechanism (predictive
read-ahead) therefore *adds* bytes at exactly the moment the plan needs ÷2.56 fewer of them
(FACTS.md:33). It points the wrong way.

**The angle everyone missed:** the frame's `h` is not the same knob the engine's lookahead flags
turn. Those flags change *when reads are issued* (they shrink the wait term), not "hide G under
reads." The only h-bearing overlap that is both exact and not already shipped is a **host-scheduling**
move: the pre-read planning block runs today with the device idle. It was never measured because
nobody split host staging into pre-read/post-read. Second, the frame assumes `o≈0` and admits
"SSD busy % at 10.7 GB is NOT measured" (FACTS.md:133,148-149), while the shipped stack has
ResidentSplitOverlap hiding ~14 ms/cycle of resident MoE (`expert-wait notes:47`) — these are in
tension and only a trace resolves them. Calibration, not another kernel, is the missing asset.

---

### IDEA 1 — Move pre-read host planning under the first demand read (D1)
- lens / stance: L20 / contrarian — the *only* cross-layer-overlap sub-mechanism not already killed; the shipped lookahead is a decoy.
- mechanism: `ExpertStore::Impl::load` builds the staging round (`pending/places/addGroup/addJob`, `ExpertStore.cpp:1866-1886`) **before** `startScheduled(demand)` issues any read (`:1889-1896`), so the SSD sits idle during planning. The plan depends only on the current cycle's routes + slot table, not on any read result. Issue block 0's demand reads first (or move planning into the previous layer's `hostDeferred()`/`resume()` window, `CommandGraph.hpp:85-93`; `ExpertStore.cpp:3593-3600`) so the 10.78 ms of host planning overlaps the read it feeds. Pure host reorder; no new dispatch, no data changed.
- exact because: it reorders host bookkeeping relative to I/O. The set of reads issued, their demand-first priority, and the fixed combine order are byte-for-byte unchanged; no expert output, routing weight or sampling step is touched.
- memory delta: 0 MB (no new buffers; reuses existing staging/jobs buffers).
- gain arithmetic: ceiling = 10.78 ms/cycle host staging (`29-cycle-reconcile/evidence/reconcile.md:16`) hidden against `G = 32.7255 ms/cycle` (FACTS.md:131) → `h ≈ 0.33`. From `model/frame.py` (script on disk, MEASURED output): `h=0.33, R=4.84` → 12.67 tok/s and `x_needed` rises 174→210 MB/token; with `R=6.69` → 16.65 tok/s. The 15 GB study put D1's ceiling at +9.5% with realistic movability unknown (`splash-overlap-expert-wait/implementation_notes.md:57`). Even fully realised this is a ~+7% stacking item, **not 2x** (DERIVED).
- dead-list check: closest kills are "overlap GPU-side expert-wait beyond shipped" (headroom 2.7–4.2% < 5%, `...:53-58`) and "early spec submit before deferred wait" (−0.5%, `w0-F8a-b.md:58`). The first kill explicitly *excludes* D1 and says "Reopen only after one timing run splits host staging into pre-read/post-read" (`...:8-9,66-67`); the second targets a different (submit-gap) stage. Changed condition: none yet — the gate measurement has not been run, so this is a flagged-open item, not a re-proposal of a killed idea.
- cheapest offline test: split the 10.78 ms host-staging counter into pre-read vs post-read phases from saved cycle logs (`splash-exactness-recheck/evidence/{T,auto}/cycles.jsonl`, @15 GB) as a first bound; decisive version adds one host-phase timer to the shipped `SPLASH_EXPERT_SLOT_TRACE` (ExpertStore.cpp:100, bounded by `..._LIMIT_BYTES`). Kill if movable pre-read time <~4 ms/cycle at 10.7 GB (the 5% gate scaled to the 81.85 ms/token wall).
- confidence: **med-low** — mechanism is exact and free, but shipped overlap already measures ~0% and the movable fraction is unmeasured, so the prior is poor.

### IDEA 2 — Offline predictability bound: is cross-layer read-ahead dead at 10.7 GB too?
- lens / stance: L20 / contrarian — answer the frame's missing calibration from data already on disk instead of trusting `o≈0`.
- mechanism: `FACTS.md:133,148-149` states SSD busy % at 10.7 GB is NOT measured and the frame assumes `o≈0`. Use the saved `69…/t3/oracle/routes.jsonl` (592 cycles × 48 layers, 8 rows × 11 routes, `inverse` = arena slot or `kNoSlot`, `verify_rows`, row contexts — FACTS.md:101-103) to compute, per layer l, the fraction of layer l+1's demanded experts that were resident or determinable from layer l's rows at the moment l+1's reads would have to be issued. Combine with the measured lookahead cost (+25 ms/cycle GPU, +11 MB/token per depth) to bound how much of the demand wait any cross-layer prefetch could hide at this exact arena size. Pure offline analysis; no engine, no model.
- exact because: analysis only — it changes no code, no quantisation and no sampling. Its output is a bound used to decide whether to spend a build on L20 at all.
- memory delta: 0 MB (reads a ~saved JSONL file; stream it, never load >~1.5 GB).
- gain arithmetic: decides `h`. `model/frame.py` (on-disk script): `h=0` needs `x≤174 MB/token`; `h=0.33` → 210; `h=0.5` → 229; `h=1, R=6.69` → 392. A ~2.2× swing in the byte-reduction burden hinges on this number (DERIVED). Prior from saved counters: 73% of demand loads unpredicted, 27% late (overlap-audit/report.md:35-37) — consistent with a near-zero bound.
- dead-list check: not a re-proposal — it is the unrun measurement recommended in `splash-overlap-audit/report.md:75-86` and left open in `splash-overlap-expert-wait/implementation_notes.md:73-76`. No killed speed idea is revived; if the bound is low it *confirms* the kills.
- cheapest offline test: the analysis itself on `routes.jsonl`, with a sabotage (shuffle `inverse` across layers) that must destroy the measured predictability to prove the script is sensitive (AGENTS §3).
- confidence: **high** that it is needed (FACTS flags the quantity as NOT measured), **med** that it flips any decision — the 27/73 prior suggests it will kill L20, which is still a useful result.
