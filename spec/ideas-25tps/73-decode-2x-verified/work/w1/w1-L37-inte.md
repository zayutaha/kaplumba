# L37 / integrator — reference engines on disk, streamed-MoE decode

Read: FACTS.md (committed), LENSES.md, spec.md, WORKER-RULES.md; dead lists README.md:1-40,
70/SIXTY_SHORTLIST.md:112-136, 72/tasks.md:1-56, `work/w0/w0-F8*.md`. No file read whole was >200 KB
(`routes.jsonl` was grepped only). No model, build, or edit.

## Integrator context — what today's shipped stack already blocks from this lens

The point of an integrator pass is to say where a cross-lens product is possible and where the shipped
stack has already eaten the mechanism. From the on-disk reference trees:

1. **omlx's expert-ordered verify gather is already shipped here.** `reference/omlx/omlx/patches/
   moe_verify_gather.py:2-15` reorders (row,expert) verify pairs by expert so rows sharing an expert read
   its tile from cache once, bit-exact per pair. `wt-59-t4i/runtime/ops/MoE.cpp:129-137,138-175,193-208`
   already groups routed rows into expert tiles on an indirect grid and fuses gate/up in one pass. So
   pairing this trick with wider verify (L10/L11) yields **no new GPU saving**. Wider verify still costs:
   all-rows 7.97 rows/cycle → 237 ms/cycle vs prod 112 ms (FACTS.md:28-29, MEASURED); D15's sibling union
   grew 2.09× (SIXTY_SHORTLIST.md:128, KILL). Product blocked by already-shipped code.
2. **omlx's "remove the per-layer device→host sync" is already shipped here.** `moe_expert_offload.py:
   408-410`: "The `.tolist()` is a device→host readback and therefore a sync per MoE layer per step.
   Removing it needs prefetch (resolve layer L+1's residency during layer L's compute) — deliberately not
   in v1." Our launcher sets `SPLASH_LOOKAHEAD_PARTIAL=1` (`~/.kaplumba/bin/splash-chat:39`) with a
   GPU-side chain and GPU→host flag poll (`wt-59-t4i/spec/splash-lookahead-partial/plan.md:15-24`); depth>1
   is measured dead (FACTS.md:114, README.md:38). The obvious `h` implementation is captured.
3. **omlx's fast verify-qmm kernels are not exact here.** `reference/omlx/omlx/patches/
   qwen35_verify_qmm.py:38-42` states fp32 lane-strided K accumulation differs at bf16 tail-ULP and
   "greedy outputs can therefore occasionally diverge." Disallowed by spec.md:28-29 — the "batch rows
   cost one pass over weights" morphology cannot be ported.
4. **ANE split in the dev trees is prefill-only and requantizes.** `wt-59-t4i/runtime/ops/AneFfn.hpp:
   22-32`: kMinimumRows=512, W8A8 with int8 weights GPU-requantized into double-buffered surfaces, with
   GPU-only fallback. Not a decode lever (L29's problem, not L37's).
5. **omlx's "positional slab reads, no converted copy" is not portable as a read-path change.**
   `moe_expert_offload.py:2-9`. Here `SPLASH_PACKED_MERGE` ABAB = 11.95/11.52 vs control 12.09–12.34
   (`work/w0/w0-F8c-a.md:55`, MEASURED), and the implemented merged path ran 0.73× slower with +14% bytes
   (SIXTY_SHORTLIST.md:85-92, `work/w1/w1-L30-lite.md:22`).
6. `SPLASH_EXPERT_DEFER_AHEAD_WAIT=1` already ships (`splash-chat:32`); not a fresh lever.

Net: of the shipped reference-engine streamed-MoE trick set, only ONE concrete gap survives — unused
lookahead candidates are *installed* into the arena, which omlx does not do (Idea 1), and neither engine
makes arena eviction aware of the OS file-cache tier that both already rely on (Idea 2).

---

### IDEA Probationary residency — do not promote unused lookahead candidates into the arena
- lens / stance: L37 (reference engines on disk) × L40/L01 (read-ahead displacing demand; replacement policy at 2362 slots).
- mechanism: omlx's `ExpertCache.ensure()` reads a bounded window of experts on an IO pool but performs **all** cache-state mutation serially, and in `finally` cancels unfinished reads without installing them (`reference/omlx/omlx/patches/moe_expert_offload.py:393-406,462-468`) — an expert the exact call did not need never becomes a resident. Our shipped engine does the opposite: `wt-59-t4i/runtime/model/ExpertStore.cpp:1576-1579` — "Unused candidates then become normal evictable residents before the native sorted miss claims", with reservations leased until the exact route (`ExpertStore.cpp:1547-1550`). Change: hold lookahead/token-table candidates in staging only; on `releaseCandidateReservations()` drop unconfirmed ones instead of leaving them as LRFU-rated residents. Keep the serial claim order (`ExpertStore.cpp:1581-1604`) untouched.
- exact because: residency changes when bytes are read, never which expert runs or its arithmetic — omlx's own contract at `moe_expert_offload.py:8-11` ("a cache miss changes *when* an expert's weights are read, never *which* expert runs"); routing and per-pair math are untouched, so greedy tokens and the sampling distribution are unchanged.
- memory delta: 0 MB (fewer residents, same arena and staging). No new buffer; at most frees slot pressure. Total stays ≤10.7 GB.
- gain arithmetic (DERIVED from FACTS:13,14,66,70,144): today 472.6 MB/token, hit 52.0%, 409 routed/token, avg read 2.405 MB. One hit point saves 409×0.01×2.405 = **9.84 MB/token**. The bundled frame point h=1,R=6.69,f=0.30,−12.4% bytes lands at 23.1 tok/s (`FACTS.md:142`) and needs ≤392 MB/token for 24.4 (`FACTS.md:144-145`). After the −12.4% byte cut, 472.6×0.876 = 414 MB/token; the remaining 22 MB/token gap = **+2.3 hit points**. Belady's ceiling is 74.2% (`FACTS.md:91`), so +2.3 pt is inside the possible range. This is a multiplier, not a standalone fix: bytes cut × hit gain × h × R. Alone at today's h/R it gives ≈+1.7% tok/s per hit point (DERIVED from the 0.142 ms/MB slope, FACTS.md:24).
- dead-list check: closest kills are (a) D30 — hit +5 pt, tok/s flat (`FACTS.md:26`, `72/tasks.md:30-33`); (b) "LRFU/frequency/hot-pin" replacement kills (`FACTS.md:115`). Changed conditions, with numbers: D30's binary lacked READ_CACHE so f=0 (`FACTS.md:26`); the shipped config now has f=0.301 (`FACTS.md:131-133`), so a hit gain now moves bytes at 0.142 ms/MB. The replacement kills changed the *policy*; this changes only the **insertion priority of speculative residents** at 2362 slots, against a measured capacity cliff at ~2064 distinct pairs/cycle (`FACTS.md:92`). No prior test toggled this insertion path.
- cheapest offline test: stream `spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` (82 MB; grep/sed only) and replay its 592×48 cycles in a 2362-slot shared-pool LRFU sim. Per cycle, `inverse` lists resident slots and `selected` the routed experts (`routes.jsonl` type=routes records). Baseline touches every entry in `inverse`; candidate demotes/does-not-touch entries absent from `selected`. Report hit-rate delta; the idea needs +2.3 pt. **Sabotage**: invert the rule (promote non-routed, demote routed) — hit rate must get worse; if not, the test is not exercising insertion order. No model load.
- confidence: **med** — the shipped/omlx code difference is verified at `path:line` and the arithmetic closes the 22 MB gap with only +2.3 pt, but the hit delta itself is unmeasured and the trace has no explicit prefetch-candidate labels, so the offline proxy may not match the engine's exact LRFU state.

### IDEA L2-aware eviction — evict arena slots whose packed pages are already in Cached Files
- lens / stance: L37 (omlx's tiered residency: resident slots + checkpoint slabs in the OS file cache, `moe_expert_offload.py:2-9`) × D07/L30 (victim cache; co-activation layout). omlx reads "positional slabs … no converted copy", so the OS file cache is its only non-resident tier; our shipped READ_CACHE does the same for packed experts (`FACTS.md:87-88`). Neither engine's victim choice knows which tier a miss will hit.
- mechanism: add `mincore()` on the packed expert file (`~/.kaplumba/models/splash-iq3-packed/experts`, path from `splash-chat:29`) to the recycler's victim scoring: among LRFU-equal victims, prefer the slot whose file pages are currently resident in the page cache, so the resulting miss is served from RAM (f) instead of SSD. This is a *reordering of victims*, not a new cache: Cached Files stays at today's 3.7–3.9 GB (`FACTS.md:17`), satisfying spec.md:31-32.
- exact because: victim choice changes only which expert's bytes are resident; routing, arithmetic and combine order are untouched (same `moe_expert_offload.py:8-11` contract). No quantisation or format change.
- memory delta: 0 MB process footprint; no growth of Cached Files (the pages probed already exist), no wired memory.
- gain arithmetic (DERIVED from FACTS.md:131-133,142-145,86): frame wall = G + B(1−f)/R, G=32.73 ms/cycle, R=4.84 today, f=0.301, B=0.971 GB/cycle. At R=6.69, −12.4% bytes (B'=0.8506 GB/cycle) and **h=0.5**: cycle = 16.37 + 0.8506×(1−f)/6.69×1000. At f=0.301 that is 16.37+88.9 = 105.3 ms → 19.5 tok/s; at **f=0.45** it is 16.37+70.0 = 86.4 ms → **23.8 tok/s**; with h=1 the same f=0.45 gives 69.9 ms → 29.4 tok/s. FACTS.md:144 independently gives the needed MB/token at h=1,R=6.69,f=0.45 as 499; our B'=414 MB/token is below it. So raising f is the lever that converts the byte cut into a 24.4 result once R and h are also won — a product, not a sum. h is explicitly uncalibrated (`FACTS.md:136`), so the 23.8/29.4 band is a GUESS conditional on h.
- dead-list check: closest is D07 (arena/page-cache victim cache), which is **PARTIAL / open**, not killed — T10 mincore census was queued and never run (`72/tasks.md:41,50`; `work/w0/w0-F8d-a.md:11,43`; `w0-F8d-c.md:17,45-48`). The old negative ("page cache 7.25% hits, 7–7.5% slower than F_NOCACHE", SIXTY_SHORTLIST.md:83-85) is from before `READ_CACHE=1` shipped; changed condition with numbers: shipped f is now **0.301** with Cached Files 3.7–3.9 GB (`FACTS.md:17,131-133`), not 7.25%. The file-cache decision (FACTS.md:114, `w0-F8d-c.md:48`) forbids *growing* Cached Files, which this idea does not do.
- cheapest offline test: (1) standalone `mincore()` sweep over the packed expert file's 16 KiB pages gives the page-cache-resident byte set (no model load). (2) Join with `routes.jsonl`'s `inverse`/`selected` to compute, per cycle, the share of eviction candidates whose pages are resident, and simulate victim choice "prefer page-cache-resident" vs "prefer page-cache-absent", scoring the fraction of misses that would become page-cache hits (f-proxy). **Sabotage**: reverse the preference — simulated f-proxy must fall; if unchanged, mincore membership is not discriminating and the idea is dead. Hard gate from D07: if page-cache/arena overlap <300 MB, kill (`w0-F8d-a.md:11`).
- confidence: **low-med** — D07 is genuinely open and the multiplication arithmetic is strong, but h is uncalibrated, the mincore census has never been run, and a page-cache hit is not free if it forces system-wide reclaim under the 10.7 GB ceiling.

## One-line integrator verdict
L37's reference tricks are almost entirely already in the shipped binary; the two survivors are both
*policy* gaps (what gets installed into the arena, and what gets evicted from it). Neither reaches 24.4
alone: they multiply with the −12.4% byte cut, R→6.69 and partial h, and that combined product is the
only on-disk-grounded exact path this lens can offer.
