# w1-L01-inte — L01 (replacement @2362 slots), stance integrator

## Integrator verdict (before the idea records)

L01 has **no additive path to 24.4 tok/s**, and almost no standalone path at all:

- Oracle (Belady) replacement at 2362 slots = 74.2% hit ⇒ ~254 MB/token ⇒ **≈19.0–19.7 tok/s**, already below 24.4
  (`FACTS.md:36-38`; re-ran `model/frame.py:28` with `x=253.8`: **19.02**). This is an *oracle* bound, not a target.
- Every causal policy measured at this geometry is ≤ LRU: decayed freq 56.2/56.2/55.2/49.7/42.7/34.5/29.9%,
  LRFU 44.5/31.0/19.5%, hybrid H=0..24 **exactly** 56.2%, H=48 56.8%, only H=∞ 74.7%
  (`w0-F10-c.md:9-12`, `69-ten-gb-no-loss/implementation_notes.md:151-169`). Shipped 1-block lookahead ⇒ H=1 ⇒ zero
  eviction gain. H=48's +0.6 pt is **+0.12 tok/s** (`w1-L01-cont.md:14-16`), inside the ±0.2–1.0 spread (`FACTS.md:12`).
- The 21-pt gap is **future knowledge**, not capacity. `w1-L01-cont.md:17-26` replayed `routes.jsonl`: with the
  *active* `verify_rows` rows the working set is ~778 pairs/cycle, ~3× under 2362 slots, yet LRU 56.9% vs
  Belady 77.0% (gap 20.1 pt). So do **not** justify L01 (or L02) with the "300 slots above the cliff" story.
- The only way L01 multiplies is through the two variables the frame actually prices — **f** (share of reads served by
  the already-shipped 3.7–3.9 GB page-cache L2) and **B** (bytes/cycle) — and only *inside*
  `wall = (1−h)G + max(hG, B(1−f)/R)` (`model/frame.py:7-11`, `FACTS.md:131-133`). Hit % is the wrong score:
  D30 raised hit +5 pt with MB/token 450→452 and tok/s flat (`FACTS.md:25-26`).

### IDEA 1 — Physical-byte + shipped-victim-semantics gate for every L01 claim (integration gate, not a new policy)
- lens / stance: L01 / integrator — I combine (a) the shipped slot-pool semantics that *all* 2362-slot sims omitted,
  with (b) the page-cache term `FACTS.md:131-133` that they also omitted. The pair is L01 × frame × L06's slot layout.
- mechanism: extend `69-ten-gb-no-loss/bench/analyze_routes.py`'s `(block,expert)` stream (MEASURED 1,231,515 accesses,
  28,416 records — `w0-F10-c.md:4`) with two changes:
  1. **Victim eligibility.** `SlotRecycler::claim` recycles only a slot "not leased, not this load's"
     (`runtime/model/SlotRecycler.hpp:112-117,124-129`) and `ExpertStore.cpp:1584` claims with `serial`, which increments
     once per block-route (`ExpertStore.cpp:1496`). With shipped `SPLASH_EXPERT_ISOLATE_BLOCKS=0`
     (`~/.kaplumba/bin/splash-chat:28`), block = layer 0..47. Hold a per-layer `pinned` set for the current route and
     forbid evicting its members. Replay LRU, LRFU and Belady under that rule.
  2. **Physical-byte score.** Add a page-cache LRU keyed on the same `(block,expert)` with budget 3.7–3.9 GB
     (`FACTS.md:17`); a miss costs bytes only when absent from *both* arena and page cache. Report Δphysical MB/token,
     not Δhit %.
  Negative result already in hand (reported because it kills half of my own hypothesis): a claim pins only the current
  *layer's* routed experts — ~16 active (`w1-L01-cont.md:21-24`) or ~43 with all 8 rows (`FACTS.md:66`), i.e. **≤2% of
  2362 slots**. So pinning is almost certainly *not* what flattens L01 (contra `w1-L06-inte.md:75-78`, which only
  hypothesised it). The gate is still worth running because it converts that hypothesis into a number and prevents R6
  from crediting a policy gain that the frame would not pay for.
- exact because: no engine state, no policy ships — offline scoring only; no token or sampling-distribution change.
- memory delta: 0 MB (analysis only).
- gain arithmetic: from `FACTS.md:24-26,131-133`, a hit-only L01 gain is worth ~0 (D30 null). Causal policies → 0 tok/s;
  H=48 → +0.12 tok/s (DERIVED, `w1-L01-cont.md:14-16`); H=∞ oracle → 19.02 tok/s (DERIVED, my `frame.py` re-run).
  Therefore the gate's pass condition is **Δphysical MB/token ≥ 10%**; below that, file L01 as contribution 0 in R6.
- dead-list check: confirms kills 07/17 (`README.md:11,21`), FACTS.md:115, and 69 R4/R5 (`F8c-c.md:34`) at THIS
  geometry; not a re-proposal — mechanism is a scoring change, and the new condition is the *measured* shipped
  READ_CACHE L2 (`FACTS.md:10,17,131`) that the 2362 sims lacked. No changed condition claimed for the policy itself.
- cheapest offline test: replay `routes.jsonl` (82 MB, no model) with the two changes above; sabotage by setting the
  page-cache budget to 0 and the pinned set to empty — output must reduce to the committed 53.04% LRU / 74.16% Belady
  (`w1-L01-cont.md:19-20`), else the harness is broken. Kill L01 if Δphysical MB/token < 10%.
- confidence: **high** that this gate is required before any L01 gain enters the plan; **low** that it will produce a
  gain (every prior causal policy scored 0, and the pinning share is ≤2%).

### IDEA 2 — Residency-biased victim selection is worth 2.2× more *after* the overlap stage; schedule it there
- lens / stance: L01 / integrator. Mechanism originates in `w1-L01-cont.md` IDEA 2 (page-cache-resident-first
  eviction); my increment is the **stacking order and the exact non-additivity law**, which is the integrator's job.
  The pair is L01(f) × L17/L19/L32(h,R) — not L01 alone.
- mechanism: bias the shared-pool LRFU victim toward experts whose bytes a mincore() resident bitmap says are already
  in the shipped page cache, so re-reads stay cheap (f rises) without growing Cached Files. Then **do not ship or
  price it until the h/R stage is live**: the same Δf is worth materially more once fixed work is hidden and the SSD
  runs at full rate. Score it in physical MB/token (IDEA 1), never in hit %.
- exact because: eviction order changes only where bytes are fetched from, never their values; greedy tokens and the
  sampling distribution are unchanged. No format, quantisation or drafter change.
- memory delta: 24,576 keys × 1 bit ≈ 3 KB bitmap (GUESS: implementation may round to <1 MB); 0 MB net, no Cached
  Files growth — it reuses the existing 3.7–3.9 GB.
- gain arithmetic: RE-RAN the committed `model/frame.py` (MEASURED from script, `model/frame.py:7-11`):
  `h=0, R=4.84`: f 0.301→0.45 = 11.88→**14.36** tok/s (+2.48).
  `h=1, R=6.69`: f 0.301→0.45 = 20.25→**25.74** tok/s (+5.49) — **2.21× the standalone value**. That is the
  multiplication: f is nearly worthless today and becomes the thing that crosses 24.4 after the overlap stack.
  Correction for R6: byte cuts are **not** worthless at h=1, contrary to `w1-L06-inte.md:78` — at h=1,R=6.69,
  x 472.6→413.9 (−12.4% unused prefetch) = 20.25→**23.12** tok/s (+2.87, re-run). The SSD term
  B(1−f)/R ≈ 140 ms still dominates G = 32.7 ms, so it is not clipped by max(hG, ·). Stack all levers inside the
  equation; never add their tok/s.
- dead-list check: closest D07 victim cache (`SIXTY_SHORTLIST.md:83-85`, `72-sixteen-live-tests/tasks.md:41`) and
  70's "demand reads bypass page cache" (`F8c-b.md:49`). Changed condition **with numbers**: the shipped binary is
  READ_CACHE=1 + SELECTIVE_CACHE unbounded (`splash-chat:35`), measured +1.72 tok/s with Cached Files 1.82→3.72 GB
  (`69/implementation_notes.md:113-118`, `F8c-b.md:22`); the old 7.25%-hit / "F_NOCACHE already" kill belongs to the
  pre-flag config (`F8a-a.md:43`, `README.md:30`) and does not price today's L2. Mechanism also differs: arena victim
  choice only, no F_RDADVISE, no new cache. If the D07 T10 mincore census (still unrun, `tasks.md:41`) finds <300 MB
  overlap, this idea dies.
- cheapest offline test: IDEA 1's two-level replay, comparing recency-first vs residency-first victims in physical
  MB/token; then a mincore overlap census on the expert files. KILL if Δphysical MB/token <10% or overlap <300 MB.
- confidence: **low-med** — the h×f multiplication and the D07 premise-staleness are measured, but that f can be
  pushed 0.301→0.45 with a fixed-size cache is a GUESS (evicting page-cache-resident experts may just trade arena
  hits for page-cache hits with no byte saving).

## Pairs that do NOT multiply (negative integrator results — carry into R6)
- **L01 × L02/L03/L06 = substitution, not multiplication.** The hit curve is concave: LRU 2362→3000 gains 6.8 pt
  but Belady gains only 5.6 pt; the Belady−LRU gap shrinks 21.1 pt @2362 → 15.0 @4000
  (`w1-L02-inte.md:105-109`, `w0-F10-c.md:6`). Applying both and adding their tok/s double-counts.
- **L01 × "unpin the arena first" (L06-inte) is likely a non-issue.** `claim()` excludes only the current block-route's
  experts (≤2% of slots, source checked above), not a 49%-of-arena pinned pool. Verify with IDEA 1 before funding a
  slot-table refactor to "unlock" L01.
- **L01 × cross-turn hot set (L07/L42) is bounded away.** I measured cross-turn overlap of active `(layer,expert)`
  pairs from `routes.jsonl` split on the 5 timestamp gaps >1 s: 73–81% for consecutive long turns, but only 6.5%
  first-cycle reuse from the previous request (`w1-L07-phys.md:31`) and all cross-turn carry-over is bounded at
  **+0.2 tok/s** (`w1-L07-phys.md:96`). An LRFU half-life of 128 loads (`ExpertCachePolicy.hpp:31`) already spans
  ~128 cycles, so a turn-boundary re-score adds nothing new.
- **L01 × predictor-fed eviction (L21) is blocked** by `w1-L21-inte.md:29-34`: causal horizon is one layer,
  horizon-limited Belady H≤24 = LRU, and D30's +5 pt hit did not pay.

## What today's shipped stack does that blocks L01
- `SPLASH_EXPERT_CACHE_POLICY=lrfu` (`splash-chat:32`) is already the deployed knob; LRU/LRFU/ARC and a Belady
  `setNextUse` hook all exist in `SlotRecycler` (`SlotRecycler.hpp:90,124-129`), so "try another policy" is exhausted —
  and the oracle hook needs future routes that do not exist at runtime.
- `READ_CACHE=1` + SELECTIVE_CACHE unbounded makes arena hit the wrong objective; all existing sims charge every miss
  as a full SSD read (`FACTS.md:10,17,131`). That is the single biggest measurement blocker.
- `SPLASH_LOOKAHEAD_PARTIAL=1 / REUSE_DOWN=1` (`splash-chat:39`) supply only a 1-block lookahead, i.e. H=1 → 0 eviction
  gain (`w0-F10-c.md:12`); the 21-pt gap needs multi-cycle future knowledge.
- The score table is capped at `4 * slots = 9448` keys (`SlotRecycler.cpp:95`, `ExpertCachePolicy.hpp:31`); experts
  beyond it "are not scored (it recycles first)" (`SlotRecycler.hpp:88-89`) — a structural reason shipped LRFU behaves
  like LRU at 2362 despite the 15 GB live win. Worth confirming before attributing any hit delta to a policy change.

## Ideas I deliberately did not file (already owned by other stances)
- Hit-rate scoring / causal-zero bound → `w1-L01-cont.md` IDEA 1.
- Residency-first eviction mechanism itself → `w1-L01-cont.md` IDEA 2 (I only add the stacking law).
- S3-FIFO / SIEVE / LeCaR / GLIDER policy sweep → `w1-L01-lite.md` IDEA 1 (expected ≤0.5 pt).
- Byte-costed row admission and cache-state-aware width (L01 × L10/L11/L14) → `w1-L10-inte.md`, `w1-L11-inte.md`,
  `w1-L14-inte.md`.

No model was loaded, no build run, no file outside this report was written.
