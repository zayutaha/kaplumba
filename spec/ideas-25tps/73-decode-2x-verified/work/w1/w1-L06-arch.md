# L06 (arena packing efficiency) — stance: archaeologist

## Headline answer to the literal lens question

Byte-level packing is already perfect; there is nothing to reclaim. Reconstructing the shipped capacity plan
from source (`ExpertStore.cpp:512-519,613-620,666-838`) + the 7 per-layer format layouts observed in
`69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` (28,416 route records, all formats read with a streaming
`python3` one-liner) gives **2,361 slots / 4,736.7 MiB**, vs FACTS' **2,362 / 4,738 MiB** (`FACTS.md:53`) —
a match within one slot. Of that arena, total 16 KiB alignment padding (`WeightLayout.hpp:17,22-24`) is
**60,416 B = 0.058 MiB = 0.0012%** (DERIVED). Within a layout every expert has identical expanded size
(`ExpertLayout = gate/up/down`, `ExpertStore.cpp:483-494`), so **variable-size slots cannot fit more experts**.
`plan.unusedArenaBudgetBytes` (`ExpertStore.cpp:837`) is one alignment-step sized. So "packing efficiency" is a
**kill** as a byte-saving lever — but the reconstruction exposed a *structural* floor that is tuned for a
different config, which is the real find below.

## Archaeology findings (not separate ideas)

1. **Per-layout floor is 320 slots, forced by 4-lane worst case.** `expertCachePlanningRows()` defaults to
   `kCycleRows` (`ExpertStore.cpp:370-372`), `kCycleRows = maximumBatchWidth(4) × targetVerifyRows(8) = 32`
   (`Model.hpp:589,605`; `ExpertStore.cpp:345-346`), so `minimumStreamedSlots` =
   `max(32×10, 128) = 320` per layout (`ExpertStore.cpp:613-620`). `slotsAt` clamps every pool to that floor
   (`ExpertStore.cpp:768-776`). The shipped runtime is **single-user, 1 staging lane, sampled verify ≈2.3 rows**
   (`FACTS.md:10,15`; `ExpertStore.cpp:353-363`), so the floor is ~10–14× the live rows/cycle. It consumes
   **4500 MiB of the 4738 MiB arena (95.0%)**; all 7 layouts are at 320, and only the two layouts with 15 and 14
   blocks rise above it (394, 367). Only **238 MiB (5%)** is actually discretionary (DERIVED).
2. **Flag exists, off by default.** `SPLASH_EXPERT_CACHE_ROWS` (`ExpertStore.cpp:370-384`) can lower the
   planning floor (1..32). Shipped `splash-chat` ENGINE_ENV does **not** set it (grep: NONE in
   `~/.kaplumba/bin/splash-chat:25-48`). This is a half-used mechanism sitting in the shipped binary.
3. **15 GB-tuned mechanism, inert/unsafe here.** `SPLASH_EXPERT_SLOTS_BY_LAYER="optimal"` hardcodes a 48-layer
   table "scaled to 4,187 slots (matches 9200M budget with 8359 MiB arena)" (`ExpertStore.cpp:420-430`) and
   **requires block isolation** (`ExpertStore.cpp:738-741`), which the 10.7 GB config has off
   (`SPLASH_EXPERT_ISOLATE_BLOCKS=0`, `FACTS.md:10`). Its minimum slot is 58 — below the crash threshold
   measured in (4). At 10.7 GB it does nothing unless isolation is re-enabled, then risks the same failure.
4. **Nearest kill.** `~/.kaplumba/dev/wt-slot-table/spec/splash-per-layer-slots/implementation_notes.md` reports
   r35 KILL at **floor 40** (block-isolated, 9.375 GB arena): greedy identity failed on a long prompt
   (top-5 drift 3.2094) and the flag-ON run crashed — "slot recycler holds fewer slots than one load's keys,
   leased=46 total=46". Also `SIXTY_SHORTLIST.md:124` lists D29 ("miss-heavy layers = shipped slot table") as a
   duplicate kill, and `72-sixteen-live-tests/tasks.md:26-28` killed D05 because the arena is fixed at
   2362 slots regardless of lane count. Any re-proposal must avoid floor 40 and block isolation.

---

### IDEA Lower the *planning* floor with the existing SPLASH_EXPERT_CACHE_ROWS flag

- lens / stance: A/L06 arena packing efficiency — archaeologist (flag already compiled in, default set by a
  4-lane constant tuned for the old config).
- mechanism: Set `SPLASH_EXPERT_CACHE_ROWS=12` (floors 128 multi-block / 120 single-block) or `=8`
  (128/80). This changes only `expertCachePlanningRows()` (`ExpertStore.cpp:370-384`) → `minimumStreamedSlots`
  (`ExpertStore.cpp:613-620`) → the clamp in `slotsAt` (`ExpertStore.cpp:768-776`). The binary search then
  gives the 15-, 14-, 9-block layouts ~686/641/412 slots (rows=12) instead of 394/367/320, taking slots away
  from the two 1-block layouts. No kernel, format, routing or byte-count change; same 7 arena pools, same
  4738 MiB budget (DERIVED: reconstructed allocations rows=12 = [686,641,412,228,137,120,120] = 2,344 slots;
  rows=8 = [716,669,430,238,143,80,80] = 2,356 slots, both ≈ shipped 2,361).
- exact because: only which experts are resident changes; the bytes read per expert, the repack kernel and the
  MoE math are identical, so greedy tokens and sampling distribution cannot change *provided* no pool ever
  holds fewer slots than one load's simultaneously leased keys. r35 measured that count as 46 at floor 40;
  floors 120/128 exceed it (an 8-row cycle can route ≤80 unique experts, so 80 is borderline — prefer 12).
  Exactness still needs the full greedy-identity + same-seed sampled regression gate (A4).
- memory delta: 0 MB (arena 4,738 MiB unchanged; ~2,344–2,356 slots vs 2,361, the ±5-slot difference is
  alignment granularity). Cached Files and wired pages unchanged.
- gain arithmetic: Offline LRU sim on `routes.jsonl` (active routes only, `inverse != 4294967295`, keyed by
  (block,expert), 592 cycles in file order, per-layout cache): shipped floors 320 → miss **726.6 GB**;
  rows=12 → **580.7 GB** (−20.1%); rows=8 → **573.5 GB** (−21.1%) (DERIVED/GUESS — LRU, not live LRFU;
  the sim's absolute miss total is not the BASE 267 GB demand-read figure, so use only the relative −20%).
  From `FACTS.md:14,24`: 472.6 MB/token × 0.80 ≈ 378 MB/token → 14.76 + 0.142×378 = 68.5 ms/token →
  **≈14.6 tok/s** (GUESS). Alone this is **not** 24.4; it is a byte-cut lever that stacks with R6.
- dead-list check: closest kills are r35 per-layer-table floor 40 (identity drift 3.2094 + crash at
  leased=46/total=46) and D29 (`SIXTY_SHORTLIST.md:124`). Changed conditions: (a) this is the *existing*
  shared-pool planning-floor flag, not a new block-isolated per-layer table; (b) floor ≥120/128, not 40, so
  the measured 46-key failure cannot trigger; (c) D05 (`72 tasks.md:26-28`) was about reclaiming unused lanes,
  which this does not do (arena stays 4,950M) — so it does not re-propose D05. If a live run crashes or drifts
  at floors 120/128 (e.g. because a shared layout's one-cycle union is larger than a block's), KILL.
- cheapest offline test: ALREADY RUN (read-only `python3` streaming `routes.jsonl`, script inline in this
  session). Sabotage: set all floors to 320 → sim miss returns to 726.6 GB; shuffle cycle order → the −20%
  disappears (locality destroyed). Before any live run, re-run with per-layout one-cycle max-union counted to
  prove floor 128 > max lease; that is the exactness gate that r35 lacked.
- confidence: med — the floor is demonstrably 4-lane-derived and the offline byte cut is repeatable, but LRFU
  live hit may not follow LRU and the r35 crash threshold must be re-measured for the shared pool.

### IDEA (kill record, no build) Variable-size expert slots / reclaim arena padding

- lens / stance: A/L06 arena packing efficiency — archaeologist (checked the half-built per-layout pool code
  and the 16 KiB plane alignment).
- mechanism: Would give each expert piece a size-matched slot instead of layout-fixed slots. There is no such
  mismatch to fix: `arenaBytes` allocates one region per plane of one layout, and all 512 experts of a layout
  share that format (`ExpertStore.cpp:483-519`); the 7 layouts are already separate pools
  (`capacityPlanOf`, `ExpertStore.cpp:687-703`). Total alignment waste is 60,416 B (DERIVED). Forcing
  variable-size slots would also break the `slot * plane` address arithmetic in `arenaBytes` and the GPU repack
  (`gguf_repack.metal:224-239`).
- exact because: n/a — killed before any output claim.
- memory delta: none achievable; best case +0.058 MiB (0.0012% of arena).
- gain arithmetic: +0.058 MiB / 4738 MiB × 2,362 slots ≈ +0.03 slots (DERIVED) — rounds to zero; with
  `FACTS.md:24`'s 0.142 ms/MB, 0.000058 MB → 0.000008 ms/token.
- dead-list check: no prior dedicated kill needed; this is a first-order structural dead end, not a re-proposal.
  The 15 GB-tuned `SPLASH_EXPERT_SLOTS_BY_LAYER` is the only related slot-table mechanism and is already
  inert/unsafe here (finding 3).
- cheapest offline test: the 16 KiB padding sum above (already run); any proposed variable-size layout must
  first beat 60 KB of reclaimable bytes.
- confidence: high — directly derived from the format table and the reconstructed plan that matches FACTS
  within one slot. Note: the +18.2% IQ3_S *repack expansion* (832,000 B expanded vs 704,000 B native gate/up,
  from `QuantFormat.h:157` and `GgufImageLayout.hpp:69-73`) is ~164 MB across the two IQ3_S layouts, but that
  is lossless in-RAM recoding — L03's lens, not reclaimable by slot packing.
