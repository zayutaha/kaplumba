# w1-L30-inte — lens L30 (co-activation layout), stance integrator

Read: WORKER-RULES, LENSES, FACTS, spec, README, 67/spec, SIXTY_SHORTLIST, 72/tasks, F8a, 08/spec,
31/implementation_notes, 38/implementation_notes, routes.jsonl (streamed). No model, no build, no edits.

## What the shipped stack does that blocks this lens (integrator answer, before ideas)

```
native GGUF on SSD --readPiece--> staging --GPU moe_expert_load--> MDGG0001 planes in arena
        ^ L30 can only reorder HERE                 ^ repack is a real transform for EVERY format
```
1. **The repack wall.** The arena holds MDGG0001 planes, not native bytes; for every format the GPU
   `moe_expert_load` transform is non-identity (31 notes:9-24). Co-location can only reorder *native* bytes on
   disk — it cannot make a read land "as-is" in the arena, and native `preadv` straight into a slot was killed
   on three independent grounds (31 notes:37-42).
2. **Part of the gain already ships.** Reads are already widened to whole 16 KiB pages over runs of consecutive
   experts ("Places", 31 notes:29) and PACKED groups by layer. "One larger read fetches several" is therefore
   only *incrementally* available to a co-activation order.
3. **The page-cache L2 mediates everything.** READ_CACHE=1 makes f=0.301 of bytes page-cache-served
   (FACTS.md:10,88; §Frame f=0.301 at :132). Past attempts to move bytes/hit without moving tok/s did exactly
   that (D30: FACTS.md:25; 38 notes:47 — "wasted bytes are not what limits the decode cycle"; 72 T07 KILL).
   A layout win that only cuts IOPS/bytes can repeat that null.
4. **Disk capacity kills the derived-plane variant.** 39 GiB free, 91% full (MEASURED `df -h` this run;
   independent 72 T05 "39 GiB free"). A second 51 GB plane file (FACTS.md:70) does not fit; an in-place
   replacement is the only capacity-safe form (31 notes:44-46).

**Measured co-activation structure (MEASURED, my inline streaming script on**
`69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl`, 28,416 records = 592 cycles × 48 layers, FACTS.md:101):
- within-layer pair concentration: top 10% of co-used expert pairs carry **46.6%** of pair-uses (min 0.360,
  max 0.640); top 25% of experts carry **72.2%** of uses. There is real structure to order by.
- union over active verify rows: **20.63 distinct experts/layer-cycle** (median 18, p90 35), of which
  **6.16 (29.9%)** are co-used by ≥2 rows. `verify_rows` is a single value in 1..8 (mean 2.97) — sibling-row
  overlap is modest and the trace has no per-row accept/reject labels.

## Gain arithmetic used below (DERIVED, from FACTS.md §Frame:131-135)
`wall_cycle = G + B(1−f)/R`, G=32.73 ms, R=4.84 GB/s, f=0.301, B=971 MB/cycle → 172.98 ms/cycle
(≈11.9 model tok/s vs 12.19 actual). τ=2.055, so tok/s = 2055/wall_cycle_ms.
- f 0.301→0.40: 153.1 ms → **13.4 model tok/s (+12.9%)**.
- R 4.84→6.69: 134.1 ms → **15.3 tok/s** (matches FACTS.md:134).
- f 0.40 + R 6.69: 119.8 ms → **17.2 tok/s**.
- removing repack 2.59 ms/cycle (FACTS.md:43): G→30.14 → +1.5% (≈12.4 tok/s from BASE).
None of these reach 24.4. Co-location is a **stackable minor**, not a 2x lever; its payoff is conditional
on the f and R levers (multiplies, does not add).

---

### IDEA A — Co-location × READ_CACHE page-cache L2: raise f without growing Cached Files
- lens / stance: L30 × FACTS §Frame f-lever ("serve more from the existing page cache" — the same stack the
  user already has; not a new cache). Integrator: the two mechanisms multiply because a co-located pair shares
  a 16 KiB page/readahead window, so reading one warms the other *in the L2 the engine already uses*; each
  saved page is a hit instead of a new Cached File byte.
- mechanism: Offline remap of the native PACKED expert file within each layer by the measured co-activation
  graph (top-10% pairs = 46.6% of pair-uses). Loader flag (08 R3, 08/spec.md:10) maps logical expert id → new
  page-aligned offset; bytes unchanged. Keep `readPiece`→staging→`moe_expert_load` exactly as shipped; do not
  attempt direct-arena reads. Reuse `Places` widening (31 notes:29) so a co-activated cluster is fetched in
  one page-run.
- exact because: reordering on-disk bytes and changing the offset map does not change any expert's weight
  bytes; the GPU repack consumes identical native bytes, so greedy tokens and the sampling distribution are
  bit-identical. No quantisation, no expert skipping, no top-k change.
- memory delta: 0 MB (layout only); Cached Files must not rise — the test asserts same-or-fewer distinct
  resident pages for the same expert set.
- gain arithmetic: GUESS f +0.05..+0.10 from co-location. DERIVED via FACTS.md:131: f 0.301→0.40 gives
  172.98→153.1 ms/cycle → 13.4 model tok/s (+12.9% over the 11.9 model BASE, ≈+1.6 tok/s from 12.19).
  Multiplied with R→6.69 (FACTS.md:134) gives 17.2 tok/s. Label: f shift GUESS, model arithmetic DERIVED.
- dead-list check: 08 hot-core-layout (README.md:8; 08/spec.md:3-12) — PARTIAL, premise "1.65 GB/s
  effective" was DERIVED not measured, microbench gate never run (F8a-a:14, F8a-b:13,75). Changed condition:
  spec 73 explicitly authorises co-location *if offline traces prove it* (spec.md:21) and the 10.7 GB
  routes.jsonl now exists to price it (FACTS.md:101); the old 67 rule "no read-size/layout tricks"
  (67/spec.md:11) is lifted. Also distinct from 38 co-activation-as-eviction (+0.63/+0.85 pt, 38 notes:11,15):
  that is a weak *policy* signal; this is a *disk* order, and its measured concentration (46.6%) is larger
  than the +0.6 pt the policy extracted.
- cheapest offline test: stream routes.jsonl into (layer, expert) co-use counts; build a co-activation order;
  replay the 592 cycles and count distinct 16 KiB disk pages touched and consecutive-expert run lengths,
  baseline vs ordered. Kill if pages touched do not fall ≥10% or run length does not grow ≥1.5×. Then 08's
  replay microbench (≥20% faster, 08/spec.md:12) before any engine change.
- confidence: **med** — real measured structure and a clean byte-exact mechanism, but f-shifting has a
  repeated live-null precedent (D30, 38 notes:47) and the f rise is a GUESS until the page-replay sim runs.

### IDEA B — Co-activation-ordered sibling unions (L30 × L11 expert-aware tree shaping)
- lens / stance: L30 × L11. Integrator: two byte cuts multiply in the frame model. L11 picks sibling rows
  whose expert sets overlap → smaller union → smaller B; L30 orders that smaller union contiguously → fewer,
  larger reads → higher effective R. `wall = G + B(1−f)/R` responds to both factors at once.
- mechanism: From routes.jsonl choose verify-row combinations by marginal miss cost, but add a disk-locality
  term from the co-activation map; lay out the union's experts adjacently per layer. Reuse the existing
  adaptive-verification row chooser; accept for any tree is already exact (FACTS.md:73-79).
- exact because: verification is exact for any proposal distribution/tree (spec.md:20), and expert reads are
  the *union* over verified rows (FACTS.md:79) — changing which rows are verified and where their experts sit
  on disk changes no accepted token or sampling probability.
- memory delta: 0 MB (row choice + ordering only); union bytes must not rise (29.9% overlap today is a floor).
- gain arithmetic: MEASURED union 20.63 experts/layer-cycle, 6.16 co-used. If overlap can be raised so union
  falls ~15% (GUESS), B 971→825 MB/cycle → wall 32.73+825·0.699/4.84=151.9 ms → 13.5 model tok/s (+14%).
  With the co-located reads also lifting R to 6.69: 32.73+825·0.699/6.69=118.9 ms → 17.3 tok/s. τ cost is
  the risk: FACTS.md:29 shows 7.97 rows → τ 2.38 but 237 ms cycles (9.02 tok/s), so overlapping siblings
  that lose acceptance erase the byte gain. DERIVED arithmetic, GUESS on the 15%.
- dead-list check: 13 wavefront-verify (README.md:17) — KILL because "reads are shared per layer so a
  rejected guess can't cancel them"; that kills *aborting* rows, not *choosing* lower-union rows. D15
  "sibling byte budget: union grows 2.09×" (SIXTY_SHORTLIST.md:127) — the caution is real: our data shows
  only 29.9% overlap, so a wrong row choice grows the union. Changed condition: 30/L11 tree-shaping is
  explicitly allowed here (spec.md:20) and we now have per-row route sets to price the union offline.
- cheapest offline test: on routes.jsonl compute, for each cycle, the union size and co-activation span of
  every 2–4 row combination from the 8 available rows; measure the Pareto front of union bytes vs a proxy
  for acceptance (row router weights are in `weight_bits` per FACTS.md:101). Kill if no combination beats
  today's adaptive choice by ≥15% union without a router-weight (acceptance-proxy) drop. Gap: the trace has
  no accepted/rejected label, so any τ claim needs `splash-exactness-recheck/evidence/*/cycles.jsonl` joined
  by cycle (FACTS.md:107) — an offline join, no model.
- confidence: **low-med** — exactness is free, but the 15% union cut and the τ trade-off are unmeasured and
  the accepted-row labels are in a different dataset.

### IDEA C — In-place MDGG-plane file, co-activated, read straight to arena (L30 × L23)
- lens / stance: L30 × L23 (direct-to-Metal). Integrator: if the on-disk file *is* the plane layout, the
  co-activation order and the removal of the repack become one change: contiguous co-used slot-sized blocks
  go straight into the arena, so the same reordering both merges reads and deletes 2.59 ms/cycle of repack
  (FACTS.md:43) plus most of the 10.78 ms host staging (FACTS.md:45).
- mechanism: one-time offline conversion of the existing packed expert file to MDGG0001 planes (31
  notes:44-46), *in place* (size equals native total, FACTS.md:70) — capacity forbids a second copy (39 GiB
  free, MEASURED). Bake the co-activation order into the file; add a loader flag to skip `moe_expert_load`
  and `pread` the plane block directly into the arena slot. Byte-exactness of plane generation must be
  proven against the GPU kernel's output for each format.
- exact because: the file stores exactly the bytes the repack would have produced (31 notes:46 "size equals
  the expert total bytes"); skipping a byte-identical transform cannot change a weight bit, so outputs are
  identical. Flag-gated and default off.
- memory delta: −0.220 GB expert staging (FACTS.md:54) if no other read path needs it; do NOT grow the arena
  with it (would change hit rate and confound the A/B) — hold footprint flat, park it as reserve.
- gain arithmetic: remove repack 2.59 ms/cycle → G 32.73→30.14 (+1.5%, ≈12.4 tok/s). Add R→6.69 from
  contiguous slot reads → 30.14+101.4=131.5 ms → 15.6 tok/s. Add f→0.40 → 117.2 ms → 17.5 tok/s.
  Still <24.4. Label: timing DERIVED from FACTS.md:43/131, gains GUESS (unproven rate/effect).
- dead-list check: NQ5a direct-to-Metal `preadv` KILL (31 notes:33-42; F8a-a:57) — that killed *native*
  bytes into a plane-reading kernel, explicitly leaving option (b) as an open lead (31 notes:44-46). Changed
  conditions: (i) spec.md:21 now permits an offline-proven layout change; (ii) in-place conversion avoids the
  un-provisioned extra file. Not a "faster disk" bet in the 67 sense because it needs no higher SSD rate
  than today's 6.69 ceiling (FACTS.md:86, 72 T05).
- cheapest offline test: for one expert of each of the 6 formats in routes.jsonl (`formats` field), generate
  planes by a CPU port of `gguf_repack_group` (gguf_repack.metal:38) and compare byte-for-byte to a captured
  arena slot from the shipped `SPLASH_EXPERT_SLOT_TRACE` (FACTS.md:149). Kill on any byte difference; also
  kill if converted file size > native size. No model load, no build.
- confidence: **low** — three independent blockers already documented (repak identity per format, IOV/align
  killed native path, 39 GiB capacity), large flag-gated engine change, and only ~2.6 ms/cycle of direct
  repack time to win; worth the *cheap* byte-identity test, not worth an implementation bet on its own.

**Integrator bottom line:** L30 pairs best with the page-cache f-lever (A); its ROI is conditional, it
multiplies with R/f rather than adding, and even the co-location + direct-read stack tops out ~17.5 tok/s
(DERIVED, GUESS-heavy) — far short of 24.4. Spend only the offline page-replay + microbench gate first.
