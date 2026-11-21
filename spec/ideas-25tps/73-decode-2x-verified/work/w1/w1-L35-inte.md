# L35 / integrator — exact MoE offloading literature, combined with other lenses

Frame used throughout (FACTS.md:128-147): `wall_cycle = G + B(1−f)/R`, G = 32.73 ms fixed GPU+host,
R = 4.84 GB/s, f = 0.301 at BASE, τ = 2.055 tok/cycle, BASE 12.19 tok/s. Overlap o ≈ 0 today.
The integrator punchline: **the levers multiply, they do not add** — individually h=1 → 14.7,
R=6.69 → 15.3, −12.4% bytes → 13.2 (sum of gains +6.63 → 18.8), but together h=1+R=6.69+−12.4%
→ 23.1 (FACTS.md:136-143), +10.9. Hiding G removes the additive floor, so every later read-term
cut converts fully into tok/s. What blocks all three literature families below is the same fact:
the shipped stack sums demand-wait 65.80 ms + GPU kernels 41.03 ms into a 123.41 ms cycle
(FACTS.md:40-48) — reads and compute are serialized, not pipelined.

### IDEA 1 — MoE-Infinity / ExpertFlow / EdgeMoE compute↔fetch overlap, fused with LLM-in-a-flash async double-buffer staging and L18 on-arrival repack
- lens / stance: L35 (literature) × C lens (L17/L18/L20/L23) — integrator.
- mechanism: Mirror MoE-Infinity's "fetch experts of the next layer while computing the current layer",
  ExpertFlow's stage-level gating/dispatch/compute/combine pipeline and EdgeMoE's eager-load-while-compute,
  using LLM-in-a-flash-style async double-buffered tensor staging: while layer l's 8 verify rows stream,
  run the resident dense/GDN/attention, the drafter and layer l−1's combine/repack; start the GPU repack
  kernel per expert on arrival (L18) with a fixed combine order. Only reorder when work happens; the
  read set, routing and accept rule are untouched. Reads stay demand-first (SsdReaders.hpp:9-12).
- exact because: no expert is skipped or approximated, routing and the union over verified rows are
  unchanged, and the speculative accept/reject rule is unchanged (FACTS.md:73-79). Reordering independent
  work cannot change values; the combine order is fixed.
- memory delta: 0 if the second staging buffer is carved from the existing 0.220 GB expert staging
  (FACTS.md:55-56); otherwise ≤+110 MB taken from the arena (~55 slots), no net growth. Do NOT use
  file-backed Metal buffers — that path was rejected (wired ~17 GB, FACTS.md:118).
- gain arithmetic: h=1 alone 14.7 tok/s, h=1+R=6.69 20.3, h=1+R=6.69+−12.4% wasted bytes 23.1
  (all DERIVED, FACTS.md:136-142). Remaining 1.3 tok/s to 24.4 closes if f rises 0.30→0.45: at
  h=1, R=6.69, f=0.45 the allowance is 499 MB/token (FACTS.md:144-145) vs BASE's 472.6 (FACTS.md:14);
  with the 12.4% byte cut, read term = 971×0.876×0.55/6690 = 70.0 ms → 2.055/0.070 = 29.4 tok/s
  (DERIVED). f, like SSD busy %, is NOT measured at 10.7 GB (FACTS.md:148-149) — this is the gap.
- dead-list check: closest kill is 72 T07 D30 (prefetch hit +5 pp, tok/s flat, spec 72 tasks.md:30-33)
  and idea 20 "missing-33ms / no hidden bucket" (README.md:24). Changed condition: those added reads
  or audited launch plumbing; neither touched the measured non-overlap — o≈0 (FACTS.md:132) and the
  additive 65.80+41.03 ms ledger (FACTS.md:41-47), adopted in the W0b frame 2026-11-21. h is explicitly
  "NOT calibrated" (FACTS.md:136), so 14.7 is an upper bound.
- cheapest offline test: replay the 29-cycle reconcile timeline (FACTS.md:40-48) plus the shipped
  SPLASH_EXPERT_SLOT_TRACE read_start/finish events (ExpertStore.cpp:100, FACTS.md:149); compute
  per-cycle max hideable time = min(fixed_GPU_ms, demand_read_wait_ms). Sabotage: permute event order,
  confirm the script reports zero overlap. No model load.
- confidence: med — the overlap is structurally available (48 layers/cycle, resident dense work) but
  the realizable h is unmeasured and the dependency on layer l router output limits how far it can go.

### IDEA 2 — Fiddler-style expert-graph scheduling × L14 width-from-cache × L13 lazy rows (τ × 1/cycle multiplier)
- lens / stance: L35 (Fiddler's expert graph, MLSys'23) × B lens (L10/L13/L14) — integrator.
- mechanism: Fiddler schedules each expert's computation when its weights become available; apply that
  to the 8 physical verify rows: build a per-cycle row schedule from routes.jsonl's row/sibling union
  (FACTS.md:101-103), fetch shared experts once, start repack on arrival, and choose the number of
  verified rows from cache warmth (L14) so the extra rows' bytes land inside the read window opened by
  idea 1. Wider trees stay exact; only the timing/width changes.
- exact because: multi-candidate/tree verification is exact for any width under RRS (FACTS.md:74-79;
  spec.md:20). Selecting width from cache state changes neither q nor the accept test.
- memory delta: 0 — reuses the 8-row verify staging (FACTS.md:74).
- gain arithmetic: @15 GB all-rows τ 2.38/cycle 237 ms → 9.02 tok/s vs prod τ 1.93/112 ms → 14.63
  (FACTS.md:28-29). If the extra rows' reads are hidden/placed in the window, keeping τ 2.38 at
  112 ms gives 21.25 tok/s (DERIVED, +45%). At 10.7 GB, combine τ 2.38 with idea 1's ~85.8 ms
  cycle (FACTS.md:142 arithmetic) → 2.055→2.38, 2.38/0.0858 = 27.7 tok/s (DERIVED). Caveat: rows
  raise B, so 85.8 ms assumes the added bytes are absorbed by f/h — unproven.
- dead-list check: verify-width sweep and unconditional tree verify are killed (FACTS.md:116,
  README.md:35) — changed condition: the sweep put extra rows on the critical path with o≈0; here
  rows are scheduled into the read window and widened only when warm. Adaptive (not unconditional) verify
  is retained.
- cheapest offline test: on routes.jsonl compute, per cycle, the distinct-expert union for R=2..8 rows
  and the extra distinct misses beyond the 1-row union, split by hot/cold arena state; find widths where
  extra misses ≈0. Sabotage: replace union with per-row sum, confirm the script flips the verdict.
- confidence: low-med — the τ gain was measured @15 GB with all rows, not cache-aware, and the bytes
  of wider rows may not be free; needs the offline union numbers before any live test.

### IDEA 3 — MoE-Lightning / Klotski correlation prefetch gated by page-cache residency × L12 cache-aware q × f
- lens / stance: L35 (MoE-Lightning, Klotski correlation prefetch) × A lens (L12) × frame f — integrator.
- mechanism: use the correlation-based next-expert predictor, but issue a prefetch ONLY for experts
  already present in the OS page cache (the D07 mincore census, spec 72 tasks.md:50), so no new pages
  are faulted in and Cached Files do not grow; pair with a cache-aware proposal q (L12) that concentrates
  routes on those same resident experts. Prefetch stays advisory; demand reads keep priority.
- exact because: prefetch changes only arrival time, never which expert is used; speculative sampling
  is exact for any proposal q as long as accept/reject uses the true p and that q.
- memory delta: 0 new cache memory — it reads the existing page cache. Binding constraint: Cached Files
  must not rise (spec.md:31-32), so a predictor that faults in new pages is a KILL.
- gain arithmetic: D30 got hit +5 pp but tok/s flat (spec 72 tasks.md:30-33) because its custom binary
  had f=0 (FACTS.md:135). If gating keeps ΔSSD bytes ≈0, a +5 pp hit ≈5% fewer SSD bytes: read term
  135.47×0.95 = 128.7 ms → wall 161.4 ms → 12.74 tok/s (DERIVED, +4.5%). Multiplied with idea 1:
  85.8×0.95 = 81.5 ms → 2.055/0.0815 = 25.2 tok/s (DERIVED) — just crosses 24.4. This is why it is
  worth testing despite being tiny alone.
- dead-list check: 72 T07 D30 (spec 72 tasks.md:30-33), 05 shadow-routing-prefetch and 11 token-table
  prefetch (README.md:8,15), 09 margin-aware prefetch (README.md:13). Changed condition: all paid SSD
  bytes and/or ran with f=0; this variant prefetches only page-cache-resident experts and is validated
  by D07's overlap census — KILL if that overlap is <300 MB (spec 72 tasks.md:50).
- cheapest offline test: on routes.jsonl, measure correlation-prediction accuracy and the count of
  predicted experts outside the current 1-row union; that bounds the extra read set. Then the D07
  mincore census supplies residency. Sabotage: randomize predictions, confirm predicted-union count rises.
- confidence: low — residency gating is unproven and D07 has not run; the whole idea dies if page-cache
  overlap is below the census gate.

## What the shipped stack blocks (integrator summary)
```
today:  [read wait 65.8 ms]            [GPU kernels 41.0 ms]  -> 123.4 ms/cycle (sum)
goal:   [read wait: GPU work + repack + draft hidden inside]   -> ~85 ms/cycle
```
Three blockers, all from the current config: demand-first + layer-serialized reads (FACTS.md:84-85),
the absence of read_start/finish-based busy instrumentation at 10.7 GB (FACTS.md:148-149), and the
ban on file-backed Metal buffers (FACTS.md:118) which forces the staging copy that ideas 1–2 must
pipeline rather than delete. No new hardware, no output change, no Cached Files growth.
