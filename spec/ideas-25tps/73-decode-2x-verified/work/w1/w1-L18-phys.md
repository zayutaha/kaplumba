# L18 — per-arrival expert compute — physicist lens

Stance: physicist (derive the bound first, then the realisable part). Read FACTS.md, LENSES.md, spec.md, WORKER-RULES.md.
No model, no build, no edits outside this file.

## Bound (this lens alone cannot reach 24.4)

Use the adopted frame `wall = (1-h)·G + max(h·G, io)`, `io = B(1-f)/R`
(FACTS.md:131, model/frame.py:5-7). At BASE: G=32.7255 ms, R=4.84 GB/s, f=0.301,
tau=2.055, x=472.6 MB/tok (FACTS.md:144, frame.py:9).

- B = 472.6 × 2.055 = **971.2 MB/cycle** (DERIVED; matches FACTS.md:15 "971 MB read/cycle").
- io = 971.2 × 0.699 / 4.84 = **140.26 ms/cycle** (DERIVED).
- h=0: wall 172.99 ms → 11.88 tok/s model / 12.19 measured (frame.py:28).
- **h=1 (hide ALL 32.73 ms of fixed work behind the 140 ms of SSD reads): wall 140.26 ms → 14.65 tok/s model, ≈15.0 scaled from the 12.19 measurement. FACTS.md:144 quotes 14.7.** (DERIVED)

So the absolute ceiling of the entire overlap lens (L17–L24, of which L18 is one member) is
**+2.5 tok/s / +20%** — 14.7 vs 12.19. It cannot reach 24.4 alone.

Two harder bounds:
1. **G never binds at any reachable byte level.** io = G occurs at x ≈ 110 MB/token
   (DERIVED: 32.7255·4.84/(2.055·0.699)). The Belady floor is ≈254 MB/token (FACTS.md:37),
   well above 110. Therefore once bytes are cut toward the 24.4 target, io stays > G and h
   contributes **nothing** — the +2.5 tok/s is only available at today's byte level, and it
   shrinks as the byte cuts that actually buy 2x are applied.
2. At h=1, reaching 24.4 with today's bytes needs io ≤ 84.22 ms → SSD rate 8.06 GB/s
   (DERIVED), above the 6.69 GB/s physical ceiling (FACTS.md:86). Even
   h=1 + 6.69 GB/s − 12.4% wasted bytes = 23.1 tok/s (FACTS.md:142), still short.

Conclusion for the coordinator: overlap is a cheap supporting lever, not a path to 2x. Its
value is front-loaded and non-additive with the byte reductions that do the heavy lifting.

## The literal L18 mechanism is already shipped and dead

`SPLASH_EXPERT_EXECUTION=overlap` is in the shipped config (splash-chat:26; FACTS.md:10).
It maps to `MoeStreamExecution::ResidentSplitOverlap` (ExpertExecution.hpp:42-43, 49-52),
which "runs those [resident gate/up] passes in the first deferred host step while the reads
proceed" (ExpertStore.hpp:22-24; ExpertStore.cpp:4093-4117). This is exactly "compute an expert
while its read is in flight, with a fixed combine order" for resident experts. Idea 67
"GPU/expert overlap" is on the dead list as "already shipped, dead" (SESSION-2026-11-15-insights.md:39;
w0-F8c-c.md:25; 67-decode-2x/discussion/01-codex-log.txt:140). So the calibrated G=32.73 and
measured o≈0 (speed_model.py:77, "gpu_ms/wall_ms=99.8%") already include it.

What is NOT done: decode runs **one** round — `roundPlaces = places.count` when
routable ≤ places.count (ExpertStore.cpp:1036-1037), so routable ≤ ~88 (8 rows × 11 routes,
FACTS.md:101) fits in one staging set. All missing (non-resident) experts are read, repacked,
and only then computed in a batched gate/up pass; the single down pass runs over the complete
intermediate table afterwards (ExpertStore.hpp:24-26). There is no per-arrival compute for the
~48% of routes that miss (1 − 52% hit, FACTS.md:14).

---

### IDEA Incremental intermediate-table fill for non-resident gate/up
- lens / stance: L18 / physicist.
- mechanism: Keep the shipped `ResidentSplitOverlap` deferred host step, but split the decode
  load into 2–4 sub-rounds (change `roundPlaces` for decode at ExpertStore.cpp:1036-1037, or add a
  decode-specific sub-round count in `load()` around ExpertStore.cpp:4092-4128). As each
  sub-round's missing-expert read completes, repack it and run its **gate/up** pass immediately,
  writing into that expert's fixed tile slot in `scratch.tileDescriptors` (MoE.hpp:99-105,
  118-120). Keep the shipped single canonical **down** pass and combine over the complete table
  at the end (ExpertStore.hpp:24-26) — arrival order never enters the reduction. The existing
  `SPLASH_SPLIT_INVARIANT=1` (splash-chat:72) is the hook that must keep the fp32 combine order
  bit-identical across splits.
- exact because: each expert writes to a fixed, route-indexed intermediate slot; the final
  down/mix runs once in the engine's existing canonical slot order, so fp32 addition order — and
  therefore greedy tokens and the sampling distribution — is unchanged. No expert, route, or
  quantisation format changes. The only risk is the combine order; pin it in a unit test against
  the unsplit kernel on the same table.
- memory delta: 0 MB total. Needs 2–4 staging place sets instead of 1, carved out of the existing
  0.220 GB expert staging (FACTS.md:54); with ~88 routable places already allocated for one
  decode round, sub-rounds reuse the same slots, so no growth. If a second set is required, cap it
  inside the 0.220 GB staging budget — never the arena.
- gain arithmetic: upper bound is the non-resident gate/up compute that can be newly hidden.
  Borrow the 15 GB ledger MoE = 16.68 ms/cycle (FACTS.md:43) as a GUESS for 10.7 GB (no 10.7 GB
  ledger exists, FACTS.md:48). Non-resident share ≈ 48% (FACTS.md:14); gate/up ≈ half of MoE
  matvec (GUESS) → ≈ 0.48·0.5·16.68 ≈ 4.0 ms/cycle GUESS. wall 168.2 → 164.2 ms →
  12.52 tok/s (DERIVED): **+0.3 tok/s**. Cost: a per-arriving-expert kernel is ~404 launches/cycle
  (FACTS.md:13-15), and dispatch is ~0.041 ms each (FACTS.md:119) → ~16.6 ms of launch overhead
  (GUESS), which swamps the 4 ms saved. With 4 sub-rounds (4 extra launches ≈ 0.16 ms, DERIVED),
  net ≈ +3.8 ms → +0.28 tok/s. Far below the 14.7 hard bound, hence below 24.4.
- dead-list check: closest kill is idea 67 "GPU/expert overlap — already shipped" (SESSION-2026-11-15-insights.md:39;
  w0-F8c-c.md:25). Changed condition claimed: shipped overlap covers only resident gate/up; the
  non-resident gate/up still waits for all reads. Honest assessment: this is a weak re-proposal —
  the kill likely still holds because the remaining work is ~4 ms and dispatch overhead can eat
  it. Also adjacent to dead "deeper lookahead chain" (FACTS.md:116) and "dispatch fusion 0.041
  ms/cycle" (FACTS.md:119).
- cheapest offline test: replay `69…/t3/oracle/routes.jsonl` (FACTS.md:101) to get per-block
  miss arrival order; from the 15 GB op-timer log take non-resident gate/up ms and the GPU kernel
  dispatch count. Compute (hidden gate/up ms) − (extra launches × 0.041) per cycle. Kill if
  ≤ 0. No model load, no build.
- confidence: **low** — mechanism already ships in its main form, the incremental remnant is
  ~4 ms, and per-arrival launch overhead plausibly exceeds it. Worth one offline kill test, not a
  build.

## Bottom line
L18's hard bound is 14.7 tok/s (+20%) and that gain is non-additive with the byte cuts needed
for 24.4; the one remaining unshipped sliver (non-resident gate/up on arrival) is worth ~+0.3
tok/s at best and is probably dead. Recommend the coordinator treat overlap as already-maxed in
the stack forecast (set h to its measured shipped value, not 1) and spend effort on L01–L04 /
L10–L12 / L30–L32 instead.
