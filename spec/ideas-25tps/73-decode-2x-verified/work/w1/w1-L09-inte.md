# w1-L09-inte — L09 duplicate bytes across experts, stance = integrator

Verdict: **0 new surviving ideas.** The "duplicate bytes across experts" premise is measured-dead in
this binary. The only L09-shaped duplication that actually exists here is a *twin copy of the same
expert in two cache tiers* (arena vs OS page cache) — that is D07, already queued at `72/tasks.md:50`
as T10. I record it below so the coordinator can see the one live gate, but it is not new scope.

All gain arithmetic uses FACTS.md numbers (`FACTS.md:20,22,24,32-33,14-15,17,87-88,131-145`) plus the
cited sources. MEASURED / DERIVED / GUESS labels are explicit.

## 1. What is actually duplicated (the integrator's inventory)

| candidate | measured fact | source |
|---|---|---|
| codebooks | **global constexpr tables in the binary**, not stored per expert: `kIQ4NLValues[16]`, `kIQ3SGrid[512]` | `/Users/zayaantaha/.kaplumba/dev/wt-59-t4i/runtime/metal/abi/QuantTables.h:15-19` |
| scales | 609,792/609,792 IQ3_S groups' scale copies identical, but whole-shard byte cut only **2.56%** (4.10% repack bit-infeasible); IQ3_S is 14.1% of shard; **SSD read path sees 0%** (GGUF already stores one scale nibble/group) | `70-sixteen-at-10gb/ideas/SHORTLIST.md:200-204`; `QuantFormat.h:156` (IQ3_S `meta_bytes=2`, scale packed in plane0) |
| identical blocks | **0.0000% non-zero duplicates** in 2.1 GB sampled; duplicates are only all-zero padding 1.5–1.8%; 64 KB: 0 dups | `47-cache-99-bound/spec.md:22`; packed bytes ~7.83 bits/byte, zstd −19 3.9%, xz −9e 3.5% (`47…/spec.md:23`) |
| generic lossless | best reversible field-split codec c = 1.0091x (0.90%); grid/code entropy 7.68–7.93 bits/byte | `64-radical-prefill-tests/x1-report.md:5,7` |
| duplicate arena slots | none: 1:1 slot↔expert mapping via `ownerBlock[]/ownerExpert[]`, eviction clears both | `ExpertStore.cpp:896,1404-1415` |
| duplicate reads within a cycle | **0.00%** — reads are a per-layer union over verify rows | `w1-L13-inte.md:6`, `70/SHORTLIST.md:94-99` |
| twin copy of one expert in two caches | real, but it is **D07**, not across-expert | `ExpertStore.cpp:385-395`, `SIXTY_LOG.md:70-75` |

So "shared scales, codebooks, identical blocks" yields at most 1.8% of bytes (zero padding) and
0.36% of the whole shard (2.56% × 14.1% IQ3_S, RAM only). There is no blob worth interning.

## 2. Integrator: which pairs multiply, which substitute

- **L09 × L03 / L04 / L06 — substitutes, not multipliers.** All four divide the same effective
  bytes-per-expert/slot term. You cannot reclaim the same padding or the same scale nibble twice;
  `w1-L04-inte.md:102-103` already records "L04 × L09 = plain substitution — you cannot dedup the
  same byte twice." Combining them gives the max of their ratios, not the product.
- **L09 × L01 (replacement) — multiplies in principle but is second-order.** Effective capacity
  enters the hit curve; locally ∂hit/∂N ≈ 0.01066 pp/slot (`69/implementation_notes.md:127-134`,
  used in `w1-L03-phys.md:20-22`). Removing the full 1.8% padding from slot stride gives
  N 2362→2405 (+43 slots) → +0.46 pp hit → ≤1.2% byte cut. The arena sits only ~300 slots above
  the capacity cliff (`69/implementation_notes.md:143`), but 43 slots is far too small to matter.
- **L09 × C-lens (h, R) — the only true multiplier, and still trivial.** Byte cuts pay in direct
  proportion to the hidden fixed time and full SSD rate (`FACTS.md:141-147`). FACTS's −12.4% cut
  gives 20.3→23.1 tok/s; scaling linearly, a −1.8% cut gives ~+0.4 tok/s to ≈20.7, and adding the
  IQ3_S scale cut (+0.36%) ≈+0.08. Required is ÷2.56 bytes (`FACTS.md:33`); L09 offers ÷1.018.
- **L09 × L12/L13 (cache-aware q / row choice) — no signal.** Those lenses use *residency*, i.e.
  whether an expert is in the arena now. Across-expert byte identity is 0, so there is no extra
  state for them to exploit. Duplicate reads are already unioned (`w1-L13-inte.md:6`).

## 3. What today's shipped stack blocks this lens

1. **The read path already de-duplicates duplicate bytes for free.** `SPLASH_EXPERT_READ_CACHE=1`
   routes demand *and* read-ahead through one cacheable fd (`ExpertStore.cpp:385-395`), so f=0.301
   of all bytes are served by the OS page cache (Cached Files 3.7–3.9 GB, `FACTS.md:17,87-88`).
   A content-addressed on-SSD dedup store would change file offsets and break this tier; Cached
   Files must not grow (`spec.md:31-32`).
2. **Fixed-stride, plane-major arena.** `expertLayout()` / `arenaBytes()` store each projection's
   plane0/plane1/meta at `slots × plane` offsets (`ExpertStore.cpp:496-520`). Aliasing two experts
   to one slot needs repack-kernel indirection plus reference-counted eviction (today `evict()` is
   1:1, `ExpertStore.cpp:1404-1415`). That charges work on **409 routed accesses/token** to save
   bytes on **~196 misses/token** (`FACTS.md:14-15`) — the same 2.09:1 unfavourable ratio that
   killed L03's decode tax (`w1-L03-phys.md:57-65`).
3. **Fixed per-expert file offsets.** `StreamedExperts` holds row offsets in the GGUF
   (`GgufImage.hpp:142-144`), and the repack assumes fixed-size byte-addressable rows
   (`w1-L04-inte.md:12-19`). Identity-based dedup needs a canonical-offset→many-slots map, which
   conflicts with the cacheable fd keyed by those offsets.
4. **Exactness/format rule.** To prove two blobs can be stored once, they must be bitwise equal;
   the only measured equal bytes are zero padding. Removing those is a stride/format change,
   forbidden by `spec.md:16` and already measured as ~0 gain.

## 4. Best-case gain arithmetic (DERIVED, generous and unmeasured)

- SSD-only, remove all 1.8% zero padding from reads: 472.6×0.982 = 464.2 MB/token →
  14.76+0.142×464.2 = 80.7 ms → **12.40 tok/s (+1.7%)**.
- Slot-only, remove it from stride: N 2362→2405, hit 53.0%→53.46% (slope 0.01066 pp/slot),
  MB/token = 409×0.4654×2.405 = 457.8 → 79.8 ms → **12.54 tok/s (+2.9%)**. Both are inside or
  near the ±0.2–1.0 cross-run spread (`FACTS.md:12`); D30's +5 pp hit with flat MB/token paid
  zero (`FACTS.md:25`), so the realisable part is ~0.
- Add the IQ3_S scale cut: +0.36% whole-shard, RAM only, 0% SSD (`SHORTLIST.md:204`) → ≈0.
- Under h=1, R=6.69 (`FACTS.md:141-145`), a 1.8% cut adds ≈0.4 tok/s to ≈20.7, far below 24.4.

**L09 cannot be a path to 24.4** (needs ÷2.56, gets ≤÷1.018). Its useful role is as a warning:
do not fund "intern identical experts" work; the bytes are not there.

## 5. Idea record (the only L09-shaped survivor — borrowed, already queued)

### IDEA 1 — Exclusive arena/page-cache copies (L09's twin-copy case = D07; do not double-fund)
- lens / stance: L09 / integrator (borrowed from D07 — already `72/tasks.md:50` T10; not a new idea).
- mechanism: hook `F_RDADVISE` on eviction in `ExpertStore::Impl::evict()` (`ExpertStore.cpp:1404-1415`)
  so pages of an arena-resident expert are dropped from the OS page cache; keep the READ_CACHE=1
  cacheable fd (`ExpertStore.cpp:385-395`) for the non-resident set. Cached Files then hold only
  non-resident experts instead of a twin copy of resident ones. No file-layout, arena, sampler or
  format change.
- exact because: F_RDADVISE / F_NOCACHE are cache hints; the bytes read, repacked and multiplied are
  identical (`WeightSource.cpp:118-127,153-166` as cited in `SIXTY_LOG.md:72-73`). Output tokens and
  the sampling distribution cannot change.
- memory delta: 0 MB steady footprint; Cached Files can only fall (user forbids growth,
  `spec.md:31-32`). Total stays ≤10.7 GB.
- gain arithmetic: ceiling **+0.6 tok/s GUESS** (`SIXTY_LOG.md:75`); kill gate mincore overlap
  <300 MB (`SIXTY_LOG.md:75`; `SIXTY_SHORTLIST.md:83-85`). 300 MB ≈ 125 expert-equivalents of
  freed page-cache room (300/2.405, DERIVED). It multiplies with L01/L02 **only if f moves**
  (BASE f=0.301, `FACTS.md:131`): unlike D30 (hit +5 pp, MB/token flat, `FACTS.md:25`), it can
  change bytes/cycle. But prior OS page cache measured only 7.25% hits and was 7–7.5% *slower*
  than F_NOCACHE (`SIXTY_LOG.md:73`), so the sign is unresolved.
- dead-list check: D07 is SURVIVES-NEEDS-LIVE, not dead (`SIXTY_LOG.md:70-75`). Closest kills are
  "hot pins lose 7.5 pt" (`FACTS.md:114`) and "page-cache double-copy" (`FACTS.md:117-118`); the
  changed condition is explicit arena-eviction-driven F_RDADVISE, which those did not test. It is
  already queued at `72/tasks.md:50`, so this is a reminder, not new scope.
- cheapest offline test: none fully offline — mincore() needs a live page cache. The read-only
  census IS T10 (`72/plan.md:32`); run it before funding any dedup work.
- confidence: **low-med** — exactness is airtight and memory is free, but the overlap is
  unmeasured and prior page-cache numbers contradict a gain.

**Other idea records: 0.** Reason: §1 shows the across-expert duplicate pool is 0.0000% nonzero
dups / 1.5–1.8% zero padding / 2.56% IQ3_S RAM-only / 0% SSD; §2 shows every pair collapses to a
substitution or a ≤1% second-order effect; §4 shows ÷1.018 against a ÷2.56 requirement.

## 6. Dead-list check (WORKER-RULES §7)
Checked: `README.md:28-30` (zstd, KQuant, page-cache double-copy), `SIXTY_SHORTLIST.md:112-135`
(43 kills incl. D09 byte-weighted eviction, D10 per-projection cache, D21 read-expert-once),
`SIXTY_LOG.md:70-75` (D07 survivor), `72/tasks.md:23-40`, `47-cache-99-bound/spec.md:22-23`,
`70/SHORTLIST.md:200-204`, `FACTS.md:111-122`. Closest kill: "byte dedup / lossless compression of
experts" KILL — 0.0000% non-zero duplicates, zstd 3.9% (`47/spec.md:22-23`) — and "IQ3_S scale
de-duplication" KILL — 2.56% whole shard, 0% SSD (`70/SHORTLIST.md:200-204`). **Changed condition
since the kill: none.** Same box, same model, same formats, same arena.

## 7. Confidence / recommendation
**High** that across-expert dedup is dead (three independent MEASURED ratios, sabotage-backed) and
that no pair reaches 24.4 (pure arithmetic on coordinator-checked FACTS). **Recommendation:** spend
no verification budget on L09; fold it into the coordinator's "bytes-per-miss" bucket as an already-
exhausted lever, and rely on the queued D07 census for the only live-shaped duplicate-copy question.
