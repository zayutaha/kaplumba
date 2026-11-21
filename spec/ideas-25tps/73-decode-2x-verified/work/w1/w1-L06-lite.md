# W1 L06 — Arena packing efficiency — stance: literature

**Verdict: 0 ideas survive.** Every packing method from the 2023–2026 literature that maps to this
lens is either (a) already implemented in the shipped engine, or (b) bounded by the physicist's
cross-pool upper bound of ≤1 hit-point ≈ **+0.24 tok/s** (`work/w1/w1-L06-phys.md:31-38`), which is
~2% of the +12.21 tok/s needed. Literature adds no new exact mechanism here.

## Literature → engine mapping (the deliverable)

| Paper / engine (from knowledge; no web used) | Method | Where it already lives here | Why not new / not gainful |
|---|---|---|---|
| Kwon et al., *PagedAttention*, SOSP 2023 (vLLM) | Fixed-size blocks + block-table indirection + on-demand allocation; no pre-reserved fragmentation | `ExpertStore.cpp:514-519` gives each format pool its own region and `GlobalSlotPool.hpp` + the slot table (`ExpertStore.cpp:600`) already provide indirection + recycling; slots are allocated/freed per miss | A fully unified dynamic pool (a freed slot of format A lent to format B) is the *one* variant not literally present — but it is bounded by the ≤1 hit-point partition ceiling below, and all 48 layers route every token so demand is already ≈proportional to the per-format split |
| jemalloc (Evans 2006) / tcmalloc size classes | Internal fragmentation from size-class rounding; recover by finer size classes | 7 format-specific size classes already exist with whole-expert sizes 1,510,400 … 2,662,400 B (`r29_slot_table_gate.cpp:31-39`; `FACTS.md:69` pieces 460,800…921,600 B). They are finer than any buddy/power-of-two allocator | No rounding left to remove: within a class all experts are byte-identical. The only rounding is 16 KiB region alignment = **0.0224%** of arena, already KILLED (`70/ideas/SHORTLIST.md:99-100`; `w0-F8c-a.md:75`) |
| Alizadeh et al., *LLM in a flash*, 2023/2024 (Apple) | "Windowing" + row/column bundling to remove padding and read amplification from flash-resident weights | The engine's packed `experts.bin` and per-projection plane regions (`ExpertStore.cpp:514-519`, `:3881-3899`) are the equivalent bundling; 16 KiB padding per projection already measured (`w0-F5-c.md:40`) | Bundling targets **SSD read bytes**, not the RAM arena; its residual (~1.7% on disk) belongs to L04/E, and cannot add resident experts inside the fixed 4.969 GB arena |
| PowerInfer-2 2024; MoE-Infinity 2024; Fiddler 2023; ExpertFlow 2024 | Fine-grained expert streaming / caching / prefetch with a global pool | "Shared pool beats per-block: 53.0% vs 48.2%" (`FACTS.md:93`) — the shared-per-format pool, slot recycler and LRFU are already the literature end-state | The remaining replacement gap is Belady's 22.2 pt, explicitly a *policy* gain capped at ~19.7 tok/s (`FACTS.md:36-38`), not a packing gain; "28 per-layer slots" (the byte-constrained version of this literature idea) was PARTIAL at +2.2% < +5% gate (`README.md:40`; `w0-F8a-a.md:49`) |

## GANTT-style size of the prize (all DERIVED from FACTS, independent of the physicist's sim)

```
arena                4,968,955,904 B  (2362 slots × 2,103,368 B avg)   FACTS:53
├─ per-slot rounding  0   (7 exact-format size classes, no padding)     ExpertStore.cpp:514-519
├─ 16 KiB region align 0.0224%  (already killed)                        SHORTLIST:99-100
└─ cross-pool partition ≤1 hit-pt = 4.09 misses/tok × 2.405 MB          FACTS:14,70
                         = 9.84 MB/tok × 0.142 ms/MB = 1.40 ms/tok      FACTS:24
                         → 12.19 → 12.43 tok/s  (+0.24; need +12.21)    w1-L06-phys.md:36-38
```

Alignment/fragmentation is ~0; the single non-zero term is cross-pool partition, and the
physicist's byte-budget-constrained search on `routes.jsonl` found **0%** improvement (byte-greedy
was −6.8%): `w1-L06-phys.md:43-58`. A literature method cannot beat a measured local optimum.

---

### IDEA Unified paged expert arena (PagedAttention applied to expert slots) — KILLED, do not test
- lens / stance: L06 / literature (Kwon et al., SOSP 2023; the only method not literally present)
- mechanism: Replace the per-format fixed partitions (`share × blocks × 512`, `ExpertStore.cpp:768-782`) with one byte-addressed arena and a size-class free-list keyed by the 7 expert formats; allocate a slot of the right class on each miss and return it to the global free-list on eviction, so a cold format's capacity can serve a hot one within a cycle.
- exact because: changes only where resident expert bytes live; gate/up/down values, router, expert math and sampling are untouched → greedy tokens and the sampling distribution are identical.
- memory delta: 0 B (same 4.969 GB arena, same 4950M budget).
- gain arithmetic: DERIVED ceiling = the ≤1 hit-point partition loss (`w1-L06-phys.md:31-38`) = 9.84 MB/tok → 1.40 ms/tok → **+0.24 tok/s**; byte-constrained offline search measured **0%** (phys §4). Target needs +12.21 tok/s. No path.
- dead-list check: closest kill = "28 per-layer slots (fixed total memory)" PARTIAL at +2.2% < +5% gate (`README.md:40`, `w0-F8a-a.md:49`); also "one-alignment-per-slot padding" KILL 0.0224% (`70/ideas/SHORTLIST.md:99-100`). Changed condition claimed by this idea: *dynamic* rather than static reallocation — but the phys §3 upper bound covers both, and `FACTS.md:93` shows the shared pool already captures almost all pooling benefit.
- cheapest offline test: already run — LRU per layout on `69…/t3/oracle/routes.jsonl` under the measured 4.969 GB budget (`w1-L06-phys.md:43-58`); adding a dynamic variant cannot exceed its ≤1 hit-point bound.
- confidence: high that it is dead — the literature method is bounded by a measured number, not a guess.

**Final: no L06 idea merits a kill-test slot. Feed R6 the negative constraint: hold arena packing at
2362 format-specific slots; book ≤+0.3 tok/s from this lens (realistically 0).**
