# L06 — Arena packing efficiency — stance: contrarian

**Verdict: 0 surviving ideas.** L06 is not a small lever; it is an empty lever. The premise
("2.006 MiB fixed slots padded to a largest format") is false in the shipped binary, the reported
`2.405 MB/read` that every gain calculation multiplies is not a read size, and the total slack that
*could* be packed is ≤~17 MB (0.34% of the arena) → ≤~8 slots → **+0.02 tok/s**. That is 0.16% of
the +12.21 tok/s required. Feed R6 a hard zero from this lens.

## Attack 1 — the thing to be packed does not exist

`arenaBytes(layout, slots) = Σ_{z=0..2} Σ_{plane=0..2} alignWeightOffset(slots * plane_bytes)`
(`/Users/zayaantaha/.kaplumba/dev/wt-59-t4i/runtime/model/ExpertStore.cpp:512-519`). Each format gets
its **own** pool, its own Metal buffer, and its own slot count
(`ExpertStore.cpp:691-702,725,825-835,3881-3899`; per-pool `formats/slots/arena_bytes` are exposed in
`runtime/engine/Status.cpp:230-243`). A live status dump shows 7 distinct format groups with
whole-expert sizes 1,510,814 … 2,662,574 B (`spec/ideas-25tps/34-memory-split/evidence/r3-abab/split/c_2/status-after.json`,
`cache_pools[]`, MEASURED). The shipped `2.006 MiB/slot` is just
`4,968,955,904 / 2362 = 2,103,285 B`, an **average over those 7 groups**
(`…/BASE_1/result.json:555,557`), not a uniform slot with padding. The GPU path likewise uses a
per-projection scalar `slot_bytes[3]` and a fixed-stride slot index
(`runtime/metal/abi/MoE.h:165-171,209-221`): within a group the stride is already exact; making it
per-expert variable would require a new byte-offset table and a new Metal ABI, to recover nothing.

## Attack 2 — the number everyone multiplies is mislabelled (angle everyone missed)

FACTS §Model shapes:70 calls `650.76e9 / 270,591 = 2.405 MB` the "average read". It is not bytes per
read. From BASE_1 `result.json:1361,1369-1371` and the three other steps (`:1712,1720-1722`,
`:2059,2067-2069`, `:2402,2410-2412`):

```
Σ decode.read_bytes          = 650,761,175,040
Σ decode.demand_read_bytes   = 267,264,622,592
Σ decode.prefetch_read_bytes = 383,496,552,448   (sum = read_bytes exactly, all 4 steps)
Σ decode.read                = 270,591            <- counts DEMAND MISSES only
```

`use.read += pending.size()` at `ExpertStore.cpp:1627`; `use.readBytes += bytes` at `:2201`. So
`2.405 MB` = (demand + prefetch bytes) / **demand misses** = 0.988 MB demand + 1.417 MB prefetch
per miss (DERIVED). The 15% excess over the 2.08 MB expert is prefetch traffic that was *already
charged to the miss* — not padding, not slack, and not something a different arena layout removes.
Any L06 gain arithmetic that treats `2.405 MB` as the physical size of a resident expert double-counts
prefetch bytes. (It also means demand bytes per miss, 0.988 MB, are **below** one expert: most of a
miss is served by in-flight read-ahead — `FACTS.md:79-80`.)

## Attack 3 — which FACTS number makes 2x impossible for this lens

To reach 24.4 tok/s at τ=2.055 needs ≤185 MB/token (`FACTS.md:32-33`). At the prefetch-inclusive
2.405 MB per miss that is 76.9 misses/token → **81.2% hit** (DERIVED). The oracle at 2362 slots is
**74.2%** (`FACTS.md:36,90`) and the cache-size curve reaches only 82.6% at 6000 slots
(`69…/implementation_notes.md:127-137`). LRU's local slope near the operating point is
(59.8−53.0)/(3000−2362) = **0.0107 hit-points per slot** (DERIVED). So:

```
all physically possible packing slack (below)  ≤ ~8 slots of 2362  = +0.34% capacity
  → +0.085 hit-pt → 0.35 fewer misses/token → 0.84 MB/token
  → 0.84 × 0.142 ms/MB (FACTS.md:24) = 0.12 ms/token
  → 81.85 → 81.73 ms/token  →  12.19 → 12.21 tok/s        (DERIVED)

even a fictitious +5% slots (118):  +1.26 hit-pt → +0.27 tok/s → 12.46 tok/s
needed:                            +29 hit-pt   → ~5800 slots → ~12.2 GB arena,
                                   i.e. +7.2 GB over today's 4.969 GB and +67% of
                                   the entire 10.7 GB footprint. Impossible. (DERIVED)
```

The binding constraint is **distinct pairs per cycle ≈2064 vs 2362 slots** (`FACTS.md:92`), i.e.
reuse distance, not slot bytes. Packing changes the denominator by <0.4%.

## Hard upper bound on every byte L06 could reclaim (all DERIVED)

| source of slack | upper bound | source |
|---|---|---|
| 16 KiB per-region alignment | 16 KiB × 9 planes × ≤7 pools ≈ 1.0 MB (0.02%) | `ExpertStore.cpp:517`; `WeightLayout.hpp:16,22-24` |
| integer `floor(share*all)` per pool | ≤7 slots ≈ 14.7 MB | `ExpertStore.cpp:768-782` |
| budget remainder after arena+staging | 5,190,451,200 − 4,968,955,904 − 220,200,960 = 1,294,336 B, of which slot tables alone are 98,304 B → unused ≤1.2 MB | `result.json:555-557,686`; `ExpertStore.cpp:596-603` |
| **total** | **≤17 MB ≈ 8 slots** | — |

The one large rounding loss that exists is **on disk**, not in RAM: the packed `experts.bin` is
51.15 GB vs 50.29 GB native (0.86 GB, 1.7%, `work/w0/w0-F5-c.md:7`, MEASURED) — and it is already
inside the 650.76 GB read figure and is deliberately aligned to the arena's own 16 KiB regions.
Slot-major alignment would **add** 26.9 MB and is already killed (`work/w0/w0-F8c-a.md:75`).

---

### IDEA Variable-size / byte-addressed expert slots in the arena — KILL, do not test
- lens / stance: L06 / contrarian (the lens's headline mechanism)
- mechanism: Replace the 7 per-format fixed-size pools with one byte-addressed arena and a
  per-slot byte-offset table; allocate each resident expert its exact gate/up/down plane bytes.
- exact because: would only change where resident bytes live; gate/up/down values, router, expert
  math and the sampler are untouched, so greedy tokens and the sampled distribution are identical.
- memory delta: 0 B claimed, but the ABI change adds a per-slot offset table; the recoverable arena
  bytes are ≤17 MB (≤8 slots), so net cannot be positive at the same footprint.
- gain arithmetic: ≤8 slots → +0.085 hit-pt → 0.84 MB/token → 0.12 ms/token → **+0.02 tok/s**
  (DERIVED from `FACTS.md:14,24,32-33,90-92`; `result.json:555-557,686`; `ExpertStore.cpp:517,768-782`).
  Target +12.21 tok/s. Note the byte-budget-constrained offline search on `routes.jsonl` already
  measured **0%** best case and −6.8% for byte-greedy (`w1-L06-phys.md:43-58`).
- dead-list check: closest kills = "one-alignment-per-slot padding" KILL at 0.0224% with slot-major
  **adding** 26.9 MB (`w0-F8c-a.md:75`; `70/ideas/SHORTLIST.md`); "28 per-layer slots at fixed total
  memory" PARTIAL +2.2% < +5% gate (`README.md:40`); `SPLASH_EXPERT_SLOTS_BY_LAYOUT` measured
  1–2% and immaterial live (`w1-L01-arch.md`). Changed condition since those kills: none — the
  shipped binary already has variable-size slots per format (`ExpertStore.cpp:512-519,691-702`).
- cheapest offline test: none needed; `w1-L06-phys.md:43-58` already ran the byte-constrained
  reallocation on `69…/t3/oracle/routes.jsonl` with the measured 4,969,000,000-byte budget. Any
  dynamic variant is bounded by the ≤1 hit-point partition loss (`w1-L06-phys.md:30-38`).
- confidence: high — premise already implemented in the shipped binary; gain is 0.16% of target.

### IDEA Recover the packed file's 1.7% padding into arena slots — KILL, category error
- lens / stance: L06 / contrarian (redirecting the only real "packing waste" found on disk)
- mechanism: De-pad the 16 KiB-per-projection packed `experts.bin` (51.15 → 50.29 GB) and spend the
  saved bytes on more arena slots at the same 10.7 GB footprint.
- exact because: de-padding preserves every weight bit; more resident experts change no arithmetic.
- memory delta: SSD file shrinks 0.86 GB; RAM arena unchanged unless extra slots are added, which
  would grow footprint above 10.7 GB (forbidden).
- gain arithmetic: the 0.86 GB is **disk bytes**, the budget is `phys_footprint` (`FACTS.md:50-62`),
  so it cannot buy Metal buffer slots. Generous upper bound if all of it were read traffic:
  472.6 MB/token × 1.7% = 8.0 MB/token saved → 8.0 × 0.142 = 1.14 ms/token → 12.19 → 12.36
  tok/s (+0.17; DERIVED via `FACTS.md:14,24`). In reality reads are issued as
  `(count−1)*native + alignUp(native, 16 KiB)` (`ExpertStore.cpp:1802`), i.e. they already skip
  the inter-expert padding, so the realisable part is ≈0; and the arena uses the same alignment
  (`ExpertStore.cpp:517`), so no RAM is freed either. GUESS-free rejection.
- dead-list check: closest kill = "one-alignment-per-slot padding" KILL (`w0-F8c-a.md:75`) and
  "file-backed arena / mlock" rejected (`FACTS.md:118`); de-padding is not a changed condition.
- cheapest offline test: none; `w0-F5-c.md:7` already measured 51.15 GB packed vs 50.29 GB native
  and `ExpertStore.cpp:3881-3899,1015` shows the arena and packed reads share the alignment.
- confidence: high — this is a category error (SSD bytes ≠ RAM budget), not a mechanism.

**Final for R6: book 0 tok/s from L06.** No L06 idea reaches a kill-test slot. The useful
contributions are the two frame corrections: (1) the arena is already variable-size per format, so
"slot padding" is ~0; (2) `2.405 MB/read` is prefetch-inclusive bytes per demand miss, not a
physical read size — do not use it to convert packed bytes into arena capacity.
