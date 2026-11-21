# w1-L19-cont — L19 queue discipline, contrarian stance

## Frame attack (before idea records)

**What must be true for L19 to reach 24.4:** queue discipline only changes *when* a fixed set of bytes is read; it does not change the byte set, τ, or the fixed 32.73 ms/cycle of GPU+host work (FACTS.md:131). So it can only move the effective SSD rate R (4.84 GB/s today, FACTS.md:131) toward the physical ceiling. That single constraint kills the lens.

**The FACTS number that makes it impossible:** the measured ceiling is **6.69 GB/s** (72-sixteen-live-tests/tasks.md:23-24; FACTS.md:86), already below the 6.875 GB/s gate. Using FACTS.md:131-132 and the required-speed arithmetic (DERIVED, re-run just now):
- B = 472.6 MB/token × τ 2.055 = 971.3 MB/cycle; physical B(1−f) = 971.3 × 0.699 = 678.9 MB/cycle.
- At R = 6.69: 678.9/6.69 = 101.4 ms + G 32.73 = 134.2 ms/cycle → **15.3 tok/s** (matches FACTS.md:139).
- 24.4 tok/s = 40.98 ms/token → 84.23 ms/cycle → SSD budget 51.5 ms → **R must be 13.18 GB/s, i.e. 1.97× the measured ceiling.**
- Even the separate, non-L19 lever h=1 (hide fixed work) plus the ceiling gives only 20.3 tok/s (FACTS.md:141).

**Angle everyone missed:** the frame's "−12.4% unused prefetch → 13.2 tok/s" lever (FACTS.md:141) may be optimistic *for this lens*. Unused prefetch bytes are admitted only when no demand task is queued (SsdReaders.cpp:603, `demandBlocked`), queued speculative pieces are cancelled when demand routes their expert (ExpertStore.cpp:2015-2018), and in-flight pieces are 1 MiB each (ExpertStore.cpp:293) — at most ~0.15 ms of stall per piece. Those bytes largely sit in gaps, not on the demand critical path. This is consistent with D30: hit +5 pp, tok/s flat (72 tasks.md:30-32; FACTS.md:25). So there is no hidden bandwidth to reclaim by better ordering; a future speed model should not credit the full 12.4% to any read-path idea. (GUESS on the exact share off-critical-path — SSD busy % at 10.7 GB is NOT measured, FACTS.md:148.)

---

### IDEA demand-priority and reader tuning are already shipped; lens ceiling is 15.3 tok/s
- lens / stance: L19 / contrarian (bound, not a proposal)
- mechanism: Demand expert reads already call `startScheduled(scheduledTasks(now, Priority::Demand), readTask, readers->readers())` (ExpertStore.cpp:2124-2125); read-ahead uses `Priority::Speculative` (ExpertStore.cpp:2990-2996). The scheduler orders demand → earliest deadline → FIFO (SsdReaders.hpp:214-215, 258-263; SsdReaders.cpp:600-603) and blocks speculative admission while demand is queued (SsdReaders.cpp:603). "Demand-priority reads" (spec/ideas-25tps/README.md:14, listed as "Live… needs model" at :39) is therefore already in the shipped binary at SPLASH_SSD_READERS=8 / SPLASH_AHEAD_READERS=6 (~/.kaplumba/bin/splash-chat:31). No new mechanism remains in this branch of the lens.
- exact because: ordering does not drop, duplicate or reorder bytes into the combine; the expert union is fixed per layer (FACTS.md:79). Bitwise identical trivially — but moot, since it is already the shipped behaviour.
- memory delta: 0 MB (config change only).
- gain arithmetic: DERIVED from FACTS.md:131-132,86,139 — ceiling R 6.69 vs effective 4.84 gives at most 15.3 tok/s (h=0), or 20.3 with h=1 (a different lens). Target 24.4 needs R 13.18 GB/s (DERIVED above), 1.97× the ceiling. Reader count specifically was measured live: 16+12 readers = 12.48 tok/s vs baseline 12.09/12.34/12.54/11.70 — noise (69 implementation_notes.md:336). Dead: spec/ideas-25tps/README.md:28, FACTS.md:116, 121.
- dead-list check: closest kills are "reader count" (README.md:28; 69 notes:336) and 72 D19 SSD ceiling (72 tasks.md:23-24). Changed condition since the kill: none. The 10.7 GB config made the arena smaller, not the SSD faster; the ceiling measurement was taken at this config.
- cheapest offline test: none needed for the bound — it is arithmetic on FACTS numbers (re-run: `python3` on B=971.3, f=0.301, G=32.73, ceiling=6.69). To close the one open data gap, have a future model-loading agent run with `SPLASH_EXPERT_SLOT_TRACE` (ExpertStore.cpp:1880-1884; FACTS.md:148-149) and compute SSD busy % from `read_start`/`read_finish`; a busy % already near 100% proves no ordering headroom.
- confidence: **high** — the R ceiling is a live measurement and the required-R arithmetic is 1.97× it.

### IDEA longest-first admission within a demand wave
- lens / stance: L19 / contrarian (last untried ordering mechanism, bounded below the gate)
- mechanism: sort `reads.pieces` by byte length descending before `makeSsdReadTasksFrom` (ExpertStore.cpp:1865-1869, called at 2125), so the largest extents (up to kLoadStepBytes = 4 MiB, WeightImages.hpp:19) are admitted first and the smallest land last. Exactness is unaffected. Likely inert: pieces are already capped at 4 MiB and ~8.4 reads/layer (DERIVED: 196.5 reads/token × 2.055 ÷ 48 layers from FACTS.md:14-15,65) against 8 demand readers (splash-chat:31) — essentially one wave per layer, so there is no queue to reorder. Read-ahead already splits into 1 MiB pieces (ExpertStore.cpp:293), so "split reads for parallelism" is also pre-existing.
- exact because: same set of extents, same staging spans, same fixed combine order; only admission sequence changes. No bytes, τ, or quantisation change.
- memory delta: 0 MB.
- gain arithmetic: absolute ceiling is the same 15.3 tok/s (DERIVED from FACTS.md:139); any realistic share is UNKNOWN/GUESS and small, because with ~8.4 pieces and 8 readers at most ~0.4 piece per layer queues. A worst-case tail saving of ~0.5 ms/layer (GUESS, using 0.46–4.0 MiB extent sizes from FACTS.md:69 and 69 notes:310) would be ≤24 ms/cycle → ~13.8 tok/s, still 10.6 short of 24.4.
- dead-list check: "demand-priority-reads" (README.md:14) is the nearest idea; changed condition = none, it is already shipped in the form that matters (ExpertStore.cpp:2124-2125). Longest-first itself is NOT FOUND in the dead list, but it inherits the reader-count/ceiling kills (README.md:28; 72 tasks.md:23-24).
- cheapest offline test: replay `routes.jsonl` (FACTS.md:101-103) mapping each routed expert to its projection byte size (FACTS.md:69), group into ≤4 MiB extents per layer, simulate 8 servers with service time bytes/6.69 GB/s, compare makespan under FIFO vs LPT. KILL if simulated cycle-time saving < 5 ms. Caveat: routes give experts, not the engine's actual coalesced extents, so this is a bound, not a proof.
- confidence: **low** — the mechanism is exact and untried, but the read-per-layer count (~8.4 vs 8 readers) predicts near-zero headroom, and the hard ceiling is 15.3 tok/s.

No third idea: every remaining branch of L19 (reader count, split reads, speculative cancellation, deadline tuning) is either already shipped at 10.7 GB or on the dead list, and all of them are capped by the same 6.69 GB/s ceiling.
