# L07 — cross-turn, stance = integrator

## What today's shipped stack does that blocks this lens (read from source)

- The expert arena is explicitly *given back while idle*: "The arena and the staging are memory the
  engine gives back while idle (model::WeightMemory): released, every slot is free; a restore reads the
  experts of the sizes of one block again" — `wt-59-t4i/runtime/model/ExpertStore.hpp:50-53`. A between-turn
  idle gap can therefore wipe exactly the resident set this lens wants to carry over. `Runtime::reclaimIdleState`
  (`wt-59-t4i/runtime/model/Runtime.cpp:4255-4261`) reclaims idle state/caches one unit at a time. **Open
  question:** whether a kept lane (`SPLASH_KEEP_LANE=1`, `splash-chat:46`) prevents that release during a
  turn gap — NOT FOUND in source; FACTS §Memory ledger lists the 4.969 GB arena inside idle footprint
  (`FACTS.md:50-53`), so in the chat server it may already stay resident. This decides idea 1.
- Cross-turn reuse that *does* survive is largely captured by the OS page cache: `SPLASH_EXPERT_READ_CACHE=1`
  + `SPLASH_WEIGHT_SELECTIVE_CACHE_BYTES=unbounded` (`splash-chat:41-42`) routes expert reads through a
  cacheable fd, giving f≈0.30 and +1.72 tok/s at unchanged footprint (`FACTS.md:10,87-88`). Growing
  Cached Files is forbidden, so L07 cannot "add a cross-turn cache" — it can only change what is already
  cached. This is the frame-level blocker.
- Dead list already kills the naive forms: 14 idle-turn-prefetch (hot pins lose 7.5 pt, `README.md:18`,
  `w0/w0-F8a-a.md:20`), 05/09/11/36/38/39/46/72 D30 prediction/prefetch (`FACTS.md:114`), and
  26-h3 cross-turn exact prefix restore is TTFT-only, tg/s gain 0 by construction (`w0/w0-F8a-a.md:82`).
  Any L07 idea must avoid predicted pins and must move *expert-arena* bytes, not KV prefix.

Offline fact I derived (MEASURED, streaming script over `69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl`,
`type=routes` records; turn boundaries = the 5 timestamp gaps >2 s, after records 47/95/7295/14783/20927):
the arena at the end of a turn holds 349–467 resident experts, and 68–91% of the *next* turn's first-cycle
demand (454–500 experts) was already resident at the previous turn's end. (Overlap is a routing property of
the 4 prompts; absolute hit rates in this oracle file are 0.25–0.42, from a 2 GiB arena cap in its `begin`
line, so treat the overlap as headroom, not as a shipped-config hit rate.) GUESS: the shipped engine may
forfeit this headroom at a turn boundary; per-cycle hit around turn starts in the trace is noisy and does
not prove a cold-start penalty. A controlled sim (reset arena at turn boundaries vs keep it) is needed.

---

### IDEA 1 — Keep-lane carry-over × L01 replacement (preserve the real hot set, not a predicted one)
- lens / stance: L07 cross-turn × L02/L01 replacement — integrator combination.
- mechanism: In `ExpertStore`/`WeightMemory` (`ExpertStore.hpp:192-303`), do not release the expert arena and
  its LRFU scores across a short between-turn idle gap while a kept lane is alive; only release on true
  process idle. On the next turn's first cycle the arena starts from the previous turn's actual resident
  set. Pair with L01: a better replacement policy at 2362 slots is then applied to a warm arena from cycle 0
  instead of re-converging, and the carried set is more valuable the better it is ranked — the two multiply.
  No speculative pins, no new slots, no prefetch bytes.
- exact because: only the *timing* of a cache release/restore changes; the same experts are read through the
  same kernels, so greedy tokens and the sampled distribution are bit-identical.
- memory delta: 0 MB steady (arena already counted at 4.969 GB in `FACTS.md:53`); risk is a transient peak if
  restore overlaps the new turn's prefill scratch — gate on peak ≤11.61 GB (`FACTS.md:17`).
- gain arithmetic: per FACTS frame `wall_cycle = 32.73 + B(1−f)/4.84`, B≈971 MB/cycle at BASE
  (`FACTS.md:131-134`). The offline overlap says up to ~0.7–0.9× of a turn's ~480-expert first-cycle demand
  could avoid a miss; if 400 experts × 2.405 MB (`FACTS.md:70`) ≈ 962 MB is saved in one cycle out of a
  ~150-cycle turn (`FACTS.md:13`: 670 cycles / 4 turns), that is 962/(150×971) ≈ **0.7% of turn bytes**
  → well under +1% tok/s (DERIVED). If the warm state persists several cycles the effect scales, but the
  ceiling is still a small stackable lever, **not a path to 24.4**. Value is the multiplication with L01.
- dead-list check: closest dead = 14 idle-turn-prefetch (`README.md:18`, hot pins −7.5 pt) and 26-h3
  cross-turn prefix restore (`w0-F8a-a.md:82`, TTFT-only). Changed conditions: (a) we pin nothing predicted
  and read no extra bytes, we merely defer releasing the *actual* LRFU resident set; (b) target is expert
  arena decode bytes, not KV prefix/TTFT.
- cheapest offline test: extend the route-trace replay to reset the 2362-slot arena at the 5 detected turn
  gaps vs keep it; report miss bytes/cycle for cycles 0–10 of each turn and total turn bytes. No model load.
  Sabotage: force the reset and confirm the script's "carry-over saved" counter goes to 0.
- confidence: med that the headroom exists (trace overlap), low that it is currently lost or worth >1%.

### IDEA 2 — Cut the 12.4% unused prefetch × cross-turn page-cache share f (same bytes, better reuse)
- lens / stance: L07 cross-turn × wasted-bytes (C/E) and frame lever f — integrator combination.
- mechanism: BASE issues 383.50 GB of prefetch reads of which 80.78 GB (12.4% of all reads) is never used
  (`FACTS.md:13`). Those bytes go through the same cacheable fd as demand reads (`FACTS.md:87-88`), so they
  occupy the page cache that *is* the cross-turn L2. Stop issuing the reads that the demand stream or the
  1-layer lookahead will not consume (tighten `SPLASH_EXPERT_PREFETCH_LIMIT`/lookahead admission,
  `splash-chat:38-39,48-49`) so the existing page-cache budget retains the previous turn's actually-reused
  experts instead. The pairing multiplies: fewer useless bytes cuts wall time directly AND raises f for
  cross-turn reuse without growing Cached Files.
- exact because: removing a *prefetch* never changes which experts a step routes or how outputs are combined;
  demand reads are unchanged, so tokens and sampling distribution are identical.
- memory delta: ≤0 MB — fewer cached pages, so Cached Files (3.7–3.9 GB, `FACTS.md:17`) cannot rise.
- gain arithmetic: cutting all 12.4% of bytes is the frame's "−12.4% bytes: 13.2 tok/s" alone, and
  "h=1 + R 6.69 − 12.4%: 23.1 tok/s" (`FACTS.md:141-142`) — DERIVED. The L07-specific increment is the
  f term: even +0.05 in f removes 0.05×B/(4.84) ≈ 10 ms/cycle at B=971 MB (`FACTS.md:131`) ≈ **+1.3 tok/s**
  (DERIVED); whether unused prefetch actually depresses f is a GUESS pending the occupancy sim.
- dead-list check: closest dead = 09 margin-aware-overprefetch and 11 token-table-prefetch / 72 D30
  (`README.md:13,15`; `FACTS.md:114`, D30 hit +5 pt but tok/s flat because bytes did not fall). Changed
  condition: this *removes* 80.78 GB of measured dead bytes (`FACTS.md:13`) rather than adding prediction;
  unlike D30, bytes genuinely fall (12.4%), which the calibrated model says moves tok/s.
- cheapest offline test: replay routes.jsonl with a timestamped LRU page cache of ~3.8 GB; tag read types
  using the oracle `inverse`/`verify_rows` (a prefetch is a read of an expert not routed by any active row
  within the next lookahead window). Report f and unique cached pages with and without the unused-prefetch
  reads. Sabotage: mark all prefetch as used and confirm f stops moving.
- confidence: med on the wasted-bytes gain (measured 12.4%), low on the f-synergy magnitude.
