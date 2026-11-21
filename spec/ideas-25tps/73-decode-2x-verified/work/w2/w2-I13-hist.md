verdict: SURVIVES

killing fact (if KILL): n/a — no history kill holds (see notes)

recomputed gain (physics angle): n/a (history angle)

what would prove it offline (if SURVIVES/UNSURE):
- Use saved `69…/t3/oracle/routes.jsonl` + the read stream; simulate an OS page cache capped at today's 3.7–3.9 GB Cached Files (LRU by file block) to get a per-read residency mask (this is GF2-14's residency signal, `work/w1b/w1b-GF2.md:20`).
- For each arena eviction, count evicted-expert bytes whose pages are still resident at the next demand: that is the arena↔page-cache overlap. Report MB; if <300 MB, kill (D07 gate, `spec/ideas-25tps/70-sixteen-at-10gb/ideas/SIXTY_LOG.md:70-77`).
- Feed the resulting f into `model/speed_model.py` (`wall_cycle = G + B(1−f)/R`) and check the f-rise is not cancelled by extra arena misses (GA1-02's own caveat, `work/w1b/w1b-GA1.md:12`).
- Sabotage: force residency mask to all-zero → f stays 0.301 → script must output 0 overlap / 0 gain.

notes:
1. Core lever (mincore residency-biased victim selection) = D07. NOT implemented: `grep -rn mincore wt-59-t4i/runtime` → 0 hits (command output); status PARTIAL/"could flip", kill gate KILL if mincore overlap <300 MB, T10 census queued but never run (`work/w0/w0-F8d-c.md:17`, `72-sixteen-live-tests/tasks.md:41`, `70-sixteen-at-10gb/ideas/SIXTY_SHORTLIST.md:83-85`). No history kill holds.
2. "priority-aware cacheable budget"/SELECTIVE_CACHE already ships: `WeightSource.cpp:102-124` (`SPLASH_WEIGHT_SELECTIVE_CACHE_BYTES=unbounded`), `ExpertStore.cpp:1874` (`cacheable = !speculative || expertReadsCacheable()`); D08/D21 listed as already implemented (`SIXTY_SHORTLIST.md:116`). No new gain in that sub-lever.
3. Other I13 sub-mechanisms are history-compromised: "compressed-blob feedback" (GA1-03, `work/w1b/w1b-GA1.md:13`) rides on I16's compression-format change barred by `spec.md:16` (waiver) and its Δf is an unmeasured GUESS; "co-location" (GE-02, `work/w1b/w1b-GE.md:9`) needs offline proof per `spec.md:21` and its f shift is GUESS.
4. FACTS §Dead relevant: page-cache double-copy (`README.md:30`), file-backed arena/mlock, LRFU/hot-pin replacement killed. Prior OS page cache measured 7.25% hits, 7–7.5% SLOWER than F_NOCACHE (`w0-F8d-a.md:11`) — but shipped READ_CACHE +1.72 tok/s (`FACTS.md:88`) supersedes that older config; not a clean kill.
5. Claimed f 0.301→0.45 → +2.48 tok/s is GUESS; P0 MEASURED f=0.268 (`FACTS.md:159`). Whole claim rests on the unrun T10 census / offline residency sim, so gain is unverified even though the idea is not killed.
6. No compute invariant blocks eviction order (8-row tile, staging lanes, ~2064-pair cliff apply to verify/replace, not mincore victim choice); memory gates (Cached Files flat, no mlock) constrain implementation, not existence. History alone cannot kill I13.
