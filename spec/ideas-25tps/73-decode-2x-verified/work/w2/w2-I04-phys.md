verdict: KILL

killing fact (if KILL): The +14.8% transport claim rests on "on an M5 Pro, four threads read 460 KiB pieces at 8.1 GB/s ... and at 9.3 GB/s ... widened to whole pages" — `wt-59-t4i/runtime/model/ExpertStore.cpp:298-299` — a microbench on the WRONG chip (shipped box = M4 Pro/Apple9, FACTS.md:10). At the target config the physical SSD rate is MEASURED **4.25 GB/s while busy at concurrency 6.6 on a 91%-full disk** — `FACTS.md:160` — nowhere near 8.1/9.3, so the ratio cannot transfer. The idea's own source concedes the fitted R already absorbs it: "Realistically the 4.84 GB/s fitted R already absorbs this, so expect ≤1.4 ms/cycle (0.8%) → 12.3 tok/s" — `work/w1/w1-L31-phys.md:104`. Moreover the whole-page widening that enables 9.3 is already shipped (`ExpertStore.cpp:1761,1802`), so the only remaining delta is the fd, and that was MEASURED null (see notes). Nothing in I04 survives the physics.

recomputed gain (physics angle): DERIVED, steps shown (model FACTS.md:131-132; τ=2.055 tok/cyc ⇒ 2055 ms/cyc numerator, FACTS.md:15)
- wall_cycle = G + B(1−f)/R, G=32.73 ms, B=971 MB/cyc, R=4.84 GB/s, f=0.301.
- SSD term = 971×0.699/4.84 = 140.2 ms/cyc (= w1-L31-phys.md:12).
- Claimed UPPER BOUND: 8.1→9.3 GB/s = +14.8% ⇒ 140.2×0.148 = 20.7 ms/cyc ⇒ wall 168.2−20.7 = 147.5 ms/cyc ⇒ 2055/147.5 = **13.9 tok/s** — UNREACHED (assumes microbench transfers to M4 Pro @4.25 GB/s, ALL misses on fast path, and zero f loss).
- REALISTIC (source's own figure, w1-L31-phys.md:104): ≤1.4 ms/cyc ⇒ wall 168.2−1.4 = 166.8 ⇒ 2055/166.8 = **12.32 tok/s = +0.13** — inside the ±0.2–1.0 tok/s spread (FACTS.md:12). bytes/token UNCHANGED at 472.6 MB/tok (FACTS.md:14); this lever touches no bytes, only a claimed transport rate.
- Interaction cost (fades the gain): routing demand misses via F_NOCACHE means they never populate the page cache that serves f=0.268 (FACTS.md:159). A f drop 0.301→0.25 adds 971×0.051/4.84 = +10.2 ms/cyc ⇒ ≈−0.9 tok/s, net NEGATIVE. f is the single biggest lever (FACTS.md:146-147).
- Even the unearned 13.9 upper bound is 10.5 tok/s short of 24.4 (FACTS.md:32-34).

what would prove it offline (if SURVIVES/UNSURE): N/A (KILL).

notes:
1. No miss-identification mechanism exists: no `mincore` anywhere in the engine (grep of runtime/, 0 hits); saved routes don't record page-cache state (w1-L31-phys.md:112-114). "Confirmed demand misses" cannot be confirmed before issue.
2. Code routes ALL demand reads to cacheable fd already: `ExpertStore.cpp:1874` `cacheable = !speculative || expertReadsCacheable()`; the distinction is speculative-vs-demand, not hit-vs-miss. Adding a miss predicate is new machinery on the hot path (spec.md:34 "no hot-path overhead").
3. READ_CACHE deliberately warms cache on read-ahead so demand hits are memory copies (ExpertStore.cpp:386-391); F_NOCACHE-on-miss undercuts that by leaving those bytes permanently uncached for reuse.
4. History corroborates physics: D07 victim-cache "7.25% hits, 7–7.5% slower than F_NOCACHE" (w0-F8d-a.md:11); page-cache double-copy kill (README.md:30); fd/QoS/alignment all measured null (work/w0/w0-F8e-a.md:46, w0-F8e-c.md:105).
5. Exact killer returned SURVIVES (no exactness harm) — this KILL is purely physics/prerequisite, so the kill stands on numbers, not correctness.
6. Change that would revive it: a measured (not microbench) F_NOCACHE-vs-F_RDAHEAD rate delta on THIS M4 Pro at 91% full, ≥5% of wall, plus a on-disk residency signal — none on disk (NOT FOUND).
