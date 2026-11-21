verdict: KILL

killing fact (if KILL): I03 is a verbatim re-proposal of D19, already executed as spec 72 T05 and closed "final KILL, no retry": rand2m F_NOCACHE on the CURRENT experts.bin @39 GiB free = 6.47 (8thr) / 6.70 (16thr) / 6.69 (2.2 MB QD4) GB/s — i.e. the exact re-measurement I03 asks for already returned 6.69, NOT 4.2–4.8, so its conditional "rewrite contiguously" branch is void. — `spec/ideas-25tps/72-sixteen-live-tests/tasks.md:23-25`, `.../implementation_notes.md:109-113`, `work/w0/w0-F8d-a.md:23` (D19 KILL), `work/w0/w0-F7-b.md:30` ("Old 4.8 line not reproduced; resolves conflict to ~6.7 today")

recomputed gain (physics angle): not my angle, but the idea's own arithmetic is already banked and still short: B_phys = 472.6 MB/tok × τ 2.055 × (1−f 0.301) = 678.9 MB/cycle; G=32.73 ms (FACTS.md:131-133). R=4.84 → 32.73+140.3 = 173.0 ms/cycle → 11.88 tok/s; R=6.69 → 32.73+101.5 = 134.2 ms/cycle → 15.31 tok/s (+3.43 DERIVED, FACTS.md:140). Hard cap 15.3, 9.1 short of 24.4; since 6.69 is already the MEASURED state, this +3.43 is not new headroom.

what would prove it offline (if SURVIVES/UNSURE): n/a — the requested measurement exists on disk; no new offline test can revive the idea.

notes:
- ALREADY IMPLEMENTED: defrag / fresh contiguous copy shipped at +22.8% (8.78→10.78 tok/s, byte-identical); fragmented original deleted, default model dir uses the fresh copy — `spec/splash-ssd-read-ceiling/implementation_notes.md:43,48,52`; `work/w0/w0-F8e-a.md:43` and note 7:63.
- The "changed condition with numbers" I03 cites (6.69 @39 GiB free vs 4.26–4.8 @~95% full) is not new: 72 T05 measured at 39 GiB free and got 6.69, and its own source GE-05 already states this (work/w1b/w1b-GE.md:12). WORKER-RULES §7 re-proposal bar not met.
- Free space itself does not buy contiguity on this APFS volume: a 2nd dd copy with 88.9 GiB free was WORSE (extents 12,250→13,925, avg 4.27→3.75 MiB) — `spec/splash-ssd-read-ceiling/implementation_notes.md:49`.
- P0 (MEASURED 2026-11-21) reinforces the kill: even on the current disk the decode-time physical rate while busy is 4.25 GB/s at conc 6.6, not the rand2m 6.69 ceiling (FACTS.md:160,168) — a synthetic re-measure would not move effective R.
- Also blocked by standing constraints: 67-decode-2x/spec.md:9 bans "read-size/layout tricks that assume more SSD throughput"; SIXTY_SHORTLIST.md:71-73 had already flagged D19's "even a yes gives ~15.3 tok/s ceiling < 16 target".
- Exactness helper found no exactness kill (w2-I03-exac.md:1); this is purely a history kill — the action is done, measured, and cannot reach 2x.
