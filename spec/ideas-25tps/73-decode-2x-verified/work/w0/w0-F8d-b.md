# F8d — Dead list: spec 70 SIXTY_LOG/SIXTY_SHORTLIST + spec 71 tasks/notes + spec 72 tasks/notes

Scope: DECODE-speed ideas only (D01–D30). All P## (prefill/TTFT-only) ideas skipped. Source prefixes: `70/` = `spec/ideas-25tps/70-sixteen-at-10gb/ideas/`, `72/` = `spec/ideas-25tps/72-sixteen-live-tests/`, `71/` = `spec/ideas-25tps/71-sixty-killtests/`.

| idea (short) | verdict KILL/DONE/PARTIAL | the number that killed it | source path:line |
|---|---|---|---|
| D01 Lossless BF16 exponent coding | KILL | 1.26 of 1.45 GB target already requantised Q8_0 (1.06 B/val) vs lossless ~1.34 B/val; saving ≤~0.06 GB ≪ 0.45 GB gate (DERIVED), dup spec-61 #5 | 70/SIXTY_LOG.md:14-22 |
| D02 Drafter shares target head | KILL | Draft manifest has NO embedding/LM-head tensor → 0 bytes reclaimable (DERIVED, false premise) | 70/SIXTY_LOG.md:24-30 |
| D03 Lower-bit drafter | KILL | Already AF4G64 4-bit; 8-bit A/B τ 2.276→2.349 flat, tg/s +2% (<gate), footprint +0.17 GB (MEASURED spec-43) | 70/SIXTY_LOG.md:32-39 |
| D04 Shrink reserve+lane state | PARTIAL (survives-needs-live, open) | Ceiling ~1.8% at 150 MB; kill if slack<150 MB — T13 never run, not killed (GUESS) | 70/SIXTY_LOG.md:41-49; 72/tasks.md:53 |
| D05 Use only lanes used | KILL | 1 decode lane already default; arena FIXED 4950M/2362 slots for 1/2/4 lanes → 0 bytes; 2 lanes 8.84 vs 9.045 tok/s (−0.205, inside spread) (MEASURED) | 72/impl_notes.md:114-120; 72/tasks.md:26-29 |
| D06 Right-size scratch + lend | KILL | −449 MiB reserved but resting 10.69→10.65 GB (noise); lend INERT (Runtime.cpp:4011-4013); tok/s +0.05 inside spread (MEASURED) | 72/impl_notes.md:129-135; 72/tasks.md:34-37 |
| D07 Arena/page-cache victim cache | PARTIAL (survives-needs-live, open) | Page cache 7.25% hits, 7–7.5% SLOWER than F_NOCACHE; kill if overlap<300 MB — T10 census never run (MEASURED/GUESS) | 70/SIXTY_LOG.md:70-77; 72/tasks.md:41 |
| D08 Only experts in page cache | KILL | Engine-admitted page-cache bytes ~100% experts; already status quo, payoff ~0 (DERIVED) | 70/SIXTY_LOG.md:79-85 |
| D09 Byte-weighted eviction | KILL | Prior replays ≤+1.07 hit-pt / +1.6% tg/s ≪ +3% bar; real sizes 1.51–2.66 MB (MEASURED) | 70/SIXTY_LOG.md:87-93 |
| D10 Cache per projection (down) | KILL | Down-only reads ≥57% of bytes vs 25% LRU/12% Belady → 2.3–4.6× MORE reads (DERIVED) | 70/SIXTY_LOG.md:95-101 |
| D11 Resident one-pass proofreader | PARTIAL (survives-needs-live, open) | τ 2.84→5.53 (1.94× passes, q_res modelled, sabotage 1.31×); kill if 8-row fwd >25 ms — T11 never run (GUESS step-time) | 70/SIXTY_LOG.md:103-110; 72/tasks.md:51 |
| D12 Layer-skip self-draft idle | PARTIAL (survives-needs-live, open) | Spare headroom only ~3–6 ms/cycle; kill if gain<1.3×; prior self-draft phase-2 KILLED — T15 never run (GUESS) | 70/SIXTY_LOG.md:112-119; 72/tasks.md:55 |
| D13 Abort rows mid-forward | KILL | cost-min-W 1.55% ms/token < 3% bar; ceiling −1.5 to −2.8% (DERIVED) | 70/SIXTY_LOG.md:121-126 |
| D14 Overlap-biased proposal q̃ | KILL | ≤8.8% draft misses / ≤6.5% bytes, realistically ~2% < +3% bar; dup spec-44 (DERIVED) | 70/SIXTY_LOG.md:128-133 |
| D15 Sibling branches byte budget | KILL | Union 21.8→45.5 experts (2.09×) for 2→8 rows; τ saturated ~1.10×; +0.5–0.6 GB/cycle at W=8 (MEASURED) | 70/SIXTY_LOG.md:135-141 |
| D16 N-gram rows where DFlash agrees | KILL | +0.03% to −6% τ; gate gives zero new acceptance; DFlash top-2 covers 72–82% (MEASURED) | 70/SIXTY_LOG.md:143-148 |
| D17 Draft during last-layer disk waits | KILL | P(all accepted) 3.52% (k8 7.17%), all < 25% threshold; block discarded 93–96% cycles (MEASURED/DERIVED) | 70/SIXTY_LOG.md:150-155 |
| D18 Check reader-thread cores | KILL | Readers self-assign P-core QoS (SsdReaders.cpp:233-235); payoff ~0 (DERIVED) | 70/SIXTY_LOG.md:157-162 |
| D19 Re-measure SSD ceiling | KILL | rand2m 6.47/6.70/6.69 → ~6.69 GB/s < 6.875 gate (~3%); even 6.94 → ~15.3 tok/s (MEASURED) | 72/impl_notes.md:109-113; 72/tasks.md:23-25 |
| D20 Bundle VERIFIED small items | KILL | tok/s median −0.02 (inside spread, 2/3 negative); ~1% not 2–5%; GDN phase-B dropped as GUESS (MEASURED) | 72/tasks.md:38-40; 70/SIXTY_LOG.md:171-176 |
| D21 Expert L2 in page cache | DONE (shipped/banked) | +1.72 tok/s MEASURED, identical footprint, ALREADY WIRED into splash-chat → marginal payoff 0 (MEASURED) | 70/SIXTY_LOG.md:178-184; 72/impl_notes.md:8-11 |
| D22 Memory-pressure-elastic arena | KILL (waiver-blocked) | +~2.3 tok/s only at +~4 GB (forbidden 15 GB), swap +86–134 MB; mechanism already exists (DERIVED) | 70/SIXTY_LOG.md:186-191; 70/SIXTY_SHORTLIST.md:106-110 |
| D23 I1 lend +0.8 GB scratch | KILL | +0.39 tok/s (+3.5%) INSIDE spread 0.44/0.89 with negative pair; grow→shrink each turn; peak +1.8 GB beyond waiver (MEASURED) | 70/SIXTY_LOG.md:201-223; 72/impl_notes.md:93-99; 72/tasks.md:17-19 |
| D24 Bytes-aware drafter fine-tune | KILL | τ −0.26% NO-GO; retrain forbidden; dead×4 (MEASURED) | 70/SIXTY_LOG.md:225-230 |
| D25 Drafter routing head | KILL | Perfect-predictor ceiling ≤6.5% bytes (~2%) < +3% bar; retrain forbidden; adds resident weights (DERIVED) | 70/SIXTY_LOG.md:232-238 |
| D26 Reach 4,464 slots by any mix | KILL | 4,464 slots = rejected ~15 GB (8940 MiB → 15.3/15.6 tok/s at 15.57 GB peak), user-reverted; at 10.7 GB need free ~4.1 GB vs ≤1.9 GB reclaimable (DERIVED) | 70/SIXTY_LOG.md:240-247 |
| D27 Persist hot set across restarts | KILL | No LRFU (only Arc/Lru); warmed-at-demand delta=0; all reads F_NOCACHE (DERIVED) | 70/SIXTY_LOG.md:249-255 |
| D28 Cost model to rank A vs B | KILL | T(W)=62.35+21.95·W ms already the GO gate; only ranking app 1.55% < 3%; unidentifiable (DERIVED) | 70/SIXTY_LOG.md:257-263 |
| D29 Spend bytes on miss-heavy layers | KILL | sim per-block 48.2% < shared 53.0% at 2362 slots; hard caps lose 4.8pp; already non-uniform slot table (DERIVED) | 70/SIXTY_LOG.md:265-270 |
| D30 PLE gather off critical path | KILL | hit +5pp / reads −10% but tok/s A 9.095 vs B 9.055, paired −0.11 (spread 0.80, one negative pair), stage p50 unchanged (MEASURED) | 72/impl_notes.md:121-128; 72/tasks.md:30-33 |

Notes:
1. 71 verdict split = 43 KILL / 16 SURVIVES-NEEDS-LIVE / 1 WAIVER-REQUIRED (70/SIXTY_SHORTLIST.md:4; 71/impl_notes.md:18); helper reports are non-sabotage-backverified agent findings (SIXTY_SHORTLIST.md:140-144).
2. 72 live decode kills SUPERSEDE 71 "survives": D23→KILL (T04), D19→KILL (T05), D05→KILL (T06), D30→KILL (T07), D06→KILL (T08), D20→KILL (T09) — all "final, not promising."
3. Four decode survivors remain OPEN (not killed): D04, D07, D11, D12 — their 72 tests (T13/T10/T11/T15) were queued but never run; the 72 queue completed only T01–T09 (72/tasks.md:41-56). Do not treat OPEN as alive proof.
4. D21 is DONE, not a live idea: +1.7 tok/s already banked in splash-chat (72/impl_notes.md:8-11); re-proposing it is a duplicate with zero marginal gain.
5. Duplicates merged in source: D01=P18 (HC requantised Q8_0), D08=D21 (page cache), D14=spec-44, D16=spec-02/23, D24/D25=drafter-retrain family, D26=reverted 15 GB config, D09=LOG.md:132-135, D13=cost-min-W (70/SIXTY_LOG.md:20,184,131,227,235,243,92,126).
6. File-cache expansion (D21/D27/P25/P26) was explicitly DECLINED by user — 7.25% hits, 7–7.5% slower than F_NOCACHE, prior 5.5 GB swap collapse (72/impl_notes.md:8-11).
7. HF MoE-streaming blog research was NEUTRAL — its slot-pool/LRU/next-layer-prefetch/3-bit/early-commit ideas are all already ours or tested (72/impl_notes.md:80-84).
8. Skipped as out of scope (prefill/TTFT-only): P01–P30 in SIXTY_LOG, incl. P10/P12/P29 live tests (72/tasks.md:5-22) and P23 protect-decode (measured dead at R0, tg/s −0.15 inside spread, 70/SIXTY_LOG.md:455-460).
9. NOT FOUND: no live result on disk for D04/D07/D11/D12; their "kill numbers" above are pre-set thresholds/gates, not measured outcomes.
