Sources read in full: `spec/ideas-25tps/{41,43,44,45,46,47,48,55,56,57,60,61,63,66-exact-800,66-idea-sweep}` (spec/plan/tasks/implementation_notes + key evidence), `README.md`, `NEXT-QUEUE.md`, `SESSION-2026-11-15-insights.md`, cross-checks in `70-…/ideas/SIXTY_LOG.md` and `wt-70-t14/out/R0-verdict.md`. No FACTS.md on disk yet.

| idea (short) | verdict | the number that killed it (label) | source path:line |
|---|---|---|---|
| 41 h1 rescue never-started late spec reads | KILL | ceiling 2.0 ms/cycle = +1.8% < +3% keep bar (DERIVED) | 41-lost-and-duplicate-reads/implementation_notes.md:14,16 |
| 41 h2 duplicate expert reads | KILL | 0 MB/token; (spec+demand)/full size median 1.00, p99 1.16 — piece splits, not re-reads (MEASURED) | 41-lost-and-duplicate-reads/implementation_notes.md:9-10 |
| 41 h3 "50–120 MB/token unattributed" | KILL | explained: 36.1 MB/token is prefill/gap, decode demand 84.9 MB/token of which 99% needed (MEASURED) | 41-lost-and-duplicate-reads/implementation_notes.md:5-8 |
| 43 all-8-bit DFlash drafter, multi-turn | KILL | 15.39→15.70 tok/s (+2.0% < +3% gate), τ 2.276→2.349, footprint UP 14.355→14.521 GB; one pair only @15GB (MEASURED) | 43-dflash-8bit-multiturn/evidence-mt.log:5,10; kill recorded 70-sixteen-at-10gb/ideas/SIXTY_LOG.md:32-39 |
| 44 residency-biased drafter / token-table q̃ (dup SIXTY D14) | KILL | ≤8.8% of draft-row misses (≤6.5% bytes), realistic ~2% < +3% bar (DERIVED) | 44-residency-biased-drafter/implementation_notes.md:7-13; tasks.md:8 |
| 45/70 R10a prefill-protect-decode (N=16) | KILL | 8.65 vs 8.80 tok/s (−1.7%, inside spread), first-64 hit Δ≤2 pt, median cold gap −6.9 pt @10.7 GB (MEASURED) | wt-70-t14/out/R0-verdict.md:14,55-58,109-112,148; 70-sixteen-at-10gb/ideas/SIXTY_LOG.md:455-460 |
| 45 variant (b) idle restore / I3 refill | PARTIAL | no verdict on disk: 45 R0 hit a process collision + bootstrap failure; T20 still unchecked (NOT FOUND) | 45-multiturn-cache-carryover/evidence/r0.log:1-2; evidence/r0/base_1/server.log:15; 70-sixteen-at-10gb/tasks.md:36 |
| 46 T1a "spec reads starved by demand priority" | KILL | 99.4% of late spec pieces had already started; lateness = in-flight, not queue order (MEASURED) | 46-ready-95-stack/implementation_notes.md:8-12 |
| 46 block-0 unscored-slot fallback fix | KILL | 4.656 GB = 7.7 MB/cycle; 1.8 ms/cycle, ≤1.4% of 125 ms cycle, expected <+2% (DERIVED) | 46-ready-95-stack/implementation_notes.md:13 |
| 46 depth-2 lookahead via resident-only MoE | KILL | 12.25 vs 13.37 tok/s (−8%), +11 MB/token @15GB (MEASURED, quoted) | 46-ready-95-stack/implementation_notes.md:14 |
| 46 global cross-layer LRFU pool / ready-95 stack | KILL | +0.17/+0.04 pt kept-hit vs deployed table, ≤+0.5% tg/s, large refactor (MEASURED sim) | 46-ready-95-stack/implementation_notes.md:17-25; tasks.md:4-5 |
| 47 99% kept-hit at current memory | KILL | Belady 87.5% at ~93 slots/layer; 99% needs ~3–4× memory (MEASURED sim) | 47-cache-99-bound/spec.md:4,8-16 |
| 47 stream padding / fewer verify rows to raise hit | KILL | Belady 87.3–88.3% (87–93 slots); 87.7/87.3/87.2% at 1/2/3 rows (MEASURED sim) | 47-cache-99-bound/spec.md:18-21 |
| 47 byte dedup / lossless compression of experts | KILL | 0.0000% non-zero dups; zstd 3.9%, xz 3.5% on 256 MB (MEASURED) | 47-cache-99-bound/spec.md:22-23 |
| 47 draft-row down-weighting in LRFU | KILL | LRFU best 82.3% vs Belady 90.2%; W=0 down-weight 79.2–81.6% (MEASURED sim) | 47-cache-99-bound/spec.md:34-36 |
| 47 horizon-limited eviction predictor | KILL | H=1 80.9, H=8 84.2, H=∞ 87.0; real 1-cycle 80.5 (MEASURED) | 47-cache-99-bound/spec.md:37 |
| 47 staged/anchor-only verify (side lead) | PARTIAL | no verdict: "needs re-check before any spec" (NOT FOUND) | 47-cache-99-bound/spec.md:30-32 |
| 48 T0 harvest idle buffers into slots | KILL | no idle buffer: arena 8359 MiB, staging 210 MB needed; only 113.2 MB state-staging removable (MEASURED) | 48-harvest-buffers-into-slots/implementation_notes.md:6-14 |
| 48 byte-aware slot table (arm B, floor58) | KILL | 15.50 vs 15.25 tok/s (+1.6%, inside spread), +0.1 pt hit; spec-48 +1 pt gate unmet @15GB (MEASURED) | 48-harvest-buffers-into-slots/implementation_notes.md:50,53,56 |
| 48 arm C = 60 Idea 1: state cache off + 58 slots | KILL | spec48 +5.0% (16.02 vs 15.25) did NOT reproduce: ABAB×5 C/A server 0.986, client 0.977, ranges overlap; cost +11% cross-chat TTFT @15GB (MEASURED) | 60-decode-speed-freebuff/ideas.md:264-279; 48-harvest-buffers-into-slots/implementation_notes.md:51-53,58 |
| 48 arm D fixed2 verify rows | KILL | 14.22 vs 15.25 tok/s (−6.8%), τ 1.80 vs 2.35 @15GB (MEASURED) | 48-harvest-buffers-into-slots/implementation_notes.md:52-53 |
| More verify rows fixed3 / `all` (30/32/48) | KILL | fixed3 −6.3% (13.37 vs 14.26), cycle +19%, +50 MB/cycle; `all` 237 vs 112 ms cycle, 9.02 vs 14.63 tok/s (MEASURED @15GB) | 60-decode-speed-freebuff/ideas.md:145; SESSION-2026-11-15-insights.md:45 |
| Cap routed experts k=4 / rank tail | KILL | skips experts → not exact (RULE) | 60-decode-speed-freebuff/ideas.md:146 |
| Merge expert's 3 pieces into 1 read | KILL | −27% tg/s (10.63 vs 14.57), +7% MB/token (MEASURED) | 60-decode-speed-freebuff/ideas.md:147 |
| Raise SSD concurrency / prefetch limit | KILL | AHEAD_READERS=8 −4.6%, PREFETCH_LIMIT=14 +2.0%, spec depth +0.3–0.5% — all noise (MEASURED @15GB) | 60-decode-speed-freebuff/ideas.md:148; SESSION-2026-11-15-insights.md:26-27 |
| Logistic / confidence-ordered prefetch (38) | KILL | precision .63→.73, tg/s flat −3…+1% (MEASURED @15GB) | 60-decode-speed-freebuff/ideas.md:149; SESSION-2026-11-15-insights.md:73 |
| Smarter eviction EWMA/TinyLFU/co-activation/hazard (37) | KILL | sim +0.4–0.5 pt at best; sim→live transfer failed once (MEASURED sim) | 60-decode-speed-freebuff/ideas.md:150; SESSION-2026-11-15-insights.md:77-93 |
| ANE drafter split (18) | KILL | drafter 5.5–7.0 ms → ≥9.0 ms with two device syncs @15GB (MEASURED) | 60-decode-speed-freebuff/ideas.md:151 |
| Direct arena reads, skip GPU repack (31) | KILL | IQ3_S bytes are bit-transformed/tile-ordered by repack (2.6 ms), raw read is wrong (MEASURED/code) | 60-decode-speed-freebuff/ideas.md:152 |
| More slots from prefill scratch / idle buffers | KILL | peak-only or already needed (MEASURED) | 60-decode-speed-freebuff/ideas.md:155; 48-harvest-buffers-into-slots/implementation_notes.md:11-13 |
| 2-layer-ahead expert prefetch (57 T4) | KILL | prefill path only; 13.85 s (346 tok/s) vs 12.55 s baseline ≈10% slower (MEASURED) | 57-moe-kloop-nobarrier-and-2layer-ahead/tasks.md:6; implementation_notes.md:21 |
| 60 Idea 2: retire per-block demand-read barrier | KILL | T2 trace: disk busy 92% of 80.5 ms window → only 5.5 ms idle/cycle, not 26.4 ms; T3 AHEAD_READERS=2: rate 2.96→3.30 GB/s (+11%) but bytes 239→286.9 MB (+20%), 14.90→14.30 tok/s @15GB (MEASURED) | 60-decode-speed-freebuff/ideas.md:80,87-90,196-202,229-245 |
| 60 Idea 3: overlap host read-plan build with SSD | PARTIAL | never tested; 10.78 ms/cycle host work ceiling, 3–5 ms/cycle GUESS (GUESS) | 60-decode-speed-freebuff/ideas.md:98-112 |
| 60 Idea 4: move finalize→submit gap off path | PARTIAL | 2.28 ms/cycle measured (1.85%); monolithic-graph test showed no clear timing gain (MEASURED + withdrawn estimate) | 60-decode-speed-freebuff/ideas.md:114-123; 61-decode-one-command-buffer/tasks.md:14-16 |
| 60 Idea 5 → 61 monolithic decode graph / one command buffer | PARTIAL | T1b correctness GO (0 stale reads/100,032 boundaries), but A ≈1.5 ms/cycle (~1%), B no gain; 5.73 ms estimate WITHDRAWN; reopen only ≥4 ms/cycle (MEASURED/DERIVED) | 61-decode-one-command-buffer/tasks.md:9-16; feasibility.md:90-96 |
| 61 agy #3 lock-free NVMe ring pinned QD8 | KILL | premise refuted: drive already 4.49–4.73 GB/s ceiling; 2.96 GB/s is a share with read-ahead; AHEAD_READERS=2 net negative @15GB (MEASURED) | 60-decode-speed-freebuff/ideas.md:243-254; 61-decode-one-command-buffer/agy-crazy.md:17-21 |
| 61 agy #5 lossless BF16 exponent packing → +190 slots | KILL | duplicate of old offline kill: 380 MB → ~2.5 ms/cycle; source `tried-ledger.md:90` NOT FOUND (scratch cleared); SESSION says ~400–520 MB → ~100 MB, `ledger:115` also NOT FOUND (GUESS/secondhand) | 61-decode-one-command-buffer/agy-crazy.md:29-33; SESSION-2026-11-15-insights.md:56 |
| 61 agy #7 zero-copy page-aligned DMA into Metal staging | PARTIAL | survived idea sweep only; F_NOCACHE already on (MEASURED code), no measurement (NOT FOUND) | 61-decode-one-command-buffer/agy-crazy.md:41-45; 60-decode-speed-freebuff/ideas.md:217 |
| 61 agy #8 prune rejected verify rows mid-forward | KILL | fails exactness: target logits exist only after layer 47 final norm (RULE) | 61-decode-one-command-buffer/agy-crazy.md:47-50 |

Notes / conflicts (≤10 lines):
1. Config: 41/43/44/46/48/60/61 numbers are @15GB (`--expert-memory 9200M`, ~15.2 tok/s): `60-decode-speed-freebuff/ideas.md:5-7`. Only the spec-70 R0 row is @10.7 GB (8.80 tok/s base): `wt-70-t14/out/R0-verdict.md:55-58`.
2. Spec 43 has no verdict in its own files (tasks.md:1-5 all unchecked); KILL comes from `SIXTY_LOG.md:32-39`. Its footprint went UP on Q8 because freed bytes were not reinvested as arena slots.
3. Spec 45 has no local verdict: `evidence/r0.log:1-2` shows collisions and `bootstrap failed` at 22:20:29; the protect-only kill is from 70 R0, not 45 itself.
4. 48's +5% arm C was measured in spec 48 t5g but FAILED reproduction in 60 T4; this is the "null" the speed model must explain (spec 73 R2).
5. 60 Idea 2's 26.4 ms ceiling was killed by its own trace (5.5 ms idle); the competing "~4.3 GB/s disk ceiling" claim in SESSION:9 is reconciled in 60 T3: demand's rate is a share of a shared drive.
6. 61 T1 and T1b proxies disagree (3.38 vs 123.10 µs/boundary) because dispatch-busy subtraction differs; coordinator withdrew 5.73 ms/cycle (feasibility.md:94).
7. `tried-ledger.md` (agy scratch) and `ledger.md:115` cited for BF16 exponent packing are NOT FOUND on disk; those numbers are secondhand and should not be treated as MEASURED.
8. Skipped as prefill/TTFT-only (per F8b scope): 42, 49–56, 57 (except its prefill T4), 58, 59, 62, 63 (byte gate 46.337 GB > 41 GB, `e1-report.md:23`), 64, 65, 66-exact-800, 66-idea-sweep (E1b KILL: 7–28% slower, `tasks.md:9`).
9. Spec 57's sabotage (16.0→7.8 tok/s, `implementation_notes.md:12`) is a test-sensitivity proof, not a decode idea.
10. Duplicates merged: spec 44 = SIXTY D14; spec 45(a) = SIXTY P23; spec 48 arm C = 60 Idea 1; spec 31 = 61 agy #7 partial overlap; spec 38 prefetch scorer = 60 rejected row.
