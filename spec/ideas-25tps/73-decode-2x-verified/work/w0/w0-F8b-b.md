# F8b — dead list, spec/ideas-25tps 41–66 (decode-speed only)

| idea (short) | verdict | the number that killed it | source path:line |
|---|---|---|---|
| 41 Lost/never-started expert reads (promote to demand) | KILL | ceiling 2.0 ms/cycle = +1.8% < +3% keep bar; "duplicate reads" = 0 MB/token (piece splits, not re-reads); "unattributed" 36 MB/token = prefill | 41/implementation_notes.md:5-16 |
| 43 DFlash drafter at 8-bit, multi-turn | KILL | tg/s 15.39→15.70 (+2.0% < +3% gate), τ 2.276→2.349, footprint +0.17 GB (14.3546→14.5211); only 1 rep @15GB | 43/evidence-mt.log:5,10; 43/spec.md:24 (cross-confirm 70/SIXTY_LOG.md:32-39) |
| 43 int8 drafter codebooks (freed bytes → nothing) | KILL | −79 MB, tg/s −1.5% (noise), τ flat; freed bytes not reinvested as slots | 43/spec.md:5; 70/SIXTY_LOG.md:34-36 |
| 44 Residency-biased drafter (q̃ / token-expert-table) | KILL | ≤8.8% of draft-row misses removable (≤3 layers) → ≤6.5% bytes, realistically ~2% < +3% bar | 44/implementation_notes.md:7-12 |
| 45 Multi-turn carryover (a): protect decode slots in prefill | KILL (verdict in 70, not inside 45) | first-64 hit ≤2 pt, tok/s 8.65 vs 8.80 (−0.15, inside spread), TTFT +12.7%/+10.5% | 45/implementation_notes.md:6-9; 70/SIXTY_LOG.md:455-460 |
| 45 Multi-turn carryover (b): idle restore | PARTIAL (never built) | no number; Spec-45 tasks T3 unchecked; 70 task T20 gated "only if R0 supports" (it didn't) | 45/tasks.md:4; 70/workers/t20-idle-refill.md:3,12 |
| 46 Spec-queue priority as cause of late reads | KILL | 32.8% of spec pieces finish after route, 99.4% already started; lead p50 1.26 ms → lateness is in-flight, not starvation | 46/implementation_notes.md:8-12 |
| 46 Layer-0 unscored-fallback removal | KILL | 7.7 MB/cycle = 1.8 ms/cycle = 1.4% ceiling; only 0.14 useful hits/cycle → expected <+2% | 46/implementation_notes.md:13 |
| 46 Depth-2 lookahead for decode | KILL | LIVE 12.25 vs 13.37 tok/s (−8%) and +11 MB/token per extra depth | 46/implementation_notes.md:14 |
| 46 Global LRFU pool vs per-layer optimal table | KILL | held-out +0.17 pt (b0)/+0.04 pt (1k) → ≤+0.5% tg/s < +2% gate; agy's +7.9% was vs a uniform-93 baseline prod already beat | 46/implementation_notes.md:16-25 |
| 47 Reach 99% expert hit rate at current memory | KILL | Belady 87.5% @93 slots; 99% needs 256 slots / ~3-4× arena | 47/spec.md:4-16 |
| 47 Stream-padding / fewer verify rows as hit-rate lever | KILL | Belady 87.3 vs 86.3 % @87 slots; rows 1/2/3 = 87.7/87.3/87.2 — routing-intrinsic | 47/spec.md:19-21 |
| 47 Byte dedup / lossless compression of experts | KILL | 0.0000% non-zero dups; zstd −19 saves 3.9%, xz −9e 3.5% | 47/spec.md:22-23 |
| 47 Draft-row down-weighting in LRFU | KILL | kept-hit falls at every half-life (W=0: 79.2–81.6% vs all-rows-1 best 82.3%) | 47/spec.md:34-36 |
| 48 Harvest buffers → slots, arm C (--max-cache-disk 0 + 58 extra slots) | KILL (as speed gain) | 48 t5g: +5.1% (16.02 vs 15.25, non-overlapping) but 60 T4 ABAB×5 FAILED: C/A 0.986, server 14.00 vs 14.20, ranges overlap; parked by user | 48/implementation_notes.md:53,58; 60/ideas.md:264-279 |
| 48 Fixed-2 verify rows (arm D) | KILL | server tg/s 14.22 vs 15.25 (−6.8%), τ 1.80 vs 2.35 (higher kept/ready is fewer rows routing) | 48/implementation_notes.md:52-53 |
| 48 Shrink staging / prefill scratch to fund slots | KILL | staging 210 MB needed (>4 verify rows → 2 SSD rounds); prefill scratch 491.6 MB peak-only; no idle item except state-staging 113 MB | 48/implementation_notes.md:6-14 |
| 60 Idea 2: retire per-block demand-read barrier | KILL | traced disk busy 92% of window, idle only 5.5 ms/cycle (not 26.4 ms); AHEAD_READERS=2 raised demand 2.96→3.30 GB/s but tok/s 14.90→14.30, bytes +20% | 60/ideas.md:170-205, 227-245 |
| 60 Strict demand-first priority / reserve readers for demand | KILL | identical aggregate to AHEAD_READERS=2: tok/s −4%, bytes +20%; no queueing left (0.03 ms dispatch, 0.68 ms/piece) | 60/ideas.md:247-255 |
| 60 More verify rows (fixed3 / all) | KILL | fixed3 cycle +19% for τ +6%; `all` 237 ms vs 112 ms, 9.02 vs 14.63 tok/s; arm D −6.8% | 60/ideas.md:145 |
| 60 Cap routed experts (k=4, rank tail) | KILL | skips experts → not exact | 60/ideas.md:146 |
| 60 Packed merge of an expert's 3 pieces into 1 read | KILL | −27% tg/s (10.63 vs 14.57), +7% MB/token | 60/ideas.md:147 |
| 60 Raise SSD concurrency / prefetch limit | KILL | AHEAD_READERS=8 −4.6%, PREFETCH_LIMIT 14 +2.0%, spec-read depth +0.3–0.5% — all noise | 60/ideas.md:148 |
| 60 Logistic / confidence-ordered prefetch | KILL | precision .63→.73 but tg/s flat (−3…+1%) | 60/ideas.md:149 |
| 60 Smarter eviction (EWMA, TinyLFU, co-activation, hazard) | KILL | sim +0.4–0.5 pt at best; sim→live transfer failed once | 60/ideas.md:150 |
| 60 ANE drafter split | KILL | draft GPU 5.5–7.0 ms → ≥9.0 ms with two device syncs | 60/ideas.md:151 |
| 60 Direct-to-arena expert reads (skip repack) | KILL | impossible: IQ3_S bytes are bit-transformed and tile-ordered by repack | 60/ideas.md:152 |
| 60 2-layer-ahead expert prefetch (for decode) | KILL | prefill path only; decode depth-2 is −8% live (46 notes:14) | 60/ideas.md:154 |
| 60 More slots from prefill scratch / idle buffers | KILL | peak-only or already needed | 60/ideas.md:155 |
| 60 Idea 3: overlap host read-plan build with SSD window | PARTIAL (open, untested) | DERIVED ceiling 10.78 ms/cycle (8.7%); realisable GUESS 3–5 ms; no spec has tried it | 60/ideas.md:98-112 |
| 60 Idea 4: move finalize→submit gap off critical path | PARTIAL (open, untested) | MEASURED 2.28 ms/cycle = 1.85% | 60/ideas.md:114-123 |
| 61 Decode as one command buffer + GPU event waits | PARKED / PARTIAL | T1b correct (0 stale reads, 100,032 boundaries) but ~1.5 ms/cycle ≈1% DERIVED; B case no gain; T1's 5.7 ms withdrawn (proxy inconsistency). Reopen only with ≥4 ms/cycle timing method | 61/tasks.md:9-16; 61/feasibility.md:90-96 |

Notes (conflicts / NOT FOUND / scope):
1. 43 has no written verdict inside 41–66 (tasks.md:5 "verdict" unchecked); the kill comes from evidence-mt.log:5,10 (+2%, footprint up) and the recorded kill in 70/SIXTY_LOG.md:32-39. Single rep, @15GB (fp ~14.35 GB, 249 MB/token, τ 2.28).
2. 41 h2 "duplicate reads" and h3 "unattributed bytes" were REFUTED, not killed ideas: 0 MB/token duplicates; the 36 MB/token is prefill, not decode (41/implementation_notes.md:5-10).
3. 45's verdict is NOT FOUND in 41–66 (all tasks unchecked); variant (a) was completed later as spec 70 R10a and killed there (70/SIXTY_LOG.md:455-460). Variant (b) never built.
4. 46 T0 live measurement was NOT RUN (GPU never free, 46/implementation_notes.md:26-28); all 46 kills above are offline/bound arguments except the depth-2 figure which is a live result from a different spec.
5. Conflict recorded: 60's original "26.4 ms ceiling" for the demand barrier was withdrawn after tracing (5.5 ms idle, disk 92% busy); 60/implementation_notes.md:10, 60/ideas.md:196-198.
6. Conflict recorded: spec 48's +5.1% win did not reproduce on spec 60's box (C/A 0.986, server 14.2 baseline vs 48's 15.25); C/A ratio, not absolute, is the comparison (60/ideas.md:271-279).
7. Skipped as prefill/TTFT/model-load-only (no decode-speed result): 42 (ttft-gap), 49, 50, 51, 52, 53, 54, 55 (paste tok/s 375/351), 56 (CPU prefill split), 57 (paste5k TTFT — its 2-layer claim was corrected to ~10% SLOWER vs 12.55 s baseline, 57/implementation_notes.md:16-22), 58, 59, 62, 64, 65, 66-exact-800, and 66-idea-sweep (all ideas target paste5k TTFT; its only new idea is queued as spec 65 S5 — 66-idea-sweep/tasks.md:12-14).
8. 63/fable-experiments is prefill-only (median TTFT 12.265 s, 46.337 GB physical reads, SSD-byte gate rejects 800 tok/s); 63/implementation_notes.md:7-10, 63/e1-report.md.
9. Merged duplicates: 60 Idea 1 = 48 arm C; 60 Idea 5 = 61; 44 = 46-adjacent "residency-biased" family (also killed in 70/SIXTY_LOG.md:129,237); 46 global-LRFU = 47 "harvest → +~1.5 pt Belady" bound; 60's 2-layer-ahead = 46 depth-2 = 57 T4.
10. NOT FOUND anywhere in 41–66: a live sampled ABAB that confirms any decode gain surviving all kills; the two open PARTIAL items (60 ideas 3/4) have ceilings ≤10.78 ms/cycle and ≤2.28 ms/cycle respectively and are unmeasured.
