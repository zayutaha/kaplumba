**Source aliases (full paths, relative to repo root `spec/ideas-25tps/`):** `41N`=`41-lost-and-duplicate-reads/implementation_notes.md`; `43S`=`43-dflash-8bit-multiturn/spec.md`; `43L`=`43-dflash-8bit-multiturn/contaminated/mt-2200.log`; `44N`=`44-residency-biased-drafter/implementation_notes.md`; `46N`=`46-ready-95-stack/implementation_notes.md`; `47S`=`47-cache-99-bound/spec.md`; `48N`=`48-harvest-buffers-into-slots/implementation_notes.md`; `60I`=`60-decode-speed-freebuff/ideas.md`; `61T`=`61-decode-one-command-buffer/tasks.md`; `61F`=`61-decode-one-command-buffer/feasibility.md`; `61A`=`61-decode-one-command-buffer/agy-crazy.md`; `66I1`=`66-idea-sweep/evidence/i1/ideas-report.md`; `66E`=`66-idea-sweep/evidence/e1b/summary.txt`.

| idea (short) | verdict | the number that killed it | source path:line |
|---|---|---|---|
| 41 h1 predicted-but-late "never started" reads | KILL | ceiling 2.0 ms/cycle (+1.8%) < +3% keep bar; h2 duplicate reads 0 MB/token; h3 "50 MB/token unattributed" = prefill reads | 41N:16 (@15GB) |
| 43 all-8-bit (Q8_0) DFlash drafter | KILL | τ 2.279→2.279 flat, tg/s 15.34→15.66 (+2% < +3% non-overlap gate), fp_steady +164 MB (rose, should have dropped) | 43S:24-26; 43L:5,10 (@15GB) |
| 43 DFlash codebook-int8 only | PARTIAL | −79 MB footprint, exact, tg/s −1.5% (noise); memory win only, not deployed | 43S:5; 43L:15 (@15GB) |
| 44 residency-biased drafter / token-table q̃ bias | KILL | token table covers ≤3 layers ⇒ ≤8.8% of draft-row misses, ≤6.5% of bytes, ~2% realistic < +3% bar | 44N:8-12 |
| 46 demand/spec priority queue reorder | KILL | 99.4% of late pieces had already STARTED before route; priority order confirmed but is not the cause | 46N:8-12 |
| 46 layer-0 unscored spec-fallback fix | KILL | upper bound 1.8 ms/cycle (~1.4% of ~125 ms), expected gain <+2% keep gate | 46N:13 |
| 46 depth-2 lookahead "for high confidence only" | KILL | live 12.25 vs 13.37 tok/s (−8%), +11 MB/token; extra depth runs a resident-only MoE on GPU | 46N:14 |
| 46 global LRFU pooling vs per-layer optimal | KILL | best +0.17 pt (b0)/+0.04 pt (1k) ≈ ≤+0.5% tg/s < +2% gate; agy "+7.9%" overstated ~10× | 46N:17-25 |
| 47 reach 99% expert-cache hit rate | KILL | Belady 87.5% @93 slots (~9 GB), 88.3% max with stream fixes; 99% needs 256–350 slots/layer ≈ 3–4× memory | 47S:4-5,8-16 |
| 47 draft-row down-weighting in LRFU | KILL | W=0 kept-hit 79.2–81.6% vs 82.3% with all rows weight 1; draft-row experts are reused | 47S:34-36 |
| 47 stream-padding / fewer verify rows / byte dedup / lossless compress | KILL | Belady unchanged 87.3–88.3%; dups only 1.5–1.8% all-zero padding; zstd −3.9%, ~7.83 bits/byte | 47S:19-23 |
| 48 harvest prefill scratch / "idle" buffers into slots | KILL | prefill scratch 491.6 MB is peak-only; every steady item needed; only state-staging 113 MB freeable (drops SSD tier) | 48N:11-14 |
| 48 byte-aware slot table, floor 58 (arm B) | KILL | +1.6% tg/s inside spread, kept +0.1 pt (74.49→74.60); footprint flat | 48N:50,56 |
| 48 fixed2 verify rows (arm D) | KILL | −6.8% tg/s, τ 1.80 vs 2.35; kept/ready higher only because fewer rows route fewer experts | 48N:52-53 |
| 48 arm C = 60 Idea 1/4: state-cache off + lend staging → +58 slots | KILL | t5g +5.1% (16.02 vs 15.25) but ABAB×5 C/A 0.986 (server) / 0.977 (client), ranges overlap → FAIL; +11% cross-chat TTFT | 48N:53,58; 60I:271,276-277 |
| 60 Idea 2: retire per-block demand-read barrier | KILL | T2 disk busy 92% of window, idle only 5.5 ms/cycle (not 26.4); T3 AHEAD_READERS=2: demand +11% but bytes +20%, tok/s 14.90→14.30 | 60I:196-201,231-254 |
| 60 Idea 5 = 61 monolithic decode graph / one command buffer | KILL | 61 T1b zero stale reads but ~1.5 ms/cycle (~1%) gain; T1's 5.73 ms withdrawn (proxy inconsistency); PARKED, reopen only ≥4 ms/cycle | 61T:14-16; 61F:90-96 |
| 60 considered: more verify rows (fixed3 / all) | KILL | fixed3 13.37 vs 14.26 tok/s (−6.3%, non-overlap); "all" 9.02 vs 14.63 tok/s, cycle 237 vs 112 ms | 60I:145; 48N:52 |
| 60 considered: packed merge of an expert's 3 pieces | KILL | −27% tg/s (10.63 vs 14.57), +7% MB/token | 60I:147 |
| 60 considered: more SSD readers / prefetch limit / spec depth | KILL | AHEAD_READERS=8 −4.6%; PREFETCH_LIMIT 14 +2.0%; spec-read depth +0.3/+0.5% — all noise | 60I:148; 46N:14 |
| 60 considered: logistic/confidence-ordered prefetch | KILL | precision .63→.73 but tg/s flat (−3…+1%); MB/token 212.8→208, hit 86.5%→86.5% | 60I:149 |
| 60 considered: smarter eviction (EWMA/TinyLFU/co-activation/hazard) | KILL | sim gains +0.4–0.5 hit-pt at best; sim→live transfer failed once | 60I:150 |
| 60 considered: ANE drafter split | KILL | drafter 5.5–7.0 ms → ≥9.0 ms with two device syncs | 60I:151 |
| 60/61 considered: direct arena reads / zero-copy DMA (skip GPU repack) | KILL | impossible: IQ3_S expert bytes are bit-transformed and tile-ordered by the repack (2.6 ms); raw read into slot is wrong | 60I:152; 61A:41-45 |
| 61-ag Idea 3: lock-free NVMe submission ring | KILL | same as 60 T3: drive shared with read-ahead, not starved; AHEAD_READERS=2 net tok/s 14.90→14.30 | 61A:17-21; 60I:240-254 |
| 61-ag Idea 5: lossless BF16 exponent packing to fund slots | KILL | duplicate of killed D01: saving ≤0.06 GB ≪ 0.45 GB goal; no speed | 61A:29-33 (D01 kill: 70/SIXTY_LOG.md:15-22, outside F8b) |
| 66-I1/E1b: b2 barrier amortization | DONE | decode already uses `gguf_staged_steps_b2` (Threads==32 only); prefill port is KILL: 20–28% slower (e.g. 3.77→4.65 ms, 17.53→22.53 ms) from 2→1 threadgroup/core | 66I1:97; 66E:43-46 |

Notes:
1. Scope: specs 41–66, DECODE/tg/s ideas only. **All numbers are @15GB** (~14–15.5 GB footprint, 13–16 tok/s, EXPM 9200M) — none measured at the shipped 10.7 GB/12.19 tok/s config; do not transfer directly.
2. Skipped as prefill/TTFT/load-only: 42 (tg/s 13.59/14.46/13.28→14.28/13.72/13.75 unchanged, 42/impl:14); 49–54; 58–59; 62 (load-time DONE, 62/t9-install.md:47-49); 63 (E1 prefill ledger); 64–65; 66-exact-800; 66-idea-sweep i1/i2 prefill idea lists.
3. 57 T1/T4 are prefill; its sabotage only shows decode test sensitivity (16.0→7.8 tok/s, 57/impl:12), no decode A/B verdict — no row.
4. 45 R0 never ran inside 41–66 (2× "collision with another model process", 45/evidence/r0.log:1-2); verdict resolved later in spec 70 — outside F8b; NOT FOUND here.
5. Merged duplicates: 48 arm C = 60 Idea 1 = 60 T4; 60 Idea 5 = 61 monolithic; 60 Idea 2 = 61-ag Idea 3; 61-ag Ideas 5/7 = D01/spec 31; 60 considered items are re-cites of earlier dead ideas.
6. Conflict resolved: 48 t5g measured +5.0–5.1%, but 60 T4 ABAB×5 C/A 0.986 FAIL; the later, larger ABAB wins (box A ~7% slower in 60 — 60I:278-279).
7. 61 sequence: T1 NO-GO → T1b GO on correctness only → coordinator PARKED; treat as KILL, not surviving.
8. Still open in 60 (no measurement, not on dead list): Idea 3 overlap host read-plan build (+3.2% DERIVED), Idea 4 finalize→submit gap (2.28 ms/cycle).
9. NOT FOUND: no 41–66 spec states a verdict for spec 43 in its own notes; KILL inferred from its acceptance gate + measured flat τ/+164 MB footprint, corroborated by 70/SIXTY_LOG.md:34-39 (outside F8b).
10. No sabotage-backed coverage claims exist in these sources (AGENTS §3) — all numbers are agent measurements/single runs; no new-hardware or memory-increase idea is included.
