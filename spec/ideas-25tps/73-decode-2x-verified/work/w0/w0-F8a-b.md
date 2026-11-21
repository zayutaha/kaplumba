All paths below are relative to `spec/ideas-25tps/`. `notes` = `implementation_notes.md`; `SESSION` = `SESSION-2026-11-15-insights.md`. Verdicts merge duplicates across README, NEXT-QUEUE and 01–40.

| idea (short) | verdict | the number that killed it | source path:line |
|---|---|---|---|
| 01 gpu-step-diet kernel rewrite | PARTIAL | dense q8_0 118 GB/s = 43% peak → rewrite ≈ −6 ms/cyc (~+4%); MoE ~18 ms/cyc unmeasured | README.md:5 |
| 19 dense-kernel bandwidth / staged pf2 | KILL | isolated q80 kernel 182–240 GB/s ≠ 118; pf2 A/B 0.0382 vs 0.0382 ms; real cost 168 q80 dispatches/cyc | README.md:22; 19/notes:6-12 |
| 02 / 23 prompt-lookup-codrafter | KILL | copied next token right 45% vs DFlash 90%; best switch +0.03% tau (worst −6%) | README.md:6; 23/report.md:26,32,37 |
| 03 expert-aware / cache-aware candidate rescoring (NEXT 2,7) | KILL | oracle retention ceiling +3.5% < +5% gate; acceptance cost unmeasurable offline | 27/notes:70-73; 32/notes:13; NEXT-QUEUE.md:8,16 |
| 04 self-draft phase2 | KILL | 12–21% routes missing/block, 9–17% median MoE error/block, 0/180 tokens fully resident | README.md:9 |
| 05 shadow-routing-prefetch | KILL | routing agreement 79–88% (<85% gate early layers); token-table prefetch 0 tok/s | README.md:8,15 |
| 06 wrapper-overhead-audit | DONE | wrapper gap 0.4 ms/token, within 1 tok/s run spread | 06/notes:18-30 |
| 07 layer-aware eviction | KILL | no gain vs LRU: 75.0 vs 75.0 layer scope, −0.4 pt global | 17/notes:23,29; README.md:11 |
| 08 hot-core-layout (NEXT 4) | OPEN | never replayed; premise "1.65 GB/s effective" was DERIVED, not measured; raw ceiling 4.8, disk already 4.26 GB/s in waits | 08/spec.md:3; SESSION:21-23; 35/notes:48 |
| 09 margin-aware-overprefetch | KILL | 61% wrong at margin<0.01 vs 11% at ≥0.3, but +20% bytes and 0 tok/s (A 13.5–19.8, B 14.0–19.1) | README.md:13 |
| 10 demand-priority reads (NEXT 1, h1 I1) | KILL | demand already admitted before speculation; in-flight wait 12.7 s of ~100 s decode (12%), bandwidth-bound; no legal candidate | 10/notes:34-42; 26/out/h1-traces.md:38-51 |
| 11 token-table-prefetch | KILL | precision 70–90%, but ABAB on 16.1–17.3/18.6–20.9 vs off 17.1–17.6/18.8–19.9 | README.md:15 |
| 12 drafter-critical-path | DONE | CPU tail 2.2 ms/cyc (1.5%); drafting runs inside GPU window | README.md:16 |
| 13 wavefront-verify | KILL | sim 0.4–1.9 ms/cyc (≤2%), hard ceiling 6.3% vs +15% gate; reads shared per layer | 13/notes:20-26 |
| 14 idle-turn-prefetch | KILL | hot pins lose 7.5 pt in sim | 17/notes:30; README.md:18 |
| 15 cpu-experts-on-arrival (NEXT 3) | OPEN | never built; gate ≤0.5 ms/expert/token and ≥+8% tg/s untested | 15/spec.md:11-14; NEXT-QUEUE.md:9 |
| 16 elastic-kv-budget | KILL | +300 MB slots → +0.9 pt only | README.md:20 |
| 17 cache-policy-simulator | DONE | LRU 75.0%, Belady 87.6% (+12.6 pt ceiling); LFU 53.5, hot-pin 67.5/51.5 | 17/notes:21-26 |
| 18 ANE-drafter (NEXT 6) | KILL | M=8 ANE <10% utilisation; backbone 4.5 ms vs 1.2 ms GPU; net −3.2% to −6.5% | 18/feasibility.md:25-36,258 |
| 20 missing-33ms | DONE | 100 ms: kernels 38.3, SSD 50.0, signal 3.5, encode 1.3, other 7.5; launch plumbing ≈5 ms; staging→arena is a GPU kernel (no CPU copy to remove) | README.md:24 |
| 21 drafter-sampler-alignment | KILL | aligned q +0.6% tau (target +10%); presence-on-draft online acc 0.508 vs 0.550; theta/bonus ≤+0.1% | 21/report.md:11-15,24,46 |
| 22 cache-size-curve | DONE | +2.3 GB → 81% (+14%), +4.7 → 86%, +7 → 90%; projection only, memory increase forbidden | 22/notes:3-7 |
| 23 prompt-lookup-offline | DONE | kills 02: best +0.03% tau | 23/report.md:26,37 |
| 24 memory-overhead-audit | DONE | experts 46.84 GiB, dense 4.43 GiB, PLE 26.82 GiB (not resident); no tg/s lever | 24/notes:6-12 |
| 25 ple-read-path | DONE | 27,465 MiB streamed, 23 MiB / 63,608-row cache; no PLE timing in trace; context-independent | 25/notes:4-8; 26/out/h3-long-context.md:17-18 |
| deeper lookahead chain | KILL | live depth>1 added 11 MB/token and slowed 8%; depth-2/3 GBM precision 0.63/0.58 | README.md:28; 26/out/h4-literature.md:73-76; 38/notes:34-35 |
| reader count | KILL | AHEAD_READERS=8 −4.6%, PREFETCH_LIMIT 14 +2.0% (noise); already ruled out | SESSION:27; 10/notes:38; README.md:28 |
| zstd / KQuant compression | KILL | zstd −19 saves 3.9%, xz 3.5%, 7.9 bits/byte; KQuant number NOT FOUND | SESSION:57; README.md:28 |
| drafter fine-tune ×4 | KILL | no number in these sources; retraining forbidden by spec | README.md:28; spec.md:19 |
| Markov expert predictor | KILL | 79% recall only at 128 candidates; 0 tg/s | README.md:28-29; 26/out/h1-traces.md:66 |
| unconditional tree verify / free-rider branches | KILL | free-riders +1–5%; all-row verify 2× cycle for +0.45 tau → −38% tg/s | README.md:29-30; 30/evidence/sweep.md:26,83 |
| page-cache double-copy | KILL | engine already uses F_NOCACHE (ExpertStore.cpp:270); 6.36 GB/s reading was page-cache contaminated | README.md:30; SESSION:22 |
| sampled verify truncation | KILL | production already caps sampled verify at 4 rows; trace S3 +0%; rows/cyc 2.18–2.32 | README.md:35; 30/evidence/sweep.md:38-39 |
| 27 B speculative admission isolation | KILL | −9.2% to −13.5% calibrated, hit −7 to −11 pt, MB/cycle +9–44% | README.md:36; 27/notes:48-50,67-69 |
| 27 C draft-guided retention (h4 I1) | KILL | oracle next-cycle ceiling +3.5% < +5% gate | README.md:37; 27/notes:70-73; 26/out/h4-literature.md:39-47 |
| long-context / attention overlap | KILL | ≤1.2% at 8k | README.md:38; 26/out/h3-long-context.md:33-40 |
| provisional-output lookahead (h2 I1) | KILL | = current 1-layer lookahead, no further gain | README.md:38; 26/out/h2-host-gpu.md:25-44 |
| 28 per-layer slots (NEXT 5) | PARTIAL | held-out +2.2% est vs +5% gate FAIL; +1.07 pt hit; small/free/exact, stackable minor | 28/notes:28,47-52; README.md:40 |
| NEXT 0 RECONCILE | DONE | cycle ledger closes to 0.03 ms; tau 1.88–1.95, not 2.5 | 29/notes:19; SESSION:44; NEXT-QUEUE.md:6 |
| NEXT 5a direct-to-Metal preadv (31) | KILL | no format is a layout identity; need >1024 iovecs per 2048-row expert; three independent blockers | 31/notes:24,39-42 |
| NEXT 5b shared-expert / event in wait | KILL | shared expert in window NO-GO, residual 1–2 ms; overlap vs full +2% noise | 26/out/h2-host-gpu.md:69-71 |
| NEXT 5c gate/up before down | PARTIAL | down cannot move on Register tile, staged tile allows; in-window down 14.67 vs 14.32 (noise) | 26/out/h2-host-gpu.md:18-19,61-66 |
| h1 I2 trim every-32nd full verify | KILL | ≤1.6 ms/cyc (≤+1.6%), below 3.7–6.4 tok/s run spread | 26/out/h1-traces.md:53-61 |
| h1 I3 price rows by predicted new experts | KILL | predictor family dead (79% recall, 0 tg/s); gain bounded by budget's own tradeoff | 26/out/h1-traces.md:62-70 |
| h2 I2 per-expert completion signal | PARTIAL | GUESS 1–3 ms/cyc; needs arrival spread ≥0.5 ms; never measured | 26/out/h2-host-gpu.md:46-59 |
| h4 I4 adaptive draft length roofline | KILL | drafting inside GPU window, cycle SSD-bound; merges into verify truncation | 26/out/h4-literature.md:78-82 |
| h4 learned ML cache policy (FlashMoE) | KILL | claimed +51% hit conflicts with measured kept-hit ≤+0.5 pt over live baseline | 26/out/h4-literature.md:91-92; 37/notes:90-91 |
| 30/32 V1 fixed3 / all verify rows | KILL | fixed3 −6.3% (13.37 vs 14.26), +50 MB/cyc; all 9.02 vs 14.63 (−38%) | 32/notes:18-24; 30/evidence/sweep.md:21,26,83 |
| 30 fixed_high prior | PARTIAL | +1.6% tg/s with overlapping spreads; demand MB −6%; not enough to change default | 30/evidence/sweep.md:43-56; 30/notes:21-22 |
| 32 V2 residency-biased drafter | KILL | 87% of draft-only misses avoidable is only an upper bound; acceptance cost unmeasurable offline | 32/notes:9-13 |
| 33 resident-row gate | KILL | eligible 11.6% of cycles at L=0, 0% at L≥1; oracle ceiling +2.9% < +5% | 33/notes:110-118,141-150 |
| 34 memory-split | KILL | gate −250 MB; achievable split −15 MB; i8-only −79 MB with −1.5% tg/s (noise), not deployed | 34/notes:23-40 |
| 35 late-prediction rescue | KILL | lever (a) ≤~3 ms/cyc vs 5 ms bar (unmeasured host time); (b) unscored; device at 4.26 GB/s ceiling | 35/notes:53-73 |
| 36 a early spec submit → 39 | KILL | 8.22 ms/cyc ceiling became measured −0.5% (15.15 vs 15.23), ranges overlap | 36/notes:17,23; 39/notes:18 |
| 36 b consumed-first reorder | KILL | oracle 1.72 ms/cyc; real-confidence ordering −1.01 ms (worse) | 36/notes:18 |
| 36 c drop low-confidence spec reads | KILL | net −0.46 ms/cyc at T=0.05, −12.0 at T=0.10 | 36/notes:19 |
| 37 lrup / Hawkeye+protect | KILL | lrup +2.10/+1.98 pt < +2.5 gate; Hawk trace1k +2.49 FAIL by 0.01 pt; vs live-equivalent baseline only +0.43/+0.51 pt | 37/notes:63-67,87-91 |
| 37 W-TinyLFU / reuse EWMA | KILL | 71.40 and 48.28 held-out hit vs LRU 74.64 — below sanity band | 37/notes:30-34,42-46 |
| 38 logistic prefetch scorer | KILL | ABAB −3.2%/−2.7%; no-wait hit 86.5% unchanged; MB/token 212.8→208 | 38/notes:42-47 |
| 38 LRFU half-life / higher-recall scorer | KILL | half-life 400: 15.20 vs base 15.46, 1200: 15.69; scorer th .15: 15.35, th .10: 15.37 vs 15.22 | 38/notes:54-63 |
| 38 eviction next-use predictors | KILL/PARTIAL | prefill-topic prior 75.44/75.82 (worse); co-activation +0.63/+0.85 pt; hazard best +0.25/+0.43; router-score EWMA 75.0/73.9/71.8 (worse); Belady 87.5 unreachable | 38/notes:8-15,49-52 |
| 40 S1–S6 agy offline sims | NOT FOUND | no results committed: tasks 1–3 unchecked, notes empty | 40/tasks.md:1-3; 40/notes:1 |

Notes:
1. All numbers are historical kills from the old 17.7 tg/s / 9200M / 15 GB regime, NOT the shipped 10.7 GB / 12.19 config; a re-proposal needs a changed condition with numbers (WORKER-RULES §7).
2. MEASURED = live A/B and trace replay; DERIVED = cycle-formula projections (22, 28, 33 ceiling, 36 ceilings); GUESS flagged where the source says so (18 ANE, h2 I2).
3. Merged: demand priority (README 10 = NEXT 1 = h1 I1); cache-aware candidates (03 = NEXT 2/7 = 27 C = 32 V2 = h4 I1); direct preadv (NEXT 5a = 31); fixed3 (30 = 32 V1); early submit (36 a = 39).
4. 40 S1–S6 results NOT FOUND in-repo; equivalent predictor numbers appear under 37/38 (SESSION:79-92) — do not double-count.
5. NOT FOUND specifics: KQuant and drafter fine-tune ×4 have no number in these sources (README:28 only); spec 03/08/15 have empty notes, so 03 is merged, 08/15 are OPEN.
6. Apparent conflict resolved: README:35 says sampled verify is capped at 4 rows; 27/notes:10 and h1:9 show `verify_rows=[3]` and 2.2–2.3 rows/cyc — both mean truncation already ships.
7. The 08 premise is contradicted: "1.65 GB/s effective" was derived (SESSION:23), raw ceiling 4.8 GB/s (SESSION:21), and the disk is already at 4.26 GB/s inside waits (35/notes:48).
8. 34/24/25/29 are memory/measurement specs with no tg/s gain; included because they kill memory-recycling and "hidden bucket" variants.
9. 29-cycle-reconcile (DONE) is a measurement, not an idea; NEXT 0 recorded for completeness.
10. TTFT/prefill-only items (h3 exact prefix restore; 42, 49, 50–66) excluded per assignment scope.
