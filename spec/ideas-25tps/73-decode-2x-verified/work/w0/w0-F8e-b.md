Decode-speed ideas only, merged across all 37 `spec/splash-*` folders. Labels: MEASURED = live/saved run, DERIVED = arithmetic on measured numbers, GUESS = estimate.

| idea (short) | verdict | the number that killed it | source path:line |
|---|---|---|---|
| **cache / 99%-hit family** ||||
| 99% hit via Markov predictor (`expert-cache-predictor-99`) | KILL | MEASURED/DERIVED: Belady upper bound 89.665% weighted / 84.324% worst at 5,629 slots; 99% needs 21.02–28.77 GB arena (>24 GiB box); best head top-128 coverage 41.51% | `spec/splash-expert-cache-predictor-99/handover.md:14-21,77-79` |
| 99% hits via 1-token oracle lookahead (`expert-cache-99-research`) | KILL | DERIVED: 6,209 slots / 8.8 GiB arena, 15.73 GiB peak (≫10.7 GB); Markov recall 79.31%@128, 92.09%@224, 94.23%@256; it is a timing sim, not live | `spec/splash-expert-cache-99-research/implementation_notes.md:31-50`; `spec/splash-pure-decode-30tps-research/evidence/t1-runtime-audit.md:60-64`; `spec/splash-expert-cache-large-scale-99/implementation_notes.md:12,38` |
| Large-scale 6,100-window 100% hits | KILL | MEASURED: oracle-lookahead replay; arena 8.8 GiB → 15.73 GiB footprint; live unassisted hit 70.0% at 4,385 slots | `spec/splash-expert-cache-large-scale-99/implementation_notes.md:12,38`; `spec/splash-iq3-cache-split-42tps/implementation_notes.md:258` |
| "100% hits ⇒ faster decode" premise | KILL | MEASURED: 15.53 tok/s at 75.16% hits vs 15.24 tok/s at 100% oracle hits — decode is not I/O-bound | `spec/splash-pure-decode-30tps-research/evidence/t1-runtime-audit.md:53-56` |
| Bigger cache / global L2 (42–47 target) | KILL | MEASURED: wall 13,897.5 ms vs GPU 13,873.9 ms (0.4% outside GPU), 9.5 t/s; 108 ms/token GPU ⇒ perfect cache still ~9.2 t/s | `spec/splash-iq3-cache-split-42tps/implementation_notes.md:246-258` |
| Cache-policy swaps (ARC/LRFU/hot-pin/bytes-per-hit) | KILL | MEASURED: live LRU 75%, replay 89% optimistic by ~20 pt; no policy beats LRU; per-layout L2 not implemented | `spec/ideas-25tps/README.md:21`; `spec/splash-iq3-cache-split-42tps/implementation_notes.md` (T4b, "two-tier gain not implemented") |
| Coalesced expert reads by ID adjacency (25tps A1) | KILL | MEASURED: only 8.5% of experts have a neighbor within 1 ID; 5-window read amplification 4.098×, 8-window 5.818× | `spec/splash-iq3-sustained-42-47tps/implementation_notes.md:124-129`; `spec/splash-25tps-research-r2/report.md:11-20` |
| Read-ahead always on (cache-eff H1) | KILL | MEASURED: total traffic off 32.17 GB vs b1 35.42 GB (+10.1%); at 96.1% hit, 15.78 of 17.45 GB prefetched unused (90.4%); 9.2→9.8 inside noise | `spec/splash-cache-efficiency-ideas/handover.md:38-45` |
| Predictor nomination online (H5 / cold-score) | KILL | MEASURED: unused prefetch 1.89→3.73 GB (+1.84 GB), hit 70.0 vs 70.6%, tok/s 9.4 vs 9.8; learned reranker 14.69 vs 14.64 medians (inside spread) | `spec/splash-cache-efficiency-ideas/handover.md:65-71`; `spec/splash-sampled-tgs/evidence/learned-prefetch-bounded-ab.md:28` |
| Token-table prefetch (ideas-25tps 11) | KILL | MEASURED: on 16.1–17.3/18.6–20.9 vs off 17.1–17.6/18.8–19.9 — no gain despite 70–90% precision | `spec/ideas-25tps/README.md:15` |
| Shadow-routing / margin-aware overprefetch | KILL | MEASURED: routing agreement 79–88% (<85% gate); margin-aware +20% bytes, no tok/s | `spec/ideas-25tps/README.md:8,13` |
| Page cache as hidden cache / mlock / F_RDADVISE | KILL | MEASURED: plain page cache 7.25% hits; page-cache mode 7.0–7.5% slower than F_NOCACHE=1; MADV_WILLNEED 1.76–1.84 GB/s (2× worse) | `spec/splash-iq3-sustained-42-47tps/implementation_notes.md:130-133`; `spec/splash-ssd-read-ceiling/implementation_notes.md:22,31` |
| Speculative-admission isolation / draft-guided retention | KILL | MEASURED: −3 to −13.5%; oracle ceiling +3.5% | `spec/ideas-25tps/README.md:36-37` |
| 28 per-layer slots | PARTIAL | MEASURED: held-out +2.2% est, gate 5% FAIL (kept as minor) | `spec/ideas-25tps/README.md:40` |
| **SSD / read path** ||||
| SSD reader count 4 / 16 | KILL | MEASURED: 14.14 / 13.68 vs 14.16 baseline tok/s; wait/layer fixed 1.39 ms | `spec/splash-ssd-stall-rootcause/evidence/report.md:16-18,36,46` |
| AHEAD_READERS 8 / 12 / 16 (sampled) | KILL | MEASURED: ar8 15.04 vs 15.76 (−4.6%); 12/16 sweep contaminated, 11.4–14.4 | `spec/splash-ssd-fill-gaps/implementation_notes.md:36`; `spec/splash-sampled-tgs/implementation_notes.md:140-151` |
| Prefetch limit 14 / lower limit sweep | KILL | MEASURED: +2.0% inside spread; prefetch limit 10/6/3 → 14.71/14.47/14.68, all inside noise | `spec/splash-ssd-fill-gaps/implementation_notes.md:36`; `spec/splash-sampled-tgs/implementation_notes.md:82-90` |
| Spec-piece / demand-piece size tuning | KILL | MEASURED: 256K −5%, 128K −7% tok/s; demand 524K median 14.3 = default, 262K 14.0 | `spec/splash-sampled-tgs/evidence/spec-pieces-ab.md:5`; `spec/splash-sampled-tgs/evidence/demand-pieces-ab.md:16-17,44` |
| Defrag / repack SSD shard | DONE | MEASURED: 8.78→10.78 tok/s (+22.8%), 2.29→2.86 GB/s, byte-identical; applied as default copy | `spec/splash-ssd-read-ceiling/implementation_notes.md:43,47-52` |
| QoS / RDAHEAD / fd-per-thread / alignment / aio / QD>4 / sorting / mmap | KILL | MEASURED: all null or worse (3.82→3.81/3.73 GB/s; mmap+WILLNEED 1.8) | `spec/splash-ssd-read-ceiling/implementation_notes.md:22,31` |
| "Queue drains during wait, keep disk busy" / SPEC_DEPTH cap | KILL | MEASURED: device idle inside waits 0.3%, 4.26 GB/s = ceiling; depth 3/4 +0.3/+0.5% KILL | `spec/splash-ssd-fill-gaps/implementation_notes.md:29-36,45-52` |
| Demand-priority + early next-layer submit | DONE | MEASURED: already shipped (`SPLASH_EXPERT_EARLY_AHEAD=1`, demand-first queue) | `spec/splash-ssd-fill-gaps/implementation_notes.md:9-12,34` |
| Speculation off | KILL | MEASURED: 13.39 vs 14.16 tok/s (−5.4%) — keep it on | `spec/splash-ssd-stall-rootcause/evidence/report.md:19,47` |
| 4.5 GB/s gate on existing shard | KILL | MEASURED: 4.25 GB/s max any pattern, today 3.2–3.4; newer re-measure 6.69 GB/s (72 T05) still below 6.875 gate | `spec/splash-ssd-read-ceiling/implementation_notes.md:16,29`; `spec/ideas-25tps/72-sixteen-live-tests/tasks.md` (T05) |
| **overlap / scheduling** ||||
| Overlap-expert-wait (D2 per-expert arrival gating) | KILL | MEASURED: GPU-side headroom 2.7–4.2% <5% gate; shipped overlap 11.330 vs full 11.331 tok/s (~0%) | `spec/splash-overlap-expert-wait/implementation_notes.md:7-9,50-58` |
| Deeper lookahead chain | KILL | MEASURED: slower when depth >1; +25 ms/cycle GPU before REUSE_DOWN | `spec/splash-overlap-audit/report.md:45`; `spec/splash-overlap-expert-wait/implementation_notes.md:49,71` |
| Free-rider branches (extra verify candidates) | KILL | GUESS/DERIVED: central ~0%, best +4%, cannot reach 25 | `spec/splash-overlap-audit/report.md:59-71`; `spec/ideas-25tps/README.md:30` |
| Host planning before first read (D1) | KILL | MEASURED: pre-read host staging 0.18 ms/cycle ≪ 6.2 ms (5%) gate | `spec/splash-gpu-step-diet/implementation_notes.md:20`; `spec/splash-overlap-expert-wait/implementation_notes.md:57,67` |
| Long-context / attention overlap | KILL | MEASURED: ≤1.2%; provisional lookahead = current 1-layer | `spec/ideas-25tps/README.md:38` |
| **drafter / verify** ||||
| Drafter fine-tune x4 (T5/T5b/ft3/ft4) | KILL | MEASURED: T5 −0.26% held-out (held-out CE 3.067→3.122); ft3 +0.8% vs +15% gate; ft4 −0.1% vs +5%; 200k-token dump still flat | `spec/splash-drafter-postmortem/evidence/postmortem.md:7-10`; `spec/splash-drafter-ft3/evidence/result.md:3`; `spec/splash-drafter-ft4/evidence/result.md:1,7-11`; `spec/splash-drafter-whatswrong/implementation_notes.md` |
| Drafter-data-200k collection | DONE (dataset only) | MEASURED: 200,398 tokens, 5.8 GB, 5h10m — no speed gain from training it | `spec/splash-drafter-data-200k/evidence/collect.md` |
| Draft presence-penalty match | KILL | MEASURED: acceptance 73.3 vs 75.4%; single-turn 14.60 vs 14.48 inside spread; README "measured negative online" | `spec/splash-sampled-tgs/evidence/draft-penalties2-ab.md:4-13`; `spec/splash-sampled-tgs/implementation_notes.md:202-211`; `spec/ideas-25tps/README.md:23` |
| Draft temperature sharpening | KILL | MEASURED: moot — no knob; MATCH_SAMPLER already gives draft same temp/top-k/top-p/min-p | `spec/splash-sampled-tgs/evidence/agy-round1-verify.md:6-12` |
| Verify rows 6/8 (sampled) | KILL | MEASURED: medians 14.0 / 14.2 / 13.6, spread 0.8 — no win | `spec/splash-sampled-tgs/evidence/agy-round1-verify.md:30-34` |
| All-8 verify rows (sampled default) | KILL | MEASURED: 8.91/8.52 vs fixed2 13.44/13.36 (+53%); +70% bytes for +0.4–0.6 tok/cycle | `spec/splash-sampled-tgs/implementation_notes.md:33-42` |
| Adaptive sampled verify (kSampledMaxRows=4) | DONE | MEASURED: 14.24–14.90, 4-run median 14.71, 6-run 14.84 — shipped | `spec/splash-sampled-tgs/implementation_notes.md:70,86,105`; `spec/ideas-25tps/README.md:35` |
| verify-rows auto (all rows) exactness | KILL | MEASURED: first divergence vs target-only at output 108 (and 34 on repeat) | `spec/splash-dflash-50tps-100cache/implementation_notes.md:145,151-153` |
| DFlash 50 tok/s with 100% cache | KILL | DERIVED: T2–T5 117–122 tok/s are trace replays with hardcoded times; real 11.91 tok/s; 50 needs 84% byte cut | `spec/splash-dflash-50tps-100cache/implementation_notes.md:12-14,81`; `spec/splash-iq3-expert-prefetch-50tps/handover.md:54,162` |
| Predictor admission into DFlash | KILL | MEASURED: 12.111 greedy / 12.852 sampled vs 13.825 / 15.766 baseline; hit 81.57%; 143.61 GB reads vs 116.59 | `spec/splash-dflash-50tps-100cache/implementation_notes.md:139-140` |
| Target-only decode as speed direction | KILL | MEASURED: 9.2849 vs DFlash 10.7762 tok/s | `spec/splash-iq3-sustained-42-47tps/implementation_notes.md:1439-1445` |
| QFN MTP drafter at 25 tok/s | KILL | MEASURED: best 20.26 tok/s short screen, inconsistent (2.8 @1 tok, 19.1 @9, 6.8 @2,050); typical 14.6–18.8; 16.65–18.9 GB; sampled not exact | `spec/splash-qfn-mtp-25tps/implementation_notes.md:295-301,361-369,372-380` |
| MTP cache +1 GB / 1-lane staging / overlap | KILL | MEASURED: 7 GiB cache +~1 tok/s at 18.35 GB; 1-lane 16.7 vs 15.7; overlap 17.09 vs serial 16.07 | `spec/splash-qfn-mtp-25tps/implementation_notes.md:308-320` |
| MTP 5 GiB memory saving | KILL | MEASURED/DERIVED: no completed 1,000-token rate; varied prose 4.73/15.61/5.85 tok/s; zstd 1.79–10.42% only; Q2/Q4 unmeasured | `spec/splash-mtp-memory-lifetime/handover.md:18,26-27,35` |
| Shared variable-size cross-layout arena | PARTIAL | MEASURED/DERIVED: offline replay only (5.8 GB two-queue 11.008 vs 7.296 GB fixed 11.478 GB missed payload); allocator not implemented | `spec/splash-shared-expert-cache-efficiency/implementation_notes.md`; `spec/splash-mtp-memory-lifetime/handover.md:26` |
| Self-draft resident phase 2 | KILL | MEASURED: 12–21% of routes missing per block, median MoE error 9–17%, 0/180 tokens fully resident | `spec/ideas-25tps/README.md:9` |
| Self-draft phase 1 probe | PARTIAL | NOT RUN — all 5 tasks unchecked | `spec/splash-self-draft-resident/tasks.md:1-5` |
| Resident-only drafting (25tps A2) | KILL | GUESS: needs ≥80% drafter routes resident; phase-2 KILL above | `spec/splash-25tps-research-r2/report.md:22-31` |
| Two-branch tree verify (25tps A3) | KILL | GUESS/DERIVED: ~16 tok/s; union bytes +30% ⇒ 143 ms cycle, raises bytes faster than τ | `spec/splash-25tps-research-r2/report.md:33-37,44` |
| **GPU / kernel / memory** ||||
| GPU-step-diet (kernel/host breakdown) | KILL | MEASURED: 109 ms = 40 GPU + 68 host + 2.3 gap; dense fusion ≤4.6 ms, host round trips 5.8 ms (5.3%) | `spec/splash-gpu-step-diet/implementation_notes.md:3,10-20,36-42` |
| Dense kernel bandwidth rewrite | KILL | MEASURED: isolated q8 182–240 GB/s; 118 GB/s was profiler+contention artifact | `spec/ideas-25tps/README.md:19` |
| MOE_TILE c128 / b2 / b2_c128 | KILL | MEASURED: +0.4 / −1.7 / −2.5%, all inside spread | `spec/splash-gpu-step-diet/implementation_notes.md:41-42` |
| Non-MMA MoE tile (nm) | KILL | MEASURED: 0–23% slower with shared expert on; T8 +3.2% (6.16→6.36) but greedy identity FAILS, drift 4.98 ≫ 0.11 waiver | `spec/splash-moe-nonmma-decode/implementation_notes.md:7-9,85-92,100-115` |
| Middle-down resident Down staging | KILL | MEASURED: 14.22 vs 14.22 tok/s (+0.0%), GPU +9.06% slower, greedy identity FAIL at token 206 | `spec/splash-moe-nonmma-decode/implementation_notes.md:128-165` |
| COL / REG gpu3 flags | KILL | MEASURED: greedy multi-turn identity FAIL (COL, BOTH); drift 1.44 vs 0.11 waiver | `spec/splash-sampled-tgs/evidence/col-drift.md:7-11`; `spec/splash-sampled-tgs/evidence/gpu3-flags.md` |
| ROWFAST load kernel | KILL | MEASURED: 14.22 vs 14.25 medians, −0.03 inside spread | `spec/splash-sampled-tgs/evidence/rowfast-ab.md:16-18` |
| Token-embedding streaming | KILL | MEASURED: 12.63 vs 14.39 medians (n=2, outlier); −311 MB not reinvested in slots | `spec/splash-sampled-tgs/evidence/embstream-test.md` |
| Merge / seq host-step merging | KILL | MEASURED: spec-merge 10.63 vs 14.57 (−27%); f2m 8.72 vs 13.5 (−35%) | `spec/splash-sampled-tgs/evidence/merge-spec-ab.md:14-17`; `spec/splash-sampled-tgs/evidence/merge-seq-ab.md` |
| Host-step GPU awake (vs idle) | DONE | MEASURED: 14.74 vs 13.61 tok/s, outside spread — already shipped | `spec/splash-sampled-tgs/implementation_notes.md:219-222` |
| Memory trim (prefill arena / token embd / codebook) | DONE | MEASURED: −204 to −530 MB peak, hash-identical, tok/s inside noise; zstd 3.2% (expert bytes incompressible) | `spec/splash-sampled-tgs/evidence/memtrim-test.md`; `spec/splash-sampled-tgs/evidence/cand16-validation.md` (verdict); `spec/splash-memory-trim-r9/implementation_notes.md` |
| Decode arena growth (D23/I1) | KILL | MEASURED: +0.39 tok/s inside spread, peak +1.8 GB; non-destructive +3–4.5% but user rejected +0.9 GB trade; 72 T04 final KILL | `spec/splash-sampled-tgs/implementation_notes.md:92-105,164-177`; `spec/ideas-25tps/72-sixteen-live-tests/tasks.md` (T04) |
| PLE gather off path (D30) | KILL | MEASURED: hit +5 pt, stage −9.3%, tok/s 9.095 vs 9.055 (−0.11, spread 0.80) — 72 T07 final KILL | `spec/ideas-25tps/72-sixteen-live-tests/tasks.md` (T07) |
| Unused decode lanes (D05) | KILL | MEASURED: engine already defaults to 1 lane; 2 lanes −0.205 tok/s inside spread — 72 T06 | `spec/ideas-25tps/72-sixteen-live-tests/tasks.md` (T06) |
| SSD ceiling re-measure (D19) | KILL | MEASURED: 6.47/6.70/6.69 GB/s < 6.875 gate — 72 T05 final KILL | `spec/ideas-25tps/72-sixteen-live-tests/tasks.md` (T05) |
| 25 sampled tok/s at ≤16 GB | KILL | MEASURED/DERIVED: clairvoyant ceiling 24.68 tok/s greedy at 16 GB (perfect prefetch + Belady); sampled acceptance lower | `spec/splash-sampled-tgs/implementation_notes.md:251-252` |
| **shipping wins (do not re-propose)** ||||
| splash-chat stack/adaptive wiring | DONE | MEASURED: 17.7 vs 15.4 tok/s (+15%), ranges non-overlapping | `spec/splash-chat-ab/evidence/ab.md:13-16`; `spec/splash-chat-stack-wire/implementation_notes.md` |
| Wrapper audit / drafter critical path / missing-33ms | DONE | MEASURED: 0.4 ms/token; 2.2 ms/cycle (1.5%); no hidden bucket, launch ≈5 ms | `spec/ideas-25tps/README.md:10,16,24` |

Notes:
1. Biggest cross-folder killer: 100% cache hits do not raise tok/s (15.53 @75% vs 15.24 @100%, `t1-runtime-audit.md:53-56`); decode is GPU/host bound, not SSD-bound (`iq3-cache-split:246-258`).
2. The 99%/50/42 tok/s claims in `expert-cache-99-research`, `expert-cache-large-scale-99`, `dflash-50tps-100cache` are oracle/synthetic replays; their own notes disclaim them (`dflash impl:12-14`).
3. Memory: every "fast" config above is 15.7–18.9 GB, far over the 10.7 GB cap; no idea here raises tok/s at that cap.
4. Exactness kills: nm tile, middle-down, COL/BOTH, verify-rows-auto, fixed3 — all diverge on near-ties with drift 1.4–5.0 vs 0.11 waiver.
5. Dead-list cross-checks done: `README.md`, `SIXTY_SHORTLIST.md`, `72 tasks.md`, `67-decode-2x/`, `FACTS.md` (NOT FOUND in repo). Re-proposals here name the new number.
6. Skipped prefill/TTFT-only items: P10/P12/P29, exact-end-resume, keep-lane, multi-turn idle replay.
7. Conflicts: `ssd-read-ceiling` ceiling 4.25 GB/s (2026-11-05) vs 72 T05 6.69 GB/s — both below their gates; `iq3-cache-split` claims 70% live hit vs `README` 75% at slightly different arenas.
8. NOT FOUND: `FACTS.md`; empty `self-draft-resident/implementation_notes.md`; `drafter-refine/implementation_notes.md` has no verdict.
