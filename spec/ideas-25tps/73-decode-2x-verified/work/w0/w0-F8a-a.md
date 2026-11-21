Sources read in full: `README.md` (1–40), `NEXT-QUEUE.md` (1–20), every `implementation_notes.md` in 01–40, plus `18/feasibility.md`, `21/report.md`, `23/report.md`, `26/out/h1–h4.md`, `22/evidence/curve.tsv`, `32/evidence/v1/summary.txt` (via notes), `40/spec.md`, `40/tasks.md`.

**Table A — README idea queue (01–23)**

| idea (short) | verdict | the number that killed it | source path:line |
|---|---|---|---|
| R01 gpu-step-diet (dense/MoE kernel rewrite to 85% peak) | PARTIAL (dense sub-idea KILL by R19) | q8_0 118 GB/s (43% peak), q6k 131 GB/s (48%); ~−6 ms/cycle (~+4%) est; MoE ~18 ms/cycle unmeasured. R19: isolated q80 already 182–240 GB/s, 118 was profiler+contention artifact | README.md:5; README.md:22; 19-dense-kernel-bandwidth/implementation_notes.md:6-8,16-17 |
| R02 prompt-lookup-codrafter | KILL | copied token right ~45% vs drafter 90%; best switch policy +0.03% tau; worst −6.2% | README.md:6; 23-prompt-lookup-offline/report.md:22-26,32,37 |
| R03 expert-aware-candidates (residency-aware re-rank) | PARTIAL (spec only; no live result on disk; carried to spec 73) | target −25% bytes/token at ≤−5% tau → ~+10%; acceptance gate ≥+8% tg/s ABAB, never run | README.md:7; NEXT-QUEUE.md:16; 03-expert-aware-candidates/spec.md:5,13 |
| R04 self-draft-phase2 | KILL | 12–21% routes missing per block; median MoE output error 9–17% per block over 48 blocks; 0/180 tokens fully resident | README.md:9; 26-haiku-idea-sweep/out/h4-literature.md:84-88 |
| R05 shadow-routing-prefetch | KILL | routing agreement 79–88% (<85% gate in early layers); token-table prefetch (R11) then showed 0 tg/s | README.md:8 |
| R06 wrapper-overhead-audit | DONE | wrapper gap 0.4 ms/token (MEASURED); engine 15.85, HTTP 15.75, chat 15.9 tok/s medians; needed +1.5 tok/s | README.md:10; 06-wrapper-overhead-audit/implementation_notes.md:12,18-21,29 |
| R07 layer-aware-eviction | KILL | no gain vs LRU in sim 17: 75.0% both (layer scope), −0.4 pt global | README.md:11; 17-cache-policy-simulator/implementation_notes.md:23,29 |
| R08 hot-core-layout (co-locate co-used experts) | PARTIAL (spec only; microbench gate not run) | effective read 1.65 GB/s vs 4.4 GB/s ceiling; gate ≥20% microbench then ≥+8% tg/s; no result | README.md:12; 08-hot-core-layout/spec.md:3-12; NEXT-QUEUE.md:10 |
| R09 margin-aware-overprefetch | KILL | 61% wrong at margin<0.01 vs 11% at ≥0.3, but +20% bytes and no tg/s (A 13.5–19.8 vs B 14.0–19.1, confounded limit 8 vs 10) | README.md:13 |
| R10 demand-priority-reads | KILL (README/NEXT-QUEUE still list open; spec result supersedes) | demand p50 967 µs (on) vs 1436 µs (off); head-of-line is the in-flight wait, not queue order; acceptance (−20% p50, +4% tg/s) unattainable under restrictions | README.md:14; NEXT-QUEUE.md:7; 10-demand-priority-reads/implementation_notes.md:20-21,28,34-42 |
| R11 token-table-prefetch | KILL | precision 70–90% all layers, but ABAB off 17.1–17.6/18.8–19.9 vs on 16.1–17.3/18.6–20.9 → 0 gain | README.md:15 |
| R12 drafter-critical-path | DONE | CPU tail 2.2 ms/cycle (1.5%); drafting runs inside GPU window; gap is GPU-side | README.md:16 |
| R13 wavefront-verify | KILL | 0.4–1.9 ms/cycle (≤2%); ceiling 3 layers = 6.3 ms = 6.3%; gate ≥15% FAIL; reads shared per layer, so a rejected guess cannot cancel them | README.md:17; 13-wavefront-verify/implementation_notes.md:20-26 |
| R14 idle-turn-prefetch | KILL | hot pins lose 7.5 pt in sim 17 | README.md:18; 17-cache-policy-simulator/implementation_notes.md:30 |
| R15 cpu-experts-on-arrival | PARTIAL (spec only; two required measurements R1 not on disk) | est −10–15 ms/step; gate ≤0.5 ms/expert/token and ≥+8% tg/s; no measurement found | README.md:19; 15-cpu-experts-on-arrival/spec.md:6,11-14; NEXT-QUEUE.md:9 |
| R16 elastic-kv-budget | KILL | +300 MB slots → +0.9 pt only (75.0→75.9%) | README.md:20; 17-cache-policy-simulator/implementation_notes.md:33 |
| R17 cache-policy-simulator | DONE | LRU 75.0%, Belady 87.6% (+12.6 pt ceiling); LFU 53.5%, hot-pin 67.5%/51.5%, layer-aware = LRU | README.md:21; 17-cache-policy-simulator/implementation_notes.md:21-31 |
| R18 ane-drafter | KILL (README/NEXT-QUEUE still list open +6% est) | HARD NO-GO: net −3% to −8% tg/s; ANE backbone 4.5 ms vs GPU 1.2–1.5 ms; cycle 127.4 vs 123.4 ms → 14.75 vs 15.23 tok/s | 18-ane-drafter/feasibility.md:25-36,183-188,255-258; README.md:27; NEXT-QUEUE.md:15 |
| R19 dense-kernel-bandwidth | KILL | q80 microbench 182–240 GB/s (67–88% of peak); "118 GB/s" was per-dispatch timestamp + contention; cost is ~168 q80 dispatches/cycle → fusion, not faster kernels | README.md:22; 19-dense-kernel-bandwidth/implementation_notes.md:6-8,11-17 |
| R20 missing-33ms | DONE | cycle 100.13 ms = kernels 38.33 + SSD wait 50.03 + signal 3.53 + encode 1.30 + other 7.48; no hidden bucket; launch plumbing ~5 ms (5%); staging→arena is a GPU kernel | README.md:24; 13-wavefront-verify/implementation_notes.md:9-11; 20-missing-33ms/spec.md:3-5 |
| R21 drafter-sampler-alignment | KILL | aligned q tau 2.4697→2.4841 = +0.6% (target +10%); presence penalty online acc 0.550→0.508 (negative); dynamic theta tau falls 2.484→2.349; bonus seed +0.1% | README.md:23; 21-drafter-sampler-alignment/report.md:13-15,24,34-46 |
| R22 cache-size-curve | DONE (projection; all arms exceed 10.7 GB) | +2.3 GB→81.1% hit (24.6→28.0 tok/s, +14%); +4.7→85.9% (+28%); +6.99→89.5% (+41%) | README.md:25; 22-cache-size-curve/evidence/curve.tsv:3-5; 22-cache-size-curve/implementation_notes.md:6-7 |
| R23 prompt-lookup-offline | DONE (kills R02) | best switch +0.03% tau (n2,L≥8), worst −6.2% (n2,L≥2); copy-right 45% vs DFlash 90% | README.md:26; 23-prompt-lookup-offline/report.md:22-26,32,37 |

**Table B — README dead list (lines 28–30) + Sweep r40/26 (lines 34–40)**

| idea (short) | verdict | the number that killed it | source path:line |
|---|---|---|---|
| deeper lookahead chain | KILL | dead list; literature sweep: depth >1 already measured slower, "expected gain ~0" | README.md:28; 26-haiku-idea-sweep/out/h4-literature.md:73-76 |
| reader count (SSD_READERS/AHEAD_READERS) | KILL | dead list; 10 notes "reader count already ruled out"; AHEAD_READERS=8 gave −4.6% in ssd-fill-gaps | README.md:28; 10-demand-priority-reads/implementation_notes.md:38; 35-late-prediction-rescue/implementation_notes.md:62-63 |
| zstd (expert-read compression) | KILL | dead list, no number recorded | README.md:28 |
| KQuant (requantisation) | KILL | dead list, no number recorded | README.md:28 |
| drafter fine-tune ×4 | KILL | dead list; spec 73 forbids any drafter retraining | README.md:28; 73-decode-2x-verified/spec.md:19 |
| Markov expert predictor | KILL | 79% recall only at 128 candidates | README.md:28-29 |
| unconditional tree verify | KILL | dead list, no number recorded | README.md:29 |
| free-rider branches | KILL | +1–5% (below gate) | README.md:29 |
| page-cache double-copy | KILL | engine already uses F_NOCACHE (ExpertStore.cpp:270) | README.md:30; 31-direct-arena-reads/implementation_notes.md:29 |
| verify-row truncation beyond production cap | KILL | production already caps sampled verify at 4 rows (kSampledMaxRows=4); trace S3 shows 0% further gain; K=2 loses tau | README.md:35; 27-sim-row-ideas/implementation_notes.md:61-66 |
| speculative admission isolation | KILL | −3 to −13.5% (later-row experts reused); sim: hit −7 to −11 pt, MB/cycle +9–44% | README.md:36; 27-sim-row-ideas/implementation_notes.md:48-50,67-69 |
| draft-guided retention / drafter-lookahead ARC admission | KILL | oracle (1-cycle) ceiling +3.5% calibrated (+4.9% spec formula), below +5% gate | README.md:37; 27-sim-row-ideas/implementation_notes.md:51-52,70-73; 26-haiku-idea-sweep/out/h4-literature.md:25-47 |
| long-context / attention overlap | KILL | ≤1.2% at 8k (1.2 ms of 100 ms); 4.8% only at 32k | README.md:38; 26-haiku-idea-sweep/out/h3-long-context.md:33-40,62-67 |
| provisional lookahead (h2 = current 1-layer lookahead) | KILL | = current 1-layer lookahead, no gain | README.md:38; 26-haiku-idea-sweep/out/h2-host-gpu.md:25-44 |
| 28 per-layer slots (fixed total memory) | PARTIAL (kept as stackable minor; gate FAIL as standalone) | held-out +2.2% est vs +5% gate (needs MB ratio ≤0.9048; greedy reaches 0.9577) | README.md:40; 28-per-layer-slots/implementation_notes.md:45-52 |

**Table C — NEXT-QUEUE unique items (not in README)**

| idea (short) | verdict | the number that killed it | source path:line |
|---|---|---|---|
| NQ0 RECONCILE cycle ledger | DONE | 15.29 tg/s traced vs 15.48 untraced; tau 1.88–1.95 (vs quoted 2.46); closure to 0.03 ms; cycle 112–127 ms | NEXT-QUEUE.md:6; 29-cycle-reconcile/implementation_notes.md:18-25; 30-verify-rows-sweep/evidence/summary-per-run.txt:1,8 |
| NQ2 cache-aware candidate rescoring (resident near-tie words) | PARTIAL (pending; needs model + accept test on rescored q; overlaps R03/h4-I1) | est ~+7%; no live number on disk | NEXT-QUEUE.md:8 |
| NQ5a direct-to-Metal preadv (MoEShift) | KILL (offline audit) | staging→arena is a GPU repack for EVERY format (no layout identity); preadv into arena impossible: bytes differ, tile-major scatter ≫ IOV_MAX (1024), F_NOCACHE page alignment lost | NEXT-QUEUE.md:12; 31-direct-arena-reads/implementation_notes.md:24-42 |
| NQ5b GPU-side MTLSharedEvent waits | PARTIAL (no result found) | would target signal 3.53 ms + spin/idle; no spec folder or measurement on disk | NEXT-QUEUE.md:13; 13-wavefront-verify/implementation_notes.md:9 |
| NQ5c gate/up start before down arrives | PARTIAL (no result found) | est ~3–5 ms/cycle GUESS; no measurement on disk | NEXT-QUEUE.md:14 |
| NQ6 ANE drafter | KILL | see R18: −3% to −8% tg/s | NEXT-QUEUE.md:15; 18-ane-drafter/feasibility.md:25-36 |
| NQ7 expert-aware candidates | PARTIAL | see R03 | NEXT-QUEUE.md:16; 03-expert-aware-candidates/spec.md:5 |
| drafter reveal-and-refine training | KILL (rule) | no drafter retraining allowed | NEXT-QUEUE.md:18; 73-decode-2x-verified/spec.md:19 |

**Table D — folders 24–40 (incl. 26 sweep outputs)**

| idea (short) | verdict | the number that killed it | source path:line |
|---|---|---|---|
| 24 GGUF tensor table / requant projections | DONE (memory audit, no standalone tg/s claim) | routed experts 46.84 GiB, dense 4.43 GiB, PLE 26.82 GiB; q6_K→q5_K −0.61 GiB, →q4_K −1.19 GiB | 24-memory-overhead-audit/implementation_notes.md:5-12,21-23 |
| 25 PLE read path | DONE (audit, 0 speedup claimed) | PLE streams 27,465 MiB from file, row cache 23 MiB; no PLE-tagged timing in trace | 25-ple-read-path/implementation_notes.md:5-8 |
| 26-h1 trim every-32nd full verify | KILL | ≤1 extra SSD wait (≤50 ms)/32 cycles = ≤1.6 ms/cycle = ≤+1.6%, below run-to-run spread | 26-haiku-idea-sweep/out/h1-traces.md:53-59 |
| 26-h1 price verify rows by predicted NEW experts | PARTIAL (deferred, no result) | proxy = dead Markov/token-table family (79% recall); drop if precision <80% | 26-haiku-idea-sweep/out/h1-traces.md:62-70 |
| 26-h1 pin recurring 45% (hot pins) | KILL (dup R14) | lose 7.5 pt in sim | 26-haiku-idea-sweep/out/h1-traces.md:73 |
| 26-h1 skip unverified rows' reads | KILL | engine already does it (moe.metal:167-200) | 26-haiku-idea-sweep/out/h1-traces.md:74; 33-resident-row-gate/implementation_notes.md:18-20 |
| 26-h1 shorter fixed verify block | KILL | auto budget already does it; fixed shorter loses tau | 26-haiku-idea-sweep/out/h1-traces.md:75; 21-drafter-sampler-alignment/report.md:38-40 |
| 26-h2 provisional-output lookahead in SSD wait | PARTIAL (needs model; close to dead R04/R13) | +5–10% GUESS (engine bound +34% at perfect 1-layer); kill if recall <0.7 or precision <0.8 | 26-haiku-idea-sweep/out/h2-host-gpu.md:25-44 |
| 26-h2 per-expert completion signal in demand wait | PARTIAL (needs per-piece timestamps) | GUESS 1–3 ms/cycle; NO-GO if arrival gap <0.2 ms, GO if ≥0.5 ms | 26-haiku-idea-sweep/out/h2-host-gpu.md:46-59 |
| 26-h2 in-window down for resident experts (staged tile) | KILL | REG A/B 14.67 vs 14.32 tok/s (noise); upper bound 0.9–1.9 ms/cycle; KILL unless provisional lookahead needs it | 26-haiku-idea-sweep/out/h2-host-gpu.md:61-66 |
| 26-h2 shared expert in the window | KILL | NO-GO, residual 1–2 ms; shared tiles already resident=1 | 26-haiku-idea-sweep/out/h2-host-gpu.md:69-70 |
| 26-h2 overlap vs full execution | KILL (flat) | T7.3ae 11.33 vs 11.12–11.55; qfn 17.09 vs ~16.75 (+2%) | 26-haiku-idea-sweep/out/h2-host-gpu.md:71 |
| 26-h2 spin removal | KILL | arithmetic ~0 ms | 26-haiku-idea-sweep/out/h2-host-gpu.md:74-75 |
| 26-h2 faster dense kernels while SSD-bound | KILL (dup R19) | GPU idle-waiting; GPU −20% = −7 ms wall | 26-haiku-idea-sweep/out/h2-host-gpu.md:76-77 |
| 26-h3 cross-turn exact prefix restore | SKIP (TTFT-only) | tg/s gain = 0 by construction | 26-haiku-idea-sweep/out/h3-long-context.md:47-60 |
| 26-h4 confidence-truncated verify block | KILL (dup verify-cap row) | net near zero: ~−5% tau on truncated cycles offsets ~+2–3% bytes saved | 26-haiku-idea-sweep/out/h4-literature.md:49-67 |
| 26-h4 draft-stage prefetch depth cutoff / adaptive draft length | KILL (dups deeper-lookahead + truncation) | depth >1 measured slower, expected gain ~0; shorter draft saves no SSD bytes unless verify shrinks | 26-haiku-idea-sweep/out/h4-literature.md:69-82 |
| 26-h4 resident trained draft expert | KILL (dup R04) | 12–21% routes missing; +2.3 GB cache worth +14% | 26-haiku-idea-sweep/out/h4-literature.md:84-88 |
| 26-h4 quantised draft model for expert prediction | KILL (dup drafter fine-tune) | second model copy, memory-growth violation | 26-haiku-idea-sweep/out/h4-literature.md:89-90 |
| 26-h4 learned ML cache policy (FlashMoE) | KILL | claimed +51% hit conflicts with measured LFU/hot-pin = LRU or worse | 26-haiku-idea-sweep/out/h4-literature.md:91-92 |
| 27-A verify truncation K=3 | CONDITIONAL→KILL (live block already 3 rows) | S8 +12.6% calibrated, but S3 (demand rows 0..2) 0%; K=2 always loses; trace shows verify_rows=[3] in 467/468 cycles | 27-sim-row-ideas/implementation_notes.md:61-66,10-16 |
| 30 more verify rows / sampled cap | KILL (cap non-binding; `all` kills) | `all`: cycle 237 vs 112 ms, tau 2.38 vs 1.93, tg/s 9.02 vs 14.63; cap 3–8 leaves rows/cyc 2.18–2.32; prod spread 14.00–14.63 | 30-verify-rows-sweep/implementation_notes.md:17-22; 30-verify-rows-sweep/evidence/summary-per-run.txt:1,6,8 |
| 32-V1 fixed3 vs auto (4 ABAB pairs) | KILL | prod 14.26 vs fixed3 13.37 tok/s (−6.3%, non-overlapping); tau 1.908→2.024 (+6%); cycle 112.5→133.6 ms (+21); MB/cyc 184→234 (+27%) | 32-agy-r42-verify/implementation_notes.md:18-24 |
| 32-V2 reroute drafts to resident experts | NO-GO (offline evidence insufficient) | 87.1% of demand misses are draft-row-only experts, but no candidate logits/margins, no accept flags, no decision-point residency → acceptance loss unestimable | 32-agy-r42-verify/implementation_notes.md:9-13 |
| 33 resident-row gate (admit only fully-resident rows) | KILL | exact, but token table recall .28–.40 (layers 0–2 only); full row resident in 5/43 eligible cycles at L=0, 0 at L≥1; oracle tau ceiling +0.057 (+2.9%) <+5% gate; ~−1.7% with host split | 33-resident-row-gate/implementation_notes.md:141-151,62-67,103-118 |
| 34 memory split (draft codebook int8 + slot table) | KILL | gate −250 MB footprint; achievable −79 MB (C1 already default ON); tg/s i8 −1.5%, split −0.8% (inside spread); split footprint −15.3 MB | 34-memory-split/implementation_notes.md:23-40 |
| 35 late-prediction rescue (submit earlier / reorder) | KILL | early-submit ceiling ≤3 ms/cycle EST (break-even needs delta ≥0.16–0.24 ms, unmeasured); reorder unscored; device at 4.26 GB/s ceiling; no lever ≥5 ms/cycle | 35-late-prediction-rescue/implementation_notes.md:53-73 |
| 36-a move early.want spec submit before deferred wait | GO-conditional (PARTIAL: only ceiling proven) | ceiling 8.22 ms/cycle (≤~7% of 110 ms, ~+0.9 tok/s if fully realised); device saturated inside waits, realistic share unknown | 36-late-read-trace/implementation_notes.md:17,23-24 |
| 36-b consumed-first reorder in a batch | KILL | oracle 1.72 ms/cycle; real confidence −1.01 ms (worse) | 36-late-read-trace/implementation_notes.md:18 |
| 36-c drop spec reads below confidence threshold | KILL | best net −0.46 ms/cycle (T=0.05); T=0.10 net −12.0; confidence does not separate consumed | 36-late-read-trace/implementation_notes.md:19 |
| 37 Hawkeye + batch-protection eviction | KILL | gate +2.5 pt on BOTH traces: +2.53 (b0 PASS), +2.49 (trace1k FAIL by 0.01 pt); vs live-equivalent baseline (engine already protects current batch) real gain +0.43/+0.51 pt ≈ <1% tg/s | 37-cache-hit-rate/implementation_notes.md:62-67,86-91 |
| 38 precise prefetch scorer (logistic) | KILL | ABAB: base 16.04 vs lr th.35 15.53 (−3.2%), th.25 15.61 (−2.7%); no-wait hit 86.5% unchanged; MB/token 212.8→208.0; LRFU half-life 400/1200 and scorer th .10/.15 flat | 38-precise-prefetch-95/implementation_notes.md:42-63 |
| 38 eviction next-use predictors (prefill-topic / co-activation / hazard / decayed freq) | KILL (as path to 95%; co-activation kept as +0.6 pt minor) | prefill-topic WORSE −1.3/−0.9 pt; co-activation +0.63/+0.85 pt; hazard best +0.25/+0.43; decayed freq 79.4% at a=.03 but live LRFU flat; Belady 87.5 unreachable | 38-precise-prefetch-95/implementation_notes.md:7-15,49-63; 40-agy-offline-sims/spec.md:7-21 |
| 39 submit before deferred wait (SPLASH_EARLY_SPEC_SUBMIT) | KILL | ABAB 3×3: base 15.23 vs early 15.15 tok/s (−0.5%), ranges overlap, memory flat 14.476 GB | 39-submit-before-deferred-wait/implementation_notes.md:17-18 |
| 40 agy offline sims S1–S6 | PARTIAL — no in-repo result; tasks S1–S3 unchecked; S3/S5/S6 NOT FOUND | S1/S2/S4 results exist only folded into spec 38 (numbers above); S5 cross-layer pooling and S6 multi-turn prefill isolation: no committed result found | 40-agy-offline-sims/tasks.md:1-3; 40-agy-offline-sims/spec.md:5-30; 38-precise-prefetch-95/implementation_notes.md:7-15 |

Notes (conflicts / NOT FOUND):
1. R18 ANE: README:27 and NEXT-QUEUE.md:15 still list it open at +6% est; `18/feasibility.md:25-36` kills it HARD NO-GO. Resolved: KILL.
2. R10 demand-priority: README:14 and NEXT-QUEUE.md:7 still list open at +4–5%; `10/implementation_notes.md:32-42` kills it. Resolved: KILL.
3. 01 vs 19 are the same dense-kernel lever; 19's 182–240 GB/s measurement supersedes 01's +4% estimate. 26-h2:76-77 agrees (GPU idle-waiting).
4. R22 cache-size gains (+14% to +41%) require +2.3 to +7 GB, all above the 10.7 GB cap; DONE as a projection only.
5. 40 S5 (cross-layer pooling) and S6 (multi-turn prefill isolation): result files NOT FOUND in repo (scratch-only, tasks unchecked).
6. Most numbers above are from older configs (~17.7 tok/s era, 9200M EXPM); the box drifted — 06:24 (15.9 chat), 10:57 (14.9), 30:1 (14.63 prod). No F8a number was re-measured at the shipped 10.7 GB / 12.19 tok/s config.
7. 26-h3 prefix restore omitted as TTFT-only; folders 41+ (F8b) outside this assignment's 01–40 range.
