Sources: README = `spec/ideas-25tps/README.md`; NQ = `spec/ideas-25tps/NEXT-QUEUE.md`; all other paths relative to `spec/ideas-25tps/`. Labels inline: MEASURED (on-disk run/sim), DERIVED (arithmetic), GUESS.

| idea (short) | verdict | the number that killed it | source path:line |
|---|---|---|---|
| 01 gpu-step-diet | PARTIAL | no kill on disk; ~+4% est (GUESS), q8_0 118 GB/s (MEASURED, old config) | README.md:5 |
| 02 prompt-lookup-codrafter | KILL | best switch tau +0.03% (MEASURED); copied token right 45% vs DFlash 90% | 23-prompt-lookup-offline/report.md:26,32,37; README.md:6 |
| 03 expert-aware-candidates | PARTIAL | no kill on disk; ~+10% est (GUESS) | README.md:7; NQ:16 |
| 04 self-draft-phase2 | KILL | MoE output error 9–17% per block; 0/180 tokens fully resident (MEASURED) | README.md:9 |
| 05 shadow-routing-prefetch | KILL | routing agreement 79–88% <85% gate; token-table prefetch null | README.md:8; 26-haiku-idea-sweep/out/h4-literature.md:73-76 |
| 06 wrapper-overhead-audit | DONE | wrapper gap 0.4 ms/token (MEASURED) vs ~6 ms/token bar | 06-wrapper-overhead-audit/implementation_notes.md:18,21,29 |
| 07 layer-aware-eviction | KILL | layer-aware = LRU, −0.4 pt global (MEASURED sim) | 17-cache-policy-simulator/implementation_notes.md:23,29 |
| 08 hot-core-layout | PARTIAL | no kill on disk; ~+15% est (GUESS), disk µbench gate unrun | README.md:12; NQ:10 |
| 09 margin-aware-overprefetch | KILL | +20% bytes, A 13.5–19.8 vs B 14.0–19.1 tok/s (MEASURED) | README.md:13 |
| 10 demand-priority-reads | KILL | demand already admitted first + cancel-on-pass; bypass needs memory; p50 967 µs on vs 1436 µs off | 10-demand-priority-reads/implementation_notes.md:34-42; 10-demand-priority-reads/tasks.md:3 |
| 11 token-table-prefetch | KILL | ABAB off 17.1–17.6/18.8–19.9 vs on 16.1–17.3/18.6–20.9 (MEASURED) | README.md:15 |
| 12 drafter-critical-path | DONE | CPU tail 2.2 ms/cycle (1.5%); drafting inside GPU window | README.md:16 |
| 13 wavefront-verify | KILL | 0.4–1.9%/cycle, hard ceiling 6.3% <15% gate (MEASURED sim) | 13-wavefront-verify/implementation_notes.md:20-26; 13-wavefront-verify/tasks.md:4 |
| 14 idle-turn-prefetch | KILL | hot pins lose 7.5 pt; +300 MB slots → +0.9 pt (MEASURED sim) | 17-cache-policy-simulator/implementation_notes.md:30,33 |
| 15 cpu-experts-on-arrival | PARTIAL | gate ≤0.5 ms/expert/token + ≥+8% never measured | NQ:9; README.md:19; 70-sixteen-at-10gb/spec.md:85 |
| 16 elastic-kv-budget | KILL | +300 MB → +0.9 pt (MEASURED sim) | 17-cache-policy-simulator/implementation_notes.md:33 |
| 17 cache-policy-simulator | DONE | LRU 75.0%, Belady 87.6% (+12.6 pt ceiling); no policy captures it | 17-cache-policy-simulator/implementation_notes.md:21-31 |
| 18 ane-drafter | KILL | ANE backbone 4.5 ms vs GPU 1.2–1.5 ms; −3% to −8% tg/s (GUESS), HARD NO-GO | 18-ane-drafter/feasibility.md:25-36,186-188,258 |
| 19 dense-kernel-bandwidth | KILL | q80 already 182–240 GB/s; pf2 0% (0.0382/0.0382 ms); real cost 168 dispatches/cycle | 19-dense-kernel-bandwidth/implementation_notes.md:3-17 |
| 20 missing-33ms | DONE | 100 ms cycle: kernels 38.3, SSD 50.0, signal 3.5, encode 1.3, other 7.5; launch plumbing ~5 ms | README.md:24; 13-wavefront-verify/implementation_notes.md:9 |
| 21 drafter-sampler-alignment | KILL | aligned q tau +0.6% vs +10% target; online penalties 0.550→0.508 | 21-drafter-sampler-alignment/report.md:7,13,24 |
| 22 cache-size-curve | DONE | +2.3 GB→+14%, +4.7→+28%, +7→+41% (DERIVED projections, not candidate) | 22-cache-size-curve/implementation_notes.md:6; README.md:25 |
| 23 prompt-lookup-offline | DONE | kills 02: best switch +0.03% (MEASURED) | 23-prompt-lookup-offline/report.md:26,37 |
| verify truncation (27 A / r40) | KILL | production already caps sampled verify at 4 rows (kSampledMaxRows=4); S3 trace +0.0% further | README.md:35; 27-sim-row-ideas/implementation_notes.md:54,61-66 |
| speculative admission isolation (27 B) | KILL | −3 to −13.5% tg/s; hit −7 to −11 pt, MB +9–44% (MEASURED sim) | README.md:36; 27-sim-row-ideas/implementation_notes.md:48-49,67-69 |
| draft-guided retention (27 C) | KILL | oracle ceiling +3.5% < +5% gate (MEASURED sim) | README.md:37; 27-sim-row-ideas/implementation_notes.md:51,70-73 |
| long-context/attention overlap (26 h3) | KILL | ≤1.2%; context-growing GPU read ceiling ~1% at 8k (DERIVED) | README.md:38; 26-haiku-idea-sweep/out/h3-long-context.md:6-8 |
| provisional lookahead in wait window (26 h2) | KILL | = current 1-layer lookahead; GUESS +5–10%, needs logged recall ≥0.7/prec ≥0.8 (unrun) | README.md:38; 26-haiku-idea-sweep/out/h2-host-gpu.md:25-44 |
| cache-aware candidate rescoring / residency-biased drafter (32 V2, 44, 70 D14) | KILL | NO-GO offline: required fields absent from every trace; upper bound ≤~2% | 32-agy-r42-verify/implementation_notes.md:12-13; 26-haiku-idea-sweep/out/h4-literature.md:25-47 |
| fixed3 verify / more verify rows (30, 32 V1) | KILL | fixed3 13.37 vs prod 14.26 (−6.3%, non-overlap); cycle +21 ms, demand +27%; `all` 9.02 vs 14.63 | 32-agy-r42-verify/implementation_notes.md:18-24; 30-verify-rows-sweep/implementation_notes.md:18 |
| fixed_high verify rows (30) | KILL | +1.6% (14.42 vs 14.19) inside spread; keep `auto` | 30-verify-rows-sweep/tasks.md:3-4; 30-verify-rows-sweep/implementation_notes.md:21 |
| per-layer slots (28) | PARTIAL | held-out +2.2% est vs +5% gate FAIL; kept as stackable minor (+1.07 hit pt) | 28-per-layer-slots/implementation_notes.md:47,52; README.md:40 |
| trim every-32nd full verify (26 h1 I2) | KILL | ceiling ≤1.6 ms/cycle (≤+1.6%) < run-to-run spread | 26-haiku-idea-sweep/out/h1-traces.md:53-58 |
| new-expert row pricing (26 h1 I3) | KILL | proxy is dead 79%-recall predictor family; cost ≤ budget tradeoff, net ~0 | 26-haiku-idea-sweep/out/h1-traces.md:62-70 |
| per-expert completion signal in wait (26 h2 idea 2) | PARTIAL | GUESS 1–3 ms/cycle; arrival spread gate (≥0.5 ms) not measured | 26-haiku-idea-sweep/out/h2-host-gpu.md:46-59 |
| in-window down for resident experts (26 h2 idea 3) | KILL | REG A/B 14.67 vs 14.32, overlapping (noise) | 26-haiku-idea-sweep/out/h2-host-gpu.md:61-66 |
| shared expert in wait window (26 h2) | KILL | residual 1–2 ms NO-GO; shared tiles already `resident=1` | 26-haiku-idea-sweep/out/h2-host-gpu.md:69-70 |
| spin removal (26 h2) | KILL | arithmetic ~0 ms/cycle | 26-haiku-idea-sweep/out/h2-host-gpu.md:74-75 |
| direct-to-arena preadv / MoEShift (31) | KILL | repack is real for every format (IQ3_S bit fields); preadv into arena ruled out by 3 reasons; T2–T5 unrun | 31-direct-arena-reads/implementation_notes.md:24,39-50 |
| resident-row gate (33) | KILL | oracle tau +0.057 (+2.9% tg/s) <+5%; 5/43 cycles at L=0, 0 at L≥1; split ≈−1.7% | 33-resident-row-gate/implementation_notes.md:106-107,117,130,141-144 |
| draft codebook int8 + slot reinvest (34) | KILL | split gate −250 MB; achievable −79 MB, reinvest −15 MB; tg/s i8 −1.5%, split −0.8% inside spread | 34-memory-split/implementation_notes.md:29,39-40; 34-memory-split/tasks.md:5 |
| late-prediction rescue (35) | KILL | no lever ≥5 ms/cycle; (a) ≤~3 ms/cycle; device saturated 4.26 GB/s | 35-late-prediction-rescue/implementation_notes.md:57-73 |
| consumed-first reorder (36 lever b) | KILL | oracle 1.72 ms/cycle; real-confidence ordering −1.01 ms/cycle (worse) | 36-late-read-trace/implementation_notes.md:18 |
| confidence-based spec drop (36 lever c) | KILL | T=0.10 net −12.0 ms/cycle (saved 7.75 vs 19.8 extra demand) | 36-late-read-trace/implementation_notes.md:19 |
| Hawkeye cache policy (37) | KILL | +0.43/+0.51 pt over live-equivalent baseline (≈<1% tg/s); missed +2.5 pt gate by 0.01 pt | 37-cache-hit-rate/implementation_notes.md:63-66,86-93 |
| logistic prefetch scorer / 95% ready (38) | KILL | −3.2%/−2.7% inside spread; no-wait hit 86.5% unchanged; LRFU half-life flat | 38-precise-prefetch-95/implementation_notes.md:47,54-63 |
| early spec submit before deferred wait (39) | KILL | ABAB 3×3: base 15.23 vs early 15.15 (−0.5%), ranges overlap | 39-submit-before-deferred-wait/implementation_notes.md:18 |
| agy offline sims S1–S6 (40) | NOT FOUND | no out.md/results in folder (impl_notes 1 line, tasks S1–S3 unchecked); results likely `~/.kaplumba/scratch/r40-s*` | 40-agy-offline-sims/implementation_notes.md:1; 40-agy-offline-sims/tasks.md:1-3 |
| deeper lookahead chain | KILL | depth >1 slower (no number on disk); dead list entry | README.md:28; 26-haiku-idea-sweep/out/h4-literature.md:75 |
| reader-count change | KILL | "no reader-count change (dead)"; AHEAD_READERS=8 −4.6% | 10-demand-priority-reads/implementation_notes.md:38; 35-late-prediction-rescue/implementation_notes.md:63 |
| zstd / KQuant | KILL | no number on disk — NOT FOUND; dead list entries only | README.md:28 |
| drafter fine-tune ×4 / byte-aware drafter | KILL | dataset has no per-token byte labels; retrain + waiver; ≤~2% | README.md:28; 70-sixteen-at-10gb/ideas/SIXTY_LOG.md:225-230,232-238 |
| Markov expert predictor | KILL | 79% recall only at 128 candidates; short-match proxies 0 tg/s | README.md:28-29; 26-haiku-idea-sweep/out/h1-traces.md:66 |
| unconditional tree verify / free-rider branches | KILL | +1–5% only, below gates | README.md:29-30; 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:36 |
| page-cache double copy | KILL | F_NOCACHE already used (`ExpertStore.cpp:270`) | README.md:30 |

Notes:
1. Conflicts: NQ:7 still lists demand-priority reads as pending +5–11%, but spec 10 KILLed it (already admits demand first). NQ:15/16 still list cpu-experts (15) and hot-core layout (08) pending — no kill or measurement exists on disk for either.
2. NQ:15 lists ANE drafter pending, but `18-ane-drafter/feasibility.md:25` is HARD NO-GO — the feasibility file postdates the queue.
3. Calibration era: README/NQ base is 17.7 tg/s with `--expert-memory 9200M`; the shipped config is 12.19 tok/s at 4950M. All 01–23 numbers are pre-10.7 GB and were NOT re-measured at 4950M — do not treat their absolute tok/s as current.
4. The only folders with verdicts sourced from LIVE A/B at or near the shipped config: 10, 30, 32-V1, 34, 38, 39 (all still 14–16 tok/s era, i.e. @old config except where noted).
5. 24-memory-overhead-audit (T2 deferred, `{12,69}` MB numbers) and 25-ple-read-path are research/memory, not decode-speed candidates — excluded per F8x instruction; 29-cycle-reconcile is instrumentation only (DONE, no candidate).
6. 26-h4 literature ideas are re-proposals of 10/11/13/05/02 with no new numbers; all map to existing kills.
7. 40: NOT FOUND in repo — the S1–S6 outputs were expected in `~/.kaplumba/scratch/r40-s1..s6/out.md`; coordinator follow-up lives in `70-sixteen-at-10gb/ideas/SIXTY_LOG.md` (43 kills).
8. Duplicates merged: (02 ≡ 23), (07 ≡ 17), (14/16 ≡ 17 sim), (10 ≡ 26-h1 I1), (verify truncation ≡ 27 A ≡ r40), (more rows ≡ 30 ≡ 32 V1), (cache-aware rescoring ≡ 32 V2 ≡ 44 ≡ 70 D14), (drafter fine-tune ≡ 70 D24), (Markov ≡ 70 D25).
9. No new-hardware idea appears in 01–40; none proposed here.
10. GUESS-labelled numbers (01, 03, 08, 15, 18 ANE ms, 26 h2) are not measurements and should not be used as kill evidence without a live run.
