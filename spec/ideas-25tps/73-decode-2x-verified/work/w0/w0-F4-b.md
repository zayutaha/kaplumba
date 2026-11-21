**Path shorthands used below:** `69ni` = `spec/ideas-25tps/69-ten-gb-no-loss/implementation_notes.md`; `69ev` = `spec/ideas-25tps/69-ten-gb-no-loss/evidence/`; `72ni` = `spec/ideas-25tps/72-sixteen-live-tests/implementation_notes.md`; `W23` = `~/.kaplumba/dev/wt-72-d23/out/abab/`; `W30` = `~/.kaplumba/dev/wt-72-d30/out-d30/ab/`. All per-token numbers computed by `work/w0/w0-F4-b/extract.py` (same field logic as `69/bench/table69.py:21-48`) from the cited result.json files; fit by `work/w0/w0-F4-b/fit.py`.

| fact | value | label | source path:line |
|---|---|---|---|
| Sweep iso8300 (9200M isolate, 4464 slots): tgs med / MB/tok / hit% / wall ms/tok / SSD GB/s / idle GB | 15.13 / 248.6 / 74.7 / 66.2 / 3.75 / 14.83 | MEASURED | `69ni:18`; `69ev/t2/sweep/iso8300_{1,2}/result.json` |
| Sweep shared9200: tgs med / MB/tok / hit% / wall ms/tok / GB/s / idle GB | 13.98 / 274.1 / 70.6 / 71.3 / 3.84 / 15.01 | MEASURED | `69ni:19`; `69ev/t2/sweep/shared9200_{1,2}/result.json` |
| Sweep shared8100: tgs med / MB/tok / hit% / wall ms/tok / GB/s / idle GB | 12.60 / 323.4 / 63.9 / 80.5 / 4.02 / 13.87 | MEASURED | `69ni:20`; `69ev/t2/sweep/shared8100_{1,2}/result.json` |
| Sweep shared7000: tgs med / MB/tok / hit% / wall ms/tok / GB/s / idle GB | 10.96 / 365.0 / 58.9 / 91.4 / 3.99 / 12.66 | MEASURED | `69ni:21`; `69ev/t2/sweep/shared7000_{1,2}/result.json` |
| Sweep shared6000: tgs med / MB/tok / hit% / wall ms/tok / GB/s / idle GB | 9.68 / 419.5 / 51.8 / 103.4 / 4.06 / 11.58 | MEASURED | `69ni:22`; `69ev/t2/sweep/shared6000_{1,2}/result.json` |
| Sweep shared4950 (pre-flag baseline, 2362 slots): tgs med / MB/tok / hit% / wall ms/tok / GB/s / idle GB | 9.59 / 450.9 / 51.5 / 106.2 / 4.25 / 10.43 | MEASURED | `69ni:23`; `69ev/t2/sweep/shared4950_{1,2}/result.json` |
| Sweep root cause: both ends ~4 GB/s; wall tracks bytes/token, gpu_ms/wall_ms = 99.8% | reads 103→196/tok, 255→452 MB/tok, 68→108 ms/tok | MEASURED | `69ni:34-50` (`69ni:43` wall/token 68/108) |
| t9 BASE = SHIPPED 10.7 GB config (4950M shared, page-cache flags on): tgs med | 12.19 (turns 12.16/12.22/12.87/11.56) | MEASURED | `69ni:383-385`; `69ev/t9/tenGB/BASE_1/result.json:1640,1985,2333,2678` |
| t9 BASE MB/tok / hit% / wall ms/tok / SSD GB/s / idle-steady GB | 472.6 / 52.0 / 81.85 / 5.77 / 10.60-10.70 | MEASURED | `69ev/t9/tenGB/BASE_1/result.json` (`status_idle.staged`, per-step `status_delta`) |
| t9 TOK (`SPLASH_EXPERT_TOKEN_TABLE=3`, REJECTED): tgs med | 11.91 (12.28/11.54/12.93/11.54) | MEASURED | `69ni:383-385`; `69ev/t9/tenGB/TOK_1/result.json:1690,2038,2383,2726` |
| t9 TOK MB/tok / hit% / wall ms/tok / GB/s | 460.5 / 50.5 / 82.36 / 5.59 | MEASURED | `69ev/t9/tenGB/TOK_1/result.json` |
| t9 token-table effect: TOK fewer bytes (−2.6%) yet SLOWER (−0.28 tok/s) | −12.1 MB/tok, +0.51 ms/tok | MEASURED | `69ev/t9/tenGB/{BASE_1,TOK_1}/result.json` |
| t4 cache ABAB A (PROD_BIN, flags ignored): tgs / MB/tok / wall ms/tok / GB/s | 9.14 med / 458.9 / 108.5 / 4.20 | MEASURED | `69ni:102-113`; `69ev/t4/cache/A_{1,2}/result.json` |
| t4 cache ABAB B (flags on): tgs / MB/tok / wall ms/tok / GB/s | 10.855 med / 464.6 / 91.3 / 5.08 | MEASURED | `69ni:102-115`; `69ev/t4/cache/B_{1,2}/result.json` |
| t4 cache A→B: +1.72 tok/s at ~SAME MB/tok (+5.7 MB) but −17.2 ms/tok | +1.72 / −17.2 ms | DERIVED | `69ni:113-115` |
| t3 pcache sweep (pc4950/6000/7000) reported "no gain" — INVALIDATED: flags absent from harness binary, arms cache-neutral | 9.43/10.02/10.76 med | MEASURED | `69ni:71-85` vs `69ni:87-93` |
| 72 T04 D23 lend (ABAB×3, tg4 sampled): A med / B med / delta | 11.29 (spr 0.44) / 11.68 (spr 0.89) / +0.39 tok/s (+3.5%), inside spread, one negative pair | MEASURED | `72ni:93-99`; `W23/A_{1,2,3}/result.json`, `W23/B_{1,2,3}/result.json` |
| D23 A→B MB/tok / hit% / wall ms/tok / steady GB | 469.3→426.0 / 51.7→56.0 / 89.8→87.1 / 10.70→11.54 | MEASURED | `W23/A_{1,2,3}/result.json`, `W23/B_{1,2,3}/result.json`; `72ni:95-97` |
| D23 grow-log: 3–4 grow-to-5750M then shrink-back-to-4950M per run; benefit never sustains; PEAK +~1.8 GB | KILL | MEASURED | `72ni:95-98` |
| 72 T07 D30 PLE prefetch (ABAB×3): A / B tok/s, paired −0.11 (spr 0.80) | 9.095 / 9.055 → KILL | MEASURED | `72ni:121-128`; `W30/A_{1,2,3}/result.json`, `W30/B_{1,2,3}/result.json` |
| D30 MB/tok / global expert hit% / wall ms/tok | ~450→452 (flat) / ~51.5→51.5 (flat) / 111.6→111.2 (flat) | MEASURED | `W30/A_{1,2,3}/result.json`, `W30/B_{1,2,3}/result.json` |
| D30 mechanism (NOT global expert hit): PLE row-cache hit 0.435→0.485 (+5pt), decode reads −10%, mean stage 1.790→1.623 ms (−9.3%) | +5pt hit, flat tok/s | MEASURED | `72ni:121-125` |
| t7 zero-RAM knobs @11.46 GB (9200M, fixed 2736 slots): prefetch 12.41, readers 12.48, LRU 11.21, ARC 10.45, LRFU32 12.31, packed-merge 11.95/11.52 (slower) | all inside spread | MEASURED | `69ni:330-349`; `69ev/t7/{knobs,policy,merge_ab}/*/result.json` |
| t8 full arena (REJECTED by user): 9200M iso 14.45 tok/s @15.10 GB; 10000M+token-table 14.84 @15.91 GB | MB/tok 248-256 / 227-237, hit 75-78% | MEASURED | `69ni:364-381`; `69ev/t8/{full15,final15}/*/result.json` |
| Verify-width LIVE pairs: NONE. server rejects `--verify-rows 1` and `4`; `all` fails at load (`leased=46 total_slots=46 load=790`) | NOT FOUND | MEASURED | `69ev/t7/verify/{V1_1,V4_1}/server.log`; `69ev/t7/verifyall/VALL_1/server.log`; `69ni:352-355` |
| Verify-width OFFLINE spec 27 (S8 lru→trunc K3): MB/tok 458.3→220.9, τ_chain 2.6721→2.4490, calibrated tgs 17.70→19.94 (+12.6%) | SIM, not live | MEASURED (sim) | `spec/ideas-25tps/27-sim-row-ideas/evidence/results.tsv:2,7` |
| Verify-width OFFLINE spec 70: cost-min W=2/3 gives 49.18→48.42 ms/tok (1.55%, below 3% bar); forced W=8 →63.85 (+31.9%); auto runs ~2.28 rows/cyc (mean 2.32) | SIM, KILL | MEASURED (sim) | `spec/ideas-25tps/70-sixteen-at-10gb/ideas/SHORTLIST.md:45-51,57-60,70-80` |
| Live τ (committed tokens/cycle) per arm: counters not separable from result.json `status_delta` | NOT FOUND | — | `spec/ideas-25tps/27-sim-row-ideas/evidence/results.tsv:2` (offline τ_cal 2.46) |
| FIT on 6 sweep arm-means: mean_x=346.917 MB, mean_y=86.508 ms, Sxx=31929.35, Sxy=6603.79 → **b=Sxy/Sxx=0.206825 ms/MB, a=ȳ−b·x̄=14.757 ms** | wall_ms = 14.76 + 0.2068·MB; R²=0.9932; 1/b≈4.84 GB/s | DERIVED | `fit.py`; inputs rows 1-6 above |
| FIT residuals (6 arms, measured−predicted): +0.04/−0.14/−1.11/+1.15/+1.87/−1.81 ms (max ±1.8%) → fit reproduces sweep within ±2% | explained | DERIVED | `fit.py` run output |
| FIT NOT explained (page-cache flags ON → cheap bytes): t9 BASE −30.7 ms (−37.5%), t9 TOK −27.6 ms (−33.6%), t4 cache B −19.5 ms (−21.4%), D23 A/B −23.5/−16.3 ms (−26/−18%) | underpredicts speed | DERIVED | `fit.py` run output; `69ni:87-97,283-293` |
| FIT explained (flags OFF, same ~4 GB/s as sweep): t4 cache A −1.1 ms (−1.0%), D30 A/B +0.7/+3.7 ms (+0.6/+3.3%). D30's +5pt PLE hit / −10% reads changed NO bytes and NO wall — the null R2 must reproduce | explained / null | DERIVED | `fit.py` run output; `72ni:121-128` |
| All-12-reps fit (sanity): wall_ms = 14.73 + 0.206918·MB, R²=0.9920 (same coefficients) | robust | DERIVED | `fit.py` run output |

Notes (conflicts / NOT FOUND):
1. **Shipped config ≠ sweep baseline.** 12.19 tok/s is t9 BASE with page-cache flags ON (5.77 GB/s). The 6-arm sweep ran pre-flag F_NOCACHE (~4.2 GB/s); its shared4950 point is 9.59 tok/s, NOT the shipped 12.19. Do not mix them when calibrating.
2. The fit's intercept 14.76 ms is fixed GPU/host cost; slope 0.2068 ms/MB is an effective ~4.84 GB/s byte price. It fits every ~4 GB/s (F_NOCACHE) arm to ±2% but systematically over-predicts wall by 16–37 ms for any arm with page-cache flags on.
3. R2 calibration implication: a single (a,b) line cannot explain both the arena sweep and the shipped config. Need a second regime/term (bytes/token ÷ effective GB/s, where GB/s is 4.2 without flags vs 5.6–5.8 with flags), or the page-cache gain will be misread as a fit failure.
4. The t3 pcache "no gain" result is explicitly invalidated by `69ni:87-93` (flags absent from that harness binary). I did NOT re-propose it; it is a measured null only in the sense that the arms were identical.
5. D23/D30 hit% I report from `streamed_experts.decode.hit_rate` (~51-52%, unchanged). The +5pt in D30 is the PLE row-cache hit, a different counter (`72ni:124`); conflating them would be wrong.
6. Live verify-width pairs NOT FOUND: 1 and 4 rejected by argparse, `all` dies at load. All spec 27/70 verify-width numbers are offline sims; label them SIM in FACTS.md.
7. Byte-level MB/tok is reproducible from result.json, but `wall ms/tok` I use is the measured `model_timing.decode.total_wall_ms`/completion_tokens, not 1000/tgs (they agree to ~1-2%; `69ni:43` rounds to 68/108 ms).
8. Conflict: `69ni:18-23` lists tgs as pairs (15.3/15.6 etc.); my arm-means (15.13 etc.) come directly from the JSON (2 reps × 4 turns). Both are MEASURED; I used the JSON values for the fit.
9. D23 gentler note: the A/B MB/tok delta (−43 MB) would predict a ~9 ms gain from the sweep fit, but measured wall improved only ~2.7 ms — D23 is also partly unexplained even before the page-cache regime issue.
10. All figures verified by re-running `extract.py`/`fit.py` on the cited files; no model/engine was loaded and nothing outside `work/w0/w0-F4-b/` was written.
