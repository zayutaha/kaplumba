### F2 — Per-cycle time ledger (decode wall time)

| fact | value | label | source path:line |
|---|---|---|---|
| SHIPPED config tok/s (10.7 GB) | 12.19 tok/s (server Done lines 12.2/12.2/12.9/11.6; 2.3–2.4 tok/cycle) | MEASURED | `spec/ideas-25tps/73-decode-2x-verified/spec.md:6`; `spec/ideas-25tps/69-ten-gb-no-loss/implementation_notes.md:384`; `.../evidence/t9/tenGB/BASE_1/result.json:6380-6384` |
| 10.7 GB cycle wall via engine τ≈1.95 | 1.95/12.19 → **≈160 ms/cycle** | DERIVED | `spec/ideas-25tps/70-sixteen-at-10gb/implementation_notes.md:40` |
| 10.7 GB cycle wall via server τ=2.3–2.4 | 2.35/12.2 → **≈193 ms/cycle** | DERIVED | `.../BASE_1/result.json:6381-6384` |
| 10.7 GB host-step work_ms (incl. read wait) | 20,432.5 ms / 9,120 steps = **2.24 ms/step** (2nd turn 11,506.6/4,560 = 2.52); pickup 0.035, resume 0.055 ms/step | DERIVED | `.../BASE_1/result.json:1359,1378,1381,1384` and `:1710,1729,1731,1733` |
| 10.7 GB decode host_wait / spin_gpu (last command) | 53.29 ms / 101.98 ms (last), 299.06 / 396.80 ms cumulative | MEASURED | `.../BASE_1/result.json:929-936` |
| 10.7 GB GPU fusion headroom (T16) | realizable **0.041 ms/cycle** vs 3 ms gate → KILL; 690.3 disp/cycle total, 165.2 dense | MEASURED | `spec/ideas-25tps/70-sixteen-at-10gb/implementation_notes.md:56-57` |
| 10.7 GB row/staging stage (T07 D30) | mean stage 1.790→1.623 ms (−9.3%) but tok/s 9.095→9.055; stage p50 2.048 unchanged | MEASURED | `spec/ideas-25tps/72-sixteen-live-tests/implementation_notes.md:121-128` |
| **@15GB** demand expert wait | **65.80 ms** (53.3%); D-run 67.37 | MEASURED | `spec/ideas-25tps/60-decode-speed-freebuff/ideas.md:20`; `spec/ideas-25tps/29-cycle-reconcile/evidence/reconcile.md:15` |
| **@15GB** host staging/plan (read excluded) | **10.78 ms** (8.7%); D 11.28 | MEASURED | `60-decode-speed-freebuff/ideas.md:21`; `29-cycle-reconcile/evidence/reconcile.md:16` |
| **@15GB** GPU kernels (span − host windows) | **41.03 ms** (33.2%); D 41.96 | MEASURED(inferred) | `60-decode-speed-freebuff/ideas.md:22`; `reconcile.md:17,26,76-79` |
| **@15GB** GPU idle: pickup / signal | **1.82 / 1.66 ms** (1.5% / 1.3%); D 1.84 / 1.66 | MEASURED | `60-decode-speed-freebuff/ideas.md:25-26`; `reconcile.md:18-19` |
| **@15GB** finalize→next-submit gap | **2.28 ms** (1.8%); D 2.43 | MEASURED | `60-decode-speed-freebuff/ideas.md:27`; `reconcile.md:20` |
| **@15GB** finalize bookkeeping | 0.01 ms | MEASURED | `60-decode-speed-freebuff/ideas.md:28`; `reconcile.md:21` |
| **@15GB** ledger SUM vs measured wall | **123.38 vs 123.41 ms** (closure −0.03, 0.02%); D 126.55 vs 126.60 | MEASURED | `60-decode-speed-freebuff/ideas.md:29-30`; `reconcile.md:22-24`; `stats-run-b.txt:2-10` |
| **@15GB** MoE routed kernels | 16.68 ms (94 disp) | MEASURED | `spec/splash-gpu-step-diet/evidence/t1-bucket-table.txt:2` |
| **@15GB** dense GGUF projections | 15.22 ms (233 disp) | MEASURED | `splash-gpu-step-diet/evidence/t1-bucket-table.txt:3` |
| **@15GB** expert copy/repack (GPU) | 2.59 ms (63 disp) | MEASURED | `splash-gpu-step-diet/evidence/t1-bucket-table.txt:4` |
| **@15GB** hyper-connection (norm/mix/combine) | 1.55 ms (256 disp) | MEASURED | `splash-gpu-step-diet/evidence/t1-bucket-table.txt:5` |
| **@15GB** GDN (linear attention) | 1.11 ms (70 disp) | MEASURED | `splash-gpu-step-diet/evidence/t1-bucket-table.txt:6` |
| **@15GB** attention (sparse/paged)+indexer | 1.01 ms (62 disp); attention+GDN = 2.12 | MEASURED | `splash-gpu-step-diet/evidence/t1-bucket-table.txt:7` |
| **@15GB** router/route/gather/group | 0.92 ms (125 disp) | MEASURED | `splash-gpu-step-diet/evidence/t1-bucket-table.txt:8` |
| **@15GB** float proj / other | 0.86 ms (63 disp) / 0.08 ms (8 disp) | MEASURED | `splash-gpu-step-diet/evidence/t1-bucket-table.txt:9-10` |
| **@15GB** GPU bucket TOTAL | 40.01 ms, 974 disp (579 cycles, op timers, 15.0 tok/s) | MEASURED | `splash-gpu-step-diet/evidence/t1-bucket-table.txt:1,11` |
| **@15GB** drafter | 5.5–7.0 ms (inside verify graph; no op-timer split) | MEASURED | `60-decode-speed-freebuff/ideas.md:24`; `spec/ideas-25tps/18-ane-drafter/feasibility.md:36`; `reconcile.md:82` |
| **@15GB** op-timer attribution (run E) | gguf GEMV 15.80, MoE 17.35, hyper/rope/sampling 1.34; decode-only 34.6 of 41 ms | MEASURED | `29-cycle-reconcile/evidence/reconcile.md:86-98` |
| **@15GB** second ledger (median, 244 cycles) | kernels 38.33 + read wait 50.03 + signal 3.53 + encode 1.30 + other host 7.48; cycle 100.13 ms | MEASURED | `spec/ideas-25tps/13-wavefront-verify/implementation_notes.md:8-9`; `67-decode-2x/discussion/01-codex-log.txt:105` |
| **@15GB** floor arithmetic | demand @4.53 GB/s → 97 ms (19.4 tok/s); @7.71 → 80.8 ms (23.3); all I/O+host hidden → 41 ms (45.9, unreachable); zero host → 17.6 tok/s | DERIVED | `67-decode-2x/discussion/00-fable-decode-answer.md:14-18` |
| 2× target at today's yield | 61.7 ms/cycle | DERIVED | `67-decode-2x/discussion/03-prompt.md:4` |

Notes (conflicts / NOT FOUND):
1. No full component ledger exists at 10.7 GB — every closed ledger is @15GB (15.24 tok/s, 123.41 ms). The 10.7 GB baseline has only aggregate counters (rows above). NOT FOUND: per-bucket 10.7 GB ledger.
2. Demand-wait metric is unsettled: 65.80/67.37 ms status counter (`reconcile.md:15`) vs 62.8 ms "reader batch elapsed" (`splash-ssd-fill-gaps/evidence/t2-base/summary.txt:6`) vs **33.1 ms traced `finish()` wait, 0.69 ms × 48 waits** (`.../gap_report.txt:3-4`); true blocked wait likely 33–66 ms (`splash-overlap-expert-wait/implementation_notes.md:40-43`).
3. 10.7 GB cycle wall is definition-dependent: engine τ≈1.95 → 160 ms vs server "2.3–2.4 tok/cycle" → ~193 ms; reconcile.md:83 documents the same server-vs-engine τ mismatch @15GB. Use one definition consistently.
4. `lm_head` has NO separate GPU bucket — it sits inside dense GEMV / float projections; NOT FOUND as its own line. Drafter and target verify are one Metal command (`reconcile.md:82`).
5. Second @15GB ledger sums to 100.67 vs 100.13 ms median (+0.54, 0.5%) — small closure error; its τ was ~2.5 assumed, so it is not a replacement for the 123 ms mean ledger (`reconcile.md:102-115`).
6. T1 SSD-timeline trace @10.7 GB: only partial results (trace built + synthetic sabotage passed); no measured busy% verdict. T8 row-cost W=1..8 table: partial, STOP — no measured T(W) on disk (`70-sixteen-at-10gb/implementation_notes.md:56-59`).
7. `20-missing-33ms/` repo spec is a stub (all tasks unchecked, empty notes); its result exists only in `13-wavefront-verify/implementation_notes.md:9` and `01-codex-log.txt:105` (host gap ~5.8 ms/cycle, launch plumbing ~5 ms, no hidden bucket; staging→arena is a GPU kernel, no CPU copy).
8. Host work metric includes page-fault stall: with file-backed arena, `host_steps.work_ms` +21% and tok/s 8.97→8.38 (`69-ten-gb-no-loss/implementation_notes.md:257`) — relevant to any host-overlap claim.
9. Host-window sub-ledger @15GB (~109 ms cycle): only 0.43 ms route + 0.18 ms pre-staging + 0.16 ms post-staging un-overlapped; honest ceiling a few percent (`70-sixteen-at-10gb/ideas/LOG.md:148-150`) — GUESS-level, not a timed split.
10. Disk-wait sub-bucket: device idle inside demand waits only 0.09 ms/cycle (0.3%); device idle across whole window 22.2% (`splash-ssd-fill-gaps/evidence/t2-base/gap_report.txt:5,20`) — conflicts with "disk busy 92% of traced window" (`60-decode-speed-freebuff/ideas.md:186`) because the windows differ.
