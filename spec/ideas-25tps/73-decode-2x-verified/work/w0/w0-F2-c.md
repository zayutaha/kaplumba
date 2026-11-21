## F2 — Per-cycle time ledger

**A. Only complete 5-bucket ledger on disk — @15GB config (9200M, engine `2eed4b6`, traced run B), NOT the shipped 10.7 GB config**

| fact | value | label | source path:line |
|---|---|---|---|
| Sum of 7 buckets | 123.38 ms | MEASURED | `spec/ideas-25tps/29-cycle-reconcile/evidence/reconcile.md:22`; `60-decode-speed-freebuff/ideas.md:29` |
| Measured cycle wall (mean finalize_end deltas) | 123.41 ms | MEASURED | `reconcile.md:23`; `ideas.md:30` |
| Closure = sum − wall | −0.03 ms (0.02%) | DERIVED | `reconcile.md:24` |
| Demand expert read wait | 65.80 ms (53.3%) | MEASURED | `reconcile.md:15`; `ideas.md:20` |
| Host staging/planning, read excluded | 10.78 ms (8.7%) | MEASURED | `reconcile.md:16`; `ideas.md:21` |
| GPU kernels (span − host window) | 41.03 ms (33.2%) | MEASURED **but inferred** (§4) | `reconcile.md:17,78`; `ideas.md:22` |
| GPU pickup idle | 1.82 ms (1.5%) | MEASURED | `reconcile.md:18`; `ideas.md:25` |
| GPU signal idle | 1.66 ms (1.3%) | MEASURED | `reconcile.md:19`; `ideas.md:26` |
| Finalize→next submit (encode/engine/sched) | 2.28 ms (1.8%) | MEASURED | `reconcile.md:20`; `ideas.md:27` |
| Finalize bookkeeping | 0.01 ms | MEASURED | `reconcile.md:21`; `ideas.md:28` |
| Verify rows / τ / demand bytes per cycle | 2.16 / 1.882 / 179 MB | MEASURED | `reconcile.md:37-40`; `ideas.md:36-40` |
| Resulting speed | 15.24 engine / 15.23 client tok/s | MEASURED | `reconcile.md:51`; `ideas.md:47` |

**B. GPU kernel split @15GB (op timers, different run “15.0 tg/s”, 579 cycles)**

| fact | value | label | source path:line |
|---|---|---|---|
| MoE routed expert kernels (gate_up+down) | 16.68 ms, 94 disp | MEASURED | `spec/splash-gpu-step-diet/evidence/t1-bucket-table.txt:2` |
| Dense GGUF projections (lm_head bundled, **not separated**) | 15.22 ms, 233 disp | MEASURED | `t1-bucket-table.txt:3` |
| Expert copy/repack into slots (GPU) | 2.59 ms, 63 disp | MEASURED | `t1-bucket-table.txt:4` |
| Hyper-connection (norm/mix/combine) | 1.55 ms, 256 disp | MEASURED | `t1-bucket-table.txt:5` |
| GDN (linear attention) scan/prepare/gate | 1.11 ms, 70 disp | MEASURED | `t1-bucket-table.txt:6` |
| Attention (sparse/paged)+indexer | 1.01 ms, 62 disp | MEASURED | `t1-bucket-table.txt:7` |
| Router/route/gather/group/combine | 0.92 ms, 125 disp | MEASURED | `t1-bucket-table.txt:8` |
| Float projections (router gate etc.) | 0.86 ms, 63 disp | MEASURED | `t1-bucket-table.txt:9` |
| Other (sampling, embed, norm, ngram, draft ctx) | 0.08 ms, 8 disp | MEASURED | `t1-bucket-table.txt:10` |
| TOTAL GPU attributed | 40.01 ms, 974 disp | MEASURED | `t1-bucket-table.txt:11` |
| Largest single op: q8_0 GEMV | 5.55 ms, 111.7 disp, 681.8 MB/cycle | MEASURED | `splash-gpu-step-diet/evidence/t1-optimes/optimes.txt:3` |
| MoE total, alt op-timer run E | 17.35 ms | MEASURED | `reconcile.md:93` |
| Drafter | 5.5–7.0 ms estimate; **not separable by kernel name in any ledger** | ESTIMATE / unmeasured | `ideas.md:24`; `reconcile.md:82` |

**C. Shipped 10.7 GB config (EXPM 4950M, ~2362 slots) — partial timings only; NO 5-bucket ledger on disk**

| fact | value | label | source path:line |
|---|---|---|---|
| Baseline speed (median of 4 turns) | 12.19 tok/s | MEASURED | `69-ten-gb-no-loss/implementation_notes.md:383-385`; `evidence/t9/tenGB/BASE_1/server.log:19,22,25,28` |
| Per-turn tok/s / tok-per-cycle (server Done) | 12.2/12.2/12.9/11.6; 2.3–2.4 tok/cycle | MEASURED | `.../BASE_1/server.log:19,22,25,28` |
| Cycle wall | ≈160 ms (from τ≈1.95) | DERIVED | `70-sixteen-at-10gb/implementation_notes.md:40` |
| Cycle wall (alternative, server 2.35 tok/cycle) | ≈193 ms | DERIVED (my arithmetic on 12.19 × 2.35) | above two rows |
| Decode wall per token (shared4950 sweep) | 108 ms/token | MEASURED | `69-ten-gb-no-loss/implementation_notes.md:43` |
| Read bytes / reads per token; effective SSD rate | 452 MB / 196; 4.4 GB/s | MEASURED | `69-ten-gb-no-loss/implementation_notes.md:39-41` |
| Host staging work per token | 81 ms/token | MEASURED | `69-ten-gb-no-loss/implementation_notes.md:42` |
| gpu_ms / wall_ms | 99.8% (counter spans the load wait, not a busy measure) | MEASURED | `69-ten-gb-no-loss/implementation_notes.md:45,48-50` |
| Last-cycle status snapshot: GPU / wall / host_wait / spin_gpu | 112.27 / 112.52 / 53.29 / 101.98 ms (noisy) | MEASURED | `.../BASE_1/result.json:929-936` |
| One turn: 384 tokens in 31,495 ms | 12.26 tok/s | MEASURED | `.../BASE_1/result.json:1416-1442` |

**D. Older-stack 100 ms ledger — STALE, do not attribute to shipped config**

| fact | value | label | source path:line |
|---|---|---|---|
| SSD / kernels / signal / encode / other host / cycle / τ / chat tok/s | 50.0 / 38.3 / 3.5 / 1.3 / 7.5 / 100.1 ms median / ~2.5 assumed / 17.7 | MEASURED (older stack) | `reconcile.md:102-111`; `ideas-25tps/README.md:24`; `spec/splash-gpu-step-diet/spec.md:10-11` |

**Notes (conflicts / NOT FOUND):**
1. The 7-bucket ledger closes to wall within 0.03 ms (sum 123.38 vs 123.41); @15GB only.
2. GPU bucket total 40.01 ms vs ledger GPU row 41.03 ms = different runs (bucket table “15.0 tg/s”, ledger run B 15.24); do not add them.
3. Drafter 5.5–7.0 ms is a separate spec-18 estimate inside the GEMV/dense bucket, NOT an extra bucket; reconcile.md:82 says its share is unmeasured.
4. lm_head is NOT separately timed — bundled into dense GGUF 15.22 ms.
5. 10.7 GB cycle is ambiguous: ≈160 ms (τ≈1.95) vs ≈193 ms (server 2.35 tok/cycle); same server-vs-engine cycle-count conflict as `reconcile.md:83`.
6. `model_timing.decode` values are status-counter deltas; some turn deltas are negative (result.json:2454) — noisy, not a ledger.
7. Read-wait metric unsettled: traced finish() 33.1 ms vs status counter 62.8 ms in the same run; 65.8 ms matches the counter, so true blocked wait is 33–66 ms (`splash-overlap-expert-wait/implementation_notes.md:40-43`).
8. NOT FOUND: any 5-bucket per-cycle ledger, or dense/MoE/attention/GDN/drafter split, measured at the shipped 10.7 GB config. Spec 70 T1/T8/T16 are assignment specs only (T16 result: fusion saving 0.041 ms/cycle, 690.3 disp/cycle total — KILL; `70-sixteen-at-10gb/implementation_notes.md:56-59`).
9. Post-hoc host-split work estimated 5.73 ms/cycle from removing 47 command-buffer boundaries (V1 125.25 µs → V2 proxy 3.381 µs) — @15GB-style stack, `61-decode-one-command-buffer/feasibility.md:54-57`.
