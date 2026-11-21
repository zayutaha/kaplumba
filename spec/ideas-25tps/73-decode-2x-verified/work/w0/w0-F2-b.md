**F2 — Per-cycle time ledger.** Format: `| fact | value | label | source path:line |`. Paths are repo-relative under `/Users/zayaantaha/coding/kaplumba/` unless stated. Two hardware states appear: the **10.7 GB shipped config** (splash-chat, EXPM 4950M, shared pool, 2362 slots, page-cache flags on, 12.19 tok/s) and the **@15GB config** (9200M isolated, 15.24 tok/s) — only the latter has a fully closed measured ledger.

| fact | value | label | source path:line |
|---|---|---|---|
| **@15GB** ledger run (engine `2eed4b6`, 636 steady cycles, nothink sampling) | 15.24 tok/s, mean cycle wall **123.41 ms** | MEASURED | spec/ideas-25tps/29-cycle-reconcile/evidence/reconcile.md:3,23,51 |
| **@15GB** demand expert wait (SSD read wait, host) | 65.80 ms/cycle (53.3%) | MEASURED | 29-cycle-reconcile/evidence/reconcile.md:15; 60-decode-speed-freebuff/ideas.md:20; 67-decode-2x/discussion/00-fable-decode-answer.md:7 |
| **@15GB** host staging/planning (read excluded) | 10.78 ms/cycle (8.7%) | MEASURED | reconcile.md:16; 60/ideas.md:21; fable:9 |
| **@15GB** GPU kernels (command span − host window) | 41.03 ms/cycle (33.2%) | MEASURED (inferred) | reconcile.md:17,26,78; 60/ideas.md:22; fable:8 |
| — GPU split: MoE routed expert (gate_up+down) | 16.68 ms, 94 disp/cycle | MEASURED | spec/splash-gpu-step-diet/evidence/t1-bucket-table.txt:2 |
| — GPU split: dense GGUF projections (q8/q6k/q5k/q4k/iq4xs/af4/bf16) | 15.22 ms, 233 disp/cycle | MEASURED | splash-gpu-step-diet/evidence/t1-bucket-table.txt:3 |
| — GPU split: expert copy/repack into slots (GPU kernel) | 2.59 ms, 63 disp/cycle | MEASURED | t1-bucket-table.txt:4 |
| — GPU split: hyper-connection (norm/mix/combine) | 1.55 ms, 256 disp/cycle | MEASURED | t1-bucket-table.txt:5 |
| — GPU split: GDN (linear attention) scan/prepare/gate | 1.11 ms, 70 disp/cycle | MEASURED | t1-bucket-table.txt:6 |
| — GPU split: attention (sparse/paged) + indexer | 1.01 ms, 62 disp/cycle | MEASURED | t1-bucket-table.txt:7 |
| — GPU split: router/route/gather/group/combine | 0.92 ms, 125 disp/cycle | MEASURED | t1-bucket-table.txt:8 |
| — GPU split: float projections (router gate etc.) | 0.86 ms, 63 disp/cycle | MEASURED | t1-bucket-table.txt:9 |
| — GPU split: other (sampling, embed, norm, ngram, draft ctx) | 0.08 ms, 8 disp/cycle | MEASURED | t1-bucket-table.txt:10 |
| — GPU bucket TOTAL (op timers, 15.0 tok/s run) | 40.01 ms, 974 disp/cycle | MEASURED | t1-bucket-table.txt:1,11 |
| — lm_head, split out separately | **NOT SPLIT OUT** — folded into dense GGUF 15.22 ms (op-timer `gguf_decode` GEMV 15.80 ms incl. drafter) | NOT FOUND | t1-bucket-table.txt:3; reconcile.md:92 |
| — drafter share (separate estimate) | 5.5–7.0 ms (used as 6.0 ms in ANE ledger) | GUESS | 18-ane-drafter/feasibility.md:36,252; reconcile.md:82 ("drafter … unmeasured"); 60/ideas.md:24 mislabels it MEASURED |
| **@15GB** GPU idle: pickup | 1.82 ms/cycle (1.5%) | MEASURED | reconcile.md:18; 60/ideas.md:25 |
| **@15GB** GPU idle: signal | 1.66 ms/cycle (1.3%); pickup+signal 3.48 in fable | MEASURED | reconcile.md:19; 60/ideas.md:26; fable:10 |
| **@15GB** submit gap: finalize → next submit | 2.28 ms/cycle (1.8%) | MEASURED | reconcile.md:20; 60/ideas.md:27; fable:11 |
| **@15GB** finalize bookkeeping (CPU) | 0.01 ms/cycle | MEASURED | reconcile.md:21; 60/ideas.md:28 |
| **@15GB** SUM of 7 ledger rows | **123.38 ms** (99.9% of wall) | MEASURED | reconcile.md:22; 60/ideas.md:29; fable:11 |
| **@15GB** measured cycle wall (mean finalize_end deltas) | **123.41 ms** | MEASURED | reconcile.md:23; 60/ideas.md:30 |
| **@15GB** closure (sum − wall) | −0.03 ms (0.02%) — no hidden bucket | DERIVED | reconcile.md:24 |
| **10.7 GB** cycle wall (shipped 12.19 tok/s, page-cache flags on) | **≈160 ms** (τ≈1.95 ÷ 12.19 tok/s) | DERIVED | 70-sixteen-at-10gb/implementation_notes.md:40; 73-decode-2x-verified/plan.md:4 |
| **10.7 GB** decode wall/token (shared4950, flags OFF, 9.5/9.9 tok/s) | 108 ms/token | MEASURED | 69-ten-gb-no-loss/implementation_notes.md:43 |
| **10.7 GB** host-steps work/token (flags OFF) | 81 ms/token | MEASURED | 69/implementation_notes.md:42 |
| **10.7 GB** demand bytes/token (flags OFF) | 452 MB/token | MEASURED | 69/implementation_notes.md:40 |
| **10.7 GB** expert reads/token (flags OFF) | 196 (routed experts 412 unchanged) | MEASURED | 69/implementation_notes.md:39,44 |
| **10.7 GB** SSD read rate (flags OFF) | 4.4 GB/s | DERIVED | 69/implementation_notes.md:41 |
| **10.7 GB** arena hit % (flags OFF) | 51% | MEASURED | 69/implementation_notes.md:23 |
| all arena sizes: `gpu_ms`/`wall_ms` | 99.8% | MEASURED | 69/implementation_notes.md:45,48 |
| **@15GB** traced cycle (build-60, trace ON, 14.9 tok/s server): median cycle | 127.7 ms | MEASURED | 60/ideas.md:184 |
| — traced read window / disk busy / idle inside window | 80.5 / 74.9 (92%) / 5.5 ms | MEASURED / DERIVED | 60/ideas.md:185–187 |
| — traced busy service rate / window rate / bytes per cycle | 2.96 / 2.72 GB/s / 239 MB | MEASURED | 60/ideas.md:188–190 |
| — AHEAD_READERS 4→2: demand rate 2.96→3.30 GB/s, bytes 239→287 MB, tok/s 14.90→14.30 | demand share ↑ but net negative | MEASURED | 60/ideas.md:231–237 |
| **@15GB** boundary-level submit/pickup idle (one-CB probe) | 125.25 µs/boundary × 47 ≈ 5.73 ms/cycle, **WITHDRAWN**; T1b revision ~1.5 ms/cycle | MEASURED / DERIVED | 61-decode-one-command-buffer/feasibility.md:54–56,93–94 |
| spec 20 "≈33 ms unattributed (23%)" | resolved by spec 29 — no unexplained remainder | (superseded) | 20-missing-33ms/spec.md:1–5; reconcile.md:114 |
| **@15GB** floors (fable, DERIVED) | demand at 4.53 GB/s→97 ms (19.4 tok/s); at 7.71→80.8 ms (23.3); all I/O+host hidden behind GPU→41 ms (45.9, not achievable); zero host→17.6 tok/s | DERIVED | fable:15–18 |

Notes / conflicts (10 lines):
1. **Config conflict:** the only fully closed measured ledger is @15GB (29-cycle-reconcile, 15.24 tok/s). No equally granular 7-row ledger exists at 10.7 GB; there only per-token /status-delta accounting and the derived ≈160 ms cycle are on disk.
2. 12.19 tok/s baseline: 73/implementation_notes.md:6; measured as flag-ON median 12.18 in 59 t4n3 (11.91 flag-OFF) at 59-followup-ttft-300ms/evidence/t4n3/t4n3-report.md:131–134; 69 t9 BASE_1 step shows 12.26 (result.json:1442). The 69 sweep per-token rows are flags OFF (9.5/9.9 tok/s), so they understate the shipped config.
3. **GPU split mismatch:** op-timer bucket total 40.01 ms ≠ ledger's 41.03 ms (~1 ms gap, flagged unexplained at 60/ideas.md:5); kernel row is inferred as span−host-window (reconcile.md:78).
4. Drafter 5.5–7.0 ms is unlabeled in its source (GUESS context) and reconcile.md:82 says its share is unmeasured; treat 60/ideas.md:24's "MEASURED" label as wrong. lm_head has no standalone bucket.
5. Sum 123.38 vs wall 123.41 → closure −0.03 ms; the spec-20 "33 ms missing" question is closed (reconcile.md:114).
6. `gpu_ms/wall_ms = 99.8%` is an identity (GPU ticket spans the load wait), not a busy measure — 69/implementation_notes.md:48–49.
7. T2 trace is one run, trace adds host work, and its 239 MB/cycle differs from spec 29's 179 MB (different prompt) — its cycle numbers do not transfer to the ledger (60/ideas.md:203–205).
8. T3: demand's 2.96 GB/s is a share of a drive already at its 4.49–4.73 GB/s ceiling; AHEAD_READERS=2 raised demand rate but bytes rose 20% and tok/s fell — scheduling cannot close the gap (60/ideas.md:240–245).
9. 70 T1/T8/T16 are assignment briefs only (no `out/` results on disk); they set gates (SSD busy ≥90% kills prefetch; fusion ≥3 ms/cycle; T(W)) but contributed no measured ledger numbers. splash-overlap-* / splash-ssd-* only support "GPU/expert overlap already ships" and the 4.5–4.8 GB/s SSD ceiling (SESSION-2026-11-15-insights.md:21,39).
10. Dead-list check done (ideas-25tps README, SIXTY_SHORTLIST): 01/12/13/19/20 and D28 cost-model are dead — F2 is fact extraction only; no idea re-proposed.
