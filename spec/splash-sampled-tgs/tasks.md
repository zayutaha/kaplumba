# Tasks — splash-sampled-tgs

Engine commits are on `~/.kaplumba/dev/wt-packed` (branch `agent/packed-experts`) unless noted.
Kaplumba commits are on this repo. Speeds marked *greedy* are historical and diagnostic only.

## T0 — Work done before the metric change (record; all output-exact)

| id | status | commit | result |
|----|--------|--------|--------|
| T0.1 | done | 487b8b4 | packed expert file + early ahead reads (`SPLASH_EXPERT_PACKED`, `SPLASH_EXPERT_EARLY_AHEAD`) |
| T0.2 | done | 922afb2 | `SPLASH_EXPERT_DEFER_AHEAD_WAIT`: SSD 4.54–4.64 GB/s sustained |
| T0.3 | done | e457162, 985a67e | LRFU expert cache (decode-only votes): greedy 14.0 → 14.7 tok/s at 16 GB (+5%) |
| T0.4 | done | e12eddf (wt-draftq) | DFlash draft precision af4/af6/af8/bf16: af4g64 best (acceptance ≈ equal, smallest) |
| T0.5 | done | fe22ff6, 93d5a86f | clairvoyant oracle: perfect prefetch + Belady = 24.68 tok/s greedy prose ceiling at 16 GB |
| T0.6 | done | e97aa28b | MTP head acceptance on prose 2.5–2.7 tok/step (llama.cpp); no gain over DFlash |
| T0.7 | done | 856d662d | repetitive/predictable output 47.2 tok/s greedy (8 tok/cycle) |
| T0.8 | done | bfa26465, 504b87e8, 707cfdeb | decode-trace cache simulator (±0.01 of live); ARC no gain; per-layer realloc +~1.7 pts |
| T0.9 | done | 9b40e9c | decode arena growth / pre-prefill shrink (`SPLASH_EXPERT_DECODE_BYTES`) |
| T0.10 | done | 943a1eb, 359eea2d | arm growth only after bootstrap memory audit (fixed `runtime_reserve_exceeded` crash) |
| T0.11 | in progress | — | retry refused growth at decode step boundaries (governor still charged released prefill arena) |
| T0.12 | done | (outside repo) | `~/.kaplumba/bin/splash-chat` interactive CLI with recommended sampling; user measured **7.7 tok/s sampled** |

## T1 — Sampled tg/s

| id | status | commit | intent / test |
|----|--------|--------|---------------|
| T1.1 | done | (this commit) | sampled harness `bench/probe3.py`, `bench/samp_run.sh` (preset, seed, hash) |
| T1.2 | running | — | sampled baseline ×2 + determinism check; greedy reference ×1 |
| T1.3 | done | (next commit) | code read: sampled batch verifies all 8 rows; draft q unfiltered; exact rejection sampling (plan.md) |
| T1.3a | done | (next commit) | sampled: auto(8 rows) 8.7, fixed3 12.7, fixed2 13.4 tg/s; CLI → fixed2 |
| T1.4b | in progress | — | draft q applies top_k/top_p/min_p (SPLASH_DRAFT_MATCH_SAMPLER), kernel exactness test |
| T1.5 | pending | — | re-run arena growth (T0.11) A/B under sampling |
| T1.6 | pending | — | update splash-chat engine snapshot to best verified config |
