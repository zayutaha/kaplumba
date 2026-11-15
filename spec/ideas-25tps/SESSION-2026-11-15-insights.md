# Session log 2026-11-15 — SSD, GPU, cache-hit research (all insights)

Coordinator log of everything tried in this session. Numbers are measured unless marked EST. Detail lives in each spec's
implementation_notes.md; agy verdicts are also in ~/.kaplumba/scratch/research/agy/tried-ledger.md ("2026-11-15" / "r42"/"r43").

## The picture that emerged
```text
cycle ~110 ms (≈1.9 tokens):  GPU kernels ~40 ms  +  host steps ~68 ms, mostly blocked on expert reads
disk during waits: already at its ceiling (~4.3 GB/s)
bytes/token live: 213 MB = ~177 MB really needed (2.0 MB/expert) + ~40 MB unused speculative
=> speed is set by bytes needed from disk = (1 - kept-hit) x routed experts x 2 MB
```
- Kept (resident) hit live ≈ 80-81% with production LRFU. Belady (perfect future) at same capacity: 87.5%.
- Ready-when-needed live ≈ 86% (resident + source-ready). Prefetch can raise "ready" but NOT bytes; only kept-hit cuts bytes.
- EST tg/s: 95% ready at low waste ≈ 22-25; + kept → 87% ≈ 30-35; GPU-only ceiling ≈ 47.
- User goal (2026-11-15): ≥95% ready AND kept pushed toward 87.5%; no memory increase; no quality loss; no rule relaxed.

## SSD
| item | result | where |
|---|---|---|
| Raw SSD ceiling, experts.bin, F_NOCACHE, 0.7-32 MB, QD1-64, random+seq | ~4.8 GB/s max; 0.7 MB QD≥4 ≈4.5; QD1 0.7 MB 2.3 | splash-ssd-stall-rootcause/evidence/ssdsweep-20261115.txt |
| 6 GB/s | not reachable on this SSD; the 6.36 reading was page-cache contaminated | same |
| Old "1.65 GB/s" | derived (109 MB / 66 ms), never measured — wrong | splash-25tps-research-r2/report.md |
| Abliterated shard2 | 2.85 GB/s (fragmented aria2 download) | sweep |
| Disk 95% full (24 GiB free) | noted | — |
| Cap spec reads in flight (SPLASH_SSD_SPEC_DEPTH) | +0.3/+0.5% noise, kill | splash-ssd-fill-gaps |
| AHEAD_READERS=8 / PREFETCH_LIMIT 14 | −4.6% / +2.0% noise | same |
| Device idle 22% of cycle | only during GPU compute, when nothing is wanted | same |
| SPLASH_SSD_TRACE per-read ring | built, agent/ssd-fill 7255791 | same |

## GPU / host
| item | result | where |
|---|---|---|
| Cycle breakdown | GPU-only 39.4 ms (MoE 16.7, dense 15.2, repack 2.6, rest <6); host-step window 67.7; pickup/signal/gap 5.8; closes to 0.03% | splash-gpu-step-diet |
| Dense dispatch fusion | already fused; headroom ≤4.6 ms | same |
| MoE tile variants | −2.5…+0.4% noise | same |
| Pre-read host staging (overlap D1) | 0.18 ms — dead | same |
| Earlier "77 ms GPU+host" framing | wrong; disk-bound host-step window dominates | — |
| GPU/expert overlap | already ships (SPLASH_EXPERT_EXECUTION=overlap); research kill | splash-overlap-expert-wait |

## Verify / drafter
| item | result | where |
|---|---|---|
| Engine tau | 1.88-1.95 (server's "2.1 tok/cycle" miscounts) | ideas-25tps/29 |
| fixed3 verify rows | −6.3% (13.37 vs 14.26), tau +6%, cycle +19%, +50 MB/cycle; extra row ≈27 ms | ideas-25tps/32 V1 |
| Resident-row gate | 11.6% cycles eligible, ceiling +2.9%; no pre-encode signal past anchor | ideas-25tps/33 |
| Residency-biased drafter | 87% of draft-only misses avoidable at zero acceptance cost (upper bound); acceptance cost unknown — needs live candidate-logit capture | ideas-25tps/32 V2 — OPEN |

## Memory
| item | result | where |
|---|---|---|
| STREAM_TOKEN_EMBD | already default (−311 MB in baseline) | ideas-25tps/34 |
| Draft codebooks int8 | −79 MB footprint, exact, tg/s −1.5% noise; not deployed (agent/memsplit dbfa39a) | same |
| Launcher uses SLOTS_BY_LAYER=optimal (4187) | --expert-memory alone adds no slots | same |
| abab.py footprint | was rounded GB; fixed to bytes (`footprint -p PID -f bytes`) | same |
| Lossless BF16 squeeze | in-engine BF16 only ~400-520 MB → ~100 MB | ledger:115 |
| Expert compression | 7.9 bits/byte, zstd ≤3% — dead | ssd-r20 |

## Prefetch timing
| item | result | where |
|---|---|---|
| Early-ahead | already ships; next block's spec batch submitted ~0.09 ms after demand | ideas-25tps/35 |
| Correct-but-late predictions | 43% of demand loads (older run said 27%) | 35 |
| Deferred wait for in-flight spec reads | 9.76 ms/cycle; demand wait 34.6 | ideas-25tps/36 |
| Spec submit sits after the deferred wait loop | lever (a) ceiling 8.2 ms/cycle → spec 39 | 36 |
| Order by confidence / drop low-confidence | −1.0 ms / net negative at every threshold | 36 |
| Trace fields P/C/W,F + expert id + Q confidence | agent/latetrace afccb88, 6c43173 | 36 |
| Never-started late predictions (38%) | already promoted to demand, no byte loss; ceiling 2 ms | ideas-25tps/41 |
| Duplicate reads | none (piece splits) | 41 |
| "50 MB/token unattributed" | prefill reads miscounted as decode | 41 |
| Expert size | 2.0 MB (not 1.4) → needed-bytes floor ~177 MB/token | 41 |
| Hit mix live | resident 80-81, source-ready 5.4, predicted-late 7.9 (49% in-flight, 38% never started, 12% both), unpredicted 5.6 | ideas-25tps/38 |
| Logistic prefetch scorer | precision .63→.73 at recall .70 live; tg/s flat (−3…+1%) | 38 (agent/precise 7b38449) |
| Schedule simulator | failed validation vs live (94% vs 86.5%) — do not trust | 38 |
| Early spec submit before deferred wait | built (agent/earlysub 42c5158, SPLASH_EARLY_SPEC_SUBMIT=1), identity PASS; ABAB running | ideas-25tps/39 — OPEN |

## Cache eviction (kept-hit)
Sim harness: r37/sim37.rb, r40-s*/; traces trace-b0, trace1k; 93 slots/layer; held-out second half.
| policy | held-out kept-hit |
|---|---|
| LRU | 74.6 |
| LRU + current-batch protection (= engine guard, SlotRecycler.cpp:133) | 76.7 |
| Hawkeye/OPTgen + protection | 77.2 |
| W-TinyLFU | 71 |
| reuse-distance EWMA | 74.4 |
| prefill-topic prior | 75.4-75.8 (worse) |
| hazard / burst-end N=150 | 77.4 |
| decayed frequency (EWMA, slow) | 78.6-79.0 (spec 38 own data: 79.4) |
| co-activation top-16 partners (768 KiB) | 78.8-79.3 |
| EWMA + co-activation | 79.3-79.5 |
| Belady | 87.5 |
- Production already runs LRFU (splash-chat SPLASH_EXPERT_CACHE_POLICY=lrfu, half-life 128 ≈ sim optimum) → live 80-81% already includes the frequency gain. Live LRFU half-life 400/1200: no change. Remaining online-eviction gain ≈ +0.4-0.5 pt.
- Sim gains did NOT transfer live once (EWMA); treat sim kept-hit gains with suspicion.
- Engine has a Belady hook: SlotRecycler::setNextUse / farthestUse.

## agy rounds (r42 turns 1-6, r43 a/b/c, r40 S1-S6)
~30 ideas; most killed on verification (wrong premises: "SSD idle", "+2.5 ms/row", "lookahead precision 0.959" from a nonexistent spec,
mid-stack early exit, 4-layer coalescing, mmap clean pages, ANE frees RAM, prefill-arena aliasing raises steady memory).
Useful: pipeline map + spec-39 invariant checklist (turn6), co-activation sim (S2), waste anatomy (S3: tail rank 5-9 = 62.5% waste;
cap k=4 saves 6.5% bytes keeping 93.8% hits). Open: S5 cross-layer slot pooling, S6 multi-turn prefill isolation.

## Other findings
- TTFT: 127-token prompt 17.8 s incl. a 14-19 s gap after cycle 2 (cap4) → ideas-25tps/42 — OPEN.
- Footprint guard can trip "sample stale" mid-run (spec 39 ABAB, 18:52-19:07) — watch for recurrence.
- Harness gotchas: unique ports per agent (18971 spec 38, 18983 spec 39); never wrap harness in lockf; no nohup duplicates;
  kill by pid; ident.py needs absolute outdir; ~/.kaplumba/bin/stack/splash has no trace stamps (use rc29/latetrace builds for traces).
- Some agents committed .py analysis scripts under spec evidence/ (spec 41) — conflicts with the no-Python rule; move to scratch if enforced.

## Open threads (as of writing)
1. spec 39 ABAB (early spec submit) — keep if ≥+3% non-overlapping.
2. spec 42 TTFT gap.
3. agy S5 (cross-layer pooling), S6 (multi-turn prefill isolation).
4. Residency-biased drafter q̃ (exact via verifier using q̃) — needs live candidate capture.
