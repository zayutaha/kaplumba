Dead list — decode-speed ideas only. Sources: 67 discussion (all rounds), 68, 69, 70 (LOG / EXTREME_LOG / SHORTLIST). Numbers verified by reading each cited file.

| idea (short) | verdict | the number that killed it | source path:line |
|---|---|---|---|
| 67: prompt-lookup-codrafter | KILL | copied token right ~45% vs drafter 90%; best switch policy +0.03% τ | 67-decode-2x/discussion/01-codex-log.txt:87 |
| 67: self-draft phase 2 (resident-only) | KILL | 12–21% routes missing/block, MoE error 9–17%/block, 0/180 tokens fully resident | 01-codex-log.txt:90 |
| 67: shadow-routing-prefetch | KILL | agreement 79–88% (<85% early-layer gate) | 01-codex-log.txt:89 |
| 67: wrapper-overhead-audit | DONE | wrapper = 0.4 ms/token | 01-codex-log.txt:91 |
| 67: layer-aware eviction | KILL | no gain vs LRU in sim | 01-codex-log.txt:92 |
| 67: margin-aware overprefetch | KILL | +20% bytes, no tok/s (A 13.5–19.8, B 14.0–19.1) | 01-codex-log.txt:94 |
| 67: token-table prefetch (spec 11) | KILL | precision 70–90%; ABAB off 17.1–17.6/18.8–19.9 vs on 16.1–17.3/18.6–20.9 | 01-codex-log.txt:96 |
| 67: drafter critical path | DONE | CPU tail 2.2 ms/cycle (1.5%), drafting inside GPU window | 01-codex-log.txt:97 |
| 67: wavefront verify | KILL | sim 0.4–1.9 ms/cycle (≤2%), ceiling ~6% | 01-codex-log.txt:98 |
| 67: idle-turn hot pins | KILL | lose 7.5 hit-rate points in sim | 01-codex-log.txt:99 |
| 67: elastic KV budget (+300 MB) | KILL | +0.9 pt only | 01-codex-log.txt:101 |
| 67: cache-policy simulator | DONE | LRU 75%, Belady 87.6%; LFU/hot-pin/layer-aware no better | 01-codex-log.txt:102 |
| 67: dense-kernel bandwidth rewrite | KILL | isolated q80 already 182–240 GB/s (118 was contention artifact); ~168 small dispatches/cycle | 01-codex-log.txt:103 |
| 67: drafter-sampler alignment / presence / bonus seed | KILL | aligned-q offline +0.6% τ; presence measured negative online; dynamic block/bonus ≤+0.1% | 01-codex-log.txt:104 |
| 67: missing-33ms audit | DONE | kernels 38.3, SSD 50.0, signal 3.5, encode 1.3, other 7.5 ms; launch plumbing ~5 ms (5%) | 01-codex-log.txt:105 |
| 67: verify truncation beyond 4 rows | KILL (already shipped) | trace S3 = 0% further gain | 01-codex-log.txt:116 |
| 67: speculative admission isolation | KILL | −3 to −13.5% | 01-codex-log.txt:117 |
| 67: draft-guided retention | KILL | oracle ceiling only +3.5% | 01-codex-log.txt:118 |
| 67: deeper lookahead / reader-count sweep / zstd / KQuant / Markov predictor / unconditional tree verify / free-rider branches / page-cache double-copy | KILL | dead list; free-riders +1–5%; Markov 79% recall only at 128 candidates | 01-codex-log.txt:109-111 |
| 67: per-layer slot realloc (spec 28) | PARTIAL | +2.2% est vs +5% gate FAIL; kept only as stackable minor | 01-codex-log.txt:121 |
| 67: split memory / int4 codebook (spec 34) | KILL | −79 MB achievable vs −250 MB gate; τ 1.733→1.695, within noise | 02-log.txt:173-180 |
| 67: drafter int8 only | PARTIAL | −125 MB Metal/−79 MB footprint, τ unchanged, exact, not deployed | 02-log.txt:180 |
| 67: residency-biased TokenExpertTable (spec 44) | KILL | ≤8.8% of draft misses, ≤6.5% bytes, below +3% keep bar | 02-log.txt:187-189 |
| 67: all-rows verify (`--verify-rows all`) | KILL | 2.0× cycle (237 vs 112 ms) for +0.45 τ; 9.02 vs 14.63 tok/s | 02-log.txt:158-159 |
| 67: draft-row down-weighting in cache | KILL | kept-hit falls at every half-life (W=0: 79.2–81.6% vs 82.3% LRFU) | 02-log.txt:345; 04-log.txt:35-36 |
| 67: drafter fine-tune (×4 variants) | KILL | T5 collapsed 2.058→0.068 tok/cycle; corrected held-out τ 2.3809→2.3749 flat | 02-log.txt:448,526 |
| 67: logistic prefetch scorer (spec 38) | KILL | precision .63→.73 at recall .70, tg/s flat −3…+1% | 03-log.txt:73 |
| 67: early spec submit before deferred wait (spec 39) | KILL | ceiling 8.22 ms → measured −0.5% (15.23 vs 15.15) | 03-log.txt:75,186 |
| 67: confidence ordering / drop low-confidence reads | KILL | −1.0 ms / net negative at every threshold | 03-log.txt:66 |
| 67: depth-2 lookahead (spec 46) | KILL | 12.25 vs 13.37 tok/s (−8%), +11 MB/token | 03-log.txt:126 |
| 67: global LRFU pool (spec 46) | KILL | ≤0.5% tg/s, far under +2% keep gate; large refactor | 03-log.txt:128 |
| 67: cache-harvest into slots (spec 48) | KILL | +5% did not reproduce, C/A 0.986 (14.20 vs 14.00), 5-pair retest | 03-log.txt:258,263 |
| 67: late-prediction rescue (spec 35) | KILL | no lever ≥5 ms/cycle; best ≤3 ms | 03-log.txt:71-72 |
| 67: consumed-first reorder / confidence drop (spec 36 b,c) | KILL | 1.72 ms oracle; real confidence −1.01 ms | 03-log.txt:76-78 |
| 67: shadow routing (spec 05) | KILL | missed early-layer accuracy gate | 03-answer.md:7 |
| 67: Hawkeye + protection (spec 37) | KILL | +0.43–0.51 pt over live-equivalent baseline, <1% tg/s | 04-log.txt:82 |
| 67: layer-aware eviction, global pool | KILL | −0.4 pt | 04-log.txt:29 |
| 67: lifetime frequency / hot pin / TinyLFU / reuse-distance | KILL | all lost to LRU/LRFU | 04-log.txt:103 |
| 67: horizon-limited next-use predictor (spec 47) | KILL | H=1 80.9, H=8 84.2, H=∞ 87.0; real 1-cycle predictor 80.5 | 04-log.txt:37 |
| 67: online replacement policy overall | KILL | at most +1% from replacement; +5% only as stretch with overlap | 04-log.txt:97 |
| 68: learned proofreader probe (1.40M params) | KILL (NO-GO) | 16.64 vs 16.81 tok/s as-is (−1.01%); switching precision 5.6–8.5% | 68-draft-proofreader/evidence/t3/t3-report.md:7,110,122-128,154-159 |
| 68: oracle top-8 proofreader ceiling | PARTIAL (oracle only) | τ 4.129@W=5→23.99 tok/s, but rescored τ 3.641→21.15; needs perfect hindsight | 68/evidence/t2/report.md:6,133; t3/t3-report.md:6 |
| 69: page-cache L2 flags (`SPLASH_EXPERT_READ_CACHE` + `SPLASH_WEIGHT_SELECTIVE_CACHE_BYTES`) | DONE (shipped) | +1.72 tok/s (A 9.14 → B 10.855), footprint identical | 69-ten-gb-no-loss/implementation_notes.md:113-118 |
| 69: R7 file-backed arena + mlock | KILL | 17.60 GB wired, 5.53 GB swap, 22.75/24 GB used; hidden ~9 GB | 69/implementation_notes.md:236-247 |
| 69: R7 file-backed arena without mlock | KILL | 7% slower (8.38 vs 8.97), host work +21%; Metal still wires 17 GB | 69/implementation_notes.md:256-270 |
| 69: causal eviction (next-use / hybrid H≤16) | KILL | H=0/1/2/4/8/16 all 56.2% = LRU; only H=∞ 74.7% | 69/implementation_notes.md:163-169 |
| 69: decayed frequency / LRFU at 2,362 slots | KILL | freq 42.7→29.9%, LRFU 44.5→19.5% | 69/implementation_notes.md:151-161 |
| 69: per-block pools at 2,362 slots | KILL | shared 53.0% vs per-block 48.2% | 69/implementation_notes.md:147-149 |
| 69: isolate-below-7.9 GiB (R9) | KILL | shared costs only ~0.5 tok/s and has no floor | 69/implementation_notes.md:28-32 |
| 69: restore packed `experts.bin` | KILL (no gain) | 12.09 vs 12.34, inside noise, 11.46 GB unchanged | 69/implementation_notes.md:317-323 |
| 69: `SPLASH_PACKED_MERGE=1` | KILL | ABAB 11.95/11.52 < control 12.09–12.34 | 69/implementation_notes.md:330-339 |
| 69: `SSD_READERS=16`/`AHEAD_READERS=12` | KILL | 12.48, noise | 69/implementation_notes.md:336 |
| 69: `PREFETCH_LIMIT=16` | KILL | 12.41, noise | 69/implementation_notes.md:337 |
| 69: ARC / LRFU32 replacement at fixed memory | KILL | LRU 11.21, ARC 10.45, LRFU32 12.31 vs shipped default 12.1–12.5 | 69/implementation_notes.md:347-348 |
| 69: `--verify-rows all` | KILL | fails at load: 2,736-slot arena cannot service a 790-key load | 69/implementation_notes.md:352-355 |
| 69: `SPLASH_EXPERT_TOKEN_TABLE=3` at 10 GB | KILL | 11.91 vs BASE 12.19 tok/s | 69/implementation_notes.md:383-385 |
| 69: NonMma decode (`SPLASH_MOE_TILE=nm`) | KILL | 9–23% slower | 69/implementation_notes.md:356 |
| 69: 15 GB / 4,464-slot config | KILL (user reverted) | 15.91 GB; "the whole point was to NOT make it 15 gigs" | 69/implementation_notes.md:378-382 |
| 69: 48→1 host-step command buffers | KILL (ceiling) | ≤+0.45 tok/s, high risk, timing claim withdrawn | 69/research-agents/implementation_notes.md:5-6 |
| 69: per-expert arrival gating | KILL | ≤+0.6 tok/s, prior killed by host-step overhead | 69/research-agents/implementation_notes.md:6-7 |
| 69: fewer/fused dense decode dispatches | KILL (ceiling) | ≤+0.4 tok/s | 69/research-agents/implementation_notes.md:7 |
| 69: wider verify at 2,736 slots | KILL | negative | 69/research-agents/implementation_notes.md:8 |
| 69: 2Q / router-score victim / freq-among-oldest / multi-row pinning / per-block caps / static top-2362 | KILL | 2Q 18–31%, router 52.2–52.9%, freq 53.22% (+0.18pp noise), pinning 52.9–53.2%, caps 49.5–53.0%, static 45.6% | 69/research-agents/implementation_notes.md:17-22 |
| 70: generation stamp vs sort+unique in `prepare()` | PARTIAL (CPU-verified only) | 275,029→5,074 ns/command (−98.2%); real decode graph unmeasured | 70/ideas/SHORTLIST.md:9-29 |
| 70: released-prefill arena growth | KILL | `configured_memory_limit_bytes=0` at 10.7 GB → patch changes nothing | 70/ideas/SHORTLIST.md:33-41 |
| 70: cost-min verify width per cycle | KILL | 49.18→48.42 ms/token = 1.55% < 3% gate; auto already ~2.28 rows | 70/ideas/SHORTLIST.md:45-51 |
| 70: skip unused verify rows in dense projections | PARTIAL (conditional) | 17.7% ALU upper bound (2.66 ms of 15 ms dense), weight-bound → needs GPU A/B | 70/ideas/SHORTLIST.md:55-66 |
| 70: sample/accept only R verify rows | PARTIAL (correctness PASS, speed unmeasured) | R<8 in 100% of sampled cycles; no tok/s measured | 70/ideas/SHORTLIST.md:70-81 |
| 70: packed expert-major file | KILL (as implemented) | 5-iovec merged path 1,588 MB/s = 0.73× vs 3,270 MB/s single preadv | 70/ideas/SHORTLIST.md:85-92 |
| 70: within-cycle read dedupe | KILL | correctly grouped duplicates 0.00%, ceiling 0.48% < 10% gate | 70/ideas/SHORTLIST.md:94-99 |
| 70: one-alignment-per-slot padding | KILL | 0.0224% waste < 1% gate (slot-major would ADD 26.9 MB) | 70/ideas/SHORTLIST.md:100 |
| 70: cycle-phase victim predictor | KILL | evict-MAX 10.74%, evict-MIN 53.12%, best 2.83pp under 56% gate; mathematically inert | 70/ideas/SHORTLIST.md:103-109 |
| 70: accepted-mass siblings / value-a-row / q^β | KILL | uniform optimal 0.00%; w=0 best; β=0.6 +0.0038% (sign flips with seed) | 70/ideas/SHORTLIST.md:111-117 |
| 70: SSD need-by deadlines / spec→demand promotion | KILL | 0.0000% of spec bytes have <1 ms life at 100 ms flat deadline; 0 bytes cancelled-then-re-read | 70/ideas/SHORTLIST.md:119-126 |
| 70: demand reads bypass page cache | KILL | warmed-at-demand delta 0; +0.118 pp at measured cap, −16.3 to −34.2 pp at larger caps | 70/ideas/SHORTLIST.md:128-136 |
| 70: idle refill | KILL | +0.012 pt primary, −0.002 pt 5-seed, best +0.598 pt << 3 pt gate; inverted sabotage same gain | 70/ideas/SHORTLIST.md:138-146 |
| 70: IQ3_S scale de-duplication | KILL | 2.56% whole-shard bytes (4.10% 16→12 B repack bit-infeasible); 0% SSD read reduction | 70/ideas/SHORTLIST.md:198-205 |
| 70: resident-expert self-draft (re-proposal) | KILL / UNVERIFIED | τ 2.84→5.53 (1.94×) is τ only; ≥8 extra forwards uncounted; prior phase-2 KILL | 70/ideas/SHORTLIST.md:173-184; EXTREME_LOG.md:8-20 |
| 70: exact small-lever stack | KILL (ceiling) | +0.2% measured, +4.9% generous ceiling | 70/ideas/EXTREME_LOG.md:24,93 |
| 70: +30% at 10.7 GB | KILL | needs ~+5 GB arena (to ~15.7 GB) or a quality waiver | 70/ideas/EXTREME_LOG.md:31,52 |
| 70: pre-issue all 48 layers' reads | KILL | +35% needs +52.8 GB residency | 70/ideas/EXTREME_LOG.md:45 |
| 70: full weight residency | KILL | needs +30.7 GB, physically impossible | 70/ideas/EXTREME_LOG.md:80 |
| 70: fp16 scale transcode / co-aligned 3-bit state / 3-bit repack | KILL | +9 GB and 82–88% of scale products change; 3.6× GEMV needs ~64 GB; lossy (13 of 16 bits dropped) | 70/ideas/EXTREME_LOG.md:48,66,92 |
| 70: top-k 10→6 / 3→2 bpw / 19-layer skip | KILL (quality waiver) | +35–60% / +40–60% / +30–35% but changes answers | 70/ideas/EXTREME_LOG.md:54,85-86 |
| 70: fp32 tree combine | KILL | inexact | 70/ideas/EXTREME_LOG.md:64 |
| 70: unused speculation simply off | KILL | 54% unused, net −5.4% | 70/ideas/EXTREME_LOG.md:83 |
| 70: defrag / expert-major layout | DONE (already applied) | +22.8% live | 70/ideas/EXTREME_LOG.md:82 |
| 70: wave/SG/register sweeps; attention split/GQA/window | KILL | occupancy 95% of 203 GB/s, sweeps inside noise; attention split ≤0.03%, GQA 0%, window 0%, attention 2.5% of step | 70/ideas/EXTREME_LOG.md:56,58-59 |
| 70: persistent kernel / command buffer | KILL (ceiling) | +3–5% only, host gap 5.8 ms/cycle | 70/ideas/EXTREME_LOG.md:44 |
| 70: phase-3b dense fusion (T16) | KILL | 0.041 ms/cycle vs 3 ms gate | 70/implementation_notes.md:56-57 |
| 70: protect-only decode slots (T14 R0) | KILL | median −6.9 pt cold-start gap | 70/implementation_notes.md:57-58 |
| 70: multi-candidate verify at W=8 | PARTIAL / likely NO-GO | τ=3.1395 vs oracle 3.64; needs T(W=8) ≤196 ms (only +22% over today's ~160 ms) | 70/implementation_notes.md:35-42 |
| 70: greedy auto verify | KILL (not exact) | not target-exact at token 108 | 70/ideas/LOG.md:326 |
| 70: per-arrival expert compute (T4) / demand-first priority / page-cache L2 | KILL (prior negatives) | each extra host step ~3.5 ms/cycle; reader sweeps and L2 already measured flat | 70/ideas/LOG.md:15-17 |

Notes:
1. Sources read in full: 67 `00-fable-decode-answer.md`, `01-codex-answer.md`, `02/03/04-answer.md` and logs `01-codex-log.txt`, `02-log.txt`, `03-log.txt`, `04-log.txt`; 68 `t2/report.md`, `t3/t3-report.md`; 69 `implementation_notes.md`, `tasks.md`, `research-agents/implementation_notes.md`; 70 `ideas/LOG.md`, `ideas/EXTREME_LOG.md`, `ideas/SHORTLIST.md`, `implementation_notes.md`, `tasks.md`.
2. The 67 round-1 dead block (`01-codex-log.txt:87-121`) is the agent quoting `ideas-25tps/README.md` (F8a's source); rows tagged 67 with original spec numbers are cross-refs — dedup against F8a/F8b.
3. Decode-only filter applied: prefill/TTFT-only entries (zero-remainder type-ahead, prefill scratch sizing, window-2×, group chunks, tail page) are omitted.
4. PARTIAL = mechanism/correctness passed but throughput unmeasured or oracle-only; these are not safe to treat as proven KILLs or as wins.
5. Two in-source corrections: 69's first page-cache "no gain" was invalid because the test binary lacked the flags (`69/implementation_notes.md:87-93`); 70 SHORTLIST kills each carry a sabotage + verifier session ID.
6. Only page-cache L2 flags are DONE and shipped (`+1.72 tok/s`, `69/implementation_notes.md:113-118`); everything else is killed, ceiling-bound, or CPU-only.
7. Consensus across all sources: every realizable exact lever is ≤~+5% (`EXTREME_LOG.md:24,93`); +30% requires +5 GB arena or a quality waiver (`EXTREME_LOG.md:31,52`).
8. Resident self-draft is the only τ-verified large idea (1.94× τ) but throughput is unmeasured and it was already killed in phase 2 — treat as possible KILL, not a win (`SHORTLIST.md:173-184`).
9. NOT FOUND: no `FACTS.md` in the 73 folder yet (no §Dead to cross-check); no round-00 log for 67 (only the answer file exists).
10. 12.19 vs 11.91 tok/s at 10 GB verified against `69/implementation_notes.md:383-385` (notes, not re-derived from the large `result.json`).
