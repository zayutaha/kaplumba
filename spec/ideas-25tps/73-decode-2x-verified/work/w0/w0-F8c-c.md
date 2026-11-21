| idea (short) | verdict | the number that killed it (label) | source path:line |
|---|---|---|---|
| **67 rounds 1–4 — 2x under user constraints (overall)** | KILL | yield fixed ~1.88 tok/cycle ⇒ need 61.7 ms cycle, but perfect-overlap floor 73.5 ms = 25.6 tok/s (DERIVED); useful traffic ~177 MB/tok at 4.53 GB/s | 67-decode-2x/spec.md:16-19; 03-answer.md:1-3 |
| 67: wider / fixed-width verify | KILL | +6% yield for +19% cycle time @15GB (MEASURED); all-rows verify fails at load: `leased=46 total_slots=46 load=790` (MEASURED) | 00-fable-decode-answer.md:28; 01-codex-answer.md:7; 69-ten-gb-no-loss/implementation_notes.md:353-355 |
| 67: tree / sibling branches (round 2) | KILL | median cycles 112→237 ms, demand 93→259 MB/emitted tok @15GB (MEASURED); free-rider branches only 1–5% | 02-answer.md:9 |
| 67: more demand bandwidth / bigger reads | KILL | demand busy 2.96→3.30 GB/s but wait 80.5→85.6 ms and bytes 239→287 MB (MEASURED); single-reader 4.70 GB/s saves only 1.4 ms (DERIVED) | 00-fable-decode-answer.md:19-20; 02-answer.md:3 |
| 67: condition later guesses on first guess + wider verify | PARTIAL | GUESS budget 3.0 tok/cycle, +5 ms draft +15 ms verify → 20.9 tok/s @15GB (DERIVED) — far below 2x | 01-codex-answer.md:9 |
| 67: rescore candidates by shared expert reads | PARTIAL | oracle ceiling 87% of draft-only misses at zero acceptance cost (DERIVED); needs 70 MB exposed reads gone | 01-codex-answer.md:13-15 |
| 67: cold-expert compute on each arrival | PARTIAL | 20 ms assumption withdrawn to ≤8 ms; 6 ms saved → 16.0 tok/s @15GB (DERIVED); overall stretch ≤+5% | 02-answer.md:1; 03-answer.md:11-14; spec.md:22 |
| 67: longest-piece-first within demand batch | PARTIAL | 0.86 ms expected, 0–1 ms; all three Fable micro-ideas → 15.4–15.7 tok/s @15GB (GUESS) | 00-fable-decode-answer.md:22-26; 03-answer.md:12 |
| 67: drafter proposalQkv reorder / deferred-retry copy | PARTIAL | ~0.42 ms and ~0.27 ms @15GB (GUESS) | 00-fable-decode-answer.md:23-25 |
| 67: better drafter / fine-tune | KILL | corrected fine-tune held-out yield 2.3809→2.3749 (MEASURED flat/negative); mean 2.164 verify rows caps yield @15GB | 02-answer.md:7; 68-draft-proofreader/spec.md:20 |
| 67: more cache (bigger arena) | KILL | +2.30 GB → LRU hits 75.0→81.1% in replay (MEASURED); +113 MiB staging reclaim → 15.25→16.02 tok/s but failed later 5-pair retest | 02-answer.md:11; 03-answer.md:3 |
| 67: prediction/prefetch family (05/09/11/14/36/38/39/46) | KILL | 1-layer 73%P/70%R no speed; deeper +11 MB/tok and −8%; 8.22 ms early-submit ceiling → −0.5%; +20% bytes flat; idle pins −7.5 pt (MEASURED) | 03-answer.md:5-7; spec.md:19 |
| 67: eviction / Hawkeye / 1-cycle foresight | KILL | live LRFU 80.5% vs Belady 87–88%; Hawkeye +0.43–0.51 pt; 1-cycle 80.9%, 8-cycle 84.2%; replacement alone ≤1% (MEASURED) | 04-answer.md:1-9; spec.md:20-23 |
| 67: per-layer slot resizing (spec 28) | KILL | held-out +2.2% vs +5% gate @15GB (DERIVED) | 04-answer.md:7; 01-codex-log.txt:121 |
| 67: prompt-lookup codrafter / offline | KILL | copied token right ~45% vs drafter 90%; best switch +0.03% τ (MEASURED) | 01-codex-log.txt:87,107 |
| 67: self-draft phase 2 | KILL | 12–21% routes missing/block, 9–17% MoE output error, 0/180 tokens fully resident (MEASURED) | 01-codex-log.txt:90 |
| 67: shadow routing / margin overprefetch / token-table prefetch / idle-turn pins | KILL | accuracy gate missed; +20% bytes flat; 70–90% precision flat; −7.5 hit pt (MEASURED) | 01-codex-log.txt:89,94,96,99; 03-answer.md:7 |
| 67: layer-aware eviction (07) / margin-aware prefetch (09) | KILL | no gain vs LRU in sim; +20% bytes and no tg/s (MEASURED) | 01-codex-log.txt:92,94 |
| 67: wavefront verify (13) / speculative admission isolation | KILL | 0.4–1.9 ms/cycle (≤2%, ceiling ~6%); isolation −3 to −13.5% (MEASURED) | 01-codex-log.txt:98,117 |
| 67: dense-kernel bandwidth (19) / drafter critical path (12) | KILL | isolated q80 kernel already 182–240 GB/s; CPU tail 2.2 ms/cycle (1.5%) (MEASURED) | 01-codex-log.txt:97,104 |
| 67: drafter-sampler alignment (21) / draft-guided retention | KILL | aligned-q +0.6% τ; penalties negative online; block/bonus-seed ≤+0.1%; retention oracle +3.5% (MEASURED) | 01-codex-log.txt:106,118 |
| 67: elastic KV budget (16) | KILL | +300 MB slots → only +0.9 hit pt (MEASURED) | 01-codex-log.txt:103 |
| 67: verify truncation / GPU-expert overlap | DONE (already shipped, dead) | sampled verify capped at 4 rows, trace S3 0% further gain; overlap ships via `SPLASH_EXPERT_EXECUTION=overlap` | 01-codex-log.txt:116,140 |
| 67: pre-read host staging / cap spec reads in flight | KILL | 0.18 ms; +0.3/+0.5% noise (MEASURED) | 01-codex-log.txt:135,139 |
| 67: logistic prefetch scorer (38) / provisional lookahead (26 h2) | KILL | precision .63→.73 at recall .70, tg/s flat −3…+1%; lookahead = current 1-layer (MEASURED) | 01-codex-log.txt:119,153 |
| 67: zstd, KQuant, drafter fine-tune ×4, Markov expert, deeper lookahead, reader count | KILL (inherited dead list) | no single number in 67; listed as dead at log line 109 (NOT FOUND: per-item numbers) | 01-codex-log.txt:109 |
| **68 — learned proofreader / candidate re-ranking** | KILL | held-out 16.64 vs as-is best 16.81 tok/s = **−1.01%**; switching precision only 5.6–8.5%; gate was +30% (MEASURED/DERIVED) | 68-draft-proofreader/evidence/t3/t3-report.md:154-159; tasks.md:17 |
| 68: oracle top-8 proofreader bound | DONE (offline bound only) | τ 4.129 @W5 → 23.99 tok/s (+57.8%), but oracle knows the realised sample; not realisable (DERIVED) | evidence/t2/report.md:4-7,135-136 |
| 68: rescore positions 5–7 against continuation | DONE | α₅–α₇ = 60.9–67.5%, top-16 hit 65.7–70.3%; oracle top-8 τ 4.234 @W8 = 17.79 tok/s (cost 237.95 ms) (MEASURED/DERIVED) | evidence/t3/t3-report.md:5-6,33-39,71-72 |
| 68: conservative switching threshold θ | KILL | precision 5.6–8.5% across θ=0…5; best 16.81 tok/s only recovers baseline (MEASURED/DERIVED) | evidence/t3/t3-report.md:120-128,137-140 |
| **69 — page-cache flags as L2 (first "no gain")** | INVALIDATED, then DONE (+1.7 tok/s) | first arms ran binary lacking both flags (0 occurrences); controlled ABAB A 9.14 vs B 10.855 tok/s = +1.72 (MEASURED) | 69-ten-gb-no-loss/implementation_notes.md:71-84,87-113 |
| 69: eviction / next-use policies at 2362 slots | KILL | Belady 74.2% vs LRU 53.0%; decayed freq + LRFU hurt (44.5/31.0/19.5%); hybrid H=0…24 all 56.2%, H=48 56.8%, only H=∞ 74.7%; 1-block lookahead = zero benefit (MEASURED) | implementation_notes.md:123-169; research-agents/implementation_notes.md:16-25 |
| 69: isolated / per-block pools at 10 GB | KILL | shared 53.0% vs per-block 48.2% hits at 2362; per-block wins only at 1945 slots (MEASURED) | implementation_notes.md:147-149 |
| 69: R7 file-backed arena + mlock | KILL | Wired Memory 17.60 GB, swap 5.53 GB, 22.75/24 GB used, only 1.2 GB free; kill → wired back to 3.77 GB (MEASURED) | implementation_notes.md:236-250 |
| 69: R7 file-backed arena without mlock | KILL | 8.38 vs 8.97 tok/s (−7%), host work +21%, GPU page faults (MEASURED) | implementation_notes.md:200-209,256-258 |
| 69: R7 file-backed arena, Metal wires it anyway | KILL | 17 GB wired, 548 MB free, 5.5 GB swap with mlock removed; process ~5.3 GB Mem (MEASURED) | implementation_notes.md:260-272 |
| 69: zero-copy mmap direct use (R7 design) | KILL | repacked slot 2,104,554 B vs native 2,045,992 B (2.9% larger) ⇒ no direct GPU read; 51.7 GB repack needs disk, only 5.8 GiB free (MEASURED) | plan.md:52-64; implementation_notes.md:178-198 |
| 69: restore packed experts.bin | KILL (flat) | 12.09 vs 12.34 tok/s (inside noise), footprint unchanged 11.46 GB (MEASURED) | implementation_notes.md:305-323 |
| 69: `SPLASH_PACKED_MERGE=1` | KILL | single run 13.09 looked promising, ABAB×2 11.95/11.52 → slower than control (MEASURED) | implementation_notes.md:330-340 |
| 69: `SPLASH_SSD_READERS=16` + `AHEAD_READERS=12`; `PREFETCH_LIMIT=16` | KILL | 12.48 / 12.41 vs baseline 12.09–12.54 = noise (MEASURED) | implementation_notes.md:332-338 |
| 69: replacement policy sweep at fixed 11.46 GB | KILL | LRU 11.21, ARC 10.45, LRFU32 12.31 vs current default 12.1–12.5 → shipped default best (MEASURED) | implementation_notes.md:347-348 |
| 69: `--verify-rows all` | KILL | fails at load: recycler `leased=46 total_slots=46 load=790`; 2736-slot arena cannot service all-rows (MEASURED) | implementation_notes.md:352-355 |
| 69: NonMma decode (`SPLASH_MOE_TILE=nm`) | KILL | 9–23% slower in splash-moe-nonmma-decode; not retried (MEASURED, other spec) | implementation_notes.md:356 |
| 69: `SPLASH_EXPERT_TOKEN_TABLE=3` at 10 GB | KILL | 11.91 vs BASE 12.19 tok/s (slower, rejected) (MEASURED) | implementation_notes.md:383-385 |
| 69: 15 GB config (10000M isolated, token table=3) | KILL (memory) | 14.84 tok/s but 15.91 GB footprint; user reverted: "the whole point was to NOT make it 15 gigs" (MEASURED) | implementation_notes.md:364-382 |
| 69: remove 48 host-step command-buffer boundaries | KILL (ceiling) | ≤+0.45 tok/s, high risk; timing claim withdrawn in spec 61 (DERIVED) | research-agents/implementation_notes.md:4-6 |
| 69: per-expert arrival gating; fused dense decode dispatches | KILL (ceiling) | ≤+0.6 and ≤+0.4 tok/s; arrival gating prior killed by host-step overhead (DERIVED) | research-agents/implementation_notes.md:5-9 |
| 69: further flag hunting | KILL | every flag-only win ≥3% already deployed (NOCACHE=1, MOE_TILE=staged, page-cache flags) or memory-increasing; best untested +0.35 tok/s (DERIVED) | research-agents/implementation_notes.md:11-14 |
| **70 — exact small-lever stack (all 30 decode agents)** | KILL (ceiling) | +0.2% measured, +4.9% generous ceiling; 10.7 GB → +30% needs ~+5 GB arena or a quality waiver (MEASURED/DERIVED) | EXTREME_LOG.md:24,31,93 |
| 70: resident-expert self-drafting | PARTIAL / possible KILL | τ 2.84→5.53 (1.94×) @W8 modelled q_res; exactness 1.1e-13; random-resident 1.94×→1.31×; step-time never counted (≥8 extra forwards), KEEP gate ≥22 tg/s; prior phase-2 KILL (MEASURED/DERIVED) | SHORTLIST.md:173-184; EXTREME_LOG.md:10-20,37-39 |
| 70: all causal Belady-gap policies | KILL | causal policies captured 0–0.5 pt of the 21-pt gap; min waiver +4 GB; full residency needs +30.7 GB physically impossible (MEASURED/DERIVED) | EXTREME_LOG.md:41,53,80,87-90 |
| 70: quality waivers (top-k 10→6, 3→2 bpw, layer skip, proofreader tokens) | KILL (quality rule) | proofreader changes 4–7% of tokens; attention-only layer skip +0.9%; top-k 10→6 +35–60% but quality waiver (DERIVED/GUESS) | EXTREME_LOG.md:26,54-55,85-86 |
| 70: fp16 transcode / 3-bit repack / pre-aligned 3-bit state | KILL | fp16 needs +9 GB and changes 82–88% of scale products; 3-bit repack lossy (13/16 bits dropped); 3-bit state needs ~64 GB (MEASURED/DERIVED) | EXTREME_LOG.md:48,66,92 |
| 70: pre-issue all 48 layers' reads | KILL | +35% but needs +52.8 GB residency (DERIVED) | EXTREME_LOG.md:45 |
| 70: one command buffer + reader-signalled events | KILL (ceiling) | +3–5% only; host gap 5.8 ms/cycle; 48→1 host steps ≤4.7%, zero-host ceiling +15.5% (DERIVED) | EXTREME_LOG.md:44,72,93 |
| 70: defrag +22.8% / hot-set pinning 1.6× / timing-aware prefetch | DONE / PARTIAL | defrag +22.8% live ALREADY APPLIED; pinning recovers topic-switch loss not new gain; prefetch 99.4–100% hits @6209 slots offline, throughput unmeasured (MEASURED) | EXTREME_LOG.md:78,82-84 |
| 70: state-staging scratch → slots | KILL | 0.119 GB → +0.7% projected; ABAB×5 FAILED, net 0 (MEASURED) | EXTREME_LOG.md:113 |
| 70: 54% unused speculation "just turn off" | KILL | net −5.4% (MEASURED) | EXTREME_LOG.md:83 |
| 70: occupancy / attention / combine / sampler sweeps | KILL (inside noise) | decode 95% of 203 GB/s; attention split+reduce ≤0.03%, GQA 0%, attention 2.5% of step; fp32 tree inexact; single-pass top-K ≤2% E2E (MEASURED/DERIVED) | EXTREME_LOG.md:56-65 |
| 70: released-prefill arena growth (`--max-memory`) | KILL | launcher has `configured_memory_limit_bytes=0`, so the patch changes nothing at the 10.7 GB baseline (MEASURED) | SHORTLIST.md:33-41 |
| 70: cost-min verify width per cycle | KILL | 49.18 vs 48.42 ms/token = 1.55%, below 3% bar; sabotage W=8 → 63.85 ms/token (+31.9%) (MEASURED) | SHORTLIST.md:45-51 |
| 70: skip unused verify rows in dense projections | PARTIAL (CONDITIONAL) | 17.7% ALU headroom (2.66 ms of 15 ms), but wall-clock unmeasured — dense tiles fixed cost; GPU A/B required (DERIVED) | SHORTLIST.md:55-66 |
| 70: sample/accept only R verify rows | PARTIAL (exactness DONE, speed unmeasured) | 0/1e6 token mismatches; cap 4 → R<8 in 100% of sampled cycles; no GPU A/B (MEASURED) | SHORTLIST.md:70-81 |
| 70: packed expert-major file / `SPLASH_PACKED_MERGE` | KILL | 0/24,576 merge-eligible now vs 24,576 expert-major; implemented merged path 1,588 MB/s = 0.73× SLOWER than 3,270 contiguous (MEASURED) | SHORTLIST.md:85-92 |
| 70: within-cycle read dedupe | KILL | correctly grouped duplicates = 0.00% (naive 23.2% was a prefill artifact); ceiling 0.48% vs 10% gate (MEASURED) | SHORTLIST.md:94-101 |
| 70: one-alignment-per-slot padding | KILL | padding waste 0.0224% of 8.67 GB vs 1% gate; slot-major would ADD 26.9 MB (MEASURED) | SHORTLIST.md:99-101 |
| 70: cycle-phase victim predictor (P∈{24…144}) | KILL | evict-MAX 10.74%, evict-MIN 53.12% (vs 56% gate); `lastLoad+P` is mathematically inert (MEASURED) | SHORTLIST.md:103-109 |
| 70: verify acceptance levers (accepted-mass, value-a-row, q^β) | KILL | best τ 3.139375 vs baseline 3.1394 = 0.00%, −0.03%, +0.0038% (seed-flip); saturated by k=4 (MEASURED) | SHORTLIST.md:111-117 |
| 70: SSD need-by deadlines / spec→demand promotion | KILL | spec bytes admitted with <1 ms life 0.0000% under flat 100 ms deadline; bytes cancelled-then-reread = 0; 2/191,672 pieces (MEASURED) | SHORTLIST.md:119-126 |
| 70: demand reads bypass page cache | KILL | warmed-resident-at-demand delta = 0; hit rate −16.3 to −34.2 pp at larger caps; F_NOCACHE 0.052 vs 0.055 ms (MEASURED) | SHORTLIST.md:128-136 |
| 70: idle refill (vote-and-fill) | KILL | +0.012 pt primary, 5-seed mean −0.002 pt, best +0.598 pt vs 3 pt gate; inverted-vote sabotage gives same gain (MEASURED) | SHORTLIST.md:138-146 |
| 70: IQ3_S scale de-duplication | KILL | whole-shard byte reduction only 2.56%; SSD read path sees 0% (GGUF stores one scale nibble/group); 12 B/group bit-infeasible (MEASURED) | SHORTLIST.md:198-205 |
| 70: generation stamp instead of sort+unique in `prepare()` | PARTIAL (VERIFIED CPU-only) | 275,029→5,074 ns/command (−98.2%), identical set; real decode `bound` size unmeasured, needs GPU A/B (MEASURED, synthetic) | SHORTLIST.md:9-29 |

Notes:
1. @15GB: all 67-round numbers (15.24 tok/s baseline, 123.41 ms cycle) are the 15 GB config; spec-73 target is 12.19 tok/s @10.7 GB.
2. All 68 numbers are offline analysis of the shipped-preset dump; "GO" in T2 was an oracle bound, overturned to NO-GO in T3 by the learned probe.
3. 69 headline: page-cache flags are the only validated win (+1.72 tok/s, token-identical), but spec 73 now forbids growing Cached Files — re-proposal would need the rule changed.
4. 69 R7/file-backed arena killed twice by system Wired Memory (17 GB) and swap, which `phys_footprint` alone hid.
5. 70 LOG.md/EXTREME_LOG.md are pre-curation proposals; only SHORTLIST.md entries carry small-test verdicts — I used SHORTLIST numbers wherever both exist.
6. Changed condition to flag: multi-candidate verify / trees were dead in 67 (spec.md:10) but spec 73 explicitly ALLOWS multi-candidate verify; self-drafting is still barred by "no drafter retraining".
7. Skipped prefill/TTFT-only items (type-ahead d≥33, zero-remainder, prefix cache, tail page, prefill scratch, all Xprefill agents) per assignment.
8. NOT FOUND: per-item numbers for the 67 inherited "dead list" at 01-codex-log.txt:109; token-table-prefetch (11), demand-first priority and reader-count sweeps are only named, not quantified, in my sources.
9. Conflicts: 69 impl-notes:71-84 first called page cache "no gain"; impl-notes:87-118 invalidated it (flags absent in harness binary) and measured +1.72 tok/s with the correct binary — I report the corrected verdict.
10. Deduped: wider verify, eviction policies, self-draft, page cache and R7 appear in several sources; each is one row with the strongest kill number and multiple citations.
