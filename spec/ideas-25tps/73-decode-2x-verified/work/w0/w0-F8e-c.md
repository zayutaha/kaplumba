Scope: all 34 `spec/splash-*` folders. Decode-speed ideas only (prefill/TTFT-only items skipped). Duplicates merged. Labels: **M**=MEASURED, **D**=DERIVED (arithmetic/sim/replay), **G**=GUESS (projection/gate, not a result).

### A. Drafter fine-tuning & speculative mechanics

| idea (short) | verdict | the number that killed it | source path:line |
|---|---|---|---|
| T5 pilot LoRA FT (r32, lr2e-4, KL0.3/0.6) | KILL | 0.4625 / 0.0385 tok/cyc vs baseline 2.1232 (−78% / −98%); gate ≥+15% [M] | spec/splash-draft-finetune/implementation_notes.md:96-99 |
| T5 collapse cause (no T² scaling + zeroed-prob prefill records) | KILL | 0.068 tok/cyc vs 2.058 (−97%); init loss 11.67 vs CE 9.59 [M] | spec/splash-drafter-postmortem/evidence/postmortem.md:7; spec/splash-draft-finetune/implementation_notes.md:109 |
| T5b conservative CE FT | KILL | held-out τ(R3) 2.3809→2.3749 = −0.26%; held-out CE rose 3.067→3.122 [M] | spec/splash-draft-finetune/implementation_notes.md:111-118 (verified) |
| ft3 (200k-tok data, softCE top-32, 12k steps) | KILL | held-out τ(R4) 2.685→2.707 = +0.8% vs +15% gate; best-by-loss 2.677 = −0.3% [M] | spec/splash-drafter-ft3/evidence/result.md:3,12-19 (verified) |
| ft3 "more steps" | KILL | gain plateau: 2.680 @2k vs 2.707 @12k; 47 min for ~0 [M] | spec/splash-drafter-ft3/evidence/result.md:15-19 (verified) |
| ft4 acceptance surrogate | KILL | best τ 2.675 vs baseline 2.676 = −0.1%; gate +5%≈2.81; early stop @1000 [M] | spec/splash-drafter-ft4/evidence/result.md:5-13 (verified) |
| ft4b engine-selector surrogate | KILL | step0 baseline 2.676 best; all steps 2.635–2.670 [M] | spec/splash-drafter-ft4/evidence/result.md:20-31 (verified) |
| Surrogate-loss objective (acceptance) | PARTIAL | held-out surrogate loss rose 0.701→0.745 while τ flat; logit-q vs selector-q mismatch [M] | spec/splash-drafter-ft4/evidence/result.md:18; spec/splash-drafter-ft4/implementation_notes.md:5 |
| "LoRA lr too small" (H1) | KILL(refuted) | ‖dW‖/‖W‖=0.95% at last ckpt; 10×-lr run never done [M] | spec/splash-drafter-whatswrong/implementation_notes.md:10 |
| "10× more data" | KILL(refuted) | ft3 used ~200k tokens (≈10× pilot), τ stayed flat [M] | spec/splash-drafter-whatswrong/implementation_notes.md:28 |
| Structural ceiling: parallel block drafter blind to own drafted tokens | KILL | acceptance pos1 0.74-0.82, pos2 0.54-0.62, pos3 0.30-0.40 vs ~0.81 needed at every pos for τ=3 [M+D] | spec/splash-drafter-postmortem/evidence/postmortem.md:10,13-19 (verified) |
| 50–120 tok/s / 100% cache historical "result" | KILL(invalid) | 117–122 tok/s, 99.99-100% hits are simulator/oracle/trace-replay artifacts; not live [M] | spec/splash-dflash-50tps-100cache/implementation_notes.md:12 |
| Live 50 tok/s acceptance target | KILL | best single live screen 20.133; all-row 13.825; live coding 11.91 tok/s [M] | spec/splash-dflash-50tps-100cache/implementation_notes.md:104,152,165 |
| Increase proposal count K (7 vs 3) | KILL(2nd-order) | at α=0.544, K=7 gains only 8.8%; 261 ms cycle→7.67–8.34 tok/s; needs 43.5 ms [D] | spec/splash-dflash-50tps-100cache/research/luna-chat-dflash-tuning.md:182-198 |
| `--verify-rows auto` exactness | KILL | greedy trace diverged from all-row at token 108; repeated auto diverged at token 34 [M] | spec/splash-dflash-50tps-100cache/implementation_notes.md:145 |
| `--verify-rows fixed3` / all-row exactness | KILL | first mismatch at output index 29 / 108 respectively [M] | spec/splash-dflash-50tps-100cache/implementation_notes.md:151-153 |
| `--verify-rows fixed2` | PARTIAL | exact on one 256-tok prompt, 20.133 tok/s, single instrumented screen; +215 MiB swap [M] | spec/splash-dflash-50tps-100cache/implementation_notes.md:152 |
| Free-rider extra verify candidates on idling GPU | KILL | best case ~+4%, central ~0%, +2.4% optimistic (cannot reach 25) [D] | spec/splash-overlap-audit/report.md:59-62,67-71 |
| Verify-width 4 prototype | KILL | Metal compile fails `draft.metal:327 unsupported MPP width 4` [M] | spec/splash-iq3-sustained-42-47tps/implementation_notes.md:1393-1398 |
| Sampled `auto` verify width exactness | KILL | p=q chain P(A)=0.49959 vs target 0.31581 — no distribution guarantee [D] | spec/splash-iq3-expert-prefetch-50tps/implementation_notes.md:535,543 |
| DFlash draft precision af4/6/8/bf16 | KILL | ≤2% acceptance change (2.3→2.4 tok/cyc), within noise; memory cost outweighs [M] | spec/splash-iq3-sustained-42-47tps/implementation_notes.md:1692-1693 |
| Tree verification (unconditional) | KILL | +5.5 experts/block ≈ +29% SSD bytes for +10-15% acceptance — net negative [D] | spec/splash-iq3-sustained-42-47tps/implementation_notes.md:1685; spec/splash-25tps-research-r2/report.md:33-37 |
| Reveal-and-refine block drafting | PARTIAL(unrun) | ≥25 tg/s, τ≥4.5, pos2-5 acceptance ≥85% — all pre-measurement gates [G] | spec/splash-drafter-refine/spec.md:4-8,35-36 |
| Self-draft on resident experts | PARTIAL(unrun) | τ 2.7→5+ hypothesised; KEEP gate acceptance ≥0.75, ≥22 tg/s [G] | spec/splash-self-draft-resident/spec.md:6-8,31,41 |
| Same-size drafter (no extra memory) constraint | DONE | 603M params / 81 tensors / 523 MB held constant; no speed gain survived [M] | spec/splash-draft-finetune/implementation_notes.md:117-118 |

### B. Expert cache / predictor / hit-rate

| idea (short) | verdict | the number that killed it | source path:line |
|---|---|---|---|
| Trained predictor heads for 99% hit | KILL | best top-128 coverage 41.51% (worst window 35.99%); need ≥99% hits [M] | spec/splash-expert-cache-predictor-99/implementation_notes.md:80 (verified) |
| Hidden→next-route predictor head | KILL | "failed candidate and will not be activated" [M] | spec/splash-expert-cache-predictor-99/implementation_notes.md:81 |
| Route-history predictor | KILL | never tested — exact-route cache ceiling fails the 99% gate [D] | spec/splash-expert-cache-predictor-99/implementation_notes.md:82 |
| Belady ceiling at current arena | KILL(limit) | 89.665% weighted / 84.324% weakest window at 5,629 slots (8.076 GB) [M,offline] | spec/splash-expert-cache-predictor-99/implementation_notes.md:87 (verified) |
| "Better split of current 8 GiB arena" → 99% | KILL | generous +2.045 GB envelope still tops out at 89.277% weakest window [D] | spec/splash-expert-cache-predictor-99/implementation_notes.md:111 (verified) |
| Reach 99% by growing arena | KILL | needs 21.02–28.77 GB arena alone > 24 GB host; 3× = 24.227 GB [D] | spec/splash-expert-cache-predictor-99/implementation_notes.md:89,99-105 (verified) |
| Static pinning (reserve slots for hot experts) | KILL | starves dynamic LRU → 93–96% hits; forcing ~38% into 2,557 slots thrashes [M,replay] | spec/splash-expert-cache-99-research/implementation_notes.md:31; evidence/t2-prewarm-timing-report.md:7 |
| All slots to LRU + 1-token lookahead = ≥99% hits claim | DONE(claim) | 99.44–100.00% (mean 99.78%) — but replay/lookahead, not live [M] | spec/splash-expert-cache-99-research/implementation_notes.md:31-32,61-64 |
| 99% at 500 sessions / 6,100 windows claim | DONE(claim) | 100.00% every window; ~15 tok/s is planning assumption, not live [G] | spec/splash-expert-cache-large-scale-99/implementation_notes.md:61-63; plan.md:52 |
| 42 tok/s via cache split (40 L1 / 4,376 L2) | KILL | 9.53 tok/s measured; 13,897 ms wall vs 13,874 ms GPU = 99.6% GPU-bound [M] | spec/splash-iq3-cache-split-42tps/spec.md:129-136 (verified) |
| Bigger/perfect expert cache → 42 | KILL | even perfect cache ≈9.2 tok/s; GPU 108 vs 23.8 ms/tok needed [M+D] | spec/splash-iq3-cache-split-42tps/implementation_notes.md:254-256 |
| Demand-weighted per-layout slot table | KILL | ~7% at most and inadmissible (needs 3.759 GB vs 2.874 GB headroom); immaterial [M] | spec/splash-iq3-cache-split-42tps/spec.md:142-145 |
| Cache-split demand reduction | PARTIAL | 15.020→13.960 GB demand (7.05%) only in-sample → ~34 tok/s assumed, not 42 [D] | spec/splash-iq3-cache-split-42tps/spec.md:22-24; implementation_notes.md:196 |
| No cross-request cache warm-up | KILL | 3 identical requests 9.53/9.54/9.47 tok/s, 30.2/29.9/28.9 GB reads [M] | spec/splash-iq3-cache-split-42tps/spec.md:131-135 (verified) |
| Live hit rate vs replay optimism | KILL | 70.0% live vs ~89% offline at 4,385 slots (~20 pt optimistic) [M] | spec/splash-iq3-cache-split-42tps/implementation_notes.md:257-260; spec.md:135 |
| Read-ahead/prefetch reduces bytes (H1) | KILL | adds +10.1%/+7.0% traffic; at 96.1% hit 15.78 of 17.45 GB prefetched unused (90% waste); 9.2→9.8 inside noise [M] | spec/splash-cache-efficiency-ideas/handover.md:38-45 |
| Live predictor cold-score-v1 (H5) | KILL | +1.84 GB unused, hit 70.0% vs 70.6%, 9.4 vs 9.8 tok/s [M] | spec/splash-cache-efficiency-ideas/handover.md:65-71 |
| Predictor precision at k | KILL | incremental precision 39.5%→16.3% as k=1→20; best byte capture 27.4% vs ~77% needed [M] | spec/splash-cache-efficiency-ideas/theories.md:160-161,176 |
| Candidate count > 4 | KILL | precision <0.30, marginal efficiency <0.25 — counterproductive on bytes [D] | spec/splash-cache-efficiency-ideas/implementation_notes.md:88-89 |
| Clairvoyant cache gets prose to 42 (H2/H3) | KILL | best 19.1 tok/s @85.4% hit; 42 needs 93.4% (94.1% for 47); best effective rate 2.33 GB/s [D+M] | spec/splash-cache-efficiency-ideas/handover.md:47-55,75-77 |
| Scan-resistant / scan-protected admission | PARTIAL(best remaining) | prose collapsed 9.6→6.0 tok/s, 226→433 MB/tok after repetition workload; worth ~1.6×, not 4.4× [M] | spec/splash-cache-efficiency-ideas/handover.md:89-92; implementation_notes.md:124 |
| Read-ahead auto-off above hit threshold | DONE(rec.) | 15.78 GB wasted at 96.1% hit; turning speculation off costs nothing [M] | spec/splash-cache-efficiency-ideas/handover.md:86-88 |
| Shared byte-budget cache across layouts | PARTIAL/OPEN | up to 1.50 GB arena saving is short-trace replay only; production 5.5–6.2 tok/s mixed [M/G] | spec/splash-shared-expert-cache-efficiency/plan.md:5; implementation_notes.md:25-31 |

### C. Prefetch / read-ahead / early-ahead

| idea (short) | verdict | the number that killed it | source path:line |
|---|---|---|---|
| Early prefetch flag `SPLASH_EXPERT_EARLY_PREFETCH=1` | KILL | 5.022 vs 5.224 tok/s; B ~0.89 s slower median wall [M] | spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3ag-early-prefetch-ab-20261104/README.md:15-20 (verified) |
| Early-stage candidate-read A/B | KILL | off/on/off 10.7529/10.0430/10.6692; on −6.24% vs off [M] | spec/splash-iq3-sustained-42-47tps/implementation_notes.md:1496 |
| Cross-cycle Layer47→Layer0 wraparound prefetch | KILL | only 1/10 candidates in next cycle's block-0 routes [M] | spec/splash-iq3-expert-prefetch-50tps/implementation_notes.md:268 |
| Early-router top-10 union widening | KILL | 70.38%/69.47% precision/recall (short), 72.96%/71.93% (medium); misses 28–31% [D] | spec/splash-iq3-expert-prefetch-50tps/implementation_notes.md:428 |
| DFlash shortlist widen (byte-weighted) | KILL | top-10 59.90% actionable-byte recall, 60.27% precision — moves bytes earlier, does not remove them [D] | spec/splash-iq3-expert-prefetch-50tps/implementation_notes.md:435-436 |
| Previous-cycle same-layer history predictor | KILL | zero cold candidate bytes / zero matched miss bytes at top-k 1..10 [M] | spec/splash-iq3-expert-prefetch-50tps/implementation_notes.md:443 |
| Rank-8 residual predictor | PARTIAL | 70.24% recall@10 vs 66.04% raw; top4 28.69% miss-byte recall at 79.51% precision [D] | spec/splash-iq3-read-ahead-42-47tps/implementation_notes.md:146 |
| Causal association scout | KILL | 4.78% cold-miss bytes @1 guess (24.30% precision); 26.04% @10 (13.24%) [D] | spec/splash-iq3-read-ahead-42-47tps/implementation_notes.md:142 |
| T8 call-level cold-score predictor (SCM1) | PARTIAL | 3.22 experts/call @64.6% precision; 2.16→needs 9.2 GB/s (4.3× cut unshown) [D] | spec/splash-iq3-read-ahead-42-47tps/implementation_notes.md:505-513 |
| Ahead readers 8 vs 16 | KILL | 10.870 vs 10.697 tok/s; ranges overlap [M] | spec/splash-iq3-expert-prefetch-50tps/implementation_notes.md:450 |
| Ahead readers 4 vs 8 / 8 vs 1 | KILL | 10.855 vs 10.971 (~1.1%); 11.467 vs 11.262 (+1.82%) — keep 8 [M] | spec/splash-iq3-expert-prefetch-50tps/implementation_notes.md:456,548 |
| SSD readers 16/32/48 sweep | KILL | 32=11.2817, 16=11.0136, 48=11.1053 tok/s — "keep 32, stop sweep" [M] | spec/splash-iq3-sustained-42-47tps/implementation_notes.md:1555-1560 |
| More pread workers 32→64 | KILL | plateau ≈3.35 GB/s; 8→64 workers only 2.0% change [M] | spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3x-storage-read-ceiling-20261102/report.md:14,18 |
| SsdReaders scheduler bookkeeping | KILL | 116 ms pickup / 3,024 loads vs 8.82 s host work; no change [M] | spec/splash-iq3-sustained-42-47tps/implementation_notes.md:1485-1487 |
| Prefetch width bounded:1 vs :2 | KILL | 10.742 vs 10.761/10.971; spread 0.210 > difference [M] | spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3r-prefetch-width-screen-20261102/report.md:11 |
| Prefetch limit 10 (cache pollution) | KILL | 5.5–7.4 vs 4–6 limit; bounded:4/limit:4 = 5.90 tok/s, resume 380→8,424 ms [M] | spec/splash-iq3-expert-prefetch-50tps/implementation_notes.md:175; handover.md:41,56-61 |
| Verify rows fixed1/2/3 (greedy) | KILL | auto median 10.637; fixed1 8.787 (−17.4%), fixed2 −1.2%, fixed3 −2.2% [M] | spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3s-row-cap-screen-20261102/report.md:17 |
| Verify rows = all (greedy) | KILL | 8.1432 vs auto 10.637; ~2.2× demand bytes [M] | spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3s-row-cap-screen-20261102/report.md:31 |
| Read-ahead OFF | KILL(keep ON) | OFF 10.0528 vs bounded:1 10.9541 tok/s; no speed win [M] | spec/splash-iq3-expert-prefetch-50tps/implementation_notes.md:292-294 |
| Prefetch admission flag toggle (T7.3af.2) | KILL | enabled 11.584 vs disabled 11.429; 75.3% hit both — null [M] | spec/splash-iq3-sustained-42-47tps/implementation_notes.md:120-123 |
| Shared vs isolated prefetch pools | KILL(shared) | isolated 11.492 vs shared 8.439 tok/s (−26.6%); +38% demand bytes; hits 76.1% vs 66.5% [M] | spec/splash-iq3-expert-prefetch-50tps/evidence/t73af1-shared-isolated-20261102/report.md:42-58 (verified) |
| LRFU in shared pool | KILL | hit .472/.471 vs .508/.509; 8.1/7.6 vs 8.3/8.2 tok/s [M] | spec/splash-iq3-sustained-42-47tps/implementation_notes.md:1661 |
| `SPLASH_WEIGHT_NOCACHE=0` (page cache +F_RDAHEAD) | KILL | F_NOCACHE=1 better by +7.0% warm (11.168 vs 10.434), +7.5% @584 tok [M] | spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3v-weight-file-cache-screen-20261102/report.md:12,14,29 |
| Plain OS page cache for expert weights | KILL | 7.25% hits on 4.3 GB over demand misses; 7.0–7.5% slower than F_NOCACHE [M] | spec/splash-iq3-sustained-42-47tps/implementation_notes.md:128-131 |
| Token-keyed expert prefetch table (L0-2) | PARTIAL | +2.9% median (14.36 vs 13.96) inside off spread 0.51; MB/tok −2.7%; default OFF [M] | spec/splash-token-prefetch-table/implementation_notes.md:32; tasks.md:12 |
| Anchor-only token-table lookup | KILL | recall .12 vs .35 for all rows [D] | spec/splash-token-prefetch-table/plan.md:21 |
| Token table with 256 entries/layer | KILL | loses 25% of unbounded recall [D] | spec/splash-token-prefetch-table/plan.md:5 |
| Target-only decode (disable DFlash) | KILL | 9.28 vs 10.78 tok/s; DFlash 16.7% faster [M] | spec/splash-iq3-sustained-42-47tps/implementation_notes.md:1442-1444 |

### D. SSD / read path

| idea (short) | verdict | the number that killed it | source path:line |
|---|---|---|---|
| ≥4.5 GB/s gate on file as stored | KILL | max 4.25 GB/s (8 MB @QD4); today's pattern 3.2–3.4 [M] | spec/splash-ssd-read-ceiling/implementation_notes.md:16,29 (verified) |
| "6 GB/s reachable" | KILL | lone 6.36 GB/s reading was page-cache-contaminated; ceiling ~4.8 [M] | spec/splash-ssd-fill-gaps/spec.md:13; splash-ssd-stall-rootcause/evidence/ssdsweep-20261115.txt:83 |
| QD beyond 4 for ≥2 MB reads | KILL | adds nothing; 8M QD64 p50 latency 133 ms while GB/s flat [M] | spec/splash-ssd-read-ceiling/implementation_notes.md:15,31 (verified) |
| Sorted-by-offset batching | KILL | no gain: 3.23/3.43 at N=16 vs today 3.20/3.43 [M] | spec/splash-ssd-read-ceiling/implementation_notes.md:14 (verified) |
| QoS tuning / F_RDAHEAD / fd-per-thread / dest alignment | KILL | 3.81/3.82/3.73; 3.82 either way; 3.78–3.87; 3.82–3.89 — all null [M] | spec/splash-ssd-read-ceiling/implementation_notes.md:22 (verified) |
| mmap + MADV_WILLNEED + touch | KILL | 1.76–1.84 GB/s = 2× worse than pread 3.82 [M] | spec/splash-ssd-read-ceiling/implementation_notes.md:22 (verified) |
| aio_read vs pread | KILL | 3.60–3.88, same as pread [M] | spec/splash-ssd-read-ceiling/implementation_notes.md:22 |
| F_NOCACHE tuning knob | PARTIAL | on/off differ <10% (512K QD4 3.14 vs 2.79 off; 16M×4 3.62 off vs 3.82 on) [M] | spec/splash-ssd-read-ceiling/implementation_notes.md:17 (verified) |
| Defragmentation (fresh contiguous copy) | DONE(SHIPPED) | **8.78→10.78 tok/s = +22.8%**, eff read 2.29→2.86 GB/s, byte-identical, 6 interleaved runs [M] | spec/splash-ssd-read-ceiling/evidence/live-defrag-ab.md:41; implementation_notes.md:43 (verified) |
| Defrag win vs replay prediction | PARTIAL | live +25% GB/s vs predicted +41%; ≈55% of fully-IO-bound forecast, ~30 ms/tok not overlapped [D] | spec/splash-ssd-read-ceiling/evidence/live-defrag-ab.md:43 (verified) |
| Byte-identical repacked expert file ≥1.3× faster | KILL | B/A = 1.00× clean (4.37/4.36); only 1.17× raw 1-expert sweep [M] | spec/splash-ssd-read-ceiling/spec.md:48; evidence/small-repack.md:108 |
| Pipelining ≥2 layer-sets / ≥6 reads in flight | DONE(free) | +13%/+10% pipe2 (4.36→4.93 / 4.37→4.80), best 5.03 @pipe4 [M] | spec/splash-ssd-read-ceiling/implementation_notes.md:39; evidence/small-repack.md:108 |
| More free disk space → better contiguity | KILL | re-copy with 88.9 GiB free worse: 13,925 extents avg 3.75 vs 12,250 avg 4.27 MiB [M] | spec/splash-ssd-read-ceiling/evidence/default-copy.md:15 |
| Small reads ≤512 KB on clean file | KILL(floor) | capped ~4–4.6 GB/s even defragmented → keep experts ≥1–2 MB ranges [M] | spec/splash-ssd-read-ceiling/implementation_notes.md:26 (verified) |
| SSD reader count 4/8/16 (stall-rootcause) | KILL | 14.14/14.16/13.68 tok/s inside ~0.5 noise; service 0.67/1.09/1.54 ms but wait/layer 1.39 ms [M] | spec/splash-ssd-stall-rootcause/evidence/report.md:23,36,46 |
| `SPLASH_SSD_SPEC_DEPTH=3/4` | KILL | +0.3%/+0.5% (15.80/15.84 vs 15.76), inside spread [M] | spec/splash-ssd-fill-gaps/implementation_notes.md:35 |
| `SPLASH_AHEAD_READERS=8` | KILL | −4.6% (15.04 vs 15.76 tok/s) [M] | spec/splash-ssd-fill-gaps/implementation_notes.md:36 |
| `SPLASH_EXPERT_PREFETCH_LIMIT=14` | KILL | +2.0% (16.07 vs 15.76) but spread overlaps base [M] | spec/splash-ssd-fill-gaps/implementation_notes.md:36,52 |
| Demand-first priority / early next-layer submit | KILL(already in code) | demand already sorted before speculative; `SPLASH_EXPERT_EARLY_AHEAD=1` already default [code+M] | spec/splash-ssd-fill-gaps/implementation_notes.md:9-12,37 |
| "Keep disk busy" premise (gap-filling whole spec) | KILL | device idle inside waits 0.3%, already at ceiling 4.26 GB/s; the 22% idle (~24 ms/cyc) is during GPU compute [M] | spec/splash-ssd-fill-gaps/implementation_notes.md:46-48 |
| 62.8 ms/cycle "reader batch elapsed" as wait | KILL(artifact) | overstates blocked time ~2×; real `finish()` block 33 ms/cycle [M] | spec/splash-ssd-fill-gaps/implementation_notes.md:19,50 |

### E. Overlap / MTP / memory / new approach

| idea (short) | verdict | the number that killed it | source path:line |
|---|---|---|---|
| Overlap independent GPU work under expert wait (as scoped) | KILL | GPU headroom bound 2.7–4.2% < 5% gate; shipped overlap ~0% over full (11.330 vs 11.331) [D+M] | spec/splash-overlap-expert-wait/implementation_notes.md:7,51,56 (verified) |
| D1 host planning before first demand read | PARTIAL(top reopen) | needs ≥6.2 ms/cyc movable (=5% of 123.4 ms); ceiling 10.8 ms → up to +9.5% [D] | spec/splash-overlap-expert-wait/implementation_notes.md:9,57-58,66-67 |
| D2 per-expert arrival gating / D3 shared slices | KILL | headroom ≤3.2 ms (~2.7%) / ≤~2 ms (~1.6%), below gate [D] | spec/splash-overlap-expert-wait/implementation_notes.md:54-55,68-70 |
| Overlap vs serial (qfn config) | PARTIAL | 17.09/16.97 vs 16.07 tok/s ≈ +6% — "not the missing 8 tok/s" [M] | spec/splash-qfn-mtp-25tps/implementation_notes.md:318-320 |
| Bounded MTP decode arena + release prompt scratch | PARTIAL | ~2.5 GiB planned reduction; "not a measured production phys_footprint; Metal may retain freed pages" [D] | spec/splash-mtp-memory-lifetime/implementation_notes.md:13,28 |
| Native MTP decode path (greedy) | DONE(works) | exact PASS at 11.857/13.795/14.675 tok/s depth 1/3/4 — "far below 25" [M] | spec/splash-qfn-mtp-25tps/implementation_notes.md:295-301 |
| MTP proposal depth tuning | KILL | depth 4 best 14.675; depth 5 regressed to 11.916; repeats 14.632/14.595/14.860 [M] | spec/splash-qfn-mtp-25tps/implementation_notes.md:296-307 |
| Bigger expert cache (MTP config) | KILL | 6 GiB 14.86, 7 GiB 15.31/15.68, 7.5 GiB 15.94 — ~1 tok/s; 8 GiB refused [M] | spec/splash-qfn-mtp-25tps/implementation_notes.md:308-313 |
| One-lane staging | PARTIAL | default 15.70/15.57 → one-lane 16.79/16.71 tok/s, no footprint change [M] | spec/splash-qfn-mtp-25tps/implementation_notes.md:314-318 |
| Reduced draft fanout | PARTIAL | fanout 1..10 = 9.71/14.53/17.65/18.46–18.82/18.21/18.85/17.07/16.76–16.88 tok/s [M] | spec/splash-qfn-mtp-25tps/implementation_notes.md:358-360 (verified) |
| Fanout 4 + depth 5 | KILL(not general) | 20.26 tok/s short screen (20/20 accepted); at prompt lengths 1/9/2050 → 2.805/19.098/6.798 tok/s [M] | spec/splash-qfn-mtp-25tps/implementation_notes.md:361-371 (verified) |
| Prefix-vocabulary / prefix-hidden MTP heads | KILL | 0/96 accepted, 3.83/3.59 and 2.81/4.02 tok/s [M] | spec/splash-qfn-mtp-25tps/implementation_notes.md:347-355 |
| Native MTP head (prose) | KILL | 2.5–2.7 tokens/step vs ~4 needed [D/M] | spec/splash-iq3-sustained-42-47tps/implementation_notes.md:1628 |
| Sampled MTP proposal generation | KILL(blocker) | throws for sampled requests; no proposal distribution exported; greedy numbers don't represent sampled workload [code] | spec/splash-qfn-mtp-25tps/implementation_notes.md:372-380 |
| Expert repack dispatch elimination (sidecar) | KILL | 48 repack dispatches 13.755 ms → ≤2.28% of 604 ms fused cycle [D] | spec/splash-qfn-mtp-25tps/evidence/mtp-sampled-profile-20261104/repack-layout-attribution.md:41,53-59 |
| Sidecar keeping 6 of 7 layouts | KILL | needs ~43.72 GiB of 44 GiB free — upper bound, no measured gain [D] | spec/splash-qfn-mtp-25tps/evidence/mtp-sampled-profile-20261104/repack-layout-attribution.md:43-51 |
| Route predictor to cut MTP source bytes | PARTIAL(falsifiable, unrun) | needs ≥68% fewer critical-path bytes (222.4 MB/output vs 71.3–79.8 MB budget) [D] | spec/splash-qfn-mtp-25tps/evidence/mtp-sampled-profile-20261104/repack-layout-attribution.md:61-80 |
| Generic lossless compression of cache | KILL | zstd 1.79%/8.45%, scale/code split 3.23%/10.42% — too little for 5 GiB [M] | spec/splash-mtp-memory-lifetime/research.md:153-157 |
| Smaller 2 GiB expert cache | KILL | 0.68%/3.43% hit rates, 21.5/20.4 GB missed payload vs 12.4/11.5 GB @7.296 GB [D] | spec/splash-mtp-memory-lifetime/research.md:120-125 |
| Memory-neutral reclaim → ~4 cache slots | KILL(too small) | 93→97 slots → −4% demand bytes → +0.3–0.6 tok/s on 14.2 base; noise 0.5 [D] | spec/splash-new-approach-r1/evidence/proposal.md:41-44 |
| Lift memory rule: +3 GB cache (123 slots) | PARTIAL(needs user) | −30% demand bytes → ~18–19 tok/s; requires memory-rule decision [D] | spec/splash-new-approach-r1/evidence/proposal.md:46-47,69 |
| Per-pool LRU reallocation | KILL | greedy predicts 4,608/6,196 (74.37%) vs current 4,621 (74.59%); "not a meaningful lever" [M/D] | spec/splash-qfn-mtp-25tps/implementation_notes.md:322-334 |
| `SPLASH_MOE_TILE=register` | KILL | Q2_0 experts K=640 not divisible by 256 — rejected [M] | spec/splash-qfn-mtp-25tps/implementation_notes.md:335-339 |

### F. GPU / MoE kernels / sampled verification

| idea (short) | verdict | the number that killed it | source path:line |
|---|---|---|---|
| GPU step diet overall (shrink 77 ms non-SSD time) | KILL | best +0.4% vs +5% gate, inside spread [M] | spec/splash-gpu-step-diet/implementation_notes.md:42 |
| Dense dispatch fusion | KILL(not built) | ≤4.6 ms/cyc ≈4% upper bound (<5%); isolated q8 already 182–240 GB/s, pf2 variant 0% [D/M] | spec/splash-gpu-step-diet/implementation_notes.md:36 |
| Remove host round-trips / sync points | KILL(not built) | pickup+signal 3.5 + gap 2.3 = 5.8 ms (5.3%) = whole prize [D] | spec/splash-gpu-step-diet/implementation_notes.md:37 |
| MoE tiles staged_c128 / b2 / b2_c128 | KILL | +0.4% / −1.7% / −2.5%, all inside spread [<+5%] [M] | spec/splash-gpu-step-diet/implementation_notes.md:42 (verified) |
| Move pre-read host staging under SSD reads | KILL | 0.18 ms/cyc vs 6.2 ms threshold [M] | spec/splash-gpu-step-diet/evidence/ld-split.txt:2 |
| nm non-MMA tile on all decode MoE | KILL | 1-lane +48% (1 row), +5% to +23% (3 rows) slower than staged [M] | spec/splash-moe-nonmma-decode/implementation_notes.md:61 |
| nm prototype −29% transfer to engine | KILL | −29% only for prefill-plan 1–4 rows without shared-expert cost; engine +0–23% slower [M] | spec/splash-moe-nonmma-decode/spec.md:10 |
| T8 routed-on-nm + shared-on-Register-MMA | PARTIAL(speed win, inexact) | +3.2% (6.36 vs 6.16 tok/s), MoE 18.16→17.56 ms/cyc; prose diverges at token 61, max drift 4.98 vs 0.11 waiver [M] | spec/splash-moe-nonmma-decode/implementation_notes.md:100 |
| nm on fragmented shard 1 | KILL(conditional) | 5.1–5.3 vs 6.3–7.1 tok/s (−19% to −25%) from APFS read amplification [M] | spec/splash-moe-nonmma-decode/implementation_notes.md:110 |
| Middle-down (`SPLASH_EXPERT_MIDDLE_DOWN`) | KILL | +0.0% tok/s (14.22 vs 14.22 median); MoE +9.06% slower (16.850→18.377 ms/cyc); greedy identity FAIL @token 206 [M] | spec/splash-moe-nonmma-decode/implementation_notes.md:158-164 (verified) |
| Cap sampled verify rows: auto(8)→fixed2 | DONE(SHIPPED) | auto 8.91/8.52, fixed3 12.48/13.01, fixed2 13.44/13.36 tok/s; fixed2 +53% over auto [M] | spec/splash-sampled-tgs/implementation_notes.md:31-42 (verified) |
| Auto verifying all 8 rows under sampling | KILL | +70% expert bytes/token for +0.4–0.6 tok/cycle, net loss [M] | spec/splash-sampled-tgs/implementation_notes.md:38 (verified) |
| Adaptive verify rows for sampled | DONE(SHIPPED) | 14.24/14.90 vs fixed3 13.12/13.77 tok/s [M] | spec/splash-sampled-tgs/implementation_notes.md:70 (verified) |
| Decode arena growth (destructive / retry) | KILL | engine failure for fixed3/adaptive+grow; destructive 15.59/14.64 vs control 15.20/14.93 (noise) [M] | spec/splash-sampled-tgs/implementation_notes.md:78,103 |
| Non-destructive arena growth | KILL(memory-trade rejection) | +3–4.5% tg/s for +0.9 GB decode; rolled back [M] | spec/splash-sampled-tgs/implementation_notes.md:171 |
| Prefetch limit sweep (10/6/3) | KILL | 14.77/14.65 vs 14.57/14.37 vs 14.58/14.78 — within noise, keep 10 [M] | spec/splash-sampled-tgs/implementation_notes.md:90 |
| SSD reader-depth sweep (8/4, 12/6, 16/8) | KILL(contaminated) | 11.4–14.4 spread > clean 14.24–15.20; keep 8/4 [M] | spec/splash-sampled-tgs/implementation_notes.md:146 |
| Draft presence-penalty matching | KILL(keep off) | off 13.76/13.78 vs on 13.34/13.50, acceptance .550→.508 [M] | spec/splash-sampled-tgs/implementation_notes.md:209 |
| Host-step GPU awake vs idle | DONE(awake kept) | awake 14.74 (13.93–14.96) vs idle 13.61 tok/s, beyond spread [M] | spec/splash-sampled-tgs/implementation_notes.md:221 |
| `SPLASH_MOE_COLUMN_TILE` | KILL(inexact) | 14.94 vs 14.32 (+4.3%) but greedy logit drift max 1.44 vs 0.11 waiver [M] | spec/splash-sampled-tgs/evidence/col-drift.md:7 |
| `SPLASH_APPLE9_REGISTER` / COL+REG | KILL | 14.67 vs 14.32 (within noise); BOTH 14.80, greedy identity FAIL [M] | spec/splash-sampled-tgs/evidence/gpu3-flags.md:42-44 |
| `SPLASH_DEMAND_PIECE_BYTES` 524288/262144 | KILL | A 14.3, B 14.3, C 14.0 (−2%); read latency flat [M] | spec/splash-sampled-tgs/evidence/demand-pieces-ab.md:44 |
| `SPLASH_SPEC_PIECE_BYTES` 262144/131072 | KILL | default 14.55 vs 13.83 (−5%) / 13.49 (−7%); MB/tok −16–19% [M] | spec/splash-sampled-tgs/evidence/spec-pieces-ab.md:5 |
| `SPLASH_PACKED_MERGE` | KILL | −35% (8.72 vs 13.50 tok/s), MB/tok +15%; spec variant −27% [M] | spec/splash-sampled-tgs/evidence/merge-seq-ab.md:10; merge-spec-ab.md:17 |
| `SPLASH_EXPERT_LOAD_ROWFAST` | KILL | −0.03 tok/s (14.22 vs 14.25), inside spread [M] | spec/splash-sampled-tgs/evidence/rowfast-ab.md:18 |
| `SPLASH_LEARNED_PREFETCH` reranker | KILL | A 14.69 vs B 14.64 vs C 14.34, ranges overlap; unused bytes ~70 MB/tok [M] | spec/splash-sampled-tgs/evidence/learned-prefetch-bounded-ab.md:28 |
| af4g64 draft selector codebooks | PARTIAL(offline pass, engine T3 unrun) | −0.047%/−0.054% tok/cyc vs bf16 (gate ≥−1%), ~190 MB saved [M] | spec/splash-memory-trim-r9/implementation_notes.md:63 |
| LRFU expert cache | DONE(greedy) | greedy 14.0→14.7 tok/s (+5%) [M] | spec/splash-sampled-tgs/tasks.md:12 |
| ARC cache policy / MTP head acceptance | KILL | ARC "no gain"; MTP "no gain over DFlash" [M] | spec/splash-sampled-tgs/tasks.md:15,17 |

### G. Feasibility ceilings & config A/B

| idea (short) | verdict | the number that killed it | source path:line |
|---|---|---|---|
| 25 tok/s sampled | KILL | clairvoyant ceiling 24.68 tok/s greedy at 16 GB (perfect prefetch+Belady); 25 sampled above it [D from M] | spec/splash-sampled-tgs/implementation_notes.md:251-252 (verified) |
| 42/47 tok/s internal-SSD targets | KILL | at 4.85 GB/s gate 42 has 0.35% (10.6 ms) margin, 47 fails (−0.88%); ~4.1 GB/s caps at 35.6–39.4 [D] | spec/splash-iq3-sustained-42-47tps/reviews/agy-gemini-3.8-flash.md:4,19-21,90 |
| 50 tok/s with fixed checkpoint | KILL | 53 ms GPU critical path alone caps at ~41.1 tok/s; 50 needs 43.6 ms complete cycle at 2.18 emitted/cyc [D] | spec/splash-dflash-50tps-100cache/research/terra-discussion-response.md:5; spec.md:47 |
| Remove all host wait → 50 tok/s | KILL(projection) | even removing 100% host waits projects only ~43 greedy / 47 sampled [D] | spec/splash-dflash-50tps-100cache/evidence/t3c-screening-2026-10-31.md:99 |
| 30 tok/s pure decode | KILL(unproven) | needs 13.5–15.5→≥30 (+93–122%), per-token 64.5–74→≤33.33 ms (−48–55%), GPU ~58–65→≤28 ms [D] | spec/splash-pure-decode-30tps-research/evidence/t1-runtime-audit.md:71-82 |
| Cache-hit improvements as pure-decode lever | KILL(not IO-bound) | 15.53 tok/s @75.16% hits vs 15.24 @100% hits [M] | spec/splash-pure-decode-30tps-research/evidence/t1-runtime-audit.md:51-56 |
| Two coincident ~9.2 tok/s ceilings (H4) | KILL(refuted) | 1000/108.3 ms was just restated cycle time; same binary did 49.9–56.4 tok/s [M] | spec/splash-cache-efficiency-ideas/handover.md:57-63 |
| Live clairvoyant / Belady ceiling @16 GB | KILL | best 24.68 tok/s (120 MB/tok) — live upper bound [M] | spec/splash-iq3-sustained-42-47tps/implementation_notes.md:1706-1708 |
| Coalesced/bandwidth-efficient expert reads (best bet) | PARTIAL(unmeasured) | 109 MB @4.4 GB/s → ~26.5 tok/s; half-gap → ~21 measured; kill if <3.5 GB/s [D] | spec/splash-25tps-research-r2/report.md:11-20,42 |
| Resident-only drafting (no SSD) | PARTIAL(not enough) | 149→109 MB, wait 66→48 ms → ~20.7 tok/s (18.6 if τ −10%) [D] | spec/splash-25tps-research-r2/report.md:22-31,43 |
| Stack Approach 1+2 | PARTIAL(only path w/ margin) | ~23.8 measured, still needs Approach 1 ≥4 GB/s effective [D] | spec/splash-25tps-research-r2/report.md:46 |
| New splash-chat config (stack engine, adaptive sampled) | DONE(SHIPPED) | +15% median: new 17.7 vs old 15.4 tok/s; ranges non-overlapping [M] | spec/splash-chat-ab/evidence/ab.md:13-16 (verified) |
| Wire splash-chat to stack engine | DONE(wiring only) | A1 smoke 10.8 tok/s greedy/8 tok; real speed verdict in chat-ab [M] | spec/splash-chat-stack-wire/implementation_notes.md:6 |

**Notes (conflicts / NOT FOUND — 10 lines):**
1. DFlash spec self-contradiction: `handover.md:4-26` declares ≥50 tok/s shipped with 117–122 tok/s; later `implementation_notes.md:12,165` says those are simulator/oracle artifacts and 50 tok/s unmet — treat KILL as authoritative (tasks T3c,T4-T7,T11 unchecked).
2. 99%/100% hit claims (`expert-cache-99-research:31-32`, `large-scale-99:61-63`) conflict with Belady 89.665%/84.324% on the same hardware (`predictor-99:87`); those are lookahead replays, not live. Live hit ≈70% (`cache-split spec.md:135`, verified).
3. Defrag conflict: `ssd-stall-rootcause/evidence/report.md:48` says defrag 2× raw gave no tok/s gain; `ssd-read-ceiling` live A/B shows +22.8% and shipped (`live-defrag-ab.md:41`, verified) — current deployed result is +22.8%.
4. Mislabeled kill: `gpu-step-diet:38` cites nm "+9% slower"; actually +9.06% slower is `middle-down` (`moe-nonmma:163-164`, verified). nm's real result is +3.2% but fails exactness (`moe-nonmma:100`).
5. NOT FOUND: no live 25/30/42/47/50 tok/s ever achieved. Best live = 20.26 tok/s short prompt-specific screen (`qfn:361`, verified); clairvoyant ceiling 24.68 (`sampled-tgs:251`, verified).
6. NOT FOUND / no verdict: `splash-exactness-recheck` verdict "(pending)", all tasks unchecked; `splash-chat-stack-wire` is wiring only; `splash-memory-trim-r9` T3–T8 unchecked.
7. Baseline τ irreconcilable across drafter folders (2.058/2.12/2.38/2.50/2.676/2.685/2.90); any "gain %" must name its baseline (postmortem.md:45-46).
8. Many "no gain" rows are contaminated by concurrent builds/swap (e.g. `sampled-tgs:148`, `cand16-validation.md:58`) — treat as weak KILL.
9. DFlash live tok/s are on Qwen3.8-Flash-Next IQ2_XS, not the shipped Gemma-4/IQ3_S config; not directly comparable to the 12.19 tok/s target.
10. All numbers cited above were verified by reading the cited source lines unless flagged otherwise; no files were written and no model/build commands were run.
