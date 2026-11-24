# Spec 87 — implementation notes

## 2026-11-23 coordinator pre-checks (offline, no model)
- Goal re-set by user: 18 tok/s (memory goal-18-tps-consistent), autonomous (no consulting).
- Spec 73 kills were judged against the 24.4 target; ideas killed only for "< 24.4" (e.g. I13, ~14-16 ceiling)
  are re-openable against 18 if they carry +1..2 tok/s.
- MEASURED (c1-a csim calibration scan, git HEAD `73-…/work/c1/c1-a/result.json`): LRU page-cache capacity C for
  expert regions → phys MB/cycle: 2.5→739.5, 3.0→701, 3.5→667, 4.0→632, 4.5→602, 5.0→570. DERIVED tok/s on the P0
  ledger (τ 2.4295, R 4.25, idle 25.3): 12.19 / 12.8 / 13.3 / 14.0 / 14.5 / 15.2. Live Cached Files mean 4.78 GB vs
  fitted effective 2.5 GB → ~2.3 GB of the page cache is not serving experts. Unknown what it is.
- MEASURED idle box (no model): File-backed pages 528177 × 16 KiB = 8.65 GB, other apps (Firefox ~2.6 GB RSS,
  omlx-server 1.23 GB RSS). Model GGUFs 0% resident when idle (mincore census tool:
  scratchpad census.py — mmap PROT_READ MAP_SHARED + mincore, validated: 50 MB read → 67 MB resident).
- KILL (MEASURED, coordinator microbench `rdahead.py`, 400 × 700 KiB random preads on GGUF shard 1, 2 reps/arm):
  F_RDAHEAD on vs off with cache on → resident growth 288/279 MB vs 286/286 MB for 287 MB requested; iostat disk
  bytes 275/266 vs 273/273 MB. Kernel read-ahead does NOT spill on random expert-sized reads; not a junk source.

## 2026-11-23 round 1 (agy `wt-85-ssd/out/r1/ideas.md`, 10 ideas) — coordinator verdicts
All 10 KILL at verification (no build):
1 cancel-on-reject / 10 early-exit: acceptance is decided after all 48 layers of the verify pass; no earlier signal.
2 anchor seam prefetch / 9 router memo: token-table predictor family (spec 73 F1–F6, 84 token table 11.91 vs 12.19, 85 T2a).
3 padding trim: SSD/page cache transfer whole 16 KiB pages anyway; 0 bytes.
4 MTLSharedEvent: spec 85 T2c GPU/host compute 5.65 ms per 248 ms cycle; waits are SSD-bound, not host-bound.
5 residency-biased q: spec 73 I18 / D14 (≤6.5% bytes bound).
7 F_RDAHEAD clamp: coordinator microbench above (no spill).
8 spec-only slicing: piece-split live KILL (−5%, splash-sampled-tgs spec-pieces-ab.md).
6 cold-layer ring: folded into the cache-partition sims below.

## 2026-11-23 coordinator cache-partition simulations (offline, `sim/`, trace = git HEAD 73 evidence/p0/trace.slots.jsonl)
Extract: `git show HEAD:…/trace.slots.jsonl | python3 -I sim/unified.py seq.json` (route_hit+route_miss, 355,023 accesses,
371 decode cycles). Metric = DEMAND SSD MB/cycle on decode accesses (speculative reads not modelled), page cache = LRU 2.5 GB
over (block,expert). LRFU = engine formula (SlotRecycler.cpp:105-127, epoch per load, potential=log2(score)+epoch/H).
| config | demand MB/cycle |
|---|---|
| shipped shape: 7 format pools, LRFU H=512/pool + pc 2.5 | 619.5 (H128 654, H2048 616) |
| same, LRU arena | 871.8 |
| ONE global LRFU arena 4.97 GB (byte-cap) + pc 2.5, H=6144 global loads | 545.2 (best; H768 581, H24576 547) |
| unified single tier 7.47 GB (arena+pc, no dup), LRU / best LRFU H384 | 549.4 / 529.3 |
| merge pool 5→0, 6→4 (larger slot, 320 floor kept), slots ∝ access^2.5 [665,352,671,328,413] | 561.3 |
| also 3→2 | 562.8 ; also 1→2: 572.5 (worse) |
| per-layer pools (isolation), floor 40, H128 | 560.6 — but engine requires 80 slots/layer when isolated (ExpertBlockPolicy.hpp:18) ⇒ 7.95 GB > arena: infeasible at 10.7 GB |
DERIVED: partitioning, not double-caching, is the loss (unified-no-dup 529 vs global-arena+pc 545). Best realisable
change at fixed memory: merge the two 1-block pools (5,6) into near-size pools (0: 2.176 vs 2.125 MB; 4: 2.586 vs 2.662 MB)
→ −9.4% demand bytes. DERIVED tok/s if physical bytes fall by the same 58 MB: 742→684 MB → 13.0 vs 12.2 on the P0 ledger
(≈ +7%). Agrees with spec 73 r2-a unconstrained −9.4% (that report stopped at the 320 floor; merging removes the floor).
Cache-policy family ceiling at fixed memory ≈ −12% (global LRFU); Belady 361 (−51%) unreachable by policy.

## Round 3 verdicts (agy cxjob r3-ideas, STATUS OK, `wt-85-ssd/out/r3/ideas.md`)
Q1 mechanism claims are mostly GUESSES (σ ratios, "q(x*)≈0.90", cycle-time variance); note q is over the 16 top
candidates, not the vocabulary. Its "measured" T150/T200 numbers were read from the in-progress spec 89 ABAB (partial).
1 Confidence verify-row truncation — KILL duplicate: VerifyBudget::sequentialRows (VerifyBudget.cpp ~150) already stops at
  survival < threshold = marginal row cost ratio, with online logistic refit of the acceptance model.
2 Per-position draft temperature vector — SURVIVES → spec 90 (cheap; builds on spec 89). Profile values are agy GUESSES.
3 Seam-idle page-cache priming — same family as killed INBLOCK_FILL/token-tables; needs a hit-rate argument; park.
4 Candidate L0/1 route eviction shield — r2 #6 repeated; needs sim (trace) before spec; queued.
5 Rejected-row route retention — r2 #7; sim first.
6 Global byte arena — sim gain above spec 88 ≈ 1% (545 vs 553); KILL (cost ≫ gain).
7 Certified top-K lm_head — exactness proof for sampled lanes missing; park.
8 Direct NVMe DMA to arena — staging is 0.22 GB; no bandwidth gain at R=4.25 GB/s; KILL.

## Round 4 verdicts (agy r4, `wt-85-ssd/out/r4/ideas.md`)
Q1/Q2 decomposition useful: T_cycle ≈ 200–208 ms; SSD ≈ 80%; idle→0 alone caps at ~16 tok/s; 18 needs MB_phys
684 → ≤450–506 MB/cycle (−26 to −34%) at τ 2.6.
MEASURED page-cache census (`wt-85-ssd/out/s87census/`, census_t.py = GGUF tensor-range mincore, 15 s samples during a
tg4 run with 88+89 flags): experts 2.86–5.46 GB resident (typ. 3.3–4.0), PLE ≤0.011 GB, token_embd/dense/lm_head/draft
0. Idle box after run: experts 3.64 GB. PhysMem during run: 89–136 MB unused, compressor 3.9–4.2 GB (box is at the
memory limit; other apps are what bound the page cache, not model-file pollution).
1 merge pools 5→0, 6→4 — KILL: sim 561 vs spec 88's 553 MB/cycle (no gain on top of 88).
2 F_NOCACHE on non-expert files — KILL (MEASURED above: no non-expert pollution exists).
3 seam layer-0/1 streaming — KILL duplicate: spec 73 R2b measured exact seam prefetch 0.17 ms (dead).
4 candidate eviction shield — open, needs candidate routes (not in trace); sim pending.
5 survival-gated lookahead — KILL as sized: "unused 32.8 GB" is cumulative per run (~5% of logical decode reads, most
  from page cache), not 55 MB/cycle physical; spec 84 T03 already bounded prefetch (83.4 → 36.7 GB).
6 coalesced preadv — KILL duplicate: spec 74 expert-major layout / spec 83 measured the layout-rate lever.
7 rejected-row retention — open; sim pending on trace.
4, 7 (candidate shield, rejected-row retention) — KILL by prior result: spec 27 verdict C "draft-guided retention":
  even a perfect next-cycle oracle gave +3.5% (ideas-25tps/27-sim-row-ideas/implementation_notes.md:70). The trace has
  no per-row routes anyway. Round 4: 0 survivors.

## Round 5 (agy r5, `wt-85-ssd/out/r5/ideas.md`) — agy verdict: 18 exact at ≤10.70 GB unreachable on this box
agy's argument: SSD transfer of 684 MB/cycle ≥ 143–161 ms vs 144 ms total budget for 18 at τ 2.6; every byte-cutting
family closed. Its 3 highest-ceiling ideas, all checked:
1 in-block attention/MoE overlap (ceiling ~15) — KILL: in-block SSD idle is waiting for the NEXT block's routes; filling
  it needs those routes early = predictor family (spec 73) or INBLOCK_FILL (spec 85, killed).
2 purge misrouted speculative prefetch — KILL (MEASURED on spec 73 P0 trace, decode phase): speculative reads 219.9 GB
  logical, of which 216.3 GB later used; never-used 3.65 GB ≈ 1.0% of 382.8 GB decode reads. Ceiling < +1%.
3 NVMe queue saturation — KILL duplicate: spec 84 M12, 12 readers 11.63 vs 8 readers 12.11 tok/s (t1r-report.md:59).
Round 5: 0 survivors. Five rounds, ~40 agy ideas: 2 kept (spec 88 +4.2%, spec 89 +6.3%) → ~12.8–12.95 tok/s measured.

## 2026-11-24 coordinator checks after "figure something else out" (no model run unless noted)
- Memory→bytes slope (MEASURED in sim, two-tier LRFU H512 + LRU pc 2.5 GB on the spec 73 trace, arena scaled from
  4.97 GB): +0.25 GB 606.7, +0.5 592.8, +0.75 581.3, +1.0 570.3, +1.5 549.0, +2.0 527.6, +3.0 488.9 vs 619.5 MB/cycle.
  ≈ −7.9%/GB at the margin. Even +3 GB is −21% bytes ⇒ memory alone cannot reach 18.
- Resident non-expert census (GGUF tensor table): 4.76 GB non-expert minus token_embd 0.34 (already streamed,
  StreamedEmbedding.hpp) ≈ 4.42 GB resident. BF16 tensors 1.53 GB: hc_{attn,ffn}_{up,down} 4×314.6 MB, ffn_gate_inp
  125.8, ple_key 52.4, indexer.q_proj 31.5, ple_value 13.1, ssm_alpha/beta 17.6, output_hc 13.2. Exponent entropy
  2.6–3.1 bits/value (lossless ideal 66–69% size); top-16 exponents cover 99.95–99.98%. Q8_0: ssm_out 601.6,
  attn_output 200.5, ffn_down_shexp 83.6 MB. Lossless repack of BF16 frees ≤ ~0.5 GB ⇒ ≈ −4% bytes ≈ +3–4% tok/s
  (DERIVED). CORRECTION: the hc_* BF16 projections are already prepared as Q8_0 at load (GgufImage.cpp:433-447
  hyperImage → quantizedOrQ8_0), so resident hc is ~0.67 GB Q8_0, not 1.26 GB BF16. Repack of the int8 quants saves
  ≤ ~0.2 GB ⇒ ≈ +1.5% — KILL (cost ≫ gain). Script: scratchpad dense.py / bf16ent.py (numpy, read-only on the GGUF).
- Confidence-adaptive draft temperature — KILL (offline, draft-proofreader dump via spec 81 common.py loader):
  per-position α is flat over scale 0.8–1.3 (pos1 0.717 at all), and the per-confidence-quintile oracle best scale lifts
  α by ≤ 0.003 (pos2 0.6173→0.6203). Caveat: the dump's recorded q does not match sampler(logit) (max diff 1.0), so the
  dump's logit field is not the live score; the live +6.3% of spec 89 is not reproduced offline either.
- Row-lead / stagger overlap (run the known anchor row ahead so its real routes feed the SSD during idle): ceiling =
  idle filled. Spec 73 P0 idle 25 ms/cycle = seam 10.6 + ≤0.9 ms/block; ⇒ ≤ +12%. Spec 13 wavefront (lanes trail by a
  layer to cancel rejected work) is a different mechanism (cancellation, ≤2%). Fresh P0 trace at the shippable config
  queued (out/s91p0), first attempt refused at load: oMLX app (not ours) held 19 GB wired.
- Stack estimate of everything still open: 12.8 × ≤1.12 (idle fill) × 1.01 (peak headroom 170 MB)
  ≈ ≤ 14.5 tok/s. Round 6 (stacking) sent to agy: workers/r6-ideas.md.
- Mid-forward rejection probe (D13 "no mid-forward information" was asserted, never measured) — KILL, now MEASURED
  offline: draft-proofreader dump, positions 1–4, 6256 samples / 19 requests, request-grouped 5-fold ridge predicting
  α_j = Σmin(p,q) (q at scale 1.2) from the target hidden of row j−1. Drafter-only (max q + position) R² 0.305;
  + layer 5/15/25/35 features best R² 0.261/0.256/0.307/0.313 (no gain); + layer 45 0.405 (signal only 3 layers
  before the head ⇒ saves ≤ 6% of a wasted row's bytes). Mid-forward row abort has no early signal. Script: scratchpad probe.py.

## Round 6 (agy r6, `wt-85-ssd/out/r6/ideas.md`, STATUS OK) — stacking round; agy verdict: best stack 14.3–15.6, 18 impossible
1 BF16 exponent compaction +0.5 GB — KILL: premise wrong, hc_* already Q8_0 at load (correction above).
2 dormant-buffer reclaim (qwen-state-staging 113 MB if SSD spill disabled; expert staging) + Q8_0/Q6_K entropy pack —
  OPEN small: buffer part ≈ +0.1–0.2 GB ⇒ ≈ +1–1.5%; needs a check that the buffers really are dormant in splash-chat.
3 seam dispatch turnaround (pre-encoded next-cycle draft graph + fused logsumexp), claimed −6 ms of the 10.6 ms seam
  ⇒ ≈ +3%. OPEN: decided by the fresh P0 trace (out/s91p0) seam bucket.
Two independent analyses (coordinator ≤14.5, agy ≤15.6) agree: 18 exact is out of reach without a rule bend.

## 2026-11-24 fresh P0 trace at the SHIPPABLE config (MEASURED, wt-85-ssd/out/s91p0, build-wt85b, EXPM 4700M,
FLOOR_LANES=1, STREAM_ALL_BLOCKS=1, DRAFT_TEMP_SCALE=1.2; tg4 12.56 tok/s traced, fp steady 10.42 / peak 11.41)
ssd_split.py --fast-gbps 6: 325 cycles; wall/cycle mean 198.8 ms (median 186.1); page-cache-fast share of bytes 0.399
(was 0.268); physical 651.2 MB/cycle at 4.25 GB/s while busy; **SSD busy 153.1 ms = 77% of wall, idle 45.6 ms/cycle**
(was 25.3): seam (after block 47 route) 11.8 ms + in-block ~33.8 ms (b00 1.50, b12 1.07, b13 1.05, … ≈0.7 ms/block).
Consequence: the idle-fill family (row-lead / stagger, seam dispatch) is now worth up to ≈ +20% (199 → ~160 ms if idle
→ ~8 ms), not +12%. Zero-idle ceiling at this byte count: 2.6/0.153 ≈ 17 tok/s.

## External engines checked (2026-11-24)
- atomic-engine (AtomicBot-ai, llama.cpp fork): pread + LRU expert store + OS page cache + next-layer preview +
  7-proposal drafter, greedy only (--temp 0), q4_0 KV. Nothing we lack; its numbers are M4/M5 Max with RAM ≥ model.
- kapitsa (nace-ai, Apache-2.0; benchmarks against "Splash 1.5.0", tie at 48 GB M5 Pro 61.3 vs 56.5 greedy):
  KFlash = best-first tree over DFlash2's 16 candidates/position, exact by "accept iff the draft equals the token the
  target samples with the plain RNG". Offline on the draft-proofreader dump (scratchpad tree.py, depth-independent
  approximation): match-rule p(rank1) 0.700/0.611/0.670/0.742 vs our spec-sampling α 0.717/0.617/0.681/0.748; sibling
  mass only +0.11 (rank2). Best-first tree at R drafted rows: R=1 1.700, 3 2.414, 7 3.016 tokens/cycle vs our chain
  1.717 / 2.461 / 3.076 — the best-first tree IS the chain (siblings never win a row) and the match rule is ~1–2% worse.
  KILL for SSD-bound decode: its gains (+3–17%) come from resident models where 8–16 rows are nearly free.
- Prefetch depth re-sweep at the shippable config queued (out/s91pf: L4 vs L6 vs L8, 2 reps): the old sweeps were at
  87% SSD duty; now 77%, so deeper read-ahead may fill idle.
- Prefetch re-sweep #1 (MEASURED, out/s91pf, run69 tg4, 2 reps interleaved L4 L6 L8, build-wt85b + shippable env;
  oMLX app closed so file cache 6.3–6.7 GB): L4 12.91 / 13.54; L6 14.11 / 13.68; L8 14.32 / 13.87 tok/s
  (L8 +6.8% mean, both reps above both L4). fp steady 10.42 all arms; peak 11.40–11.44. Arms set PREFETCH_LIMIT and
  READ_AHEAD=bounded:N together (limit max 16, ExpertStore.cpp:2159). Exact by construction (timing only). Sweep #2
  (L4 L8 L12 L16) running: out/s91pf2.
- Prefetch re-sweep #2 (MEASURED, out/s91pf2, 2 reps L4 L8 L12 L16): L4 13.38 / 13.00; L8 13.92 / 14.19;
  L12 14.21 / 14.11; L16 13.86 / 13.91. Pooled with #1: L4 median ≈ 13.2 (4 reps), L8 ≈ 14.05 (4), L12 14.16 (2),
  L16 13.9 (2). Plateau 8–12, +7%; 16 slips. Memory flat (steady 10.42, peak 11.40–11.44). Chosen: L12
  (PREFETCH_LIMIT=12 + READ_AHEAD=bounded:12). Greedy identity L4 vs L12 running (out/s91id, copy of s88t9 ident.py).
- Greedy identity L4 vs L12 (MEASURED, out/s91id/ident.log): short/chat4/mid/paste5k MD5 bit-identical 4/4; sabotage
  arm caught (short MD5 mismatch). Guard PASS (2232 slots, 4489 MiB).
- DEPLOYED 2026-11-24 to ~/.kaplumba/bin/splash-chat (backup splash-chat.bak-20261124): BIN → ~/.kaplumba/bin/stack-s91/
  splash (frozen copy of wt-85-ssd/build-wt85b + metallibs, PROVENANCE.txt, source-wt85-ssd.diff); env adds
  FLOOR_LANES=1, STREAM_ALL_BLOCKS=1, DRAFT_TEMP_SCALE=1.2, READ_AHEAD=bounded:12, PREFETCH_LIMIT=12; --expert-memory
  4950M → 4700M. Smoke via splash-chat start_server (typeahead on): ready 17 s, two 384-token answers 13.16 / 13.90 tok/s,
  arena 4489 MiB. NOTE: run69.py imports ENGINE_ENV from splash-chat, so every later run69 baseline arm now carries
  these flags (PROD_BIN still bin/stack/splash, which ignores 88/89 flags) — pass --bin and explicit arms.

## 2026-11-24 committed + critical-path anatomy
- Engine committed on agent/85-ssd: dc4058c spec 88 (ExpertStore.cpp incl. default-off T6/T7 flags), 2e8c108 spec 89
  (DraftSelector.cpp). Spec 90 reverted (its t1.patch was cumulative and also carried spec 89, re-applied by hand).
  Clean build-wt85d vs deployed build-wt85b (which carried dead spec-90 code): greedy 4/4 bit-identical, sabotage
  caught (out/s91id2). Deployed build-wt85d to bin/stack-s91 (PROVENANCE.txt names commit 2e8c108).
- Per-block anatomy (s91p0 trace, L4, blk2.py): decode route_begin→next route_begin median 3.28 / mean 3.90 ms;
  route → last own read finish median 2.05 / mean 2.54 ms; last read → next route (GPU-only tail: block L experts +
  L+1 mixers/router) median 1.28 / mean 1.37 ms ⇒ ~62 ms/cycle of GPU tail on the critical path; next block's bytes
  already landed at its route: median 8.1 MB. Every decode route carries 8 rows (verify tile).
- Decode lookups (pred.py): arena hit 52.4%; miss predicted+ready 13.1%; predicted not ready 1.5%; UNPREDICTED 32.9%.
  Only ~31% of misses were prefetched at limit 4. appendLookahead caps depth-1 at PREFETCH_LIMIT (max 16) per block
  union. SPLASH_LOOKAHEAD_DEPTH=2..6 exists (spec 84 M10: depth 2 11.13 vs 12.1 when SSD was saturated) — re-sweep
  queued at 77% duty (out/s91la: BASE, D2, D2+DEEP_LIMIT16, D3, all with PARTIAL_LOG for P/R).
- Queued also: s91sw (G6 verify rows 6, A8 ahead readers 8, M4850), s91dup (live arena∩page-cache census),
  s91op (SPLASH_OP_TRACE per-kernel GPU µs for the tail).
- Sweep s91sw (MEASURED, build-wt85d, L12 base, 2 reps): BASE 13.75 / 13.67; G6 (VERIFY_SAMPLED_MAX_ROWS=6) 13.80 /
  13.77 (noise); A8 (AHEAD_READERS=8) 13.03 / 11.93 (KILL); M4850 13.85 / 12.86 (noise). Base drifted ~0.4 below
  the s91pf2 L12 runs (box drift; interleaving matters). Turn 4 of tg4 is always slowest (test-plan prose; content,
  not a systemic cost).
- agy r7 (out/r7/ideas.md) checked against code: #1 survival-weighted ranking INVALID (rankedExperts
  ExpertStore.cpp:2238 already skips unverified rows; every verified row's experts are demand reads anyway);
  #2 DEFER_AHEAD_WAIT already 1 in splash-chat (premise wrong); #3 recentRouted fill for blocks > 0
  (ExpertStore.cpp:3547 restricts to block 0) — OPEN, needs code; #4 F_RDADVISE page-cache priming of low-rank
  candidates — OPEN, needs code; #5 LOOKAHEAD_DEPTH=2 — queued (s91la). Added s91ch: LOOKAHEAD_CHAIN=full (exists).
- L12 trace (MEASURED, out/s91p1, build-wt85d, traced 12.89 tok/s): lookups hit 51.9%, miss pred+ready 19.5%,
  pred NOT ready 10.8%, unpredicted 17.8% (was 13.1/1.5/32.9 at L4). Physical MB/cycle 651 → 849 (+30%: wrong-guess
  prefetch), SSD busy 89%, idle 23.9 ms (seam 11.5). GPU tail 1.42 ms/block median; next-block bytes landed 12.1 MB.
  ⇒ The lever is now prefetch PRECISION (same recall, fewer wasted bytes) and the late 10.8%.
- Code: SPLASH_EXPERT_RECENT_FILL=N (default 0; appendRecent in ExpertStore.cpp, after appendLookahead in both
  prefetch paths) appends up to N non-resident recently-routed experts of the next block. Built build-wt85e; A/B
  queued (s91rf: BASE, RF4, RF8 with READ_AHEAD bounded:16 so the extra groups are not capped).
- Prefetch precision (prec.py: decode speculative read bytes whose expert was routed in that block's next route):
  L4 used 106.5 / wasted 18.0 GB (P 0.855); L12 used 165.7 / wasted 43.3 GB (P 0.793). Waste ≈ 21% of speculative
  bytes at L12.
- Census #1 (s91dup) used the wrong clock (CLOCK_UPTIME_RAW vs engine steady_clock = CLOCK_MONOTONIC_RAW) ⇒ arena
  reconstructed empty; only valid figure: OS page cache held 4.05–4.92 GB of expert bytes (1994–2416 experts) after
  turns 1–3. Fixed and re-queued (run2.log, pc_snaps.json saved).
- Op trace (MEASURED, out/s91op, SPLASH_OP_TRACE serializes dispatches so absolutes are inflated; 64 tokens, ~33
  cycles): GPU total 4.26 s ≈ 129 ms/cycle. Top: gate_up_mixed 19.2%, **moe_expert_load 17.0% (avg 520 µs, ~1/block,
  ~13 MB/block ⇒ ~25 GB/s, far below 273)**, m8_a 12.6%, q80 l1 9.7%, gate_up 9.2%, fused_l1 7.8%, q6k lm-head 4.8%.
  moe_expert_load (gguf_repack.metal:224) runs after load()'s host step and before the block's routed experts ⇒ on
  the decode critical path. Read pattern: consecutive threads = consecutive rows ⇒ strided ~14 B reads per thread.
- Code (default off, build-wt85e): SPLASH_EXPERT_LOAD_REPEAT=N (measurement: idempotent extra repacks; tok/s drop
  prices the repack); SPLASH_EXPERT_WARM_CANDIDATES=N (F_RDADVISE page-cache warm of the next N depth-1 candidates
  past the prefetch limit; no slot/staging/reader). A/B queued s91wm: BASE / REP2 / WARM8 / WARM16.
- s91la (MEASURED, wt85d, 2 reps interleaved): BASE 13.87 / 12.75; D2 12.25 / 11.03; D2L16 12.62 / 11.67; D3 11.88 /
  11.59 ⇒ LOOKAHEAD_DEPTH≥2 KILLED (−10%). Lookahead log (block 47): provisional P≈0.41 R≈0.57; depth-1 "today"
  P≈0.49 R≈0.56 — deeper opinions are no more accurate and add wrong-guess bytes.
- 2026-11-24 USER DIRECTIVE: "forget the guessing; focus on no wasted / no wrong experts". Cancelled s91ch (CHAIN=full),
  s91rf (RECENT_FILL), s91wm (WARM_CANDIDATES) — all add guesses. Kept: s91dup2 (dedup census). New zero-waste work:
  spec 91 fast repack (agy, wt-91-repack), spec 92 pipelined decode load (Copilot, wt-92-pipe; overlap landed experts'
  repack+compute with remaining demand reads), s91nw A/B: BASE / REP2 (repack cost) / SPEC_PIECE_BYTES 512K, 256K
  (smaller speculative pieces ⇒ wrong in-flight guesses cancel sooner ⇒ fewer wasted bytes).
- Census #2 (MEASURED, s91dup run2.log, correct clock, after turns 1–3): arena 4.55–4.58 GB (2219–2231 experts);
  page cache 1.43–2.71 GB of experts; overlap 0.29–0.35 GB (142–172 experts) ⇒ ~11% of the page cache duplicates the
  arena. Sim slope ⇒ removing it ≈ −3% bytes. PARKED (small) behind spec 91/92.
- spec 92 follow-up: pipeline now eligible with LOOKAHEAD_PARTIAL=1 + REUSE_DOWN; A/B ab2 queued (3 reps, chat config
  BASE / PIPE2 / PIPE3), snapshot build-92la.
- Rejected-row waste: already handled — chat runs SPLASH_VERIFY_ADAPTIVE_SAMPLED=1 + SEQUENTIAL_SAMPLED=1 (confidence-
  fitted rows, ≈2.3 rows/cycle; VerifyBudget.cpp:154 sequentialRows; spec 76 notes). No new lever there.
- Expert bytes incompressible (zstd -19 0.995) ⇒ compressed arena killed. Drafter resident ≈523 MB BF16 (spec 43);
  Q8+codebook int8 test q4 running.
- CORRECTION: the drafter is ALREADY af4g64 (4-bit) by default (DraftCheckpoint.cpp projection()); SPLASH_DRAFT_Q8=1
  raises it to af8g64 ⇒ +0.16 GB steady (q4: CHAT 12.50/12.23, Q8 12.98/12.77 @10.58 GB, Q8M 12.84/13.11 @10.79 GB).
- q5 MEMORY-FLAT (MEASURED, quick harness, 3 reps interleaved, build-92q8 = agent/92-pipe dce25d2):
  CHAT (EXPM 4700M) 12.25 / 12.13 / 12.55; Q8F (DRAFT_Q8=1 + CODEBOOK_INT8=1, EXPM 4540M) 13.16 / 13.19 / 13.19
  ⇒ +6.5%, non-overlapping. Steady 10.42 → 10.41 GB, peak 11.43 → 11.35 GB. WIN. Identity (greedy, OFF = deployed
  stack-s91 chat config, ON = Q8F) running: out92/id.
- DEPLOYED 2026-11-24b: ~/.kaplumba/bin/stack-s92 (= wt-92-pipe build-92q8, agent/92-pipe dce25d2); splash-chat
  BIN → stack-s92, + SPLASH_DRAFT_Q8=1 SPLASH_DRAFT_CODEBOOK_INT8=1, --expert-memory 4700M → 4540M (backup
  splash-chat.bak-20261124b). Identity out92/id: 4/4 MD5 bit-identical vs stack-s91 chat config; sabotage caught
  (the guard's "expected 2362 slots" line is a stale expectation from s88t9, printed for both arms). Smoke through
  splash-chat: 13.71 / 13.29 tok/s at 384 tokens, 2150 slots / 4325 MiB.
- Strata sampling check (user request): presets identical (nothink 0.7/0.8/20/presence 1.5; think 1.0/0.95/20/0);
  difference = Strata's penalty_last_n=64 window over answer tokens vs ours whole answer ⇒ spec 93 (agy, wt-93-pen).
- q6 (MEASURED, stack-s92, quick, 2 reps): T12 12.41/13.07, T11 13.08/12.51, T135 13.19/12.50 (noise) ⇒ keep 1.2;
  CBF (BF16 codebooks, EXPM 4460M) 11.46/12.25 ⇒ worse, keep CODEBOOK_INT8=1.
- Cache efficiency at TODAY's size (sim17.rb on out/s91p1 trace via conv17.py, 45 slots/layer, layer scope, 276
  decode cycles): LRU hit 54.2% (≈ live 52%), 1189 MB/cycle; LFU 48.2%; **Belady 74.0%, 676 MB/cycle (−43%)**.
  ⇒ policy gap 20 pts; misses 1.76x optimal. (Spec 17 at 93 slots/layer: LRU 75 vs Belady 87.6.)
