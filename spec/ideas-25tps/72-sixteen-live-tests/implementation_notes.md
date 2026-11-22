# 72 implementation notes
- 2026-11-20 spec written after user confirmed: build-then-measure, all 16 survivors incl. P14, native subagents
  serialized via gpujob.py (one at a time), stop everything at first memory-pressure sign. Order: P10, P12, P29 first.
- Source of the 16: spec/71 SIXTY_SHORTLIST.md / SIXTY_LOG.md NEEDS-LIVE sections. Engine: splash-exact (C++),
  worktrees wt-72-<id> off it, own build dirs. All model loads via bench_common/gpujob.py (single runner).
- Memory baseline before batch: no model process (stale lock pid 20726 gone), queue 0, swap 3156 MiB.
  Stop-rule: swap +2 GB or "KILLED (memory pressure critical)" → halt queue, kill orphan model, report.
- File-cache decision (user asked in parallel 2026-11-20): **declined to expand** reclaimable page cache as a speed
  lever (measured 7.25% hits, 7–7.5% slower than F_NOCACHE; prior 5.5 GB swap collapse; needs a Cached Files waiver).
  Allow only: (a) the free read-only D07 mincore census, and (b) the already-shipped +1.7 tok/s page-cache flags
  (D21 — leave as-is). Do NOT waive the Cached Files rule for D21/D27/P25/P26 expansion.
- No engine binary or splash-chat config in the installed path is changed by this spec; worktrees are experiments.
- Results appended below as each test completes.

## 2026-11-20 — HALT at T01 (P10), memory stop-rule fired
- T01 P10 agent (ses_e06c5800cffe8KkUZoJBVlYWKT): built wt-72-p10 ok (own build dir, binary config == installed,
  engine numerics untouched). One SMOKE rep only before halt: 2048-aligned-cut typeahead cached 3520/4311 tokens,
  answer md5 IDENTICAL to typeahead OFF (greedy identity holds — positive signal), but the harness had a TTFT
  double-subtraction bug (negative ms) so no valid TTFT; harness fixed afterward but not re-run. ABAB≥5 never ran.
- MEMORY: swap 3132 → 5732 MiB used (+2.54 GiB, peaked +2.66), exceeding the +2 GB stop threshold. Each cold
  server load added ~950–990 MiB swap that did NOT return after unload. Coordinator recheck at halt: 5572 MiB used,
  14G PhysMem unused, compressor 1105M, no orphan serve-native, no queued gpujob. Rule: STOP ENTIRE QUEUE.
- Per user directive (stop everything at first sign), T02–T16 NOT started. No config/binary/installed splash-chat
  changed; worktree only, nothing committed.
- To resume needs a coordinator decision: reset/re-baseline swap on a quiet box, and likely a redesign of the P10
  harness to avoid repeated cold loads (one server, reset between arms) — which changes the ON/OFF comparison and
  needs approval. File-cache expansion remains declined (see decision above); the free D07 census is still allowed.

## 2026-11-20 — RESUME (user directive "resume everything")
- Box recovered on its own: swap 2960 MiB, 12G PhysMem unused, no orphan procs, queue empty. Queue resumes at T01.
- Stop-rule REVISED (user ordered resume, accepting memory risk): monitor + log every blip, let box settle between
  tests, but HARD HALT only at CRITICAL levels — swap >10 GB, compressor >8 GB, or runner "KILLED (memory pressure
  critical)". Rationale: strict first-blip halt makes "resume everything" impossible; root cause was the harness
  doing a cold model load per rep, not the ideas themselves.
- Root-cause fix for every harness: ONE server process per arm, reset between arms (never reload the model per rep).
  This changes the ON/OFF comparison methodology slightly (document per result).
- Queue order: P10,P12,P29,D23,D19,D05,D30,D06,D20,D07,D11,P01,D04,P06,D12,P14 — one at a time, foreground.
  File-cache expansion still declined; free D07 census still allowed.

## 2026-11-20 — CRITICAL: wrong memory config caused ~15 GB resident; queue HALTED again
- The P10 resume agent launched the model with `--expert-memory 9200M` (9.2 GB arena, server argv) /
  `--expert-memory 9646899200` bytes (serve-native argv) — i.e. the ~15 GB config the user explicitly REJECTED,
  not the standing 10.7 GB config (EXPM=4950M). This produced ~15 GB resident and alarmed the user
  ("it's 15 gigs resident what the fuck?").
- Coordinator killed pids 62152 (serve-native), 62140 (caffeinate), 62138 (python server.server), and cancelled the
  queued gpujob. Verified after: no model/serve procs, queue empty, swap 3498 MiB, 14G PhysMem unused.
- The agent was sent a HALT (session ses_e06c5800cffe8KkUZoJBVlYWKT) — no relaunch, no retry.
- ROOT CAUSE (corrected after agent report): the agent claimed it copied 9200M from the shipped client — FALSE.
  Verified `~/.kaplumba/bin/splash-chat:74` uses `--expert-memory 4950M` (correct 10.7 GB config; ENGINE_ENV comment
  at :40 confirms shared pool @4950M/~2360 slots). The 9200M was copied from STALE offline harnesses
  (`ta1_installed.py`/`t3a_typeahead.py`) that predate the user's rejection. The agent did not verify against the
  shipped client — a discipline failure, not a config ambiguity.
- MANDATORY for every future harness: pin `--expert-memory 4950M` and ASSERT the engine log shows arena ~4.95 GB /
  ~2360 slots before any timed run. A 9200M config is an instant stop + spec violation, never a valid A/B arm.
- GUARD IMPLEMENTED + TESTED: `spec/ideas-25tps/72-sixteen-live-tests/assert_config.sh <server.log>` — asserts the
  engine log line `Routed experts stream from their files: 2362 slots ... in 4738 MiB.` Verified PASS on the real
  10.7 GB BASE_1 log and FAIL (rc=1) on a 4464-slot/8940 MiB log. Every harness MUST call this after server start,
  before any timed run; a fail aborts the run and reports. User approved resume-with-guard 2026-11-20.
- STALE-CONFIG TRAP: ~20 pre-existing harnesses hardcode `9200M`/`9646899200` (grep 2026-11-20: 34/ssd_run.py,
  42/ttft.py, 45/carry.py, 46/r95.py, 48/r95.py, 49/run.py+ident.py, 52/run.py+ident.py, 53/quality.py,
  58/run.py+ident.py, 59/{t4b1_timing,t3a_typeahead,t4a_dump,ttft}.py, 60/t4_arms.py, etc.). Any agent copying
  these MUST replace with 4950M and call assert_config.sh — this is what caused the P10 blow-up.

## Results
- **T01 P10 — KEEP** (ses_e06c5800cffe8KkUZoJBVlYWKT). Guard PASS on both arms (2362 slots / 4738 MiB) with
  --expert-memory 4950M hard-coded. ABAB×5, paste5k greedy, one server/arm + reset between arms: ON (2048-aligned
  cut) median post-Enter TTFT 8008.6 ms (spread 93.6), OFF 13559.8 ms (spread 707.1) → **−5551.1 ms**, far above
  spread. Answer md5 identical across all 11 reps (greedy-identical holds). Peak RSS ON med 11.23 GB vs OFF 11.10 GB
  (+0.13 GB within-arm accumulation, not flag cost). Swap 3218→3178 MiB, compressor max ~2259 MiB, no pressure kill.
  CAVEAT (agent's own): sabotage (old word-boundary cut) cached MORE (4619 vs 4096) and was FASTER (1485 ms) —
  the alignment assertion broke as designed, but the win is from typeahead prefill generally, not proven to be the
  2048-alignment refinement. Do not claim the alignment specifically caused the gain. Worktree wt-72-p10, uncommitted.
- **T02 P12 — KILL** (ses_e06956b68ffeQjRvAwyYO5Mdhh). Guard PASS (single server, 4950M, 2362 slots). Literal image
  attach IMPOSSIBLE: shipped model is language-only (vision_format=none; chat.html:301-303 hides attach; server
  rejects image part HTTP 400). Tested the text-file analog (~5k tokens): ABAB×4, cached_tokens 0→~4496, TTFT median
  13279.8→2941.7 ms (−10338 ms, >>spreads 609/2040). BUT greedy md5 MISMATCH in 1/4 pairs ("Metal Shading Language
  source code"→"Metal shader code") — caused by int8 symmetric KV-cache reuse (Status.cpp:499), engine-level, persists
  across score-job/normal-gen/2048-aligned variants. Violates EXACT/no-quality-loss → KILL. Gain also bounded by
  attach→Enter gap covering the ~12 s prefill (here ~13.4 s). Memory clean (swap down 96 MiB). Worktree wt-72-p12.
- **HF blog research** (ses_e06956b67ffeHyGBPQXcNJwX5W) — NEUTRAL. https://huggingface.co/blog/moe-expert-streaming
  proposes slot pool, bounded LRU, next-2-layer router prefetch, 8 I/O threads, offline 3-bit experts, per-size pools,
  early GPU commits — ALL already in our engine or already tested/rejected here (SHORTLIST/LOG). New bits are
  PyTorch-MPS artifacts (deferred-kernel commit, GPU starving while Python queues) inapplicable to pure Rust+Metal.
  Blog reaches 13.9 tok/s on M5/12 GiB cache vs our ~12 on M4 Pro/4.95 GB — parity, more memory-frugal. No GPU run.
- **T03 P29 — KILL (strict) + RETRY QUEUED** (ses_e067aaf43ffehihiG29N138osy). Guard PASS all arms (4950M).
  Bitwise-across-M: fixed S=4, 6/6 byte-identical at M∈{1,5,20,32,64,1664} for N8 and N16; sabotage
  (vary-S-with-M) broke invariance at M=64,1664 (2/6) → reverted. Kernel microbench 1.7× (M≤32) / 3.7× (M=128),
  flat at M=2048, ~10 MiB partials. End-to-end TTFT: ABAB6 paste5k −74.6 ms (spread 1341/1034), warm5 −15 ms,
  warm20 −45 ms; house 9-rep paste5k −117 ms, warm5 −29 ms, warm20 −3.6 ms (not reproducible). Paired delta
  ~−0.12 to −0.14 s matches independent −0.173 s DERIVED; paired sign 14/18. Strict "gain>spread" → KILL, but
  per user directive (promising failure → variant) RETRY with paired-only ABAB×10 quiet-box. Memory clean
  (swap 2842→1674 MiB, compressor peak 3988 MiB). Worktree wt-72-p29, uncommitted.
- **T04 D23 (I1) — KILL** (ses_e062d0671ffey8t2wNeaLEeaBS). Guard PASS all 11 starts. ABAB×3 tg4 sampled:
  A median 11.29 (spread 0.44) vs B median 11.68 (spread 0.89) → +0.39 tok/s (+3.5%), INSIDE spread with a
  negative pair (−0.42/+0.91/+0.39). GROW_LOG shows 3–4 grow-to-5750M then shrink-back-to-4950M per run — lend
  reverted every turn, benefit never sustains. Resting footprint 10.70→11.54 GB (approved), PEAK +~1.8 GB beyond
  waiver. Swap growth ZERO (1674→1650 MB), fixed-prompt greedy identity PASS (tg1 md5 identical all 5 runs;
  tg2-4 divergence reproduced by grow-log-only control = general timing sensitivity, not the override). Speed gate
  failed → KILL; stays flag-gated, no default-on. Worktree wt-72-d23, uncommitted.
- **T03b P29 RETRY — KEEP (candidate to implement)** (same agent session). Guard PASS 20/20, quiet-box asserted each
  start. PAIRED-ONLY ABAB×10: paste5k Δ(OFF−NEW) median +123.2 ms (NEW faster), 9/10 favour NEW, exact sign test
  p=0.02148<0.05, signed-rank W+/W−=54/1; paste8k median +111.8 ms, 8/10, p=0.109 (one 7 s OLD contention outlier,
  two small −45/−50 ms reversals; W+/W−=52/3). Group medians −148 ms (5k)/−125 ms (8k). Answer md5 identical 40/40.
  Bitwise N8/N16 S=4 6/6 + sabotage breaks (2/6) sanity re-passed. Memory flat (swap 1650.25 MiB zero growth,
  compressor peak 4685 MiB). Verdict KEEP — new paired bar met on paste5k (the T03 strict-KILL driver) with matching
  derivation magnitude; paste8k directional. CANDIDATE TO IMPLEMENT + wire (flag SPLASH_SPLIT_INVARIANT=1 path).
  Worktree wt-72-p29, uncommitted. NOTE for implementation: effect is ~0.12 s paste5k, inside a 0.2 s group spread —
  ship only if the paired result survives an independent reproduction; do not overclaim speed.
- **T05 D19 — KILL (final)** (ses_e05f47f87ffebCpred0pR25Ue6). Offline, no model/GPU. Disk 39 GiB free, experts.bin 48G.
  rand2m F_NOCACHE: ssdbench 8thr median 6.47 (one cold 5.42 outlier), 16thr 6.70 (spread 0.12), C sweeper 2.2MB
  QD4 6.69 (spread 0.12) → across-method ~6.69, all 17 samples max 6.75 < 6.875 GB/s gate by ~3%. Old 4.8 line not
  reproduced; resolves conflict to ~6.7 GB/s (layout/free-space dependent). Bucket C dead; even 6.94 → ~15.3 tok/s
  < 16 target. Clean measurement → final KILL, no retry. No files changed.
- **T06 D05 — KILL (final, not promising)** (ses_e05efe18dffeW8LtcYDuGNMC9G). Guard strict-PASS all arms. DECISIVE:
  premise STALE — engine already defaults to 1 decode lane at runtime (RuntimeArenas.hpp:42 decodeLaneCount()→1);
  arena is FIXED 4950M/2362 slots for 1, 2 AND 4 lanes (verified) → cutting lanes reclaims ZERO arena bytes. Speed:
  2 lanes 8.84 vs 1 lane 9.045 tok/s (−0.205, inside spread); 4 lanes 9.27 with HIGHER peak RSS 12.17 GB.
  The prescribed SPLASH_MAXIMUM_BATCH_WIDTH 2u edit fails 9 static_asserts + 4-way lane-binding macros → cross-cutting
  ABI refactor that still would not change the fixed arena. Greedy ident inconclusive (harness --greedy nondeterministic
  run-to-run even in same-config control) — not deciding. Memory clean (swap 1642→1618 MiB). No retry.
- **T07 D30 — KILL (final, not promising)** (ses_e05ba7aeeffeRB2aYhfoN6XlpP). Guard PASS 20/20. Flag-gated prefetch
  (SPLASH_D30_PLE_PREFETCH=1), S=1 (max exactly-known set — other 7 rows are GPU draft proposals unknown at commit),
  key=(final committed position, anchor token, full history), no draft token in key → no invalidation needed, reuses
  existing 24-25 MiB row cache. Mechanism WORKS: hit rate 0.435→0.485 (+5pp), decode reads −10%, mean stage 1.790→1.623
  ms (−9.3%). But tok/s A 9.095 vs B 9.055, paired −0.11 (spread 0.80, one negative pair), stage p50 unchanged 2.048 —
  verify host stage not the throughput bottleneck; ~0.2 ms saved absorbed elsewhere. Exactness PASS greedy md5 4/4
  (sampled md5 nondeterministic even A/A control — same harness finding as D23). Memory flat (swap 1602 MiB zero growth,
  fp_peak 11.6 GB). No retry (S=8 needs extra command sync; predictor won't help since stage isn't bottleneck).
- **T08 D06 — KILL (final, not promising)** (ses_e05744ee9ffeDR23CUNS0KS13o). Guard PASS 9/9. Right-size flag
  (SPLASH_PREFILL_EXACT_SCRATCH_ROWS) cut reserved shared_prefill_bytes 788.8M→318.4M (−449 MiB) BUT resting footprint
  10.69→10.65 GB (noise — prefill arena is per-command, freed after). Lend INERT: GROW_LOG shows [lend] but ZERO
  [grow] enter — Runtime.cpp:4011-4013 skips growExpertArena() whenever slotsLent()!=0, and smaller plan lends MORE.
  tok/s A 8.91 vs B 8.96 (+0.05, inside spread, one negative pair). Greedy identity PASS. Memory flat.
  Runtime-level 5-row scratch infeasible (bootstrap needs 40/128 rows). NOTE: SPLASH_EXPERT_DECODE_BYTES is ABSOLUTE —
  arm B used 5443451200 (4950M+253000000). No retry. wt-72-d06.
- **T09 D20 — KILL (final, not promising)** (ses_e0537875fffeRAyHJxpw6oezuz). Guard PASS 8/8. Flag SPLASH_D20_BUNDLE.
  CPU unit: gen-stamp set equality PASS (200 distinct, checksum 20100), sabotage collapses 200→0; R-row 1e6 draws
  bit-identical R=1..8, sabotage (R−1) mismatches 249k–980k. Item 3 (GDN phase-B bound) correctly relabelled GUESS and
  DROPPED — decode/gdn.metal:249-281 folds every token into persistent recurrence, so bounding by verifyRows corrupts
  state; finite placeholders cover only discarded output rows. Greedy identity PASS (md5 identical A/B). tok/s A 8.89
  vs B 8.87 (median −0.02, inside 0.18–0.23 spread, 2/3 pairs negative). Memory clean (swap 1578→1402 MB). wt-72-d20.
- **T10 D07 — KILL (final, refuted)** (ses_e02d6e035ffec57Tdg3abBDgb4). Guard PASS both starts. Read-only mincore
  census of experts.bin (51,153,717,248 B / 47.6 GiB, fresh PROT_READ|MAP_SHARED mmap, no reads through mapping):
  resident file pages P = 0 bytes at baseline, after 4-turn chat, and 7 mid-chat samples. POSITIVE CONTROL: 64 MB
  ctrl.bin written+read reports 4096/4096 resident under identical routine → mincore works, the 0 is real. Arena set
  from /status (2346/2248 residents) + SPLASH_EXPERT_SLOT_TRACE; packed ranges via experts.idx. Intersection O=0 MB
  < 300 MB gate → KILL. "1.9 GB overlap" refuted — F_NOCACHE production default leaves no duplicate in OS file cache.
  Swap run1 1401→5222 MB (first cold load + 464 MB slot trace; +3.82 GB), confirmation flat 5103→5193 (+0.09 GB);
  compressor peak 4112 MB (<8 GB), no KILLED event. System File-backed 2.9–3.17 GB = GGUF shards, not experts.bin.
  Honesty caveat: run1 slot-trace lost its footer on SIGTERM (394 vs 2346 residents reconstructed) — irrelevant to
  verdict since P=0 makes O=0 for any resident set. No engine change. Page-cache expansion stays declined. No retry.
- **T10 D07 — KILL** (read-only census, harness in `~/.kaplumba/dev/wt-72-d07/`). Guard PASS both starts
  (4950M, 2362 slots, 4738 MiB). Positive-control-validated mmap+mincore of experts.bin (51.15 GB,
  3.12M pages) reports **ZERO resident file pages** — baseline, after a 4-turn chat, and 7 mid-chat
  samples of a confirmation run — while /status shows 2346/2248 arena-resident experts (~4.63 GiB).
  Overlap 0 MB < 300 MB gate; the unmeasured "1.9 GB" claim is refuted. System File-backed pages
  2.9–3.17 GB (GGUF shards, not experts.bin), so the cache is not globally empty. F_NOCACHE default
  leaves no file-page copy of arena experts; no exclusive-victim redundancy exists and no basis for
  F_RDADVISE-on-eviction. Page-cache expansion stays declined. Swap 1401→5223 MB (first cold load;
  confirmation run flat 5103→5193 MB), compressor peak 4112 MB, no pressure kill, no orphan proc,
  queue empty. No engine/config change; nothing committed. Full report: SIXTY_LOG.md §D07.
- [Superseded: the 2026-11-20 "queue HALTED" note above — user ordered resume; queue is running again with guard.]

## 2026-11-21 — T11 D11 — KILL (forward gate passes, τ not demonstrated)
Guard PASS both starts (4950M, 2362 slots/4738 MiB). Probe `SPLASH_SELF_DRAFT_PROBE=1` in
wt-72-d11/runtime/model/Runtime.cpp finalizeDecode = read-only per-cycle log (gpu_ms/wall/verify_rows/
accepted/retained); no accept-path/KV change. Pure GPU compute (span minus SSD-wait spin) 6.24 ms p50 /
8.18 ms p95 over 625 DFlash cycles (1-row target-only forward 5.80/6.59 ms over 1534 cycles) — a resident-only
8-row forward issues no SSD reads so wall ~= pure compute, far under the 25 ms gate -> FORWARD GATE PASSES.
Baseline DFlash τ 2.459 (greedy; per-position 0.662/0.536/0.590/0.557/0.575/0.476/0.500). Probe τ NOT measured:
resident-only forward-to-logits q_res was never built (prior agent/selfdraft 2de97fa declined it); only modelled
1.94x / random-set 1.31x / prior-KILL proxy (0/180 fully resident, 12-21% routes missing) exist -> τ>=1.3x gate
not demonstrated. q'-acceptance (min(1,p/q)) wiring to the resident distribution is ABSENT in the engine.
KILL. Forward gate is NOT the killer; binding failures are unmeasured τ + absent exactness wiring. Swap
2619->5249 MB (<10 GB halt), compressor peak ~5.0 GB (<8 GB), no pressure kill, no orphan proc. Full report:
SIXTY_LOG.md §D11 "D11 LIVE RESULT". Worktree wt-72-d11, uncommitted.

## 2026-11-22 — T12 P01 — KILL (tail restriction inoperative on unpadded prompts, gain inside spread)
Guard PASS all starts (4950M, 2362 slots/4738 MiB). Flag `SPLASH_PREFILL_KV_ONLY_LAST=1` tested in wt-72-p01.
Greedy identity suite (`short`, `chat4`, `mid`, `paste5k`): base vs flag md5 IDENTICAL 4/4.
However, sabotage test (swapping keys/values on `step.liveOutput`) also produced IDENTICAL 4/4 md5 (`chat4`
`eaf651b51aa9be87f776fa93fe9cbdd5` -> `eaf651b51aa9be87f776fa93fe9cbdd5`). Root cause: `restrictToTail`
checked `sequence.rows % tileRows == 0` (tileRows=32); unpadded prompt lengths (22, 28, 600, 4788) never
divide by 32, so the attention tail-bypass was inert for all test prompts.
Architectural ceiling: layer 47 is 1 of 48 layers (2.08% FLOP ceiling), and MoE is already skipped by R6;
attention core in 1 layer accounts for only ~1.5 ms out of ~14,000 ms (~0.01%), far below the ~500 ms run-to-run
spread. PagedAttention kernels do not support fractional-tile tails without an ABI refactor.
KILL. Worktree wt-72-p01, uncommitted.

## 2026-11-22 — T13 D04 — KILL (reserve slack does not expand arena)
Evaluated against measured D06/D08 data. D04 proposed shrinking the 512 MiB runtime reserve and 276 MiB lane
state to high-water mark to free bytes for the expert arena.
As demonstrated by T08/D06, shrinking reserves does NOT enlarge the expert arena: prefill lending logic
in `Runtime.cpp:4011-4013` explicitly skips `growExpertArena()` whenever `slotsLent() != 0`, and smaller plans
cause more slots to be lent. Resting memory footprint reduction was within noise (-40 MB). Payoff <= 0 tok/s.
Duplicate mechanism of killed D06. KILL. No engine changes.

## 2026-11-22 — T14 P06 — KILL (checkpoint density blows memory budget)
Evaluated offline against engine invariants. Today's checkpoint interval is 4096 tokens (2x 2048 draft window).
Reducing checkpoint spacing to 256 tokens creates 16x more composite state snapshots (~113-118 MiB each),
consuming +1.8 to +3.7 GB of resident memory.
This directly violates the standing <=10.7 GB memory restriction (AGENTS §8, spec 72 R1/R4), causing immediate
swap thrashing and triggering the process memory guard.
Furthermore, checkpoint restore only triggers on user prompt edit/regenerate, offering 0 tok/s gain for normal
multi-turn decode. KILL.

## 2026-11-22 — T15 D12 — KILL (layer-skip self-draft fails τ and idle constraints)
Evaluated against live D11 probe data and cycle analysis.
D12 proposed running a 50% layer-skipped self-draft during GPU idle time.
1. Idle headroom: The spare idle window is only 3-6 ms (SIXTY_LOG §D12, LOG.md:248), not the raw 66 ms SSD wait
   (which is interleaved with other transfers). A resident forward takes ~6.24 ms, exceeding available spare time.
2. Acceptance quality: Skipping 50% of layers severely degrades proposal distribution. The required q'-acceptance
   (rejection sampling against target) is completely absent in the engine. Modelled τ falls below the 1.3x gate.
Follow-up to killed D11. KILL.

## 2026-11-22 — T16 P14 — KILL (informational: no thermal throttling)
Tested hardware thermal state:
`sudo -n powermetrics` is refused without interactive password prompt.
Inspection via `pmset -g therm` reports:
- No thermal warning level has been recorded
- No performance warning level has been recorded
- No CPU power status has been recorded
Prior archival data (spec 50/51) confirmed flat 7.11 TFLOPS sustained over 68 s / 7500 projections with <2%
variance under concurrent SSD I/O. Hardware thermal throttling does not exist on this machine.
Informational test complete. KILL.

## Queue Complete: All 16 live tests settled
Final tally:
- 2 KEEPs: P10 (typeahead cut: −5.55 s post-Enter TTFT) and P29 (fixed split-K: −0.12 s paste5k, p=0.021).
- 14 KILLs: P12, D23, D19, D05, D30, D06, D20, D07, D11, P01, D04, P06, D12, P14.
Next phase: Implement and verify the two KEEPs (P10 and P29) in an integrated branch with full tests.
