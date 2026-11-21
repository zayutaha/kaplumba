# 73 implementation notes

- 2026-11-21 (later) — USER CHOSE option (a) from HANDOVER: prove Stage 3 (I21 stop-on-non-chain multi-candidate
  verify) on paper first. Result: **LIKELY-NO-GO** (read-only proof, no GPU/model). In its only exact form, I21
  continues only when the emitted candidate == chain token, so continuation probability = target mass at chain token
  ≈0.6991 (MEASURED top-1, bound.json:134) and is k-INDEPENDENT — it discards exactly the non-chain accepts that make
  T7's +7.5% lift. Derived τ(W=2)=1.699 vs today 1.713 (−0.8%); W=3 ≈−1.0%; gate needs +5.25% (τ 2.557). Even a
  generous +3 pt selector advantage gives ~+2%. Exactness proof design SOUND but must be multi-position enumeration
  (single-position T7 test cannot exercise the stop branch — AGENTS §3 false-coverage pattern): |V|=6, 2 positions,
  check first-marginal + length-marginal + second-conditional; PASS max|exact−target|≤1e-9; sabotage = remove stop guard
  → length marginal moves p_chain≈0.70→a1(k)≈0.78 (error ≈0.08). Same-seed regression: greedy md5 identical, sampled
  1e6 draws max|z|≤3, instrument "cycle ended on non-chain" ≈1−0.699. No engine code built; Stage 3 dead on paper.

- 2026-11-21 spec written after the interview (answers in spec.md "User decisions"). Coordinator = Claude Opus,
  planning and verification only. Helpers = opencode `opencode/hy4-flash-free` (unlimited quota). Implementers =
  Sonnet subagents (W5 only, after GO and user confirmation).
- Baseline: 12.19 tok/s @ 10.7 GB, splash-chat EXPM=4950M shared pool, page-cache flags on
  (69 notes:383-388; `~/.kaplumba/bin/splash-chat:25-48,74`).
- opencode facts (measured 2026-11-21):
  - The `plan` agent refuses writes; read/grep/glob work.
  - 6 concurrent sessions grew the `opencode serve --service` process 540→678 MB, so ~25 MB per session.
  - `sandbox-exec` + `--standalone --auto --agent build` works: writes inside the allowed subpath succeed, others
    fail with "Operation not permitted", and exec of splash-chat/make returns 126.
  - A deny-then-allow subpath inside the denied tree works (the later allow wins).
- Do not touch pid 37385 (`opencode --dangerously-skip-permissions -c`), the user's own interactive session.
- 2026-11-21 W0 done (42 reports, `work/w0/`). Corrections to earlier planning numbers: τ = 2.055 tok/cycle
  (1377/670 cycles), not 1.95; MB/token at the shipped config = 472.6 (452 was the flags-OFF sweep); cycle 168.2
  ms; 971 MB read per cycle; unused prefetch 12.4% of reads; logical read rate 5.77 GB/s (page cache included).
- Calibration gap: the flags-OFF fit (14.76 + 0.2068·MB) under-predicts BASE by 27%; the page-cache L2 makes bytes
  cheaper (effective 0.142 ms/MB at BASE). The speed model must model the L2.
- Headline bound: Belady @2362 (74.2%) alone → ≈19.7 tok/s by the BASE-effective relation, so 2x needs more than
  replacement.
- hy4 quota: rolling account-level limit for all opencode free models after ~35 runs; cleared after ~90 min.
  hy4pool now detects "Free usage limit reached", requeues without spending a try, and backs off 180→900 s.
  Concurrency is not the limiter; total usage is. Plan waves at ≤30 jobs per window.
- Memory per helper: `opencode run` client ~150 MB (read) / ~500 MB (math, standalone); service grew to ~1.1 GB
  at 37 sessions; total ~6.4 GB at 37 concurrent.
- 2026-11-21 W0b: 3 independent speed models all PASS. Adopted w0b-M1-c: wall = G + B(1−f)/R, G=32.73 ms/cycle,
  R=4.84, f=c·max(0,p−p0) with p = source_ready_hits/read (counter), c=2.046, p0=0.2698. Overlap o≈0 (boundary).
  It explains D23 (τ rose, so bytes/cycle −5%, plus arena churn) and D30: the D30 binary `wt-72-d30/build-d30` has
  no SPLASH_EXPERT_READ_CACHE handler (md5 bac6ebcb… ≠ shipped 9a8f9647…), so f=0.
- `model/frame.py`: from BASE, h=1 (hide fixed time) → 14.7; R 6.69 → 15.3; both → 20.3; plus −12.4% bytes → 23.1;
  Belady alone 19.0. The SSD duty cycle at 10.7 GB is the unmeasured key unknown. The shipped binary has
  SPLASH_EXPERT_SLOT_TRACE (ExpertStore.cpp:100) with read_start/finish events; wt-70-t1 has an unverified SsdTimeline
  trace (STOP.txt: no measured trace).
- Keeper throughput: ~17 reports/hour for one keeper (each subagent reads 10–20 min). Three keepers in parallel, with
  a skip-if-exists rule.
- 2026-11-21 P0 correction: routes.jsonl cannot give SSD timing. `inverse` = grouped position, 0xffffffff only for
  inactive routes (MoeTrace.hpp:152-161); timestamps are a diagnostic sync. The hy4k-p0 keeper was stopped after
  ~4 min with no reports. Replacement: the shipped `SPLASH_EXPERT_SLOT_TRACE` (strings present in
  ~/.kaplumba/bin/stack/splash) logs read_start/finish {bytes, projection piece}, route_begin {phase, cycle},
  route_miss, slot_published. Limit env = plain bytes (BoundedTrace.hpp:32), with a 2 GiB default.
  The only saved slot traces (wt-stream-sampled-io/out/sampled-route-20261120-*) are truncated at 16 MiB after
  ~7 s of prefill, with no decode cycles.
- Prod binary is now 4,699,080 B (Nov 20 14:02), not the 4,681,080 B that measured the 12.19 baseline, so
  p0_trace.sh runs its own untraced BASE arm.
- 2026-11-21 07:27 keeper memory blow-up: 3 W1 keepers grew from ~1 GB each to a combined +6 GB in ~1 min
  (unused 1048→93 MB, swap +5.5 GB, pressure lvl 2). No model run was involved. The guard stopped all keepers at
  55/225 reports. Likely cause: a helper pulled a large file into context. Fixes: WORKER-RULES §8 (size-check,
  never cat big or evidence files); keeperwatch per-keeper RSS cap (KEEPER_RSS_MB, process tree of the tmux pane;
  kills only the offender); auto-restart of dead/capped keepers under lvl 1 (≤5 per part; skip-if-exists makes it
  resume-safe). Restarted 3 keepers at 07:30 with the cap at 2000 MB.
- 2026-11-21 09:03–09:12 P0 live run done (one model process via gpujob; keepers stopped first). Result in FACTS §P0.
  ssd_split.py first crashed: its line filter matched read_ahead_* events. Fixed to exact kinds.
  The analyzer's `wait_ms` (route_begin → last demand slot_published) = 192.6 of 233 ms mean. It includes queueing
  behind speculative reads, so it is not pure SSD time.
- New lead (coordinator): expert-major file layout → 1 read/expert of ~2.1 MB instead of 3 × 0.7 MB. Needs an
  offline replay proof on a layer subset (disk-space limit), plus an engine change of read planning and repack
  source offsets.
- 2026-11-21 P1 (p1-a, work/p1/p1-a.md): expert-major test file (6 blocks, 6.36 GB) vs tensor-major control at K=7:
  12.72 vs 5.98 GB/s. But the mandatory SABOTAGE FAILED: B-split (3 separate projection reads on file B) = 12.67,
  so the gain is ADJACENCY, not read size. Diagnose: 3 adjacent reads 10.68, 1 merged 8.73 cold / 10.85 warm,
  3 far-apart on B 6.97. Rates above the 6.69 full-file ceiling, plus B residency swinging 0→40%, suggest a
  small-span effect (SSD controller/SLC). NOT a verified gain. Follow-up P1b: full-span locality on the original
  51 GB file, read-only, with random-offset sabotage. Mapping: tensor t = 3*block + {down 0, gate 1, up 2};
  idx line = t*512 + expert; 144/144 sizes match; 26.8% of live reads take the GGUF path (+1 page).
  Also: an expert-major rewrite can be done in place per block (a block's 3 tensors are contiguous, ~1.07 GB),
  so the 39 GB free-disk limit is not a blocker.
- 2026-11-21 P1b: the layout lever is DEAD as a 2x lever (+6–7%). The coordinator independently confirmed it
  (FAR 4.47–4.51, NEAR 4.75, MERGED 4.74–4.79 GB/s). The R family is capped. Round 2 pivots to physical bytes:
  arena/page-cache exclusivity, unused-prefetch cut, τ-per-byte, plus idle fill. A trace-driven cache simulator
  over evidence/p0 is the needed tool.
- 2026-11-21 ~10:55 STATE (for a resumed session):
  - Round 1 (W1→W1b→W1c→W2) done: 23 ideas, nearly all KILLED (work/w2). Partial: I13 resbias, I21 (exact only with
    stop-on-non-chain, tiny).
  - P1/P1b: layout +6–7% only; real SSD ceiling ~4.5–4.8 GB/s.
  - C1 c1-a calibrated sim (C = 2.5 GB effective page cache): P-excl +14% worse; unused-prefetch 0; arena Belady −19%.
  - Round 2: R2a pool rebalance 0 (320-slot floor); R2b seam prefetch 0.17 ms exact (dead); R2c pending;
    R2d oracle ceiling 74 tok/s. KEY: Belady page-cache contents at the same 2.5 GB give −39% bytes
    (739.5→451.1 MB/cycle).
  - Round 3 dispatched (assign/R3.md, keeper hy4k-r3): page-cache ADMISSION control (per-read F_NOCACHE) with
    realisable predictors (r3-a1/a2), joint two-tier oracle (r3-b), macOS page-eviction APIs (r3-c).
  - 24.4 needs ≈316–361 MB/cycle.
  - Keepers still running: hy4k-c1 (cross-check c1-b), hy4k-r2 (r2-c).
  - Guard: KEEPERS env per-keeper caps "session:wave:part:capMB".
- 2026-11-21 11:50 R4 so far: a1/a2 msync-steered replacement 0; c1 cross-layer 0.3%; c2 temporal negative (also found
  and fixed MRU-degenerate MIN harness, gates 739.5/451.1 pass); c3 n-gram set sequence negative (−47% of gain),
  rank ρ 0.32. c3 also claims a PERFECT cycle-granularity next-use oracle gives only 572.5 MB/cycle (15.2 tok/s) vs
  read-granularity Belady 361.7. That is suspicious, since an expert region's block is fixed, so cycle+block ≈ read
  order; it may be a tie-break artefact. R5 (horizon oracle, exact within-horizon ordering, gates) cross-checks it.
  User challenge: "it's not random, the drafter must help" → R5 dispatched (assign/R5.md).
- 11:55 R4 c4 learned KILL (AUC ≤0.57); c6 hybrid 0% (the shipped plan has ρ 0.94 but only 1.5 ms lead); c5 draft-aware
  KILL as a MIN-timing predictor. Signal kept for R5: rejected draft rows → next-cycle demand p 0.333 r 0.531 (set level).
  Not yet tested as a protect-set; R5 Part 2 covers it.
- 12:50 r5-a1 cross-check stopped unfinished (70 min, still iterating) to free the box for spec 74 Gate 0; r5-a2 stands (gates pass; consistent with r4-c3/c5/c6).
