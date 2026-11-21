# 73 FACTS — verified fact sheet (coordinator-checked 2026-11-21)

W0 = 42 hy4 reports in `work/w0/` (3 per question). Every number below was either re-derived by the coordinator from
the raw file (marked ✔) or agreed by ≥2 of 3 helpers with a matching `path:line` spot-check (marked ≈). Paths are
repo-relative unless absolute. "BASE" = `spec/ideas-25tps/69-ten-gb-no-loss/evidence/t9/tenGB/BASE_1/result.json`.

## §Baseline — shipped splash-chat @10.7 GB (12.19 tok/s)
| fact | value | src |
|---|---|---|
| config | `~/.kaplumba/bin/splash-chat:25-48,74`: EXPM 4950M, shared pool, LRFU, PACKED experts, EARLY_AHEAD, PREFETCH_LIMIT 10, SSD_READERS 8, AHEAD_READERS 6, READ_CACHE=1 + SELECTIVE_CACHE unbounded (page cache as L2), LOOKAHEAD_PARTIAL + REUSE_DOWN (1-layer), adaptive sampled verify, `--kv-format int8 --state-format fp32 --verify-rows auto --max-context 16384` | ✔ |
| binary / source | `~/.kaplumba/bin/stack/splash` = md5-identical to `wt-59-t4i` build, HEAD dfcca31 | ≈ (F1-a/b/c) |
| measurement | ONE rep, tg4 (4 turns, 384/384/225/384 out, nothink preset, seeds 42+), per-turn 12.16/12.22/12.87/11.56 → median 12.19 (table69 upper-middle 12.22). Cross-run spread elsewhere ±0.2–1.0 | ✔ BASE steps[].tgs |
| totals (4 turns) | 1377 tokens; 670 decode cycles; routed 563,300; reads 270,591; read bytes 650.76 GB (demand 267.26 + prefetch 383.50, of which **unused prefetch 80.78 GB = 12.4% of all reads**); source_read_bytes 692.02 GB; decode wall 112,714 ms; drafted 875, accepted 704 | ✔ |
| per token | **472.6 MB/token**, 196.5 reads/token, routed 409/token, **hit 52.0%**, wall 81.85 ms/token | ✔ |
| per cycle | **τ = 2.055 tokens/cycle** (1377/670; server "2.3–2.4 tok/cycle" uses another cycle definition — do not mix), **168.2 ms/cycle**, **971 MB read/cycle**, drafted 1.31/cycle (adaptive sampled verify ≈2.3 rows), acceptance 80.5% | ✔ |
| SSD rate (logical) | 650.76 GB / 112.7 s = **5.77 GB/s** (source 6.14). Includes page-cache-served bytes; physical SSD busy % at 10.7 GB is NOT measured | ✔ |
| footprint | idle 10.60 GB, steady 10.70, peak 11.61 GB (BASE). Cached Files ≈3.7–3.9 GB with the flags on vs 1.8–2.3 off (69 notes:102-121) | ✔ |

## §Speed relation (calibration status)
- Flags-OFF 69 sweep (6 arms, ✔ re-run `work/w0/w0-F4-a/fit.py`): wall/token = **14.76 ms + 0.2068 ms/MB**, R²=0.993
  (1/b = 4.84 GB/s).
- That fit FAILS the flags-ON points by 17–27%: BASE predicted 8.89 vs actual 12.19, and spec-69 T4 cache-B 9.04
  vs 10.86. The page-cache L2 makes bytes cheaper. Effective flags-ON marginal cost at BASE =
  (81.85 − 14.76)/472.6 = **0.142 ms/MB** (DERIVED; this assumes a stays 14.76).
- D30 null: MB/token did not move (450→452) even though console hit +5 pt. A bytes model "explains" the null only
  because bytes did not fall. D23: the fit over-predicts the gain 2× (+0.76 predicted vs +0.39 actual).
  **The W0b speed model must add a page-cache term, and must explain D23's half-realised gain.**
- Verify width (spec 30 @15GB live): all-rows 7.97 rows/cycle → τ 2.38 but cycle 237 ms, 9.02 tok/s, vs prod
  2.28 rows, τ 1.93, 112 ms, 14.63 tok/s. Rows are expensive; τ grows slowly.

## §What 2x requires (DERIVED from the above)
- 24.4 tok/s = **41.0 ms/token** (today 81.85).
- With the BASE-effective relation (14.76 + 0.142·MB): **≤185 MB/token, i.e. ÷2.56 bytes/token**.
- With perfect SSD overlap at the 6.69 GB/s ceiling, only bytes from SSD counted: ≤275 MB/token physical (÷1.72),
  and the GPU must fit too (@15GB GPU kernels ≈40 ms/cycle ≈ 19.5 ms/token at τ 2.05).
- **Perfect (oracle) replacement alone is not enough:** Belady @2362 = 74.2% hit → reads/token 409×0.258 = 105.5
  (vs 196.5) → ≈254 MB/token → 14.76 + 0.142·254 = 50.8 ms → **≈19.7 tok/s**. 2x therefore needs bytes-per-token
  cuts beyond any replacement policy (τ per byte, bytes per miss, effective capacity), or all of them together.

## §Cycle time ledger (only closed ledger is @15GB, 29-cycle-reconcile/evidence/reconcile.md:15-24) ≈
@15GB, 123.41 ms/cycle (15.24 tok/s, τ 1.88):
- demand expert wait 65.80 ms;
- GPU kernels 41.03 ms. Op timers: MoE 16.68, dense GGUF 15.22 (lm_head and drafter inside), expert repack 2.59,
  hyper-conn 1.55, GDN 1.11, attention 1.01, router 0.92, float proj 0.86;
- host staging 10.78 ms;
- pickup + signal 3.48 ms;
- submit gap 2.28 ms.
Drafter 5.5–7 ms is a GUESS. **No per-bucket ledger exists at 10.7 GB** (NOT FOUND); 70 T1/T8 never finished.

## §Memory ledger @10.7 GB (idle phys_footprint 10.43–10.60 GB) ≈
| part | bytes | fixity |
|---|---|---|
| expert arena | 4.969 GB (4738 MiB, 2362 slots × 2.006 MiB) | the cache (grow target) |
| expert staging | 0.220 GB | fixed at 1 lane |
| dense target weights (resident) | ≈3.62 GB (attn/GDN ≈1.9–2.0, hc_* Q8_0 0.67, lm_head Q6_K 0.53, shared expert 0.15, router BF16 0.13, PLE small 0.07) | fixed (no format change) |
| drafter | 0.523 GB (5 layers af4g64 0.25 + 2 BF16 selector codebooks 0.254) | fixed (int8 codebook −125 MB exists, sampled exactness unproven) |
| lane/GDN state + staging | 0.276 + 0.119 GB | fixed (state staging removable only by dropping the SSD state tier) |
| KV resident | 0.109 GB at idle (int8, context-sized) | fixed |
| scratch/reserves | prefill 0.789 GB is per-command (peak only); D06 showed resting footprint unchanged | not a steady lever |
| non-Metal residual | 0.35–0.40 GB | — |
Movable without output change: drafter codebook int8 (−0.125 GB, needs a sampled exactness proof), state staging
(−0.119 GB, feature loss). **Nothing else large is movable** (D04/D05/D06 kills).

## §Model shapes ≈ (byte arithmetic ✔)
- 48 layers: 12 full-attention ({3,7,…,47}) + 36 GDN.
- 512 routed experts/layer, top_k 10, plus 1 shared expert (sentinel 512 in traces). hidden 2560, expert
  intermediate 640, vocab 248,320.
- Expert = gate/up/down, each 1,638,400 weights. Mixed formats per layer: gate/up in IQ2_S 524,800 B /
  IQ3_XXS 627,200 / IQ3_S 704,000 / IQ4_XS 870,400; down in Q2_0 460,800 / IQ4_NL 921,600.
- Total routed expert bytes 51.15 GB (avg ≈2.08 MB/expert); average read ≈2.405 MB (650.76e9/270,591, ✔).
- PLE table 26.8 GiB on SSD (24 MiB row cache); token_embd streamed.

## §Verify mechanics (wt-59-t4i) ≈ (F6)
- DFlash: 7 proposal positions, 16 candidates kept per position, 8 physical verify rows.
- Sampled cap kSampledMaxRows=4 (`VerifyBudget.hpp:77`). Row choice maximises E[accepted]/cost(rows) with a
  learned logistic acceptance model and an online a+b·R cost.
- Acceptance: single-candidate `u·q < p` with residual resampling (`sampling.metal:1649-1672`); bonus row only if
  all accepted.
- Expert reads per layer are the union over verified rows. Rejected rows' reads and compute are wasted.
- 1-layer lookahead: resident-only partial output → next layer's router → read-ahead (`ExpertLookahead.hpp:3-8`).

## §SSD / read path ≈
- `pread`/`preadv`, 16 KiB aligned, QOS user-interactive.
- Demand first, then earliest deadline, then FIFO; read-ahead never delays demand (`SsdReaders.hpp:9-12,258-263`).
- Staging → arena via GPU repack kernel.
- Ceilings: 72 T05 rand2m 6.47 (8 thr) / 6.70 (16 thr) / 6.69 GB/s.
- Shipped READ_CACHE routes all expert reads through a cacheable F_RDAHEAD fd, so the OS page cache is a
  de-facto L2 (+1.72 tok/s, Cached Files ≈+1.5–2 GB).

## §Cache simulators @2362 (69 bench, ✔ table at 69 notes:127-167)
- LRU 53.0%, Belady 74.2% (gap 21.1 pt; Belady@2362 = LRU@4464).
- Capacity cliff at ~2064 distinct pairs per cycle (1945 slots → 10.7%).
- Shared pool beats per-block (53.0 vs 48.2).
- LRFU and frequency HURT in sim (44.5/31.0/19.5%), but live LRFU beat LRU at 11.46 GB (12.31 vs 11.21, 69 T7).
  Sim and engine LRFU parameters differ (open).
- Horizon-limited Belady with LRU fallback: H ≤24 blocks = LRU exactly, H=48 (one cycle) 56.8%. Gains need
  multi-cycle future knowledge.
- Other sims (17/22/27/28/46/47) ran at 93 slots/layer (15 GB) on a now-deleted trace.

## §Datasets (F9 ≈)
- `69…/t3/oracle/routes.jsonl`: 10.7 GB config, 592 cycles × 48 layers, 4 real requests, 8 rows × 11 routes,
  `inverse` = arena slot or kNoSlot, `verify_rows` = active rows (1–8), `weight_bits` router weights,
  `row_contexts`. Answers: hit under any policy, row/sibling union, reuse distance.
- `~/.kaplumba/data/draft-proofreader/` (@15GB): 6,275 committed-token records (5-layer bf16 features + target
  top-32 ids/probs), and `draft_reference.bin` (3,154 cycles × 7 positions × 16 candidates, raw logits + q).
  Positions 5–7 never live-verified.
- `splash-exactness-recheck/evidence/{T,auto}/cycles.jsonl` (@15GB): per-cycle verified/retained/accepted plus
  timing.
- More gz route traces @15GB (F9 §E). `wt-stream-sampled-io` traces are ephemeral.

## §Dead — consolidated in the F8 reports (read the ones for your lens)
`work/w0/w0-F8a-*.md` (ideas-25tps 01–40), `w0-F8b-*` (41–66), `w0-F8c-*` (67–70), `w0-F8d-*` (SIXTY + 72),
`w0-F8e-*` (spec/splash-*). Headline kills relevant to decode at 10.7 GB:
- prefetch/prediction: 05, 09, 11, 14, 36, 38, 39, 46, 72 D30 (hit +5 pt, tok/s flat);
- replacement: LRFU/frequency/hot-pin/layer-aware, Hawkeye +0.5 pt, horizon-limited Belady = LRU;
- deeper lookahead chain, reader count, zstd, KQuant, drafter fine-tunes ×4, wavefront verify, unconditional tree
  verify, free-rider branches;
- page-cache double-copy, file-backed arena / mlock (wired ~17 GB, rejected);
- verify-width sweep (more rows cost more than τ gains), dense-kernel bandwidth (19), dispatch fusion 0.041
  ms/cycle (70 T16);
- 72: D23 lend (+0.39 inside spread), D05 lanes, D06 right-size, D19 SSD ceiling (6.69 < 6.875 gate);
- self-draft phase 2 (non-exact), prompt-lookup codrafter.

## §Process facts
- hy4-flash-free has a rolling account-level quota: ~35 runs were OK, then "Free usage limit reached" for all
  opencode free models, cleared after ~90 min. hy4pool now backs off. Waves are sized to ≤30 jobs per window.

## §Frame — calibrated speed model (W0b, adopted 2026-11-21) — USE THIS for gain arithmetic
`model/speed_model.py` (from w0b-M1-c; coordinator re-ran: PASS, in-sample max 3.61%, LOO 3.89%, sabotage FAILs).
Three independent W0b models agree within ±5%.
- **wall_cycle = G + B·(1−f)/R**, with G = 32.73 ms/cycle fixed GPU+host, R = 4.84 GB/s effective SSD, and
  f = page-cache-served fraction (BASE 0.301). B = bytes/cycle = MB/token × τ.
- Overlap o ≈ 0 today: the 33 ms of fixed work does NOT overlap SSD reads.
- D23 null explained: τ rose, so bytes/cycle fell only 5%, plus arena churn. D30 null explained: its custom binary
  lacks READ_CACHE, so f = 0.
- `model/frame.py` (extension; h = share of G hidden under SSD reads, NOT calibrated) gives these single levers
  from BASE:
  - hide all fixed time (h=1): 14.7
  - SSD at 6.69: 15.3
  - h=1 + 6.69: 20.3
  - −12.4% bytes (unused prefetch): 13.2
  - h=1 + 6.69 − 12.4%: 23.1
  - Belady alone: 19.0
- MB/token needed for 24.4 at τ 2.055: 174 (h=0, R 4.84, f 0.30) … 392 (h=1, R 6.69, f 0.30) … 499 (h=1, R 6.69,
  f 0.45).
  **So the biggest lever families are: keep the SSD 100% busy at full rate during the fixed work (h, R), serve a
  larger share from the existing page cache without growing Cached Files (f), and cut wasted bytes.**
  SSD busy % at 10.7 GB is NOT measured. The shipped `SPLASH_EXPERT_SLOT_TRACE` (read_start/finish events,
  ExpertStore.cpp:100) can measure it.

## §P0 — SSD duty cycle at 10.7 GB, MEASURED 2026-11-21 (evidence/p0, bench/p0_trace.sh, ssd_duty.py, ssd_split.py)
One run per arm, shipped binary 4,699,080 B, assert_config PASS (2362 slots / 4738 MiB), tg4 4×384 sampled.
- BASE untraced: **11.22 tok/s** median (turns 11.35/11.09/12.39/9.77). This is BELOW the 12.19 of t9 (older
  binary, n=1, spread ±1.3), so it needs ABAB before any claim. TRACE: 10.83 (−3.5% trace cost). Footprint 10.70
  steady / 11.6 peak in both.
- 366 decode cycles traced (trace cap 600 MB, roughly turns 1–3). Traced wall/cycle mean 199.9 ms, median 183.4.
- Reads: 632k, **50.2% speculative**; one read per PROJECTION (gate/up/down), 448–896 KiB, mean 0.70 MB;
  expert_count = 1 for 99.3% of reads.
- Page-cache-served share of bytes (per-read rate > 6 GB/s): **0.268** (model f = 0.301, consistent).
- **Physical SSD busy 87.3% of wall; rate while busy 4.25 GB/s at mean concurrency 6.6; 742 MB/cycle physical;
  3.71 GB/s over wall.** Idle **25.3 ms/cycle**: **10.7 ms at the cycle seam** (after block 47's route: draft,
  sample, accept), and ≤0.9 ms per block elsewhere (~14.6 ms total).
- Why reads are small: `experts.bin` is TENSOR-MAJOR (69 bench/rebuild_packed_experts.py:47-52 loops tensor, then
  expert; each projection is page-aligned). An expert's 3 projections sit in 3 far-apart regions, so an expert costs
  3 reads. The SSD ceiling at 2.2 MB QD4 on this file is 6.69 (FACTS §SSD). w1b GE-04 cites contiguous preadv
  3,270 vs 2,163 MB/s (1.51×).
- Disk: 39 GiB free of 460 (91% full); experts.bin = 51.15 GB. A full expert-major copy does NOT fit beside the
  original; an offline proof uses a layer subset.
- DERIVED ledger from the trace: cycle ≈ 175 (SSD busy) + 25 (idle). At 6.69 GB/s while busy: 742/6.69 = 111 ms,
  so ~136 ms (×1.47). Plus idle filled: ~111 ms (×1.80). 2x (100 ms) further needs ~−10% physical bytes (unused
  prefetch cut or f up).

## §SSD-corrected — the real random-read ceiling on experts.bin (P1b + coordinator spot-check, 2026-11-21)
Measured on the full 51 GB file with F_NOCACHE, 0% residency, K=7, fresh regions:
- P1b (work/p1b/p1b-a.md): FAR 4.48 GB/s, NEAR 4.78, SABOTAGE ≈ FAR. The coordinator re-ran it
  (bench/ssd_spotcheck.py, seed 11): FAR 4.47/4.51, NEAR 4.75/4.76, MERGED 2.1 MB 4.74/4.79.
- **The SSD delivers ~4.5–4.8 GB/s for this read mix, whatever the adjacency, merging or K (4/7/12).**
  Live decode gets 4.25 while busy, i.e. ~90% of that.
- **The old "6.69 GB/s ceiling" (FACTS §SSD, 72 T05) is NOT reachable for decode reads.** macOS does not honour
  F_NOCACHE for ≥2 MB reads: one 2.1 MB F_NOCACHE pread left 52.6% of its pages resident (P1b diag_near1), so
  large-read benches are page-cache-contaminated.
- p1-a's 12.7 GB/s came from small-test-file caching. The expert-major layout is worth +6–7% (P1b), not 2x.
- **Consequence for the frame:** R is essentially fixed (≤ +12% headroom). From the P0 ledger
  (175 ms busy + 25 ms idle), 2x needs idle → 0 AND physical SSD bytes/cycle −43% at the same τ (or an equivalent
  τ-per-byte gain). The R family (I01–I04) is capped at ~+6–12%.
