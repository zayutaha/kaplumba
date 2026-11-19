# Plan
S1a in wt-64b (bench only, agy via cxjob). S1b..S3 later in a worktree off agent/load-62 + P3.1 (5d37493) merge, designed after S1a.

## Amendment A1 plan (2026-11-19) — 600 tok/s, 5k-16k

### Data flow (prefill, today)
prompt → chunks of ≤ 2,048 rows (paste5k = 3 chunks; RuntimeArenas.hpp:172, Runtime.cpp:653) → per layer:
attention (flash, O(L)) + dense projections on GPU → routed experts: union of needed experts read from the packed
file on SSD (ExpertStore readFile/readFileGather, 8 readers + 4 ahead), repacked into ~59 slots (~2.1 MB each),
GEMM per subset (merged across chunks with S1d2); shared expert on CPU (S2b) → next layer.
Critical path at paste5k ≈ max(SSD reads ~8.7 s, GPU ~11.5 s) + exposed repack (~0.64 s, S3a) + tails.

### Sequencing
1. T-A1 baseline curve + 16k feasibility (measure only). Decides how much of the gap is storage vs compute vs
   attention at each length. No code change. Everything below is re-ranked by its result.
2. Compute track (helps every length; needed for 5k too):
   - T-A3a CPU co-compute beyond the shared expert: whole dense projections (q/k/v/o, routed-expert tails) on
     CPU via cpuMatmulBf16, one sync per job, bitwise (spec 58 T19 shows CPU == GPU bitwise). Budget: CPU sustains
     ~1.65 TFLOPS without slowing the GPU.
   - T-A3b Long-context attention at 8k/16k: profile its share (KAPLUMBA_GPU_PROFILE / SPLASH_OP_TRACE); tune
     only if T-A1 shows it > ~10% of prefill at 16k. Must stay flash-style, fixed scratch.
   - T-A3c Exposed repack (0.64 s) with zero extra memory: e.g. repack straight from the read buffer (no on-disk
     format change). S3b/S3c showed double-buffering the slot pool is dead under the memory cap.
3. Storage track (paste5k only binds here). **No disk reordering / new on-disk layout — excluded by the user
   2026-11-19 (tried many times before).** Existing packed file only:
   - T-A2d Earlier read start: begin expert reads for layers 0..k while tokenizing/embedding (prefetch already
     exists: SPLASH_EXPERT_EARLY_AHEAD); measure exposed read wait before layer 0.
   - If T-A1 confirms paste5k read wall > 7.98 s, raise OQ-A1 with the user; 8k/16k work continues.
4. T-A4 short-prompt gate (< 2,048 tokens → old path) wired with every flag; verified each step.
5. T-A5 integration: all accepted flags together, ABAB on paste5k/8k/16k, all gates, then report.

### Requirement → task mapping
R-A1 → T-A1. R-A2 → T-A2d. R-A3 → T-A3a..c. R-A4 → T-A4 (+ checked in every step). R-A5 → every step's gates,
T-A5. Acceptance → T-A5.

### Risks / fallbacks
- paste5k read wall > budget (likely: 8.744 s replay) → OQ-A1 to user; 8k/16k work continues.
- Memory cap (~105 MB left) blocks bigger batches at 16k → consider dropping S1d2 (+395 MB for -0.2 s) to free
  budget if a better use is measured; ask user before swapping.
- CPU co-compute slows the GPU via shared bandwidth at 16k → measure GPU time with CPU on/off in every ABAB.
- Workers: agy / Copilot via cxjob; GPU runs only via gpujob; one model process at a time.
