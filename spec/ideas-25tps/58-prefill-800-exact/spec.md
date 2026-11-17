# spec/ideas-25tps/58 — prefill toward 800 tok/s, exact answers, memory not above today

User goal (2026-11-16): "get prefill to 800 t/s with the least amount of memory possible", and
"NO MATTER WHAT NO QUALITY LOSS". Interview answers: target 800 hard; memory no higher than today; judged on
paste5k (4.8k tokens), other sizes no slower; measured cold (fresh server, cached_tokens 0, as today); answers
token-identical and chat (decode) speed unchanged; implementers are Haiku agents; no separate baseline ABAB
before building.

## Goal
Cut cold paste5k TTFT from ~12.5-13.9 s (~350-380 tok/s) toward 6.0 s (800 tok/s) with exact greedy answers and
peak footprint not above the reference build. Track A removes the remaining GPU-side waste (exact floor on the
GPU alone is ~9.9 s ≈ 485 tok/s, spec 50 "Floor analysis"). Track B measures whether the Apple Neural Engine
(ANE), idle during prefill, can carry part of the dense matrix work with token-identical answers — the only
exact route past the GPU floor on this box.

## Non-goals / restrictions
- **No quality loss, ever**: greedy md5 of `short`, `chat4`, `mid`, `paste5k` identical to the reference build
  (`6da908628e8e94c681eeb7d13b395863`, `c351f25aec70024bfccf3b8a4b4fe762`, `f9ffc9b414f9eae148f9dff3ea6fa8a1`,
  `47452f3071195907d4b76af5ab70ec7e`). No expert skipping/top-k cuts (spec 53 is out of scope), no extra weight
  quantization, no KV quantization, no layer skipping, no approximate attention.
- Peak phys footprint (harness `fp_peak`, `phys_footprint_peak`) on paste5k and paste8k **not above the reference
  build** measured in the same ABAB. Any change that raises it is rejected regardless of speed.
- Decode / follow-up turn time unchanged (followup scenario within spread).
- No new hardware. One model process at a time (engine lock + `bench_common/modellock.py`).
- Known dead ends — do not retry: M64 / KS64 MoE tiles (spec 50, +38% slower), CPU/SME co-compute split
  (spec 51/52/56: wash, shares package power), dense kernel retuning (already 90-94% of 7.7 TFLOPS peak).

## Requirements
- R0 Reference: freeze the current engine (`agent/gpufloor` e67ec88) as `build-ref`; one op-trace profile of the
  paste5k window to refresh the time table of spec 52 T6.
- R1 hc-down (q80, N=320, K=10240, 65 threadgroups ≈ 5.2 TFLOPS, ~0.56 s) fills all 20 cores (split-K or
  narrower tiles) with deterministic reduction order fixed per shape.
- R2 Pre-GPU host time (~1.3 s: lend "pools resized" plane copies ~0.49 s, request setup) overlapped with or
  removed from the TTFT path (e.g. start layer-0 dense work while the lend copy runs).
- R3 `moe_gather_rows_list` folded into the MoE gate_up kernel (gather rows through the index list inside the
  kernel; no gathered copy), removing ~0.4 s of gather time and its scratch.
- R4 `block_indexer_score` (~0.36 s) and the f32 router (`gguf_float_bf16_f32`, ~0.17 s at 4 TFLOPS) tiles
  re-shaped toward peak.
- R5 ANE feasibility (research, no product change): measured ANE fp16 matmul throughput on this M4 Pro at the
  real dense shapes, alone and concurrently with a GPU q80 loop; whether the GGUF block formats used by dense
  weights map exactly onto an ANE-executable weight format; memory cost; and whether ANE results are
  token-identical when substituted. Output: go/no-go with numbers.
- Every product task (R1-R4) lands only with: 4/4 md5 identity, a sabotage run proving the identity check fails
  when the new path is broken (AGENTS.md §3.4), ABAB ×3 vs the previous accepted build with median faster beyond
  spread, fp_peak not above, followup unchanged.

## Acceptance criteria
1. Each accepted task: evidence folder with identity json, sabotage result, ABAB table (paste5k, paste8k,
   followup; TTFT and fp_peak), commit hash.
2. Final ABAB ×3: reference vs final build, paste5k TTFT and tok/s, fp_peak, followup.
3. R5 report with measured ANE TFLOPS (alone / concurrent), exactness verdict, memory verdict, and a projected
   paste5k TTFT if adopted.

## Open questions
- None from the interview. If R5 is "go", ANE integration gets its own spec and user sign-off on memory.

## Amendment 1 (2026-11-16, coordinator; agy r48 ideas verified against code)
- R6 Last-layer dead rows: in layer 47 (full attention, not a capture slot) only the K/V (and indexer keys) of rows
  0..n-2 are needed by decode; Q, sparse attention, indexer score/select, attention output projection, hyper-connection
  combine/mix, ffnHyper and finalHyper (`addPrefillEnd`) are needed for each sequence's last row only. Today only the
  MoE routing honours `liveRows` (Qwen4ExpTarget.cpp:136-150, 249-254). Expected ~0.14 s (GUESS from per-layer shares).
- R7 MoE kernel efficiency root cause: MoE gate_up/down run ~5.1-5.3 TFLOPS on live rows vs dense 7.1; spec 57 T1
  ("no-barrier") left MoE time unchanged (4.34 s spec 52 vs 4.35 s T0). Find the limiter (per-K-step barriers in
  gguf_staged_tile.h:104-105/194-195/242-243, occupancy, dequant share, row-list indirection) with microbenchmarks at
  real shapes, then fix it bitwise-preserving. M64/KS64 stay dead. Up to ~1.4 s if MoE reached dense efficiency.
- R8 MoE 24-row matmul step for 17-24-row tails (moe_expert_slab.h `moe_matmul_rows`), spec 50 estimated ~3% of MoE.

## Amendment 2 (2026-11-17, coordinator): speed gate uses paired differences
- Reps drift (thermal/sustained load: REF paste5k 12.29-12.90 s within one ABAB), so unpooled ranges overlap even when every
  interleaved pair moves the same way. New speed criterion: ABAB ≥5 pairs (A B A B ...), per-pair difference NEW-REF on paste5k;
  accept if the median paired difference < 0 and at least 4 of 5 pairs (or ≥80%) are faster; paste8k median paired difference
  must not be > +1% (no slower); followup unchanged within its own paired spread. Identity, sabotage and fp_peak rules unchanged.
- R2 extended: pre-GPU time is mostly the streamed PLE table read (~830 ms SSD, T2 notes), not the lend copy. Overlap PLE row
  reads with GPU work: read the first chunk's PLE rows, submit, and stream the later chunks' rows behind GPU execution (GPU waits
  on a shared event only if a row is late). Memory: row staging must stay fixed-size.

## Amendment 3 (2026-11-17, coordinator; from T9 research 0654c574)
- MoE time ∝ executed (padded) rows; kernels already run ~7.8 TFLOPS on executed rows. Today paste5k runs 2048/2048/692-row
  chunks (Runtime::preparePrefill greedy fill; kPrefillRows = ExecutionLimits::prefillTokenBudget = 2048, Model.hpp:594;
  kPrefillGroupChunks = 4, RuntimeArenas.hpp:73). Each chunk pays its own expert tails; the 692-row chunk also runs the dense
  kernels at their worst efficiency (spec 50 R696 table).
- R9 One chunk per command: allow a command's rows (up to kPrefillGroupChunks × 2048 = 8192) to run as ONE chunk instead of
  up to 4 chunks of 2048, so every expert gets one tiling over all rows and the dense kernels see one large M. Scratch is
  sized for the same total rows, so the arena should not grow; fp_peak is measured and may not rise. Prediction (T9 CPU
  model): MoE −0.47 s, plus dense tail-chunk gain (unmeasured). Fallback if R9 is too invasive: R9b cross-chunk merged expert
  tiling (per-subset row lists spanning the command's chunks, chunk buffers unchanged).
- R10 8-row MoE tail step (T9 v5 kernels, bitwise identical at 2048 rows in-process): integrate; predicted −0.1 s (more with R9
  because tails remain once per expert).
- Exactness note for R9: chunk boundaries may change math (e.g. later chunks read earlier chunks' K/V from the int8 KV cache
  while rows inside one chunk may not). The gate is token identity vs build-ref; if md5 differs, R9 is rejected (report why).

## Amendment 4 (2026-11-17, coordinator; agy r48 round 2, ~/.kaplumba/scratch/research/agy/r48/b/out.md, code-checked)
Claims checked against code: GDN scan stages q/k in fp32 threadgroup arrays (17.5 KB, gdn.metal:179-182) and writes one bf16
per row per token from 1 of 8 lanes (gdn.metal:147-150); IQ3_S repack builds the sign word with a 32-iteration loop
(gguf_repack.metal:201-202, quant_slot = fixed 5-bit permutation, QuantFormat.h:229); sparse prefill attention uses 8-row
query tiles (ExecutionGeometry.h:23). agy's savings are estimates (GUESS) — measure. Rejected agy claim: "single chunk saves
530 ms host encoding" (T2 measured pre-GPU time is PLE reads).
- R11 Sparse prefill attention (557 ms): fewer barriers per step / scores kept in registers / larger query tile; agy GUESS −0.33 s.
- R12 Hyper-connection fusions: combine→next norm, hc-up epilogue→mix (no gate round trip); GUESS −0.17 s.
- R13 GDN scan (413 ms): bf16 threadgroup staging (higher occupancy), staged coalesced output stores; GUESS −0.16 s. Staging bf16
  must reproduce the same fp32 values (inputs are bf16) — bitwise check.
- R14 moe_expert_load IQ3_S sign repack: closed-form bit permutation instead of the 32-step loop; bitwise identical arena; GUESS −0.14 s.
- R6 (T7) extended: layer 47 indexer query projection / score / select / block lists only for last rows (keys + pooling for all).
- T8 (R8 24-row step) superseded by T11 (8-row tails).

## Amendment 5 (2026-11-17, coordinator): gate for bitwise-identical kernel changes
A kernel change whose outputs are proven bitwise identical at real shapes (in-process compare, sabotage shown to be detected)
cannot change answers; for it the speed criterion is: kernel microbenchmark ABAB ≥5 pairs faster in ≥4/5 with median gain
≥3%, AND the model gate (identity 4/4 + ABAB ×5) not slower: median paired difference ≤ 0 on paste5k and on paste8k, fp_peak
not above. Changes without a bitwise proof keep the Amendment 2 gate.
Applied retroactively: T14 (GDN bf16 staging + staged stores; scan 4.92→3.60 ms at 2048 rows, bitwise identical; model gate
with T15: paste5k median −0.03 s, paste8k −0.16 s 5/5, fp_peak 14.94 vs 15.00) → ACCEPTED. T15 (−0.8% kernel) → rejected (gain
below 3%).

## Amendment 6 (2026-11-17, coordinator): R15 PLE stage read throughput
T2 notes: the streamed PLE table staging (Qwen4Steps::preparePrefill → SparseRowStore::stage) takes 830 ms before the first
GPU submit (312/238/~250 ms per 1664/1664/1460-row chunk, ~18k distinct rows per chunk read from SSD; rows ~0.4 KB; table
27.5 GB). That is ~58k rows/s, while SsdReaders.hpp:52-56 records 168-230K random 4 KiB reads/s from 16-32 readers and the
pool has kSsdReaders = 32. T2b (overlap behind the GPU) failed twice; R15 instead makes the stage itself fast:
- R15 Measure the stage's achieved reads/s, in-flight depth, and what else shares the reader pool during it (expert
  read-ahead, scheduled-read budget/demand reserve in RuntimeResources.mm:744); then raise throughput (more rows in flight,
  stage reads not throttled by the scheduled-read budget, dedupe across the command's chunks, reads issued for all chunks
  at once, offset-sorted submission). Same bytes staged → exact; no new memory (working memory bounded as today).
  Target: ≤ 250 ms for paste5k's PLE staging.

## Amendment 7 (2026-11-17 06:40, coordinator; user: "optimize the math, write a new kernel, figure something out, use agy")
Status: T10 (one chunk per command) FAILS identity (paste5k md5 9d4568c0… ≠ 47452f30…): chunk boundaries change the math, so
R9 is rejected; R9b (cross-chunk merged expert tiling, chunk boundaries kept for everything else) is next. T7 identity PASS
(sabotage/ABAB pending).
- R16 Hardware ceiling, re-examined (research, microbenchmarks only). Every floor so far assumes the 7.78 TFLOPS simdgroup
  half×half→float peak. Measure on this M4 Pro: (a) FP32-FMA, FP16-FMA, int16/int32 multiply-add peaks alone; (b) whether
  the FP16 and FP32 (and integer) pipelines dual-issue (two simdgroups/kernels, one FP16-pipe heavy, one FP32-pipe heavy,
  concurrently; total > either alone?); (c) simdgroup_matrix half-accumulate vs float-accumulate rates; (d) GPU clock under
  sustained load (powermetrics if available without sudo, otherwise infer from FMA rate). Output: the real exact-capable
  throughput ceiling and any EXACT scheme that uses spare pipelines (e.g. integer-pipe dot products of integer weight codes
  with exactly-representable activation pieces, error-free splits) with a microbenchmark proving bitwise equality vs the
  current kernel's float accumulation (or token-identity plan). No product change.
- R17 MoE kernels read experts in their native (packed-file) layout so moe_expert_load's repack pass (486 ms GPU) and its
  arena copy disappear; dequant happens in the expert kernel. Exact (same values). Memory may go DOWN (no repacked arena
  copy needed during prefill). Owner: MoE kernel agent after R9b/T11.
- T7 completes (sabotage + ABAB), then T13, T12 as before.
