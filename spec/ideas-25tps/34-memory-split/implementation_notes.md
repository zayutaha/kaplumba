# implementation notes — 34 memory-split

## 2026-11-15 implementer session
- Model busy at start (spec 32 ABAB on wt-rc29 holds /private/tmp/claude-501/kaplumba-disk.lock between runs); did non-model work first.
- Harness: bench/ssd_run.py + bench/abab.py (copied from splash-gpu-step-diet/bench). abab footprint now `footprint -p PID -f bytes --noCategories`
  -> phys_footprint_peak / phys_footprint in BYTES, sampled every 5 s after 20 s, pgrep by OUR binary path only (rc29 server also runs). Binary
  override: env MS_BINARY. Server is stack_ab.serve() with the lockf wrapper (ROOT=wt-stack python server pkg).
- C1 SPLASH_STREAM_TOKEN_EMBD=1 already in agent/stack (and in frozen ~/.kaplumba/bin/stack/splash: strings count 2). No code needed.
- C2 implemented in worktree ~/.kaplumba/dev/wt-memsplit (branch agent/memsplit from agent/stack f9a6381), commit dbfa39a:
  env SPLASH_DRAFT_CODEBOOK_INT8=1; new gguf Conversion::QuantizeRowsInt8 (BF16 row of 256 -> 256 int8 + F32 scale, 260 B/row, symmetric
  max|v|/127); model.bin writer quantizes at draft load from the safetensors (no on-disk change, no cache to invalidate); kernel
  draft_select_edges_i8 (sampling.metal) selected in DraftSelector::add. Expected saving 2 x 248k x (512-260) B ~ 125 MB (not 127).

### Results (all evidence under evidence/, logs evidence-r{1..6}.log; analysis: bench/analyze.py)
PREMISE ERROR: SPLASH_STREAM_TOKEN_EMBD is DEFAULT ON in the binary (StreamedEmbedding.cpp `streamTokenEmbeddingRequested`: on unless =0; server.log
"Token embedding streams from its file ... banked 287 MiB, not reinvested in expert slots"). The launcher does not need to set it. C1 is already in the
baseline. Its measured value (r2, SPLASH_STREAM_TOKEN_EMBD=0 vs default): steady phys_footprint 15,392,756,080 -> 15,081,574,576 B = 311.2 MB.
Harness-vs-launcher gap: stack_ab BASE_ENV lacks SPLASH_EXPERT_SLOTS_BY_LAYER=optimal (launcher has it: 4187 slots / 8359 MiB arena instead of 93x48=4464),
KEEP_LANE, IDLE_REPLAY, LOOKAHEAD_REUSE_DOWN. r3 used the harness default (4464 slots, uniform); r4 (the production-faithful run) adds those four.
With the optimal table, --expert-memory is only an upper bound check (bytes > arenaBudget throws); extra slots need a new table (ExpertStore.cpp:363).
Uniform case: slots move in steps of 48 (+62M -> 4464->4512 = +96 MiB).
Footprint metric: `footprint -p PID -f bytes`, phys_footprint median of last 6 samples (5 s apart, after 20 s) = "steady"; phys_footprint_peak = "peak".
C2 freed (Metal current_bytes, exact): 14,720,450,560 -> 14,595,309,568 = 125,140,992 B (uniform r1/r3); production 14,111,113,216 -> 13,985,972,224 (same 125.14 MB).
C2 freed (steady phys_footprint, r4 prod, 3 reps each, spread <1 MB): 14,482,223,280 -> 14,403,334,152 (medians) = -78.9 MB (peak 15,242.4 -> 15,162.1 = -80.3 MB). Only 63% of the
allocation shows in phys_footprint; not chased.
Split arm (r4): i8 + custom table = optimal scaled to 4217 slots (+30, ~+60 MiB = freed(alloc)/2) + MS_EXPERT_MEMORY=9262M (arena 8419+839 <= 9258): metal 14,049,591,296
(+63.6 MB vs i8), steady footprint -15.3 MB vs base (peak -15.7 MB).
ABAB r4 (production env, sampled 1024 tok seed 42, 3 interleaved base/i8/split reps):
  tg/s   base 15.72 (15.72-15.90)   i8 15.49 (15.44-15.72)   split 15.59 (15.14-15.76)   -> i8 -1.5%, split -0.8%, both inside spread
  tau(sampled, tokens/cycle = out/(out-accepted))  base 1.733  i8 1.733  split 1.695   (per-run range 1.66-1.78 for base alone: sampling noise > effect)
  demand MB/token (decode)  base 85.9  i8 91.1  split 89.1 (single-digit-% noise)
ABAB r3 (harness default env, uniform 4464 slots): tg/s base 15.57 (15.47-16.01) i8 16.03 (15.67-16.22) split(+48 slots) 15.80 (15.51-15.88); steady footprint base 15,091.4 MB, i8 15,012.5 (-78.9), split 15,113.4 (+22).
Greedy identity r5 (2 prompts x 256 tok, i8 vs base): PASS. tau greedy: prose 1.969 -> 1.939 (-1.5%), long 3.200 -> 3.507 (+9.6%), pooled 2.438 -> 2.498 (+2.5%).
SABOTAGE (AGENTS.md 3): (a) bench/ident.py SABOTAGE=1 flips a token -> FAIL first_diff=128 (harness can fail). (b) kernel sabotage (draft_select_edges_i8 successor_scale=1): greedy
output STILL identical to base (so identity is vacuous for any draft-only change - it cannot catch a broken draft) but tau collapses 1.969->1.020 prose, 3.200->1.004 long
(accept 0.01). So only the tau measurement covers C2 correctness; it fails loudly. Kernel restored after the test (git clean at dbfa39a).
Ideas not built: int4 codebook rows (another ~125 MB; ~12% element noise, would need tau gate); C3 hunt (footprint has 173 MB "Malloc Large" + 102 MB unmapped graphics
unattributed; 107 MB of shared prefill arena appears to remain after the 408 MB release - alloc 14.714 GB vs listed 14.613 GB - not verified).
VERDICT: KILL the split as specified (gate was footprint -250 MB; achievable total is -79 MB because C1 was already on; returning half leaves -15 MB, tg/s within noise but
point estimate lower). i8-only is a safe pure-memory option (-125 MB Metal, -79 MB footprint, tau unchanged, exact output) but is not deployed: caller decides.
Launcher ~/.kaplumba/bin/splash-chat NOT changed, no backup made. Worktree ~/.kaplumba/dev/wt-memsplit removed after the run; code kept on branch agent/memsplit (dbfa39a).
