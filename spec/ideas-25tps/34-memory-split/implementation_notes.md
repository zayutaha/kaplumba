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
