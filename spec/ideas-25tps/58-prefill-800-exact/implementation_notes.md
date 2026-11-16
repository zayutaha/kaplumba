# Implementation notes — spec/ideas-25tps/58

## Coordinator facts (2026-11-16)
- Read first: spec 50 notes ("Floor analysis", M64/KS64 negative, 7.7 TFLOPS practical peak), spec 52 notes (T0/T6
  profiles, harness, op_trace.diff), spec 57 notes (correction: baseline 12.55 s, T4 13.85 s single run).
- Engine repo: `~/.kaplumba/dev/wt-gpufloor` branch agent/gpufloor head e67ec88 (spec 57 T4). Build:
  `make -j8 build/splash build/splash.metallib` (~25 s warm; grep `error:`).
- Exact GPU-only floor for paste5k ≈ 9.9 s (≈485 tok/s). 800 tok/s = 5.99 s for 4,788 tokens; needs extra
  compute (ANE, T5) on top of a GPU at its floor.
- Harness port 19058 (spec 52 = 19052, spec 49/51 = 19049). modellock serializes model processes.
