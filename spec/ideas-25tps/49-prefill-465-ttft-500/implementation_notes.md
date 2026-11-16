# implementation notes — spec/ideas-25tps/49

## Facts at spec time (2026-11-16, coordinator)

- Expert weights: `~/.kaplumba/models/splash-iq3-packed/experts.{bin,idx}` — 73,728 idx lines
  (48 layers × 512 experts × 3 projections), 50.29 GB total. Arena ~8.2 GB resident (optimal table,
  4187 slots). Full model GGUF 84 GB (2 shards) under
  `~/Library/Application Support/Splash/models/.resolved/7dd3f7…/target/`.
- Streaming every non-resident expert once ≈ 42 GB / 4.3–4.8 GB/s ≈ 9–10 s → 465 tok/s needs
  ≥ ~4.5k tokens just to amortize reads, with full overlap. 5k paste budget = 10.75 s.
- Baseline follow-up (spec 48 evidence/t5g/A_1/server.log): input 459 cached 418 → TTFT 4.0 s;
  886/841 → 4.4 s; 1316/1267 → 4.9 s; first turn 37 tokens → 4.1 s. Each request logs
  `[alloc] 389.7 MB shared qwen-shared-prefill` and `[alloc] 101.9 MB shared qwen4-prefill-scratch`.
- Spec 42: prefill = 5 rows/command (min pool 58 slots, margin 8); ~65 ms/token; latency bound
  (~2.3 of 8 reader threads busy), not bandwidth bound.
- `Runtime::prefillPasses()` already = 48 (one pass per layer) when an ExpertStore exists and no ANE FFN.
- Spec 48 guard: Mac maintenance sleep stalls the process ~15 min → "sample stale" kills; run under
  `caffeinate -ims`. de2a4f3 fixes the guard's own-lateness false positive.
- Model processes: one at a time; check `pgrep -f "build/splash serve-native"` and
  `pgrep -f "stack/splash serve-native"` before starting; no lockf.
