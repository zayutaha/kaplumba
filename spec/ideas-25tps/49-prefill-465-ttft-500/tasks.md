# tasks — spec/ideas-25tps/49

- [ ] T0 Baseline + physical floor (R1). Files: bench/ttft_followup.py, bench/paste.py, evidence/t0/*.
  Measure on production binary/env: 40-token follow-up TTFT (3 reps), 5k + 8k paste prefill wall and
  pp/s (3 reps), SSD bytes read during each prefill, unique experts/layer and resident share, GPU busy,
  per-request alloc cost. Compute floors (bytes/SSD rate, GPU). Write go/no-go for A1/A2 into
  implementation_notes.md. Test: numbers reproducible across reps (spread reported).
- [ ] T1 ExpertStore sub-batch acquire/release for prefill (R2). Files: model/ExpertStore.{hpp,cpp}.
  Test: unit test acquiring > slots experts in sub-batches never exceeds pool, each expert read once
  per layer per command; sabotage (double read) caught.
- [ ] T2 Expert-major MoE dispatch, exact accumulation (R2, R6). Files: model/Qwen3_6Moe.cpp,
  model/Runtime.cpp, metal/kernels/shared/moe*.metal if needed. Env-gated `SPLASH_PREFILL_EXPERT_MAJOR=1`.
  Test: greedy identity vs base on 4 prompts; sabotage (skip a sub-batch) fails identity.
- [ ] T3 Read/compute overlap via double-buffered sub-batches (R3). Test: identity; prefill wall ↓; SSD
  busy ≥ 80% during long prefill.
- [ ] T4 Lift row bound + scheduler command size (R2). Files: RuntimeArenas.hpp, Runtime.cpp:4039,
  engine/Scheduler.cpp. Test: 40-token follow-up = 1 command; footprint not above base; identity.
- [ ] T5 Long-paste arena takeover (R4). Test: 5k/8k pp/s; decode after paste works, tg/s recovers;
  identity on the 5k paste.
- [ ] T6 Follow-up fixed costs (R5): per-request prefill buffer alloc, server overheads. Test: TTFT ↓,
  idle footprint not above base.
- [ ] T7 ABAB ≥3 reps all metrics + footprint + identity (R6, R7). evidence/t7/*.
- [ ] T8 Deploy with backups if gates pass; rollback documented (R7).
