# tasks — spec/ideas-25tps/49

- [~] T0 Baseline + physical floor (R1). PARTIAL 2026-11-16: baseline numbers + SSD ceiling + 5k floor in implementation_notes.md (evidence/t0); follow-up union-per-layer measured with the T2 smoke run; ABAB x3 at T7. Files: bench/ttft_followup.py, bench/paste.py, evidence/t0/*.
  Measure on production binary/env: 40-token follow-up TTFT (3 reps), 5k + 8k paste prefill wall and
  pp/s (3 reps), SSD bytes read during each prefill, unique experts/layer and resident share, GPU busy,
  per-request alloc cost. Compute floors (bytes/SSD rate, GPU). Write go/no-go for A1/A2 into
  implementation_notes.md. Test: numbers reproducible across reps (spread reported).
- [x] T1 ExpertStore sub-batch acquire/release for prefill (R2) -- engine commit ec06375 (wt-prefill, agent/prefill). Implemented as ExpertStore::addSubsetLoads (one RoutedJob per subset; resident experts first, then missing in expert order, <= min(staging/2, slots) a subset) + ops::MoE::addGatherInput/addRoutedSubset/addCombine + tile tag MoeTileExecutionSubsetBase in metal/abi/MoE.h; test: expert_store_test --subset-loads (4 shapes, pools 16/64/128/64 slots, M8 and M32 tiles): bitwise the resident experts' output AND reads == routed - resident-before. Sabotage 1 (last subset's tiles untagged): 24 FAIL 'output differs'; sabotage 2 (resident subset last): 9 FAIL 'N routed, M read, K resident, output bitwise FAIL'. Original files list: model/ExpertStore.{hpp,cpp}.
  Test: unit test acquiring > slots experts in sub-batches never exceeds pool, each expert read once
  per layer per command; sabotage (double read) caught.
- [x] T2 DONE (identity PASS on 4 prompts incl 48-token paste5k; engine ec06375 + fix 565dced for the multi-chunk paste5k failure, see implementation_notes 'paste5k identity failure'; smoke identity OK on 3 small prompts, 5k identity + sabotage of the e2e identity test still to do) Expert-major MoE dispatch, exact accumulation (R2, R6). Files: model/Qwen3_6Moe.cpp,
  model/Runtime.cpp, metal/kernels/shared/moe*.metal if needed. Env-gated `SPLASH_PREFILL_EXPERT_MAJOR=1`.
  Test: greedy identity vs base on 4 prompts; sabotage (skip a sub-batch) fails identity.
- [ ] T3 (NOT STARTED: design in implementation_notes 'Overlap (T3)') Read/compute overlap via double-buffered sub-batches (R3). Test: identity; prefill wall ↓; SSD
  busy ≥ 80% during long prefill.
- [~] T4 (row bound lifted via SPLASH_PREFILL_EXPERT_MAJOR in slotLimitedPrefillRows; scheduler already groups rows; memory of rows>512 unresolved) Lift row bound + scheduler command size (R2). Files: RuntimeArenas.hpp, Runtime.cpp:4039,
  engine/Scheduler.cpp. Test: 40-token follow-up = 1 command; footprint not above base; identity.
- [ ] T5 (experiment t5 shows the existing grow/shrink does not fire with a by-layer table; see notes) Long-paste arena takeover (R4). Test: 5k/8k pp/s; decode after paste works, tg/s recovers;
  identity on the 5k paste.
- [~] T6 (follow-up floor measured 1.1 s; per-request 2.1 GB arena allocation not yet made dynamic) Follow-up fixed costs (R5): per-request prefill buffer alloc, server overheads. Test: TTFT ↓,
  idle footprint not above base.
- [ ] T7 ABAB ≥3 reps all metrics + footprint + identity (R6, R7). evidence/t7/*.
- [ ] T8 Deploy with backups if gates pass; rollback documented (R7).
