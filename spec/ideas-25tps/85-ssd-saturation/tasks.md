# Spec 85 — Tasks

- [x] **T0 Worktree.** (done 2026-11-23: binary bit-identical to deployed; metallib mismatch noted in implementation_notes.md — live baseline folded into T1(b)) Create `~/.kaplumba/dev/wt-85-ssd` (branch `agent/85-ssd` @ `9315894`),
  `WORKER-RULES.md`, build `build-wt85`; confirm built `splash` matches deployed behaviour
  (one tg4 run, `assert_config.sh` PASS). Owner: coordinator.
- [ ] **T1 Diagnose (agy, no fix).** Files: `ExpertStore.cpp`, `WeightSource.cpp` (trace only, behind
  `SPLASH_SSD_TRACE=1`, default off). Deliver in `out/t1/`:
  (a) device ceilings measured on this box: sequential and random 1.4 MiB reads at queue depth 1/4/8/16
  against the model file (read-only, page cache dropped via `F_NOCACHE` reads);
  (b) one tg4 run at the standing config with trace on, plus one with trace off (overhead check);
  (c) timeline analysis: achieved GB/s over time, queue depth, idle-gap histogram and where gaps fall
  (in-layer / between layers / between cycles), bytes split used-demand / used-prefetch / unused / late;
  (d) `report.md` ranking causes by ms of decode lost, with MEASURED/DERIVED/GUESS labels, and 1–3
  concrete fix proposals per top cause (no implementation). Test: trace off ⇒ identical tokens and
  tok/s within spread; sabotage the trace (drop demand records) and show the analysis flags it.
- [ ] **T2 Fix.** Written after T1 from its ranking (amend plan.md first).
- [ ] **T3 Measure.** ABAB ≥ 5 tg4 flag off/on via `run69.py`, plus followup/paste5k TTFT.
- [ ] **T4 Identity.** `test_integration.py` scenarios flag off vs on, plus a sabotage run.
- [ ] **T5 Ship.** Tell user, install binary + flag in splash-chat, keep backups.
