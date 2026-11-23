# Spec 85 — Tasks

- [x] **T0 Worktree.** (done 2026-11-23: binary bit-identical to deployed; metallib mismatch noted in implementation_notes.md — live baseline folded into T1(b)) Create `~/.kaplumba/dev/wt-85-ssd` (branch `agent/85-ssd` @ `9315894`),
  `WORKER-RULES.md`, build `build-wt85`; confirm built `splash` matches deployed behaviour
  (one tg4 run, `assert_config.sh` PASS). Owner: coordinator.
- [ ] **T1r Research from existing evidence (Haiku subagent; NO new measurements, no model runs, no code).**
  User 2026-11-23: "we've already measured all this". Mine `spec/ideas-25tps/*` (esp. 60-84),
  `implementation_notes.md` files, evidence logs (`[lookahead]`, `[expert-store]` lines, result.json) and the
  memory notes. Deliver `research/t1r-report.md` in this spec folder:
  (1) every measured fact about SSD reads during decode (GB/s achieved, device ceiling, late/unused MB,
  readers, idle gaps), with source path:line; (2) every lever already tried toward decode tok/s at
  ≤ 10.7 GB with its result (kept / rejected, numbers); (3) the measured or derived tok/s ceilings and
  their assumptions; (4) levers NOT yet tried, ranked by expected tok/s gain with evidence; (5) whether
  18 tok/s at 10.7 GB exact has been ruled out anywhere, and on what basis. Label MEASURED/DERIVED/GUESS.
- [~] **T1 Diagnose (agy, no fix).** SUPERSEDED by T1r (agy job s85-t1 killed 2026-11-23 before any edit). Files: `ExpertStore.cpp`, `WeightSource.cpp` (trace only, behind
  `SPLASH_SSD_TRACE=1`, default off). Deliver in `out/t1/`:
  (a) device ceilings measured on this box: sequential and random 1.4 MiB reads at queue depth 1/4/8/16
  against the model file (read-only, page cache dropped via `F_NOCACHE` reads);
  (b) one tg4 run at the standing config with trace on, plus one with trace off (overhead check);
  (c) timeline analysis: achieved GB/s over time, queue depth, idle-gap histogram and where gaps fall
  (in-layer / between layers / between cycles), bytes split used-demand / used-prefetch / unused / late;
  (d) `report.md` ranking causes by ms of decode lost, with MEASURED/DERIVED/GUESS labels, and 1–3
  concrete fix proposals per top cause (no implementation). Test: trace off ⇒ identical tokens and
  tok/s within spread; sabotage the trace (drop demand records) and show the analysis flags it.
- [x] **T2a — KILL** (agy s85-t2a OK: ON 11.38 vs OFF 11.34 tok/s, spread 0.39–0.75; identity PASS + sabotage; metallib A/B deployed vs wt85 ≈ equal, ~11.3 both; patch `wt-85-ssd/out/t2a/t2a.patch`). L0 spec off + metallib A/B (agy).** `ExpertStore.cpp` flag `SPLASH_L0_SPEC_OFF=1`. ABAB ≥5 tg4 off/on
  (run69.py, build-wt85 + its metallib) + one ABAB ≥3 deployed-dir vs build-wt85 (flag off). Identity: greedy
  test_integration.py scenarios flag off vs on + sabotage. Out: `out/t2a/report.md`.
- [x] **T2b — KILL** (agy s85-t2b OK: ON 11.29 vs OFF 11.33, inside spread; identity PASS; misses already staged as single-expert groups). k-major emission (agy).** `ExpertStore.cpp` / `WeightSource.cpp` flag `SPLASH_KMAJOR_EMIT=1`. Same ABAB +
  identity + sabotage. Out: `out/t2b/report.md`.
- [x] **T2c — KILL** (agy s85-t2c OK: SSD busy 80.8%, GPU 5.65 ms/cycle, overlap 0.74 ms; seam 11.7 ms + in-block 35.9 ms idle not fillable with known routes; `SPLASH_INBLOCK_FILL` 11.30 vs 11.35, identity PASS + sabotage). Overlap check + in-block fill (agy).** One traced tg4 run (`SPLASH_EXPERT_SLOT_TRACE`, existing) →
  overlap of GPU/host vs SSD-busy per cycle; if exact-fillable serial gap ≥5 ms/cycle, implement
  `SPLASH_INBLOCK_FILL=1` + ABAB + identity; else report and stop. Out: `out/t2c/report.md`.
- [x] **T2d I21 — KILL at design** (Δτ = 0 at flat rows; see spec 86 implementation_notes.md).
- [ ] **T3 Measure.** ABAB ≥ 5 tg4 flag off/on via `run69.py`, plus followup/paste5k TTFT.
- [ ] **T4 Identity.** `test_integration.py` scenarios flag off vs on, plus a sabotage run.
- [ ] **T5 Ship.** Tell user, install binary + flag in splash-chat, keep backups.
