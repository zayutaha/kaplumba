# Spec 113b — Can a read-driven (dataflow) decode schedule reach 30 tok/s at 12 GB? Trace + simulator

Context: `BRIEF.md` (same folder). Hard rules unchanged: lossless, ≤12.0 GB steady phys_footprint, no extra hardware,
one model process at a time, ALWAYS restore Studio after model runs, kill only your own process group.
Job dir: `~/.kaplumba/jobs/qwen38-iq3-boost/` (you already set it up: eng/, bench/, model under .resolved/, STATUS.md).
Append progress lines to STATUS.md. Never fabricate numbers; label MEASURED / DERIVED / SIM.

Known: `--expert-memory 6600M` with slots `852,400,1009,225,464,116,116` = 11.821 GiB steady fp (PASS), 14.44 tok/s
on one story (MEASURED, your T1 probe). Use exactly that config for the baseline.

## Why
At 6.6 GB of slots the byte bound for 30 tok/s is marginal (26–36 tok/s depending on hit rate). Live runs reach ~14.
The hypothesis is that the fixed layer-by-layer schedule (route → wait for misses → compute → next layer) leaves the
GPU ~70% idle and SSD ~22% idle, and that a read-driven schedule could approach the byte bound. Decide with a
simulator on a real trace BEFORE any engine work.

## T1 — Capture a production-config trace (one model run, ~10–15 min)
- Config: 6600M profile above, greedy, thinking off, 3 prose prompts (story, explanatory_essay, argument) × 768 tok.
- Enable: `SPLASH_MOE_TRACE` (routes per block per cycle incl. row_contexts / verify rows),
  `SPLASH_EXPERT_SLOT_TRACE` (read_start/finish, bytes, hit/miss, route_begin {phase, cycle}),
  `SPLASH_GPU_OP_TIMES` (per-op GPU ms). Check the source (`eng/runtime/ops/MoeTrace.hpp`, `ExpertStore.cpp`,
  `MetalBackend.hpp`) for exact env names/values. Also record an untraced control of the same prompts so trace
  distortion is known (spec 104 saw traced 9.3 vs 13.2 tok/s).
- From the trace derive, per cycle: accepted tokens, rows verified, per-layer unique experts (all rows / accepted rows
  only), hits/misses/bytes, read start/finish times, GPU per-layer time (dense vs MoE), drafter time, host gaps.
  Report medians and the measured cycle breakdown (GPU busy %, SSD busy %, exposed wait).
- Measure the SSD service rate in the same run (bytes / busy time) — use it as the sim's bandwidth.

## T2 — Simulator (`JOB/sim/dataflow_sim.py`, offline, no model)
Inputs: the T1 trace (routing per row per layer per cycle, accept/reject, per-layer GPU cost, expert sizes), slot
capacity (6.6 GB), SSD model (bandwidth + per-read latency from T1, N readers), cache policy LRFU-like (and LRU, and
Belady as a bound).
Schedules to simulate (same routing ⇒ output identical by construction; only timing changes):
- S0 current: per layer, all rows; misses read on demand; 1-layer partial-sum lookahead prefetch with the MEASURED
  precision. Must reproduce the live untraced tok/s within ±10% — if not, fix the model before trusting S1–S4.
- S1 anchor run-ahead: the verified anchor row runs up to D layers ahead of draft rows (its routing is exact ⇒ its
  reads are guaranteed); draft rows follow; cost: extra dense/attention pass per split group (use measured dense ms).
- S2 = S1 + cross-cycle head-start: next cycle's anchor starts its first layers as soon as it is known.
- S3 = S2 + lazy draft-row reads: a draft row's own (non-shared) expert misses are issued only after earlier rows'
  acceptance is likely (try: after the previous row's layer-L/2 logit-free proxy, and the oracle bound "only
  accepted rows' experts are ever read").
- S4 = oracle bound: perfect overlap, zero waste, Belady at 6.6 GB.
Report tok/s for each, SSD duty %, GPU duty %, MB/token, and sensitivity to D, readers, bandwidth ±15%.
Tests: unit tests for the scheduler on tiny hand-made traces (expected timeline computed by hand); sabotage: break a
dependency (let a row compute layer L before its experts arrive) ⇒ a dependency-check assertion must fail.

## Decision rule (write it at the top of REPORT2.md)
- Best realistic schedule (S2 or S3, not S4) ≥ 28 tok/s SIM ⇒ GO: write an engine implementation plan for it
  (files/functions to change in eng/, identity tests, sabotage), do not implement yet.
- ≤ 22 tok/s ⇒ NO-GO at 12 GB; state the measured bound and what memory would be needed for 30.
- In between ⇒ report which single factor (bandwidth, hit rate, waste, GPU) binds and by how much.

## Deliverables
`JOB/REPORT2.md` (bottom line first), `JOB/sim/` with tests, trace summary JSON, STATUS.md lines; copy REPORT2.md
into this spec folder as `implementation_notes-113b.md`. Studio restored, no stray model processes.
