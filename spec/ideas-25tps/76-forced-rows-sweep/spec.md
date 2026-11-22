# Spec 76 — forced-rows sweep: drafter acceptance per position + physical bytes per verify row (2026-11-22)

## Goal
One measurement session, no training and no code change, that decides whether ANY drafter work (retrain, alignment,
filter tweak) can pay at the 10.7 GB config (Fable review, spec 73 FABLE-PROMPT follow-ups). Metric context:
sampled multi-turn tg/s; baseline 11.38 (spec 74 T0).

## Restrictions
- No engine source change and no build. Use only existing env knobs of the shipped binary.
- One model process at a time, only via `bench_common/gpujob.py`; `--expert-memory 4950M`; assert_config.sh on every
  server.log.
- Exactness is untouched. Only the verify row budget and draft settings change; outputs stay exact by construction.

## Requirements
- R1 Find from source (`~/.kaplumba/dev/wt-59-t4i/runtime/model/VerifyBudget.{hpp,cpp}`, `Runtime.cpp`,
  `splash-chat`) how to FORCE a fixed number of verify rows K in sampled and greedy mode. Candidates:
  `SPLASH_VERIFY_ADAPTIVE_SAMPLED=0`, `SPLASH_VERIFY_SAMPLED_MAX_ROWS`, `SPLASH_VERIFY_SEQUENTIAL_SAMPLED`,
  `SPLASH_VERIFY_PRIOR`. Cite path:line. Also find how to verify that K was really applied (log line or trace
  field).
- R2 τ(K): committed tokens per cycle (server `Done … tok/cycle` lines, or better per-cycle data if any log
  exists) for sampled K ∈ {1,2,3,4,6,8} (as far as the knobs allow) and greedy K = 8. From τ(K) derive the
  survival S_K = τ(K) − τ(K−1) and the conditional acceptance α_K. Also run the shipped adaptive config as the
  reference.
- R3 B_phys(K): physical MB/cycle for each run, from the slot trace + `73…/bench/ssd_split.py --fast-gbps 6`
  (P0 convention). Also the distinct experts per block per cycle.
- R4 Decision (Fable's matrix):
  - Check A: if B_phys(8) > 1,150 MB (≥ ~95 MB/row), drafter training is not worth it.
  - Check B: greedy α1 < 0.72 → IQ3_S drift is real; α1 ≥ 0.78 → the drafter is healthy.
  - If a draft-filter knob exists (draft top-p / temperature), one extra sampled run with it relaxed. Otherwise
    report NOT AVAILABLE.

## Acceptance
`evidence/report.md` containing:
- a table K → τ, S_K, α_K, MB/cycle, distinct experts per block, tg/s;
- the fitted bytes-per-row slope;
- the Check A/B verdicts;
- exact commands.
The coordinator re-derives one number.
