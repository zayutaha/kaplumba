# Notes
- Correction: the P3.1 CPU split already calls cpuMatmulBf16 with rowBlock = rows and QoS user-interactive
  (CpuColumnSplit.cpp:116, CpuMatmul.cpp:39), so X2's rowBlock/QoS fix is not a free win for it.

## Handover state (2026-11-18 ~13:45)
- Running (cxjob, agy):
  - S1a expert-kernel microbench variants in ~/.kaplumba/dev/wt-64b (task-s1a.md; job s1a-expert-kernel;
    output wt-64b/out/s1a-report.md).
  - Spec 59 T4m (cost of the split-invariant flag) in ~/.kaplumba/dev/wt-59-t4i (task-t4m.md; job t4m-cost;
    output out/t4m-report.md).
  - Check them with `python3 spec/ideas-25tps/bench_common/cxjob.py status`.
- Worktrees:
  - wt-64a (agent/radical-64a 35a5ac7, SPLASH_OP_TRACE).
  - wt-64b (agent/radical-64b 3969f0f, X2/S1a bench).
  - wt-59-t4i (agent/followup-59-t4i 1f2b744, T4i).
  - wt-800-p3a (P3.1 CPU split, not installed).
  - wt-62 (installed load-62 source).
- The machine was loaded in the afternoon (paste5k 16-17 s untraced for BOTH builds vs 12.3 s earlier;
  2.7 GB swap). Don't compare timings until it's quiet.
- Copilot couldn't run gpujob in X3b (approval prompt) though it did in X1. Prefer agy for GPU jobs.
- agy shells run at nice 5 → E-cores. Any CPU benchmark it starts directly must set QOS_CLASS_USER_INTERACTIVE.
- Disk cleaned 2026-11-18 (68 GB free). ~/.kaplumba/scratch was wiped; the E3 probe source was lost (results are
  recovered in spec 63 evidence/e3).
