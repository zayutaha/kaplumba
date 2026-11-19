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

## Fable follow-up 6 answer (2026-11-18 evening; prompt spec/prefill-800-implementation/fable-followup-6.md)
- **Planning target (GUESS):** ~11.7 s if S1d works; 11.3-11.5 s with dense wins too. No evidence yet for 2 s more.
  ~10.3 s needs another ~1 s from somewhere new; the best candidate is exposed repack time (S3a).
- **Why 3 chunks:** the 2,048-row expert-major scratch limit (RuntimeArenas.hpp:172, Runtime.cpp:653): ceil(4788/2048)=3,
  balanced to 1,664+1,664+1,460. Scratch above the reservation borrows from the expert arenas.
- **S1d guidance:**
  - Keep the chunks for the rest of the layer; merge only the routed work. The loader already takes the union
    (QwenTarget.hpp:683, ExpertStore.cpp:4204).
  - Saving launches = concatenate the three tile lists.
  - Recovering padding = fill an expert's last partial tile with rows from the next chunk; scatter results back to
    the original token/route position so the combine order is unchanged.
  - Zero extra weight slots if the subset plan is kept. An index array is ~191 KB; the peak depends on reusing the
    gather/intermediate buffers.
- **Subsets:** the minimum nonempty count is ceil(R/S)+ceil(M/C) (ExpertStore.cpp:3543, :4176), and the planner
  already packs to it, so reordering can't reduce it.
- **Dense:**
  - b2 (gguf_staged_tile.h:138) is the best exact candidate. All 128 threads must hit the barriers. 4 stage slots may
    lower occupancy, so a neutral result is plausible.
  - Shared-input fusion: 0-0.15 s.
  - HC fusions: conditionally exact; credit 0 until each wins alone.
  - q8_0 is already at 7.07 TFLOPS; integer accumulation and split-K are NOT bitwise.

## Amendment A1 (2026-11-19)
- User set 600 tok/s as a HARD floor for 5k-16k (incl. paste5k), nothink, < 2,048 tokens untouched, +500 MB total cap.
- Baseline facts used: paste5k ~11.8 s (S2b on) ≈ 405 tok/s; paste8k 18.47-18.58 s (evidence/fp/fp-report.md:34,80);
  16k never measured. Storage: distinct-range replay 8.744 s, contiguous proxy 7.471 s
  (spec/prefill-storage-feasibility/report.md) → paste5k at 600 is storage-blocked unless the read path improves.
- Next step: T-A1 (measure only), then re-rank the tracks.
- 2026-11-19: user dropped all disk-reordering / on-disk layout work ("we've done that many times"). Storage track =
  earlier read start (T-A2d) only. paste5k at 600 now hinges on OQ-A1 if T-A1 confirms read wall > 7.98 s.
