# 70 implementation notes
- 2026-11-20 spec written. Baseline: splash-chat 10 GB config, 12.19 tok/s @ 10.7 GB (69/t9/tenGB).
- Engine source: ~/.kaplumba/dev/wt-stack @ dfcca31. No tree/multi-candidate verify exists today
  (kSampledMaxRows=4 in VerifyBudget.hpp:77).
- SSD facts: decode avg 4.4 GB/s @ 452 MB/token (69 notes); microbench 2.2 MB random 5.56 GB/s (8 thr) /
  6.94 GB/s (16 thr) (49 notes:61). Reader count alone was flat in 69.

## Orchestration (2026-11-20)
- Two engine repos exist. Specs/Rust engine: ~/coding/kaplumba. Splash C++ engine this spec targets:
  ~/.kaplumba/dev/splash-exact (worktree alias ~/.kaplumba/dev/wt-stack → wt-59-t4i), HEAD dfcca31.
  Worker worktrees are off that repo, one per task, own build dir, no shared files.
- External worker CLIs tried and unavailable: agy (Google OAuth timeout, exit 1), Copilot (monthly quota
  exhausted, exit 1). Fell back to native subagents per AGENTS §6.2.
- Worktrees: wt-70-t1 (T1–T3 trace+gate), wt-70-t7 (T7 offline bound), wt-70-t8 (T8 row cost),
  wt-70-t14 (T14 carry-over R0), wt-70-t16 (T16 launch profile). File ownership disjoint:
  T1 owns ExpertStore.cpp/SsdReaders; T7 owns bench/multicand_bound.py; T8 owns VerifyBudget/Runtime
  (never ExpertStore/SlotRecycler); T14 owns ExpertStore/SlotRecycler (Phase-3 copy); T16 is measurement only.
- All GPU/model runs go through bench_common/gpujob.py (single runner serialises them).
- Code recon facts (native explore agents): no tree/multi-candidate code exists at dfcca31.
  kSampledMaxRows=4 (VerifyBudget.hpp:77); parseSampledMaxRows already accepts 1..8 (VerifyBudget.cpp:115-124).
  Current sampled acceptance is single-candidate `u < p/q` (sampling.metal:1649-1672); all 16 drafter
  candidates per position exist as ProposalProbs but only the selected one is verified (sampling.metal:1428-1528).
  GDN state is one HeadDim² matrix per (lane,layer,head) — a tree needs per-branch copies (gdn.metal:31-62).
  Combine order is fixed `slot` index (MoE.cpp:611-615 / moe.metal:451-476), so per-arrival compute can be
  bit-identical. Phase-3 commits ce458c4/efcbb51 exist on agent/carry, not merged into dfcca31.
  GPU profiler flags: SPLASH_GPU_OP_TIMES=1, SPLASH_GPU_OP_TIMES_FILE, SPLASH_GPU_OP_TRACE (needs LABELS=1).
  Prior dense census (~111.7 q80 dispatches/cycle, 5.55 ms/cycle) at spec/splash-gpu-step-diet/evidence/t1-optimes.

## Results
- T7 DONE (wt-70-t7, offline only). Files: bench/multicand_bound.py, out/{bound.json,summary.md,sabotage.txt}.
  Dataset 3,154 cycles / 6,275 chunk records verified. RRSw exact acceptance rule (Jeon et al.,
  arXiv:2402.14160 Eq 2-3 / Thm 3.1); brute-force max|exact-p| ≤1.001e-13, 1e6-draw max|z| ≤2.565
  over 3 random p,q. Sabotage (skip residual renormalisation) fails: enum max|exact-p|=1.694e-1,
  MC max|z|=346.301, EXIT=1; reverted.
  τ(k,W): k=1: 1.7131/2.1329/2.3716/2.5106/2.6044/2.6616/2.6983 for W=2..8;
  k=2: 1.7721/2.2644/2.5674/2.7584/2.8981/2.9903/3.0543;
  k=4: 1.7842/2.2919/2.6093/2.8125/2.9635/3.0646/3.1359;
  k=8: 1.7847/2.2931/2.6111/2.8149/2.9663/3.0679/3.1395.
  W=2 DERIVED (exact level-1 p), W>=3 ESTIMATE. k-lift saturates ~1.10; best τ=3.1395 (k8,W8) vs
  spec-68 oracle 3.64. Today τ≈1.95 at 12.19 tok/s => ≈160 ms/cycle. R7 needs T(W=8) ≤196 ms
  (only +22% over today) to reach 16 tok/s — tight; R7 likely NO-GO unless sibling expert-union
  keeps bytes(W) nearly flat.

## 2026-11-20 — STOP of all implementation agents, pivot to idea-only phase
- User observed memory pressure RED with ~16 GB compressor/swap. Diagnosis: our 7 concurrent implementation
  workers submitted many gpujob model runs; the runner killed one job with "KILLED (memory pressure critical)".
  Only ONE model process existed at a time (GPU lock held), but repeated loads plus concurrent builds drove
  the compressor to 16 GB and swap to 37.4 GB used. All agents were told to stop; our 3 queued gpujob entries
  and the orphaned `splash serve-native` were terminated. After cleanup: 11 GB unused, compressor ~1.2 GB,
  swap stable ~4.1 GB used. No worktree was deleted; incomplete `out/STOP.txt` notes left by workers.
- User directive: stop implementing, deploy ~20 idea-only agents, and have the coordinator verify/ curate ideas
  itself. 20 read-only `explore` agents were launched with disjoint topics (SSD scheduling, cache policy,
  routing, verification, attention, GDN, dense kernels, MoE math, memory layout, prefill, sampler, CPU host
  work, page cache, Metal backend, host overhead, reference mining, prior negatives, cross-layer pipelining,
  idle refill, lane scheduling). Hard rules: no shell/build/model/GPU, no file edits, final response only.
- Completed before the stop: T7 (exact multi-candidate τ, see above), T16 (Phase 3b KILL: realizable fusion
  saving 0.041 ms/cycle vs 3 ms gate; 690.3 disp/cycle total, 165.2 dense), T14 R0 (protect-only KILL;
  coordinator overturned the gate interpretation: median −6.9 pt cold-start gap SUPPORTS idle refill I3),
  T1 partial (trace built + synthetic sabotage passed: "done_ns ... not an integer: 'DELETED'"), T8 partial.
- No engine binary or splash-chat config was changed at any point. This spec is still in measurement/ideation;
  no acceptance claim has been made.
