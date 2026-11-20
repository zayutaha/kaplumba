# 70 plan

Engine source: `~/.kaplumba/dev/wt-stack` (what `~/.kaplumba/bin/splash-chat` runs). Work in a new worktree
off it with its own build dir. Key files: `runtime/model/ExpertStore.cpp` (read planning, arrivals),
`runtime/model/SsdReaders.cpp` (reader pool, SPLASH_SSD_READERS), `runtime/model/ExpertLookahead.hpp`,
`runtime/model/VerifyBudget.{hpp,cpp}` (kSampledMaxRows=4, SPLASH_VERIFY_SAMPLED_MAX_ROWS),
`runtime/model/Runtime.cpp:~2731` (sampled verify / acceptance), `runtime/model/DFlashDraft.cpp` (drafter
7×16 candidates, q).

## Phase 1 — SSD always busy
1. Trace (R1): per-read record {layer, expert, issue_ns, start_ns, done_ns, bytes, demand|ahead} plus per-layer
   {router_done_ns, gpu_submit_ns, gpu_done_ns}, into a bounded ring (BoundedTrace.hpp), dumped at exit; flag
   SPLASH_SSD_TIMELINE=path. Reuse spec 10's queue log (branch agent/dp10, 351a843) if it fits. Analysis script
   (offline, Python) computes SSD-busy % (union of in-flight intervals) and idle-gap causes.
2. Gate (R2) on 2 runs.
3. Levers (R3): (a) per-arrival compute: split the layer's MoE dispatch so resident experts run first and each
   arriving expert's gate/up/down is encoded as soon as its read completes (MTLSharedEvent signal per arrival or
   small per-arrival command buffers; spec 67 estimated ≤8 ms/cycle). (b) Issue lookahead reads for layer L+1 at
   router L+1 prediction time instead of after layer L's MoE; measure wasted bytes (must not grow >10%).
   (c) re-sweep SPLASH_SSD_READERS 8/12/16 only after (a)/(b).
Exactness: summation order per expert output must stay identical (accumulate in a fixed expert order into the
combine buffer; per-arrival only changes *when* each expert's matvec runs, not the combine order). Bit-identity
test vs flag-off.

## Phase 2 — multi-candidate verify
4. Offline bound (R5): reads draft_reference.bin (7×16 candidates, q, raw logits) + committed tokens/target
   logits from chunk files. Acceptance rule: recursive rejection sampling (draw k distinct candidates from q
   without replacement; accept candidate i with min(1, p_i/q'_i) on the residual; residual update after each
   rejection) — exact for any q. Level-1 branching is exact offline (target p at the parent is known); deeper
   siblings' p is unknown → estimate with the committed-path acceptance rates and say so.
5. Row cost (R6): force W rows with SPLASH_VERIFY_SAMPLED_MAX_ROWS (extend cap past 4 under a test flag) and a test
   mode that fills extra rows with drafter top-2..k siblings; log cycle wall + expert bytes from /status deltas.
6. Gate (R7) = max over (k,W) of τ/T. Stop if <16.
7. Engine (R8): tree layout = anchor + chain of the drafter's top-1 + k−1 siblings at the first m positions
   (shape chosen by R7). Attention: tree mask in the verify attention kernel; GDN/linear-attention state:
   per-branch state scratch for the rows (bounded by W), commit only the accepted branch. Acceptance in
   Runtime.cpp sampled path. Memory: extra row scratch ≤ W_max × per-row state; must fit R9.

## Phase 3 — software only (independent track)
8. Carry-over (R10a): rebase agent/carry (ce458c4, efcbb51; SlotRecycler.{hpp,cpp}, ExpertStore.cpp) onto wt-stack;
   run spec 45's R0 with spec 43 bench/mt.py at the 10.7 GB env; then N sweep 4/16/64 for PROTECT_DECODE.
   File conflict: ExpertStore.cpp is also Phase 1's — serialize (Phase 3a starts after T4/T5 merge, or before T4).
9. Launch fusion (R10b): KAPLUMBA/SPLASH GPU profile of one decode cycle → list dense dispatches sharing an input
   (q/k/v/gate per layer, hc_* projections); fuse into one kernel writing disjoint outputs, same per-output reduction
   order. Files: runtime/metal/kernels (dense q8_0), the decode encoder in runtime/model. No overlap with Phase 1 files.

## Additional ideas (user 2026-11-20)
- I1: no engine change needed to measure — `SPLASH_EXPERT_DECODE_BYTES=<budget>` (ExpertDecodeBudget.hpp:58-62,
  whole-process decode cap) is already read by RuntimeResources.mm:1328. The 10.7 GB config uses EXPM=4950M and
  has no decode override. Measure a ~+0.8 GB target; the existing lend/restore path (Runtime.cpp:690/701) then
  keeps those bytes during replies. Resting ~11.5 GB — approved for experiment only. Separate worktree;
  no installed-binary change.
- I2: spec `15-cpu-experts-on-arrival` R1/R2 first (never run). CPU matvec on the packed expert format must be
  ≤0.5 ms/expert/token; otherwise kill with measurements, no engine change. Touch only the straggler path;
  serialize with Phase 1 if it reaches implementation (both touch ExpertStore.cpp/MoE dispatch).
- I3: spec 45 variant (b), after T14 R0. Needs the last reply's top experts (T0 `[turn-stats]` gives misses),
  a bounded idle-time re-read, and a flag. Serialize with T14's SlotRecycler/ExpertStore ownership.

## Risks / fallbacks
- Phase 1 gains hidden by GPU compute already overlapping → R2 kills it early (cheap).
- GDN/SSM recurrent state makes tree branching costlier than for plain attention (each branch needs its own state
  copy). If per-branch state > memory slack, restrict branching to the first position (k siblings, then chains).
- Sibling rows may route to different experts → bytes(W) grows near-linearly → R7 kills Phase 2.

## Requirement → task map
R1→T1,T2; R2→T3; R3/R4→T4–T6; R5→T7; R6→T8; R7→T9; R8→T10–T12; R9→T12; R10a→T14,T15; R10b→T16,T17; R11→T15,T17; A1–A4→T13.
