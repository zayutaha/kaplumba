# plan — splash-overlap-expert-wait
## Where
- Code to read: ~/.kaplumba/dev/wt-stack (agent/stack, f9a6381): runtime/model/ExpertStore.cpp (demand finish/wait,
  readPiece), ExpertExecution.hpp, runtime/engine (decode loop, command buffer encoding), runtime/metal.
- Evidence: spec/splash-ssd-fill-gaps/evidence/t2-base (trace + gap_report), spec/ideas-25tps/20-missing-33ms,
  spec/ideas-25tps/29-cycle-reconcile, NEXT-QUEUE.md 5b/5c.
- Phase B worktree: ~/.kaplumba/dev/wt-overlap, branch agent/overlap, based on agent/stack AFTER gpu-diet's
  kept changes (or f9a6381 if gpu-diet killed). Bench scripts: copy from spec/splash-gpu-step-diet/bench (or ssd-fill-gaps).
## Steps
A1 dependency map (R1) → A2 headroom numbers (R2) → A3 designs (R3), report.md, commit.
B1 worktree → B2 implement top design → B3 identity → B4 ABAB → B5 keep/kill.
## Risks
- GPU work may already overlap disk reads (reads are CPU threads); real headroom may be small — R2 decides.
- Reordering partial expert sums changes fp accumulation → must keep per-row summation order fixed.
## Requirement map
R1-R3→A1-A3; R4→B2; R5→B3; R6/acceptance→B4-B5.
