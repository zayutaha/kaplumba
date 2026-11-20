# Assignment T19 (I2) — CPU finishes late expert pieces (spec 15, never run)

User calls this a guess, not a measurement. Measure first, build only if spec 15's gate passes.

## Read first
- Spec 70 R13 / tasks.md T19 / plan.md "Additional ideas" I2.
- Spec 15 in full: ~/coding/kaplumba/spec/ideas-25tps/15-cpu-experts-on-arrival/
  (Goal: straggler experts computed on idle CPU cores the moment their read lands; R1 measurements GPU MoE
  kernel vs overhead per layer and CPU per-expert matvec cost; R2 gate ≤0.5 ms/expert/token; R3 deterministic
  accumulation; R4 bit-identity + ABAB×3; acceptance ≥+8% tg/s else kill with the two measurements).
- Current code: MoE.cpp:704-710 `moe_expert_load` repack dispatch; MoE.cpp:138/242/306-309 expert gate/up/down
  and combine; ExpertStore.cpp:1872-1937 `readPiece`, 1945-2215 `stage`; combine order fixed
  `slot` index (MoE.cpp:611-615 / moe.metal:451-476).

## Steps (work ONLY inside your worktree)
1. R1 measurement A — GPU MoE kernel cost vs launch/sync overhead per layer: use SPLASH_GPU_OP_TIMES=1,
   SPLASH_GPU_OP_TIMES_FILE=./out/optimes.txt through gpujob at the 10.7 GB config (run69.py copied locally,
   EXPM=4950M, shared pool, tg4). Parse per-op ms/cycle and dispatches/cycle. Note: the profiler inflates
   wall time — use counts/shares, not throughput.
2. R1 measurement B — CPU per-expert matvec: write a small C++ microbench inside your worktree (dev/tests/ or
   a standalone .cpp built by make) that loads ONE packed expert from ~/.kaplumba/models (READ-ONLY) and times
   gate/up/down at the exact model dimensions with the production thread count. Report ms/expert/token on the
   M4 Pro. If a CPU path already exists in the repo, measure it instead of writing a new one.
3. R2 gate: if CPU per-expert > 0.5 ms (or if GPU overhead per layer is already smaller than the straggler
   window), write ./out/I2-verdict.md = KILL with both measured numbers and stop. If the gate passes,
   implement the straggler path behind default-off `SPLASH_CPU_STRAGGLER=1`: compute the last-arriving expert's
   gate/up/down on a CPU thread at read completion, write into the same expert_output row index, keep the
   combine summation order fixed so greedy output is BIT-IDENTICAL.
4. If implemented: bit-identity vs flag off (ident suite, `--verify auto`), a sabotage that changes the
   accumulation order and FAILS with a recorded message, and ABAB ×3 pairs through gpujob at the 10.7 GB config.
   Acceptance ≥+8% tg/s else KILL with numbers.

## Hard rules
- Only your worktree. No installed binary/model changes (model files read-only). No quantisation/KV quantisation,
  quality loss, memory increase, Python in engine code, new/external hardware ideas.
- Do not touch ExpertStore.cpp or SlotRecycler in another worktree; this worktree has its own copy.
- Do not git add/commit. Finish with a short summary: both R1 measurements, R2 verdict, and if built the ABAB numbers.
