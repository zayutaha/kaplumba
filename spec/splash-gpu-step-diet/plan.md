# plan — splash-gpu-step-diet
## Where
- Base: agent/stack at ~/.kaplumba/dev/wt-stack (HEAD f9a6381; do NOT include agent/ssd-fill). New worktree
  ~/.kaplumba/dev/wt-gpu-diet on branch agent/gpu-diet; `make -j8` in its own build/.
- Kernels/host: runtime/metal, runtime/ops (LinearGguf.cpp decodeKernel, gguf_staged_tile.h), runtime/engine,
  runtime/model (decode loop). Profilers: SPLASH_GPU_OP_TIMES (per-dispatch; inflated, use for counts/shares
  only), CYC/SPIN/TAIL stamps from ideas-25tps/29, Metal command-buffer GPUStartTime/GPUEndTime.
- Harness: copy spec/splash-ssd-fill-gaps/bench/{ssd_run.py,abab.py,ident.py} into this spec's bench/ and
  retarget WT. They take the disk lock themselves; never wrap in another lockf.
- Microbench: build/engine-tests/gguf-projection-benchmark (ideas-25tps/19) for fused-vs-split no-model checks.
## Steps
1. R1 breakdown run + per-bucket table; write to implementation_notes.
2. Pick target(s); no-model microbench where possible (fused dispatch vs N dispatches at real shapes).
3. Implement, identity test, ABAB.
## Risks
- Fusion changes accumulation order → not bit-identical; keep math order identical per output row or gate on identity.
- Profiler overhead distorts small-dispatch timing; confirm with wall-clock ABAB only.
## Requirement map
R1→T1-T2, R2→T3, R3→T4, R4→T5, R5/acceptance→T6-T7.
