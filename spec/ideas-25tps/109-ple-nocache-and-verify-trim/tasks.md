# Tasks — Spec 109

- [ ] **T1 (Spec & Worktree Setup)**: Write `spec.md`, `plan.md`, `tasks.md`, `implementation_notes.md`; commit spec in main repo; create worktree `~/.kaplumba/dev/wt-109-ple-trim` off `agent/108-reader-spin`.
- [ ] **T2 (`SPLASH_PLE_NOCACHE`)**: Add `WeightCacheMode::BypassCacheNoReadahead` to `WeightSource.{hpp,cpp}` (`F_NOCACHE=1`, `F_RDAHEAD=0`) and flag-gated `SPLASH_PLE_NOCACHE=1` in `GgufTarget.cpp:streamTable()`. Add unit test + observe sabotage failure + revert + verify PASS. Commit in worktree.
- [ ] **T3 (`SPLASH_PLE_VERIFY_TRIM`)**: Add `verifyRows` propagation to `addVerifyInput`, implement `SPLASH_PLE_VERIFY_TRIM=1` index/token folding in `Qwen4Steps.{hpp,cpp}` and `StreamedEmbedding.{hpp,cpp}`. Add unit tests (`sparse_row_store_test` / `qwen4_steps` helper) ensuring 0 `RowReader` reads for inactive rows + observe sabotage failure + revert + verify PASS. Commit in worktree.
- [ ] **T4 (`SPLASH_PREPARE_GEN_STAMP`)**: Implement O(N) monotonic generation stamping in `MetalBackend::Impl::prepare()`. Add test in `metal_backend_test.mm` + observe sabotage failure + revert + verify PASS. Commit in worktree.
- [ ] **T5 (Full Unit Suite & Release Build)**: Run relevant unit test targets (`weight-source`, `sparse-row-store`, `ssd-readers`, `metal-backend`, `qwen4-kernels`, `dflash-batch-control-metal`, `target-sampling-metal`) + compile `BUILD=build-109 splash` cleanly (`-Werror`). Commit if needed.
- [ ] **T6 (Live Verification & A/B Benchmark)**: Write `spec/ideas-25tps/109-ple-nocache-and-verify-trim/bench/run109.py`, execute via `gpujob.py`:
  - Phase 1: 4/4 greedy MD5 identity (`short`, `chat4`, `mid`, `paste5k`) + harness sabotage verification.
  - Phase 2: Interleaved 3-rep `tg4` benchmark (`BASE` vs `OPT_109` vs isolated toggles if warranted) with `footprint -p <pid> -f bytes --noCategories`, `iostat`, `/status` telemetry, and swap check.
- [ ] **T7 (Audit, Deployment Decision, Handover)**: Record exact measured results, update `tasks.md` and `implementation_notes.md`, deploy only if median speedup clears noise without memory/quality violation, clean up worktree/notes, commit in main repo.
