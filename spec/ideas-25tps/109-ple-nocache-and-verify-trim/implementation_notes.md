# Spec 109 Implementation Notes — PLE Page-Cache Isolation, Verify-Row Trim, and O(N) Prepare

## 1. Diagnostic Baseline (`diag_s108`, `stack-s108` + `SPLASH_READER_SPIN_US=500`, 2026-11-25)
- Baseline `tg4` greedy (`stack-s108`, `SPIN500`): turns `[12.71, 13.30, 13.23, 11.22] tok/s`, TTFT `2873–3376 ms`, `decode_tokens_per_second = 12.73` (`512` tokens / `219` decode batches = $\tau = 2.338\text{ tok/cycle}$, `draft_acceptance_rate = 91.2%`).
- `/status` exact time split (`T4 - IDLE`, `40,220.9 ms` decode wall = `183.7 ms/cycle`):
  - `ExpertStore::load()` host step `work_ms`: `27,186.0 ms` (`124.1 ms/cycle`, `67.6%`).
  - Non-overlapped GPU compute (`total_wall_ms - total_host_wait_ms`): `11,723.6 ms` (`53.5 ms/cycle`, `29.2%`).
  - `streamed_table` (`per_layer_token_embd.weight`, 28.8 GB on `shard2`): `221` blocking stages before Layer 0, `28,288` requested rows (`27,968` unique), `17,119` SSD row reads (`1.71 MB` logical), `stage_ms.total = 398.1 ms` (`1.82 ms/cycle`), worker `read_ms.total = 3,945.7 ms`.
  - Physical `iostat disk0` over 65 s: `211.02 GiB` total, `3,296.7 MB/s` median (`3,761.9 MB/s` p90, `3,932.2 MB/s` max).
- Identified flaws in current decode hot path:
  1. `shard2` (`per_layer_token_embd.weight`, 28.8 GB, single tensor) opens via `WeightSource` with `F_NOCACHE=0` and `F_RDAHEAD=1`. Each 90-byte random row read triggers Darwin speculative read-ahead and inserts junk pages into OS Unified Buffer Cache (~4.7 GB expert L2 cache).
  2. `Qwen4Steps::addVerifyInput` always hashes and stages all `8` verify rows (`128` PLE rows, `8` token_embd rows) even though adaptive `verifyRows` averages `2.32` rows (`96.88% < 8` rows).
  3. `MetalBackend::Impl::prepare()` sorts & deduplicates ~6,000–8,000 buffer bindings via `std::vector` + `std::ranges::sort` + `std::ranges::unique` every command buffer (`~270 µs/command` synthetic in `SIXTY_SHORTLIST.md`).

## 2. Progress Log
- **2026-11-25**: Spec, plan, tasks, initial notes created (`468064df`).
- **T2 (`SPLASH_PLE_NOCACHE`, worktree commit `ce86788`)**: Added `WeightCacheMode::BypassCacheNoReadahead` (`F_NOCACHE=1`, `F_RDAHEAD=0`) in `WeightSource.{hpp,cpp}` and `BypassOwner` in `GgufTarget::streamTable()`. Sabotage observed: `BypassCacheNoReadahead source did not enable bypass mode` (exit 1); reverted -> `weight-source` PASS, `model-loading` PASS.
- **T3 (`SPLASH_PLE_VERIFY_TRIM`, worktree commit `517ad18`)**: Added `foldInactiveVerifyRows()` in `SparseRowStore.{hpp,cpp}` and propagated optional `verifyRows` buffer through `Runtime::Impl::encodeBatchVerifyInput` -> `QwenTarget::addVerifyInput` -> `Qwen4ExpTarget::addVerifyInput` -> `Qwen4Steps::addVerifyInput`/`stage` -> `StreamedEmbedding::stageNow`. Sabotage observed: `sparse row store test failed at 90-byte rows: inactive verify rows triggered extra backing reads` (exit 1); reverted -> `sparse-row-store` PASS, `model-loading` PASS.
- **T4 (`SPLASH_PREPARE_GEN_STAMP`, worktree commit `8a98642`)**: Added O(N) monotonic generation stamping in `MetalBackend::Impl::prepare()` (cached per-backend `prepareGenStamp`, `prepareMutex` guarding `pipelines` and `prepareSequence`, and `BackendInstrumentation::lastRetainedAllocations`). Sabotage observed: `FAIL: prepare() did not retain the exact deduplicated set {base, grid} (expected 2, got 5)` (exit 1); reverted -> `metal-backend` PASS.
- **T5 (Unit Sweep & Release Build)**: Verified PASS across `weight-source`, `sparse-row-store`, `ssd-readers`, `model-loading`, `dflash-batch-control`, `target-sampling`, `metal-backend`, and `qwen4-kernels` (`SPLASH_PREFILL_EXPERT_MAJOR=0` + `bitwise`; note default `SPLASH_PREFILL_EXPERT_MAJOR=1` pre-existing causes `prefillScratchLifecycleTest`'s initial prefill byte assertion because prefill scratch is deferred until first use). Built `build-109/{splash,splash.metallib,host-step.metallib}` with `-Werror`.
- **T6 (Live `run109.py` via `gpujob.py spec109`)**:
  - **Phase 1 Greedy Identity (4/4 scenarios, `BASE` `stack-s108` vs `B109_OFF` vs `B109_OPT`):**
    - `short`: `bac214fdd07c8300b9e19d3bb5ec935a` (MATCH)
    - `chat4`: `3edfadedd9089d20d2053c6e7b726343` (MATCH)
    - `mid`: `bafd7322c6e97d25b6299b5d6fe8920b` (MATCH)
    - `paste5k`: `bafd7322c6e97d25b6299b5d6fe8920b` (MATCH)
    - Sabotage observed: `Sabotage assertion triggered: MD5 mismatch on short`.
    - Identity peak `phys_footprint`: `BASE 10.993 GiB`, `B109_OFF 10.987 GiB`, `B109_OPT 10.987 GiB`.
  - **Phase 2 Interleaved `tg4` (3 reps each, `BASE` vs `B109_OPT`):**
    - `BASE`: rep medians `[12.185, 12.93, 12.32]` -> aggregate median **`12.32 tok/s`** (spread `0.74`), TTFT `3132.4 ms`, `peak_fp 10.579 GiB` (`cur 9.698 GiB`), swap `+0.0 MB`, `iostat` rep 1 `3,177.8 MB/s` median (`3,894.0` max).
    - `B109_OPT`: rep medians `[12.88, 13.185, 12.805]` -> aggregate median **`12.88 tok/s`** (spread `0.38`), TTFT `3078.6 ms` (`-53.8 ms`), `peak_fp 10.566 GiB` (`-13 MiB`, `cur 9.698 GiB`), swap `+0.0 MB`, `iostat` rep 1 `3,251.7 MB/s` median (`3,908.5` max).
    - **Delta: `+4.55%` (`+0.56 tok/s`, all 3 paired reps faster)**!
    - Telemetry mechanism confirmed: `streamed_table` decode `unique_rows` dropped `~28,352 -> ~8,656` (`-69.5%`), `read_rows` dropped `~17,100 -> ~7,293` (`-57.4%`), `stage_ms.total` dropped `~397 -> ~212 ms` (`-46.6%`), `read_bytes` dropped `~1.73 MB -> ~0.85 MB` (`-50.9%`), `model_timing.decode.total_gpu_ms` dropped `41,717 -> 40,848 ms` (median rep).
- **T7 (Deployed `stack-s109`)**: Copied `build-109/{splash,splash.metallib,host-step.metallib}` to `~/.kaplumba/bin/stack-s109` with `PROVENANCE.txt`; updated `~/.kaplumba/bin/splash-chat` `BIN` and enabled `SPLASH_PLE_NOCACHE=1`, `SPLASH_PLE_VERIFY_TRIM=1`, `SPLASH_PREPARE_GEN_STAMP=1`.
