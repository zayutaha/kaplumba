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
- **2026-11-25**: Spec, plan, tasks, initial notes created.
