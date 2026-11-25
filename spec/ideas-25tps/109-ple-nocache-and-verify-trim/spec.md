# Spec 109 — PLE Page-Cache Isolation, Verify-Row Trim, and O(N) Command Prepare

## Goal
Eliminate OS page-cache pollution and wasted random SSD seeks caused by streaming `per_layer_token_embd.weight` (28.8 GB `shard2`) with kernel read-ahead (`F_RDAHEAD=1`) across all 8 speculative rows even when `verifyRows` averages 2.32 rows, and eliminate O(N log N) pointer sorting in `MetalBackend::Impl::prepare()`. Target: cut random PLE disk seeks by ~70%, preserve warm expert pages in the OS file cache (~4.7 GB L2), and shave host command-prepare overhead — all at **0 MB memory increase**, **0 swap growth**, and **100% bit-for-bit greedy output identity**.

## Non-Goals / Restrictions
- **Zero quality loss**: Every active token `0 .. verifyRows[lane] - 1` must compute mathematically identical activations, states, KV, logits, and sampled tokens. Greedy outputs must match baseline MD5 hash 4/4 bit-for-bit across all reference scenarios.
- **Zero memory increase**: Process `phys_footprint` (`<= 10.70 GiB` steady, `--expert-memory 4540M`) and peak footprint must not increase; 0 MB swap growth.
- **No new or external hardware** (AGENTS.md §8).
- **No Python in engine code** (AGENTS.md §8).
- **Default off** behind explicit env flags (`SPLASH_PLE_NOCACHE`, `SPLASH_PLE_VERIFY_TRIM`, `SPLASH_PREPARE_GEN_STAMP`) until A/B benchmarked and accepted.
- **Isolated worktree + own `BUILD` dir**, single model process serialized via `gpujob.py`.

## Requirements
- **R1 (`SPLASH_PLE_NOCACHE`)**: Add `WeightCacheMode::BypassCacheNoReadahead` to `WeightSource` which configures `fcntl(fd, F_NOCACHE, 1)` and `fcntl(fd, F_RDAHEAD, 0)` cleanly. When `SPLASH_PLE_NOCACHE=1`, `GgufTargetLoader::streamTable()` opens a dedicated `WeightSource` in `BypassCacheNoReadahead` mode while preserving `checkUnchanged()` semantics against the source file.
- **R2 (`SPLASH_PLE_VERIFY_TRIM`)**: Pass `DecodeTensor::VerifyRows` into `QwenTarget::addVerifyInput`, `Qwen4ExpTarget::addVerifyInput`, and `Qwen4Steps::addVerifyInput`. When `SPLASH_PLE_VERIFY_TRIM=1` and `verifyRows` is provided, the synchronous host step stages only rows `0 .. active - 1` (`active = verifyRows[lane]`) for both `streamedTable` and `streamedEmbedding`, remapping inactive row entries `[active .. kVerifyRows)` to row 0's token/PLE indices so `SparseRowStore` deduplicates them to valid slot `0` with zero disk reads and zero out-of-bounds memory access.
- **R3 (`SPLASH_PREPARE_GEN_STAMP`)**: In `MetalBackend::Impl::prepare()`, add an O(N) monotonic `prepareSequence` counter paired with `preparedSequence` on `MetalAllocation` (enabled when `SPLASH_PREPARE_GEN_STAMP=1`) that deduplicates `retainedAllocations` without allocating or sorting `bound`. Failed `prepare()` calls must never reuse a sequence number.
- **R4 (Default-off parity)**: With all three flags unset/0, code paths remain functionally identical to `stack-s108`.
- **R5 (Unit tests + AGENTS.md §3.4 sabotage proofs)**:
  - Unit test for `WeightSource` bypass-cache mode + sabotage proof.
  - Unit test for verify-row trim helper ensuring inactive rows generate zero `RowReader` reads and populate valid slot `0` + sabotage proof.
  - Unit test for `MetalBackend` generation-stamped `prepare()` uniqueness, error-recovery sequence monotonicity, and multi-command lifetime + sabotage proof.
  - All existing CPU and Metal engine tests pass cleanly with `-Werror`.
- **R6 (Live verification & acceptance)**:
  - Phase 1: 4/4 greedy MD5 bit-for-bit exactness (`short`, `chat4`, `mid`, `paste5k`) + harness sabotage verification.
  - Phase 2: Interleaved 3-rep `tg4` benchmark comparing `BASE` (`stack-s108` + `SPLASH_READER_SPIN_US=500`) vs `BUILD-109` with flags enabled, reporting medians, spread, `iostat` MB/s, `/status` deltas, and `footprint -p <pid> -f bytes --noCategories` (`phys_footprint_peak`, `phys_footprint`).

## Acceptance Criteria
1. All C++/Metal unit tests pass cleanly (`-Werror`), with documented sabotage failures observed and reverted.
2. Greedy MD5 hashes match 4/4 bit-for-bit across baseline and candidate arms.
3. Peak `phys_footprint` does not exceed baseline (`<= 10.70 GiB` steady), 0 MB swap growth.
4. Candidate arm is promoted to deployed stack only if median throughput improves cleanly beyond run spread (and otherwise negative/neutral findings are logged honestly per AGENTS.md).

## Open Questions
None (autonomous execution directed by user).
