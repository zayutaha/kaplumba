# T4h2: one-split prefill attention (incomplete; gate 1 failed)

**Summary:** Added the default-off, use-time `SPLASH_SPLIT_INVARIANT=1` flag; flagged prefill plans report one split for every row count. Verify/decode planning is separate and remains unchanged. However, the flagged production-dispatch attention matrix still has row mismatches across call splits, so one split alone does not make the output invariant. The test reports one split for all plans, including 5 rows (1 tile) and 2048 rows (256 tiles). Tile count/call grouping therefore remains a live cause; no tile-grouping fix was completed. Gates 2-5 were not run after gate 1 failed. The planner workspace bound is unchanged; runtime footprint was not measured.

## Gate 1: attention operator matrix

Run: production `PagedAttention` dispatch through `prefill-split-invariance`, with `SPLASH_SPLIT_INVARIANT=1`. The test prints the flag and each plan's rows, tiles, splits, and per-plan scratch bytes. Unsplit repeats remain deterministic (M=4699: 0 mismatching rows).

| M | Split offset | Attention mismatching rows | Result |
|---:|---:|---:|---|
| 4699 | 5 | 4699 | FAIL |
| 4699 | 32 | 4699 | FAIL |
| 4699 | 64 | 4699 | FAIL |
| 4699 | 323 | 4699 | FAIL |
| 387 | 5 | 387 | FAIL |
| 387 | 32 | 387 | FAIL |
| 387 | 64 | 387 | FAIL |
| 387 | 323 | 387 | FAIL |
| 64 | 5 | 64 | FAIL |
| 64 | 32 | 64 | FAIL |
| 64 | 64, 323 | skipped (offset >= M) | — |
| 5 | 5, 32, 64, 323 | skipped (offset >= M) | — |

The logged plans confirm `splits=1` at all sizes: 5 rows = 1 tile, 32 = 4, 64 = 8, 323 = 41, and 2048 = 256. For M=4699, row 0 still differs from the 2048-row reference: 6136 columns at split 5 (first column 8), and 6143 at split 323 (first column 1). The requested row-count sabotage/revert/zero-again sequence was not run because the unmodified flagged attention baseline is already nonzero.

## Gates 2-5

| Gate | Result | Notes |
|---|---|---|
| 2. Layer-3 d=64 dump, prefix 415 | NOT RUN | Gate 1 failed; the T4g dump harness/raw scratch is not present in this worktree. |
| 3. Flag-off md5s, six prompts, dump unset/set | NOT RUN | No prompt md5s collected. |
| 4. Flag-on identity, d=64/d=382 | NOT RUN | No reference or split-answer md5s collected. |
| 5. ABAB x3 timing | NOT RUN | No paste5k TTFT, decode tok/s, 5/32/64-row KV 400-800, or warm40 measurements. |

## Gate 6: workspace and memory

For Qwen3.8 attention (24 query heads, dimension 256), `prefillWorkspace(2048, ...)` remains **50,724,864 bytes before and after** (50,331,648 partials + 393,216 statistics). The existing bound scans tile counts 1..256; with flag on, `tiles * splits` peaks at 256, same as before. Smaller individual plans use less scratch when flagged (for example, a 5-row plan has one split). This is the planner formula, not a process allocation measurement. `phys_footprint` was not measured.

## Decode / verify path

`prefillSplits` is called only from `prefillPlan` and `prefillWorkspace` (`runtime/ops/PagedAttention.cpp`). Verify has its separate `verifyPlan` and `kv::verifyAttentionSplits`; decode uses dedicated decode attention kernels. The flag does not change decode or verify.

## gpujob logs

- Test target build: `~/.kaplumba/gpujobs/logs/1794940664286-46596-fb59.log`
- Flag-on attention matrix: `~/.kaplumba/gpujobs/logs/1794940784770-47510-fb59.log`
- Production binary build: `~/.kaplumba/gpujobs/logs/1794941181708-50950-fb59.log`
- Raw matrix capture: `/private/tmp/claude-501/t4h2/attention-on-diagnostic.txt` (deleted after writing this table)
