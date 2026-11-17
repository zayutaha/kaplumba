# T4h5: dispatch-first comparison

**Plain-language summary:** The 5-row and 2048-row calls select the same sparse BF16 kernel and compile-time tile geometry. The compiled attention geometry is gate-enabled, but gating runs as a separate operator. With `SPLASH_SPLIT_INVARIANT=1`, both calls use one split; row 0 starts at position 64 and consumes the same 18 first-tile list entries over step range `[0,18)`. `N=16`, `Blocks=4`, and the pipeline variant do not depend on the call row count. The plan's tile grid necessarily scales with rows (1 vs 256), and the list buffer stride grows with the call's maximum visible block count (18 vs 528), while the actual first-tile list remains 18 entries. The 323-row full-tile control also differs from 2048, so the 5-row partial tile is not required for the mismatch. No optional plan/template difference was found that can be made call-independent while preserving coverage; no product fix was attempted.

## First differing field and source

The first differing field in the recorded host order is `plan.rows` (5 vs 2048), which carries the requested input row count. The test passes `count` into `prefillPlan` at `dev/tests/engine/prefill_split_invariance_test.mm:581`; the returned plan stores that value at `runtime/ops/PagedAttention.cpp:260`.

The first differing dispatch-plan selection after the input row count is `plan.tiles` (1 vs 256). `runtime/ops/PagedAttention.cpp:256` computes it as `kv::prefillAttentionTiles(rows)`. This tile count is required to cover the requested rows; workspace and split/reduce grid dimensions follow it at `:260-267`. It is not a free reduction-order choice. The flagged split count is one for both calls (`:238-246`), and no change was made.

Full dispatch field tables, including every tile's first position, active row count, list count, and split partition:

- [5-row call](dispatch_5.md)
- [2048-row call](dispatch_2048.md)
- [323-row control](dispatch_323.md)
- [Field-by-field comparison and suspect checks](field_diff.md)

## Gate 1: flag-on attention matrix

The production operator test ran with `SPLASH_SPLIT_INVARIANT=1`. Unsplit M=4699 was deterministic (0 mismatching rows). Split results:

| M | Split 5 | Split 32 | Split 64 | Split 323 |
|---:|---:|---:|---:|---:|
| 4699 | 4699 mismatches | 4699 | 4699 | 4699 |
| 387 | 387 | 387 | 387 | 387 |
| 64 | 64 | 64 | skipped | skipped |
| 5 | skipped | skipped | skipped | skipped |

Against the 2048-row first-call reference, row 0 differs in 6,136 columns for the 5-row first call (first column 8), and in 6,143 columns for the 323-row control (first column 1). Gate 1 fails; no sabotage/revert sequence was run. Gates 2–6 were not run as instructed. See [gate status](gate_table.md).

## gpujob logs

- Final build including complete geometry constants: `~/.kaplumba/gpujobs/logs/1794947761078-29661-fb59.log`
- Final flag-on matrix and dispatch run: `~/.kaplumba/gpujobs/logs/1794947781824-30495-fb59.log`

The final run wrote the raw dispatch capture and matrix output under `/private/tmp/claude-501/t4h5/`; the dispatch tables in this folder preserve the required fields and per-tile records.
