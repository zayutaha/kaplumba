# T4h5 dispatch comparison

## First differing field

The first differing logged field is `plan.rows`: 5 vs 2048. This is the requested call input copied into the returned plan (`runtime/ops/PagedAttention.cpp:260`); the test supplies `count` to `prefillPlan` at `dev/tests/engine/prefill_split_invariance_test.mm:581`.

The first differing dispatch-plan choice after that input is `plan.tiles`: 1 vs 256. It is set by `kv::prefillAttentionTiles(rows)` at `runtime/ops/PagedAttention.cpp:256`, because the dispatch must cover every row. Its downstream workspace sizes and split/reduce grid dimensions scale with the tile count (`runtime/ops/PagedAttention.cpp:260-267`). This is required dispatch sizing, not an optional kernel variant or per-row reduction-order choice, so no call-independent plan change was made.

| Field | 5 rows | 2048 rows | 323-row control | Set by |
|---|---:|---:|---:|---|
| `plan.rows` | 5 | 2048 | 323 | Input copied by `prefillPlan`, `PagedAttention.cpp:260` |
| `plan.tiles` | 1 | 256 | 41 | `prefillAttentionTiles(rows)`, `PagedAttention.cpp:256` |
| `plan.splits` | 1 | 1 | 1 | Flagged `prefillSplits`, `PagedAttention.cpp:238-246` |
| partials bytes | 196,608 | 50,331,648 | 8,060,928 | `PagedAttention.cpp:260-267` |
| statistics bytes | 1,536 | 393,216 | 62,976 | `PagedAttention.cpp:260-267` |
| split groups | `2,1,1` | `2,256,1` | `2,41,1` | `PagedAttention.cpp:266` |
| reduce groups | `2,96,1` | `2,96,256` | `2,96,41` | `PagedAttention.cpp:267` |

The kernel pipelines and all template values are identical. Both calls use `prefill_attention_bf16_sparse_kv2_g12` and `prefill_attention_sparse_reduce_kv2_g12`; the tile is `sparse_attention_tile`, `Located=false`, list-backed, token-major BF16, no sinks, and not quantized. Its compiled geometry is gate-enabled, with gating applied by a separate operator. `RowsPerTile=8`, `N=16`, `Blocks=4`, `KVHeads=2`, `HeadDim=256`, and group size 12. See the complete [5-row dispatch](dispatch_5.md), [2048-row dispatch](dispatch_2048.md), and [323-row control](dispatch_323.md) tables.

## Coordinator's step-partition reading

In `sparse_attention_tile.h:242-253`, `N` and `Blocks` are compile-time values derived from `CacheElement`; they do not depend on rows. The sparse pipeline variant is selected from the compiled layout/format in `PagedAttention.cpp:253-267`, also independently of rows. `splash_sparse_split_entries(count, splits)` uses the list count and split count (`sparse_attention_tile.h:56-64`), then the kernel sets `begin = split * per_split` and `end = min(count, begin + per_split)` (`:248-252`). For split 0, both first tiles have `per_split=24`, `begin=0`, `end=18`; there is no row-dependent starting offset.

## Other suspects

- **Page/list length:** page-table entries are 149 in both calls. The global list stride is 18 vs 528 (323-row control: 97), from visible blocks over the whole call (`dev/tests/engine/prefill_split_invariance_test.mm:591-605`). The first tile's actual block-list count is 18 in all three calls, and prior same-fixture evidence found identical first-tile block IDs 0–17 ([T4h3](../t4h3/t4h3_table.md)). Thus the stride capacity changes, but the list consumed by row 0 does not grow or change order.
- **Padding rows:** the 5-row tile has `active_rows=5`, while the 2048- and 323-row first tiles each have 8. The 323-row control still differs from the 2048-row result at row 0 (6,143 columns, first column 1; matrix log), despite both first tiles being full. Padding rows in the 5-row partial tile are therefore not required for the mismatch.
- **Scale/offset constants:** all three calls use score scale 0.0625 and masked score `-INFINITY`; the sparse kernel has no per-call score offset. First position is 64 for each first tile. No scale or offset difference was found.

The dispatch comparison does not identify a differing optional plan/template choice that can be changed safely for correctness. The existing attention mismatch remains unexplained at this step; no fix was attempted.
