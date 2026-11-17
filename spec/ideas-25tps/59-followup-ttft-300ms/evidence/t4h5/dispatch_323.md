# First dispatch call: 323 rows

## Host and kernel fields

| Field | Value |
|---|---|
| `call.begin` | `0` |
| `call.first_position` | `64` |
| `kernel.split_pipeline` | `prefill_attention_bf16_sparse_kv2_g12` |
| `kernel.reduce_pipeline` | `prefill_attention_sparse_reduce_kv2_g12` |
| `kernel.variant` | `sparse_attention_tile` |
| `kernel.Located` | `false` |
| `kernel.list` | `true` |
| `kernel.valuesTokenMajor` | `1` |
| `kernel.sinks` | `0` |
| `kernel.quantized` | `0` |
| `kernel.geometryGated` | `true` |
| `kernel.tileAppliesGate` | `false` |
| `kernel.rotaryPairs` | `32` |
| `kernel.windowTokens` | `0` |
| `kernel.queryHeads` | `24` |
| `template.RowsPerTile` | `8` |
| `template.tokens_per_step_N` | `16` |
| `template.Blocks` | `4` |
| `template.KVHeads` | `2` |
| `template.HeadDim` | `256` |
| `template.group_size` | `12` |
| `plan.rows` | `323` |
| `plan.tiles` | `41` |
| `plan.splits` | `1` |
| `plan.workspace_partials_bytes` | `8060928` |
| `plan.workspace_statistics_bytes` | `62976` |
| `plan.fusedRows` | `96` |
| `dispatch.split_groups` | `2,41,1` |
| `dispatch.split_threads` | `256,1,1` |
| `dispatch.reduce_groups` | `2,96,41` |
| `dispatch.reduce_threads` | `256,1,1` |
| `params.chunk_tokens` | `323` |
| `params.chunk_stride` | `352` |
| `params.page_table_entries` | `149` |
| `params.splits` | `1` |
| `params.block_stride` | `97` |
| `params.block_list` | `0` |
| `params.debug_offset` | `0` |
| `list.stride` | `97` |
| `list.blocks_visible` | `97` |
| `list.block_list_count` | `18` |
| `constants.score_scale` | `0.0625` |
| `constants.masked_score` | `-INFINITY` |
| `constants.per_call_score_offset` | `none` |

## Per-tile first position, active rows, block-list count, and split 0 partition

| Tile | First position | Active rows | List count | Per split | Begin | End |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 64 | 8 | 18 | 24 | 0 | 18 |
| 1 | 72 | 8 | 20 | 24 | 0 | 20 |
| 2 | 80 | 8 | 22 | 24 | 0 | 22 |
| 3 | 88 | 8 | 24 | 24 | 0 | 24 |
| 4 | 96 | 8 | 26 | 32 | 0 | 26 |
| 5 | 104 | 8 | 28 | 32 | 0 | 28 |
| 6 | 112 | 8 | 30 | 32 | 0 | 30 |
| 7 | 120 | 8 | 32 | 32 | 0 | 32 |
| 8 | 128 | 8 | 34 | 40 | 0 | 34 |
| 9 | 136 | 8 | 36 | 40 | 0 | 36 |
| 10 | 144 | 8 | 38 | 40 | 0 | 38 |
| 11 | 152 | 8 | 40 | 40 | 0 | 40 |
| 12 | 160 | 8 | 42 | 48 | 0 | 42 |
| 13 | 168 | 8 | 44 | 48 | 0 | 44 |
| 14 | 176 | 8 | 46 | 48 | 0 | 46 |
| 15 | 184 | 8 | 48 | 48 | 0 | 48 |
| 16 | 192 | 8 | 50 | 56 | 0 | 50 |
| 17 | 200 | 8 | 52 | 56 | 0 | 52 |
| 18 | 208 | 8 | 54 | 56 | 0 | 54 |
| 19 | 216 | 8 | 56 | 56 | 0 | 56 |
| 20 | 224 | 8 | 58 | 64 | 0 | 58 |
| 21 | 232 | 8 | 60 | 64 | 0 | 60 |
| 22 | 240 | 8 | 62 | 64 | 0 | 62 |
| 23 | 248 | 8 | 64 | 64 | 0 | 64 |
| 24 | 256 | 8 | 66 | 72 | 0 | 66 |
| 25 | 264 | 8 | 68 | 72 | 0 | 68 |
| 26 | 272 | 8 | 70 | 72 | 0 | 70 |
| 27 | 280 | 8 | 72 | 72 | 0 | 72 |
| 28 | 288 | 8 | 74 | 80 | 0 | 74 |
| 29 | 296 | 8 | 76 | 80 | 0 | 76 |
| 30 | 304 | 8 | 78 | 80 | 0 | 78 |
| 31 | 312 | 8 | 80 | 80 | 0 | 80 |
| 32 | 320 | 8 | 82 | 88 | 0 | 82 |
| 33 | 328 | 8 | 84 | 88 | 0 | 84 |
| 34 | 336 | 8 | 86 | 88 | 0 | 86 |
| 35 | 344 | 8 | 88 | 88 | 0 | 88 |
| 36 | 352 | 8 | 90 | 96 | 0 | 90 |
| 37 | 360 | 8 | 92 | 96 | 0 | 92 |
| 38 | 368 | 8 | 94 | 96 | 0 | 94 |
| 39 | 376 | 8 | 96 | 96 | 0 | 96 |
| 40 | 384 | 3 | 97 | 104 | 0 | 97 |
