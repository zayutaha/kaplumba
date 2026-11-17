# First dispatch call: 5 rows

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
| `plan.rows` | `5` |
| `plan.tiles` | `1` |
| `plan.splits` | `1` |
| `plan.workspace_partials_bytes` | `196608` |
| `plan.workspace_statistics_bytes` | `1536` |
| `plan.fusedRows` | `96` |
| `dispatch.split_groups` | `2,1,1` |
| `dispatch.split_threads` | `256,1,1` |
| `dispatch.reduce_groups` | `2,96,1` |
| `dispatch.reduce_threads` | `256,1,1` |
| `params.chunk_tokens` | `5` |
| `params.chunk_stride` | `32` |
| `params.page_table_entries` | `149` |
| `params.splits` | `1` |
| `params.block_stride` | `18` |
| `params.block_list` | `0` |
| `params.debug_offset` | `0` |
| `list.stride` | `18` |
| `list.blocks_visible` | `18` |
| `list.block_list_count` | `18` |
| `constants.score_scale` | `0.0625` |
| `constants.masked_score` | `-INFINITY` |
| `constants.per_call_score_offset` | `none` |

## Per-tile first position, active rows, block-list count, and split 0 partition

| Tile | First position | Active rows | List count | Per split | Begin | End |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 64 | 5 | 18 | 24 | 0 | 18 |
