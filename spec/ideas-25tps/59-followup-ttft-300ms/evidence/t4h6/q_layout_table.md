# T4h6 kernel-read Q layout

The kernel's Q tensor is BF16 with logical layout `[KV head][row][query head within group][dimension]`. Each KV head's row stride is `params.chunk_stride`; the prefill tile pointer is `(kv_head * chunk_stride + tile_start) * group * head_dim` (`runtime/metal/kernels/common/paged_attention_tile.h:95-105`), then the kernel views the fused query group as `M = tile_rows * group` rows (`runtime/metal/kernels/common/sparse_attention_tile.h:259-265`). The sparse kernel passes `queries + tile.offset` at `runtime/metal/kernels/shared/sparse_attention.metal:241-246`.

| Test call row count | Query/chunk stride (rows) | Attention tiles | Attention rows/tile | Kernel row-0 bytes |
|---:|---:|---:|---:|---:|
| 5 | 32 | 1 | 8 | 12,288 bytes (24 × 256 BF16) |
| 323 | 352 | 41 | 8 | 12,288 bytes |
| 2048 | 2048 | 256 | 8 | 12,288 bytes |

All three row-0 Q captures have MD5 `704c87e3ec271c2c4b96ca14ef1dcc77`. For each KV head, row 0 starts at the head's own group base; row 0 therefore does not advance by the row stride. The kernel's tile offset correctly uses that same M-dependent stride. Raw captures are in [`raw/baseline/`](raw/baseline/).
