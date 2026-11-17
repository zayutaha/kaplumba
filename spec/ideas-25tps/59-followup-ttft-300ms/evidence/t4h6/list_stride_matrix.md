# T4h6 controlled list-stride comparison

The control set `T4H6_LIST_STRIDE=528`, so the 5-, 323-, and 2048-row calls all allocated and populated lists with global stride 528 (the 2048-row call's original stride). Their tile-0 count remained 18; tile-0's list base offset was 0 in all arms. Row-0 outputs were byte-identical between the natural-stride run and the forced-528 run for each call size, and the complete operator-matrix output files compare byte-for-byte equal.

| First-call rows | Natural global list stride | Forced global list stride | Tile-0 list count | Tile-0 base offset | Row-0 output changed? |
|---:|---:|---:|---:|---:|---|
| 5 | 18 | 528 | 18 | 0 | No (byte-identical) |
| 323 | 97 | 528 | 18 | 0 | No (byte-identical) |
| 2048 | 528 | 528 | 18 | 0 | No (byte-identical) |

The list accessor computes `offset = index * stride` in `runtime/metal/kernels/shared/sparse_attention.metal:104-109`, and the sparse kernel reads `list[index]` in `runtime/metal/kernels/common/sparse_attention_tile.h:287-295`. The input to this sparse kernel is effectively `[tile][block]`, with each tile separated by `listStride`. Tile 0 always starts at element 0, so changing the global stride cannot alter tile-0 reads. The experiment confirms this: row 0 and all other matrix results are unchanged.

With the forced stride, the attention operator matrix remains as before: M=4699 has 4699 mismatching rows at splits 5/32/64/323; M=387 has 387 at each split; M=64 has 64 at splits 5/32; M=5 offsets are skipped. Gate 1 still fails. No stride difference was correctness-relevant, so no product fix or sabotage run was made.
