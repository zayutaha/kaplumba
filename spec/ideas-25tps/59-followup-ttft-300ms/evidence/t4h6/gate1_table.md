# T4h6 attention matrix result

Flag: `SPLASH_SPLIT_INVARIANT=1`. The table is identical with natural per-call list strides and with all calls forced to stride 528.

| M | Split 5 | Split 32 | Split 64 | Split 323 |
|---:|---:|---:|---:|---:|
| 4699 | 4699 mismatches | 4699 | 4699 | 4699 |
| 387 | 387 | 387 | 387 | 387 |
| 64 | 64 | 64 | skipped | skipped |
| 5 | skipped | skipped | skipped | skipped |

The 4699 row-0 comparison reports 5,928 differing BF16 values for the 5-row call and 6,072 for the 323-row call (see the [size table](row0_size_table.md)). The 2048-row unsplit repeat is deterministic. Sabotage/revert was not run because no candidate fix was made. Gates 2–6 were not run because gate 1 failed.
