# T4h3 per-stage evidence

The rows-5 and rows-2048 captures are from the same M=4699 operator fixture with `SPLASH_SPLIT_INVARIANT=1`.

## Call inputs

| Field | 5-row call | 2048-row call |
|---|---:|---:|
| Active rows | 5 | 2048 |
| Query stride | 32 | 2048 |
| Query tiles | 1 | 256 |
| KV splits | 1 | 1 |
| Committed prefix | 64 | 64 |
| Page-table entries | 149 | 149 |
| Extent geometry | 160 pages × 1 | 160 pages × 1 |
| Block-list stride | 18 | 528 |
| First-tile list count | 18 | 18 |

The query row 0 and host K/V source prefix bytes match. Block IDs 0–17 match. Per-entry row masks differ for rows outside row 0: `0x1f` versus `0xff` on blocks 0–16 and `0x10` versus `0xf0` on block 17. Row 0's mask bit is the same.

## Row 0 stages

The kernel capture contains five BF16 sparse steps (four list entries per step, 16 tokens per step). Each row below compares row 0 across its 12 query heads.

| Stage | Step 0 | Steps 1–3 | Step 4 | First difference |
|---|---|---|---|---|
| Gathered K | equal | equal | differs in future block data | Not the first input difference |
| Q×K scores | equal | equal | 36 values differ | step 4, head 0, slot 5: `0` vs `-0.007250786` |
| Running max / sum / previous scale | equal | equal | equal | none |
| Gathered V | **differs** | equal | differs | **step 0, token 3, dimension 0: `-0.033203125` vs `-0.103515625`** |
| Probabilities | equal | equal | equal | none |
| P×V running value | equal | equal | differs | step 4, head 0, dimension 8 |
| Final normalize | differs | — | — | output first differing column 8 |

The first differing attention input is therefore the gathered V tile in step 0, before the P×V operation. The later Q×K difference is for KV position 69, after row 0's causal end at 65; row 0 masks that entry and its probabilities/statistics stay equal.

## Relevant code locations

- The sparse page/block loop resolves list entries to KV pages at [sparse_attention_tile.h](/Users/zayaantaha/.kaplumba/dev/wt-59-fb/runtime/metal/kernels/common/sparse_attention_tile.h:287) and gathers V into the stage at [sparse_attention_tile.h](/Users/zayaantaha/.kaplumba/dev/wt-59-fb/runtime/metal/kernels/common/sparse_attention_tile.h:353).
- PagedAttention builds the one-split plan from call rows and tile count at [PagedAttention.cpp](/Users/zayaantaha/.kaplumba/dev/wt-59-fb/runtime/ops/PagedAttention.cpp:251), dispatches using that plan at [PagedAttention.cpp](/Users/zayaantaha/.kaplumba/dev/wt-59-fb/runtime/ops/PagedAttention.cpp:515), and builds sparse block-list parameters/grid at [PagedAttention.cpp](/Users/zayaantaha/.kaplumba/dev/wt-59-fb/runtime/ops/PagedAttention.cpp:582).
- The operator fixture derives its page-table geometry from total M and stores the committed prefix before current rows at [prefill_split_invariance_test.mm](/Users/zayaantaha/.kaplumba/dev/wt-59-fb/dev/tests/engine/prefill_split_invariance_test.mm:519) and [prefill_split_invariance_test.mm](/Users/zayaantaha/.kaplumba/dev/wt-59-fb/dev/tests/engine/prefill_split_invariance_test.mm:543).
