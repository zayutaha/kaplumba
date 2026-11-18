# T4h12: V fixture corrected; one KV split still fails attention invariance

**Plain-language summary:** Fixed the synthetic test to stage current V using the dimension-major layout consumed by the store. Deliberately restoring the wrong row-major V layout reproduced broad attention mismatches. The production QKV producer already writes the correct dimension-major layout. With the corrected fixture, gate 1 still has mismatches with both the original split plan and `SPLASH_SPLIT_INVARIANT=1`; one split therefore does not fix attention. The requested real-model comparison is conditional on flag-on passing and was not run.

## Fixture and sabotage

The test now keeps K row-major, `((head * stride + row) * dim + d)`, and stages V at `((head * dim + d) * stride + row)` in `dev/tests/engine/prefill_split_invariance_test.mm:673-675`. This matches `splash_current_value_index` in `runtime/metal/kernels/common/paged_store_row.h:38-41`.

Sabotage temporarily restored the prior wrong V expression `((head * stride + row) * dim + d)`. Gate 1 then failed: M=4699 had 4699/4699 mismatching rows at splits 5/32/64/323; M=387 had 387/387 at all four; M=64 had 64/64 at 5/32. The first differing element was row 0, column 0 or 1 depending on split (first-column values are in the sabotage log). M=5 and offsets >= M were skipped. The wrong expression was reverted, and the fixture rebuilt before official matrices.

## Production V writer

`full_qkv_storage_phase` is the writer used by both prefill and decode QKV preparation (`runtime/metal/kernels/common/attention_qkv_prepare.h:16-21`, called from `runtime/metal/kernels/prefill/attention_qkv.metal:25-27`). For each row/head/thread dimension it writes:

`value_offset = (head_index * HeadDim + thread_index) * params.stride + row`

then `chunk_values[value_offset] = source[KWidth + thread_index]` (`attention_qkv_prepare.h:60-63`). This is dimension-major and matches `splash_current_value_index`. The row stride is `params.stride`, populated for prefill chunks as the row count rounded up to the attention tile size; `Runtime.cpp:2259-2261` (prefill sequence setup) sets that padded stride. No production layout bug found.

## Gate 1 attention matrix

Cells show mismatching rows. Offset >= M is skipped. Both tables use the corrected V fixture.

| M | Flag off: splits 5 / 32 / 64 / 323 | Flag on (`splits=1`): splits 5 / 32 / 64 / 323 |
|---:|---:|---:|
| 4699 | 4699 / 4699 / 4699 / 4699 | 4699 / 4699 / 4699 / 4699 |
| 387 | 387 / 387 / 387 / 387 | 387 / 387 / 387 / 387 |
| 64 | 64 / 64 / skip / skip | 64 / 64 / skip / skip |
| 5 | skip / skip / skip / skip | skip / skip / skip / skip |

The unsplit reference is deterministic (0 mismatching rows). For flag off, first differences: M=4699 split 5 row 0 col 0, split 32 row 0 col 7, splits 64/323 row 0 col 1; M=387 split 5 row 0 col 0, splits 32/64/323 row 0 col 1; M=64 split 5 row 0 col 0, split 32 row 0 col 1. With the flag on: M=4699 split 5 row 0 col 1, split 32 row 0 col 8, splits 64/323 row 0 col 1; M=387 and M=64 valid splits first differ at row 0 col 1.

Since gate 1 fails when the flag is on, the conditional real-model layer-3 comparison was not run. No conclusion is drawn here about real-model two-call equality.

## gpujob logs

- Test build with corrected fixture: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794965982760-39702-fb59.log`
- Sabotage gate 1 (wrong row-major V): `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794965886868-39181-fb59.log`
- Corrected fixture, flag off: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794966050958-40263-fb59.log`
- Corrected fixture, flag on: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794966002264-39876-fb59.log` (repeat: `1794966074799-40404-fb59.log`)

Scratch captures were under `/private/tmp/claude-501/t4h12/` and removed after this report. No commit, staging, or stash operation was performed.
