# T4f: remaining prefill operators

PagedAttention split outputs differ at every valid tested offset; sparse indexer scores differ at offsets 5 and 323, while indexer selection is invariant. The tested attention operator uses the target's sparse 24-query-head / 2-KV-head geometry, a prior 64-token cache prefix written with the production store, production block-list generation, and carried cache writes between split calls. These results make attention a strong candidate for the d=64 divergence, but they do not prove that the real layer-3 model result is reproduced: this is an operator test, and its attention masks include every visible causal block rather than the indexer's selected masks.

MoE routing, gather, expert intermediate/output, and combine are byte invariant in the tested matrix. Its geometry comes from the target GGUF header (hidden 2560, 512 experts, top-10, expert intermediate 640), and staged dispatch is selected through `SPLASH_MOE_TILE=staged`. Expert weights are deterministic IQ3_S fixtures with ten resident slots aliased by the slot table, not the model's loaded expert tensors. Embedding uses production lookup dispatch and hidden width 2560, but a 512-row synthetic BF16 table rather than the target's full vocabulary table.

## Mismatch rows by M and split

Cells give mismatching rows for offsets `5/32/64/323`; `skip` means offset >= M. Split outputs are compared to one reference run, with calls capped at the production 2048-row budget.

| Operator | M=4699 | M=387 | M=64 | M=5 |
|---|---|---|---|---|
| PagedAttention | 4699/4699/4699/4699 | 387/387/387/387 | 64/64/skip/skip | skip/skip/skip/skip |
| Sparse indexer score | 4356/0/0/1641 | 359/0/0/24 | 56/0/skip/skip | skip/skip/skip/skip |
| Sparse indexer select | 0/0/0/0 | 0/0/0/0 | 0/0/skip/skip | skip/skip/skip/skip |
| MoE route select | 0/0/0/0 | 0/0/0/0 | 0/0/skip/skip | skip/skip/skip/skip |
| MoE gather | 0/0/0/0 | 0/0/0/0 | 0/0/skip/skip | skip/skip/skip/skip |
| MoE expert intermediate | 0/0/0/0 | 0/0/0/0 | 0/0/skip/skip | skip/skip/skip/skip |
| MoE expert output | 0/0/0/0 | 0/0/0/0 | 0/0/skip/skip | skip/skip/skip/skip |
| MoE combine | 0/0/0/0 | 0/0/0/0 | 0/0/skip/skip | skip/skip/skip/skip |
| Embeddings | 0/0/0/0 | 0/0/0/0 | 0/0/skip/skip | skip/skip/skip/skip |

## First differences

- PagedAttention, M=4699 split=5: first differing output is row 0, column 8; all 4699 rows differ. M=387 split=5 and M=64 split=5 first differ at row 0, column 1. Suspected cause: row-count-derived attention tile/split plan at `runtime/ops/PagedAttention.cpp:236-260`.
- Sparse indexer score, M=4699 split=5: first differing score is row 1, column 513; 4356 rows differ (rows 1..4692). Split=323 first differs at row 320, column 592; 1641 rows differ (rows 320..4690). M=387 and M=64 have the same first difference columns/rows as summarized in the raw output. Selection masks remain byte-identical. The production score/select dispatch loop is `runtime/ops/BlockIndexer.cpp:98-127`.

## Sabotage and run records

`TEST_FLOAT_GEMM_ROWCOUNT=1` adds mismatches only to float GEMM; filtering `float_gemm` lines from mutation-on and mutation-off outputs produces identical files. Off has zero float-GEMM mismatches. On details are in `matrix_sabotage_on.txt`; off details are in `matrix_sabotage_off.txt`. The stdout copies are retained separately.

- Build: `~/.kaplumba/gpujobs/logs/1794936426392-83360-fb59.log`
- Mutation off: `~/.kaplumba/gpujobs/logs/1794936489551-83799-fb59.log`
- Mutation on: `~/.kaplumba/gpujobs/logs/1794936539672-84107-fb59.log`

Chunking: totals above 2048 are called as production-sized chunks, including split segments. Skips: M=64 offsets 64 and 323; M=5 all offsets. The layer-3 QwenTarget two-call-versus-one model run was not performed, so the operator findings do not establish that this exact model divergence is reproduced. The attention masks were constructed with all causal blocks; the sparse indexer was measured independently rather than feeding its selected bitmap into attention. MoE and embedding use deterministic fixtures, as described above.
