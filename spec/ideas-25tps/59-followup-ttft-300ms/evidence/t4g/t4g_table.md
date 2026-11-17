# T4g: attention-plan confirmation and layer-3 cause

**Summary:** The T4f attention test is deterministic and its mask, KV prefix, query packing, and page-aligned staging are valid. Row 0 changes because each call builds a PagedAttention plan from that call's row count. In the original d=64 model scenario (cached prefix 415), layer 3 does not run QSA selection; the first captured difference is attention output row 0, column 0. With a longer cached prefix (2364) that activates production indexer-selected masks, the first differing layer-3 output is the sparse indexer score at follow-up row 0, score column 0. Prepared indexer queries/keys match and the selected bitmap remains identical.

## Attention operator test

- Repeated unsplit M=4699 output: **0 mismatching rows**.
- Row 0 from the 2048-row reference chunk vs a 5-row call: first difference at output column 8.
- Row 0 from the 2048-row reference chunk vs a 323-row call: first difference at output column 1.
- Same 2048-row first chunk compared with itself: 0 differing columns.
- The test's `stride = ceil(count / kPageTokens) * kPageTokens` is the required page-aligned layout. Production uses the same `kTileRows = kv::kPageTokens` alignment (`runtime/model/RuntimeArenas.hpp:87`). A trial using the 8-row attention tile stride failed `chunk_stride_invalid` validation and was reverted.
- The per-row mask sets blocks through `ceil((history + begin + row + 1) / SPLASH_ATTENTION_BLOCK_TOKENS)`. `blocksVisible` is `ceil((history + begin + count) / SPLASH_ATTENTION_BLOCK_TOKENS)`. These match the production block-list bounds (`PagedAttention.cpp:584-590`) and causal block visibility. The fixture intentionally gives all visible causal blocks to attention; it is not an indexer-selected sparse mask.
- Exact M-dependent plan: `PagedAttention.cpp:249-255` computes `tiles = prefillAttentionTiles(rows)`, then `splits = prefillSplits(tiles, ...)`, and sizes the workspace and dispatch groups from `tiles` and `splits`. For the compared calls, counts 2048, 5, and 323 have 256, 1, and 41 tiles; their split counts are 1, 32, and 1. Thus row 0 is affected even when comparing 2048 vs 323, which share one split but have different tile/workspace plans. No test correction was needed.

## Real model layer 3, production sparse masks

The original T4a2 prefix at position 415 is below the model's QSA threshold: `indexerTopBlocks=512`, with 4 tokens per block, so QSA selection is not enabled there. For a production indexer-selected comparison, I used the same two-run harness and state-carry path with a longer prior turn, yielding cached prefix 2364; all later prompt tokens, weights, and state carry were identical between one-call and split-at-64 runs. Model answers differed (S0 MD5 `cbbc2c217eb82d3f464b07b1c4cdd403`; split-64 MD5 `0d12a934933d9422186780b850ee1ac1`).

The d=64 follow-up has 387 rows. The model calls were one sequence of 387 rows vs sequences of 64 and 323 rows. Per-op bytes compared below cover those same 387 absolute follow-up rows; score storage has 4128 columns per row, with only the sequence's active rows compared.

| Layer-3 op (execution order) | Mismatching rows | First differing row, column |
|---|---:|---|
| Attention norm input | 0/387 | — |
| Indexer query projection | 0/387 | — |
| Indexer key projection | 0/387 | — |
| Prepared indexer query | 0/387 | — |
| Prepared indexer key | 0/387 | — |
| **Sparse indexer score** | **39/387** (rows 0–381) | **row 0, column 0** |
| Sparse indexer select bitmap | 0/387 | — |
| Attention output | 64/387 (rows 0–63) | row 0, column 0 |
| Post-attention residual streams | 64/387 (rows 0–63) | row 0, column 0 |
| MoE route selection | 1/387 (row 2) | row 2, route column 7 |
| MoE route weights | 64/387 (rows 0–63) | row 0, column 0 |
| MoE combine output | 64/387 (rows 0–63) | row 0, column 0 |
| Layer output | 64/387 (rows 0–63) | row 0, column 0 |

The first mismatch is therefore **sparse indexer score**, at logical prompt row 2364, score column 0. Query/key projections and their prepared query/key tensors match before scoring. The score dispatch varies with the per-call row count: `BlockIndexer.cpp:117-127` batches rows and sets `params.rows` and the score/select grid (`grid.y = ceil(params.rows / BLOCK_INDEXER_SCORE_ROWS)`). The row-count-dependent plan choice is the call-local score-row tile grid; score kernel work is `block_indexer.metal:232-273`. Selection stays equal despite score changes. The later attention plan also receives each sequence's row count through `QwenTarget.cpp:375-379`, then `ExecutionPlans.cpp:32-35` and `PagedAttention.cpp:249-255`.

For the original cached-prefix-415 d=64 model run, layer-3 attention norm input matched, QSA selection was correctly skipped because it was below the 512-block threshold, and attention output first differed at follow-up row 0, column 0; 64 rows differed. This is consistent with the row-count-derived PagedAttention plan above. The selected-mask long-prefix run isolates the earlier QSA score difference when production sparse masks are active.

## GPU job logs

- Attention test build: `~/.kaplumba/gpujobs/logs/1794939804940-38846-fb59.log`
- Attention test run: `~/.kaplumba/gpujobs/logs/1794939824660-39036-fb59.log`
- Default-off dump-hook build: `~/.kaplumba/gpujobs/logs/1794938922874-31970-fb59.log`
- Original prefix-415 model run: `~/.kaplumba/gpujobs/logs/1794937441979-96490-fb59.log`
- Production sparse-mask model run (prefix 2364): `~/.kaplumba/gpujobs/logs/1794939322053-34915-fb59.log`

Raw model dumps and the test output table were kept under `/private/tmp/claude-501/t4g/` during comparison and removed after evidence was written.
