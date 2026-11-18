# T4h13 B: production layer-3 comparison

One call answer MD5: `082f22fad7840a996ef7e9937759e765`; two-call answer MD5: `127f80269b260cbfcc5b7fc88807ab0b`.

Compared one call of 387 rows at logical position 415 with two calls of 64 rows at 415 and 323 rows at 479. Captures are production `SPLASH_PREFILL_DUMP` outputs. All row counts below are over the 387 follow-up rows.

| Op | Width | Mismatching rows | First differing row, column | Bitwise equal | Normalized error / row |
|---|---:|---:|---|---|---|
| Attention norm input | 2560 | 0/387 | — | yes | — |
| Indexer query projection | 512 | 0/387 | — | yes | — |
| Indexer key projection | 128 | 0/387 | — | yes | — |
| Prepared indexer query | 512 | 0/387 | — | yes | — |
| Prepared indexer key | 128 | 0/387 | — | yes | — |
| Sparse indexer score | — | — | — | — | not captured: QSA is inactive below its 512-block threshold at prefix 415 |
| Sparse indexer select | — | — | — | — | not captured: QSA is inactive below its 512-block threshold at prefix 415 |
| Attention output | 2560 | 64/387 | 0, 0 | no | min 0.0018081899; median 0.0024058721; max 0.0032621177 (across differing rows) |
| Post-attention residual | 10240 | 64/387 | 0, 0 | no | min 0.00015927728; median 0.00029346505; max 0.00046827998 (across differing rows) |
| MoE route selection | 11 | 3/387 | 19, 9 | no | categorical route IDs; norm not meaningful |
| MoE route weights | 11 | 64/387 | 0, 0 | no | min 0.0001952112; median 0.00060843703; max 0.0013807518 (across differing rows) |
| MoE combine output | 2560 | 64/387 | 0, 0 | no | min 0.0028798364; median 0.0042881873; max 0.062318206 (across differing rows) |
| Layer output | 10240 | 64/387 | 0, 0 | no | min 0.00035080968; median 0.0006143733; max 0.0060244836 (across differing rows) |

Operations are listed in execution order; projection/prepared indexer query/key are shown separately. Indexer score and select are absent because the 415-token prefix is below the QSA activation threshold (512 blocks × 4 tokens/block). Normed errors are row L2 error divided by the one-call row L2 norm, summarized over rows that differ.
