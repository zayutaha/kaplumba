# T4h10: kernel-staged capture validation and split comparison

**Plain-language summary:** The new default-off kernel trace captures the query bytes and the raw INT8 K/V bytes plus per-token scales from the sparse attention kernel's own buffers. On the synthetic arms, Q is byte-equal to the host query row. The visible V bytes differ between the 5-row and 2048-row calls at absolute token 64 (head 0, dim 0: -115 vs -113; head 1, dim 8: 44 vs -8), with a different value scale. The first row-0 trace-stage difference is earlier in the ordered pipeline: K at step 2, list slot 1/token 1 (absolute token 69), dim 0 (0 vs 71). That position is beyond row 0's causal end. Row 0's visible V at token 64 also differs and the scaled P/PV/output differ afterward. The calls have the same sparse kernel, N=32, Blocks=8, one split, and step partition [0,18); their tile count and row masks differ. The synthetic host input pack is not a clean production reference for values because the store kernel reads current V as [head][dimension][row], while this fixture fills it as [head][row][dimension].

**Incomplete production check:** T4h8/T4h9 raw row-483 dumps had been removed after those tasks. The permitted device trace parameter is currently provisioned only by the existing test path for `committed_tokens=64` and row counts 5 or 2048 (`runtime/ops/PagedAttention.cpp:493-506`); the real S2 row 483 prefill is in the 323-row call starting at 479. I did not capture the real kernel-staged Q/K/V, so byte comparisons against the T4h8/T4h9 host captures and a same-byte row-483 reference recomputation are not available. The T4h9 normalized errors below are historical reference comparisons, not recomputed from kernel-staged bytes. The hard-cap condition therefore was not tested or triggered.

## Part 1: per-tensor staged bytes

Kernel K/V representation in these captures is **raw INT8 plus FP32 per-token scales**. The values are not dequantized BF16; they are copied from `scratch.stage` after gather, with `scratch.key_scales` / `scratch.value_scales` captured separately. Q is copied from `tile_queries` as raw BF16 bytes. Synthetic Q is 24 query heads, grouped 12 per KV head, dimension 256.

| Tensor / comparison | Result | First difference when unequal |
|---|---|---|
| Synthetic 5-row Q: kernel tile vs host `query-row0.bin` | Byte-equal (6,144 bytes) | — |
| Synthetic 2048-row Q: kernel tile vs host `query-row0.bin` | Byte-equal (6,144 bytes) | — |
| Synthetic 5 vs 2048 Q | Byte-equal for both KV-head groups | — |
| Synthetic K, visible positions 0..64: 5 vs 2048 kernel gather | Raw INT8 bytes and scales byte-equal for both heads | — |
| Synthetic V, visible positions 0..64: 5 vs 2048 kernel gather | Not equal | token 64/head 0/dim 0: -115 vs -113; token 64/head 1/dim 8: 44 vs -8 |
| Synthetic value scale, 5 vs 2048 | Not equal | token 64/head 0: 0.00381397642 vs 0.00387549214 |
| Synthetic Q vs host reference input | Byte-equal | — |
| Synthetic K vs host `cachedKeys` using prefix plus local current-row indexing | Byte-equal for visible positions 0..64 in both arms | — |
| Synthetic V vs host `cachedValues` generated from the BF16 source | Not equal | token 0/head 0/dim 1: staged 28 vs host-reference -87 |
| Real S2 row 483 Q/K/V vs T4h8/T4h9 host captures | Not captured in T4h10 | T4h8/T4h9 raw dump directories were cleaned; no byte comparison is claimed |

The synthetic K/V source comparison uses the test's host BF16 source vectors and its per-token/head symmetric quantization (`maxAbs/127`, rounded/clamped to INT8). The V mismatch is evidence that the synthetic host-side reference bytes do not reproduce the bytes the kernel reads. The fixture reference indexes current rows locally after the 64-token prefix, as the test itself does. In particular, the test's value staging writes `[head][row][dimension]`, while `splash_current_value_index` reads `[head][dimension][row]` (`runtime/metal/kernels/common/paged_store_row.h:38-40`). No fixture or product fix was made in T4h10.

## Part 2: row-483 reference from kernel-staged bytes

| Comparison | Normalized per-head max | Normalized per-head median | Source/status |
|---|---:|---:|---|
| Verify/decode vs reference | 1.48727 | 1.00000 | T4h9 historical result, `verifyPlan(lanes=1, history=483, splits=32)` |
| Prefill vs reference | 1.44168 | 1.28603 | T4h9 historical result |
| Verify/decode vs prefill | 2.89318 | 1.18989 | T4h9 historical result |
| Reference recomputed from T4h10 kernel-staged bytes | NOT RUN | NOT RUN | Real staged bytes unavailable as described above |

T4h9 also reported BF16 P/output reference noise 0.00249748 max / 0.00166365 median per head. Since this task did not obtain the real staged bytes, these error values do not satisfy the same-byte comparison requested in T4h10. **Hard-cap decision: not reached.** The correctness hunt was not extended with more real captures.

## Part 3: 5-row vs 2048-row first differing stage

The captured first tile had 18 list entries in both calls, one split, `N=32`, `Blocks=8`, and split-0 range `[0,18)`. `plan.tiles` is 1 vs 256; global list stride is call-sized. The first-tile block IDs are the same, but row masks reflect 5 active rows vs 8 active rows. The mask/list plan does not explain the changed captured bytes below; the specific bytes at current/future positions differ between the two calls' cache inputs.

| Order | Stage | First row-0/head-0 difference (step, element) | 5 rows | 2048 rows |
|---:|---|---|---:|---:|
| 1 | Q | None | identical | identical |
| 2 | Gathered K | step 2, local token 5 / list slot 1 token 1, dim 0 (absolute KV token 69) | INT8 0 | INT8 71 |
| 3 | Gathered V | step 2, token 0, dim 0 (absolute KV token 64) | INT8 -115 | INT8 -113 |
| 4 | Raw score | step 2, row 0/token 5 | 0 | -480.359375 |
| 5 | Running max/sum/previous scale | No row-0/head-0 difference observed in the captured triples | equal | equal |
| 6 | Scaled P (BF16) | step 2, row 0/token 0 | 0.00376892090 | 0.00382995605 |
| 7 | P×V running value | step 2, row 0/dim 0 | -1.27375138 | -1.27311051 |
| 8 | Final BF16 output | Differs (matrix test: row 0 differs in 6,143/6,144 output columns) | — | — |

The earliest difference is **K gather**, produced by `splash_sparse_gather` at [`sparse_attention_tile.h:337-338`](/Users/zayaantaha/.kaplumba/dev/wt-59-fb/runtime/metal/kernels/common/sparse_attention_tile.h:337). The row-0-visible V difference follows at [`sparse_attention_tile.h:388-404`](/Users/zayaantaha/.kaplumba/dev/wt-59-fb/runtime/metal/kernels/common/sparse_attention_tile.h:388), before softmax/PV. The store that supplies current rows is [`paged_store_row.h:60-70`](/Users/zayaantaha/.kaplumba/dev/wt-59-fb/runtime/metal/kernels/common/paged_store_row.h:60). The synthetic V staging layout mismatch above makes its current-row bytes call-stride-dependent; for K, token 69 is an uncommitted future token in the 5-row call but is populated in the 2048-row call. Thus the first-stage mismatch is explained by **input/cache bytes**, not by split count or step partition. This does not establish that production has the same V-layout defect.

The test fixture's actual decoded tile uses `N=32` and three steps. The diagnostic stores the complete 96-row tile-stage arrays; the row-0 values in this table select fused row 0. No fix to math or runtime dispatch was attempted.

## gpujob logs and comparison

- Kernel/test build: `~/.kaplumba/gpujobs/logs/1794964315857-25403-fb59.log` (follow-up build after correcting test dump path: `~/.kaplumba/gpujobs/logs/1794964407120-26326-fb59.log`).
- T4h10 kernel-staged synthetic capture, flag on: `~/.kaplumba/gpujobs/logs/1794964427127-26539-fb59.log`.
- Same matrix with T4H10/T4H3 dump flags off: `~/.kaplumba/gpujobs/logs/1794964892816-30452-fb59.log`.
- The two `matrix.tsv` files compare byte-for-byte equal (`cmp` exit 0).
- An initial diagnostic run failed because its test dump path was not propagated to the legacy trace allocator; corrected and rerun. It was left only in the local gpujob log, not used for results.

Raw scratch was deleted after preserving the findings here. No staging, commit, or stash operation was performed.
