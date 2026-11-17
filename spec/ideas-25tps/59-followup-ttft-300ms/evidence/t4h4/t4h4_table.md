# T4h4: prefix V store and gather diagnosis (2026-11-18)

**Plain-language summary:** The fixture writes the same 64-token prefix in both arms, and the current-row store leaves every prefix V byte unchanged. After adding a diagnostic synchronization point, the gathered V bytes for prefix tokens 0–63 match cache storage for both KV heads and all 256 dimensions in both arms. The earlier T4h3 token-3 mismatch came from reading the Metal threadgroup gather buffer before all threads had finished writing it. No fixture, committed-KV store, or page-mapping difference was found. The split-invariance attention output matrix still fails; T4h4 does not fix that separate result.

## Decision

None of (a), (b), or (c) reproduces. The fixture is consistent; committed prefix V is not overwritten by current rows; and gathered prefix V matches the stored bytes. This does not trigger the production overwrite stop condition, so no production store-overwrite probe was needed. No product fix was made.

The earlier gathered-V dump was not synchronized after `splash_sparse_gather` wrote the threadgroup stage. The new flag-gated barrier at `runtime/metal/kernels/common/sparse_attention_tile.h:355-356` makes the diagnostic read valid. The per-head raw capture then matches the cache bytes. Store behavior remains in `runtime/ops/PagedAttention.cpp:459-475`; page and token mapping is in `runtime/metal/kernels/common/kv_paging.h:28-35` and `runtime/metal/kernels/common/sparse_attention_tile.h:113-132`.

## Fixture check

Both calls use M=4699, the same aligned pool geometry, page IDs `[0..148]`, table contents, deterministic source K/V arrays, and `store(0,64,0)` for the committed prefix. The prefix store uses stride 64 in both arms. The current call uses stride 32 for 5 rows and 2048 for 2048 rows, as intended. See `dev/tests/engine/prefill_split_invariance_test.mm:519-564` and `:604-611`.

## Prefix V bytes

`byte_table.md` contains all 256 BF16 dimensions of token 3 at the three points and MD5s over prefix tokens 0–63 for each KV head. The after-prefix and after-current-store bytes are equal for the 5-row and 2048-row captures. At gather, both heads match the actual post-store cache, byte-for-byte, across all 64 prefix tokens.

| Point | KV head 0, token 3, dim 0 | KV head 1, token 3, dim 0 |
|---|---:|---:|
| After prefix store | BF16 `0xbd08` = -0.033203125 | BF16 `0x3c90` = 0.017578125 |
| After current-rows store | BF16 `0xbd08` = -0.033203125 | BF16 `0x3c90` = 0.017578125 |
| At attention gather | BF16 `0xbd08` = -0.033203125 | BF16 `0x3c90` = 0.017578125 |

The verified prefix MD5s are identical across both arm sizes and all three points: KV head 0 `f96b0f4d3e1c8df04e083770902fe6c7`; KV head 1 `1142cb774ed27c3047d158bb5837dea5`.

## Attention matrix status

The operator matrix remains nonzero under `SPLASH_SPLIT_INVARIANT=1`: M=4699 has 4699/4699 mismatching rows for splits 5, 32, 64, and 323; row 0 first differs at column 8 for splits 5/32 and column 1 for splits 64/323. Unsplit repeat is deterministic. This task stopped after the store/gather diagnosis and made no attention behavior fix.

## Flag-off output MD5s

The build-59 production path ran with `SPLASH_PREFILL_DUMP`, `SPLASH_SPLIT_INVARIANT`, and T4h diagnostic variables unset. The six recorded reply MD5s and names are in `flagoff_md5.md`; the harness returned successfully. The locally present T1 harness has five scenario names, and no previous six-prompt manifest appears in T4h/T4h2/T4h3 evidence, so the sixth entry is a second-run `turn1` sample. All ten collected samples are retained in that table. These are measured flag-off hashes; this run did not compare against a separate reference build.

## gpujob logs

- Diagnostic build (Metal library and test): `~/.kaplumba/gpujobs/logs/1794946165998-17344-fb59.log`
- Diagnostic matrix and byte capture: `~/.kaplumba/gpujobs/logs/1794946209537-18995-fb59.log`
- Production binary build for flag-off prompt run: `~/.kaplumba/gpujobs/logs/1794946302899-19412-fb59.log`
- Flag-off prompt run: `~/.kaplumba/gpujobs/logs/1794946345914-19723-fb59.log`

Scratch captures were under `/private/tmp/claude-501/t4h4/` and removed after writing the evidence tables. No commit, staging, or stash operation was performed.
