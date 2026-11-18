# T4k answer-level split matrix

With the split-invariant flag on, this matrix compared an unsplit follow-up against ten prefill-only split offsets, in two independent repetitions.
The prompt was 802 tokens; its cached prefix P0 was 415, leaving 387 valid split tokens, so every requested offset ran.
Answers differed at d=5, 16, 31, and 32 in both repetitions; every offset from d=33 onward matched S0.

## Answer identity

| d | rep1 answer md5 | rep2 answer md5 | rep1 = S0 | rep2 = S0 | matching reps |
|---:|---|---|:---:|:---:|---:|
| 5 | 53693b75f761efc87b82c9f9cce98557 | 53693b75f761efc87b82c9f9cce98557 | no | no | 0/2 |
| 16 | cff8a29e43fd348ea4d93797b3ee481c | cff8a29e43fd348ea4d93797b3ee481c | no | no | 0/2 |
| 31 | 3ef3242fed67e8160f381d04462e65dd | 3ef3242fed67e8160f381d04462e65dd | no | no | 0/2 |
| 32 | 53693b75f761efc87b82c9f9cce98557 | 53693b75f761efc87b82c9f9cce98557 | no | no | 0/2 |
| 33 | 082f22fad7840a996ef7e9937759e765 | 082f22fad7840a996ef7e9937759e765 | yes | yes | 2/2 |
| 64 | 082f22fad7840a996ef7e9937759e765 | 082f22fad7840a996ef7e9937759e765 | yes | yes | 2/2 |
| 128 | 082f22fad7840a996ef7e9937759e765 | 082f22fad7840a996ef7e9937759e765 | yes | yes | 2/2 |
| 200 | 082f22fad7840a996ef7e9937759e765 | 082f22fad7840a996ef7e9937759e765 | yes | yes | 2/2 |
| 323 | 082f22fad7840a996ef7e9937759e765 | 082f22fad7840a996ef7e9937759e765 | yes | yes | 2/2 |
| 382 | 082f22fad7840a996ef7e9937759e765 | 082f22fad7840a996ef7e9937759e765 | yes | yes | 2/2 |

S0 reference md5: `082f22fad7840a996ef7e9937759e765` in both repetitions.

## Case measurements

TTFT is milliseconds for the final greedy request. Prompt-token counts are actual usage counts; `failure` is `none` for every case. The raw JSON files retain full answer text and hidden-prefill measurements.

| rep | d | answer md5 | TTFT ms | cached tokens | prompt tokens | failure |
|---:|---:|---|---:|---:|---:|---|
| 1 | 0 | 082f22fad7840a996ef7e9937759e765 | 5674.7 | 415 | 802 | none |
| 1 | 5 | 53693b75f761efc87b82c9f9cce98557 | 5600.4 | 420 | 802 | none |
| 1 | 16 | cff8a29e43fd348ea4d93797b3ee481c | 5437.1 | 431 | 802 | none |
| 1 | 31 | 3ef3242fed67e8160f381d04462e65dd | 5320.7 | 446 | 802 | none |
| 1 | 32 | 53693b75f761efc87b82c9f9cce98557 | 5442.5 | 447 | 802 | none |
| 1 | 33 | 082f22fad7840a996ef7e9937759e765 | 5382.0 | 448 | 802 | none |
| 1 | 64 | 082f22fad7840a996ef7e9937759e765 | 5361.9 | 479 | 802 | none |
| 1 | 128 | 082f22fad7840a996ef7e9937759e765 | 5137.2 | 543 | 802 | none |
| 1 | 200 | 082f22fad7840a996ef7e9937759e765 | 4709.5 | 615 | 802 | none |
| 1 | 323 | 082f22fad7840a996ef7e9937759e765 | 3619.6 | 738 | 802 | none |
| 1 | 382 | 082f22fad7840a996ef7e9937759e765 | 696.8 | 797 | 802 | none |
| 2 | 0 | 082f22fad7840a996ef7e9937759e765 | 5696.9 | 415 | 802 | none |
| 2 | 5 | 53693b75f761efc87b82c9f9cce98557 | 5513.3 | 420 | 802 | none |
| 2 | 16 | cff8a29e43fd348ea4d93797b3ee481c | 5472.0 | 431 | 802 | none |
| 2 | 31 | 3ef3242fed67e8160f381d04462e65dd | 5388.2 | 446 | 802 | none |
| 2 | 32 | 53693b75f761efc87b82c9f9cce98557 | 5482.2 | 447 | 802 | none |
| 2 | 33 | 082f22fad7840a996ef7e9937759e765 | 5279.2 | 448 | 802 | none |
| 2 | 64 | 082f22fad7840a996ef7e9937759e765 | 5262.7 | 479 | 802 | none |
| 2 | 128 | 082f22fad7840a996ef7e9937759e765 | 5115.7 | 543 | 802 | none |
| 2 | 200 | 082f22fad7840a996ef7e9937759e765 | 4838.8 | 615 | 802 | none |
| 2 | 323 | 082f22fad7840a996ef7e9937759e765 | 3604.9 | 738 | 802 | none |
| 2 | 382 | 082f22fad7840a996ef7e9937759e765 | 759.9 | 797 | 802 | none |

## Flag-off identity

HEAD and the worktree binary were run with the split flag unset and `ntok=48`; all six prompt hashes match. See [comparison](ident_flagoff/comparison.md), [HEAD result](ident_flagoff/head.json), and [worktree result](ident_flagoff/worktree.json).

## Build and GPU job logs

- Final explicit worktree build (`make -B BUILD=build-59 build-59/splash build-59/splash.metallib -j8`): `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794970759375-92515-fb59.log` (rc=0). Earlier make attempts: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794969009424-73199-fb59.log` and `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794969068014-73850-fb59.log` (rc=0).
- Flag echo: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794969131185-74325-fb59.log` (printed `SPLIT=1 TA=1`).
- Detached HEAD build: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794969187763-74775-fb59.log` (rc=0).
- Flag-off identity, HEAD: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794969236540-80921-fb59.log`; worktree: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794969373493-81903-fb59.log`.
- Matrix rep1: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794969570931-83335-fb59.log`; rep2: `/Users/zayaantaha/.kaplumba/gpujobs/logs/1794970055680-87341-fb59.log`.
- Identity server logs: `evidence/t4k/ident_flagoff/head/server.log` and `evidence/t4k/ident_flagoff/worktree/server.log`. Matrix server logs:
  - `evidence/t4k/rep1/rep1_S0/server.log`
  - `evidence/t4k/rep1/rep1_d5/server.log`
  - `evidence/t4k/rep1/rep1_d16/server.log`
  - `evidence/t4k/rep1/rep1_d31/server.log`
  - `evidence/t4k/rep1/rep1_d32/server.log`
  - `evidence/t4k/rep1/rep1_d33/server.log`
  - `evidence/t4k/rep1/rep1_d64/server.log`
  - `evidence/t4k/rep1/rep1_d128/server.log`
  - `evidence/t4k/rep1/rep1_d200/server.log`
  - `evidence/t4k/rep1/rep1_d323/server.log`
  - `evidence/t4k/rep1/rep1_d382/server.log`
  - `evidence/t4k/rep2/rep2_S0/server.log`
  - `evidence/t4k/rep2/rep2_d5/server.log`
  - `evidence/t4k/rep2/rep2_d16/server.log`
  - `evidence/t4k/rep2/rep2_d31/server.log`
  - `evidence/t4k/rep2/rep2_d32/server.log`
  - `evidence/t4k/rep2/rep2_d33/server.log`
  - `evidence/t4k/rep2/rep2_d64/server.log`
  - `evidence/t4k/rep2/rep2_d128/server.log`
  - `evidence/t4k/rep2/rep2_d200/server.log`
  - `evidence/t4k/rep2/rep2_d323/server.log`
  - `evidence/t4k/rep2/rep2_d382/server.log`
- Split-only staged patch: `evidence/t4k/splits1.patch`.

## Index and remaining diagnostics

The index contains only the two include additions and the `prefillSplits` early return in `runtime/ops/PagedAttention.cpp` (7 added lines). The patch path is `evidence/t4k/splits1.patch`.
Working-tree diagnostics remain unstaged in `dev/tests/engine/prefill_split_invariance_test.mm`, `runtime/metal/abi/PagedAttention.h`, `runtime/metal/kernels/common/sparse_attention_tile.h`, `runtime/metal/kernels/shared/sparse_attention.metal`, `runtime/model/Qwen4ExpTarget.cpp`, `runtime/model/QwenTarget.cpp`, `runtime/model/Runtime.cpp`, and the diagnostic hunks in `runtime/ops/PagedAttention.cpp`.

Raw split results: [rep1](rep1/raw_results.json), [rep2](rep2/raw_results.json).
