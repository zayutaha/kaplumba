# T4d: op-level split invariance

This is a partial matrix. Production GGUF linear dispatch was tested for every tensor format found in both selected model GGUF headers, plus float GEMM and RMS norm. All 12 tested GGUF formats show byte differences at one or more split points; float GEMM and RMS norm are byte invariant. The test-only IQ3S row-count mutation is detected, but the unmutated quantized GEMMs already fail split invariance. GDN, attention, MoE, hyper-connection, embeddings, and their state carry paths are not covered, so this does not complete T4d or establish model-wide invariance.

The local selected target is Qwen3.8-Flash-Next IQ3_S. GGUF tensor types read from both shard headers map to Q4K, IQ4XS, Q5K, Q6K, Q8_0, IQ3S, IQ3XXS, IQ4NL, IQ2S, F16, BF16, Q2_0, and F32. The first 12 are exercised through `Linear::addPrefill`; F32 uses `addGgufFloat`.

## Raw output

- [Mutation on](matrix_sabotage_on.txt)
- [Mutation off](matrix_sabotage_off.txt)

Each line reports operator, total M, split offset, count of differing rows, row range, first five differing rows, first differing cell, and union of differing columns. `split=none` is the reference call. Skipped offsets are recorded inline.

## Unmutated mismatch counts

Counts are mismatching rows. For M=4699 and M=387, split 5 and split 32 have the same counts shown below; split 64 and split 323 have zero mismatches for every format. For M=64, split 5 and split 32 are shown separately. At M=5 every requested split offset is skipped because offset >= M. The complete per-row evidence is in the raw table.

| GgufPrefill format | M=4699/387 split 5 | split 32 | M=64 split 5 | split 32 |
|---|---:|---:|---:|---:|
| IQ3S | 1 | 21 | 1 | 39 |
| Q4K | 2 | 17 | 2 | 33 |
| Q5K | 1 | 13 | 1 | 28 |
| Q6K | 2 | 14 | 2 | 26 |
| Q8_0 | 2 | 22 | 2 | 38 |
| IQ4XS | 3 | 18 | 3 | 36 |
| IQ4NL | 3 | 17 | 3 | 36 |
| IQ2S | 3 | 10 | 3 | 26 |
| IQ3XXS | 3 | 17 | 3 | 37 |
| Q2_0 | 0 | 5 | 0 | 8 |
| F16 | 2 | 13 | 2 | 27 |
| BF16 | 2 | 9 | 2 | 19 |

Float GEMM and RMS norm had zero mismatching rows for every valid tested M/split combination. The on/off comparison changed only IQ3S results, confirming the mutation is confined to that op. The mutation-on full matrix still includes the other formats' unmutated mismatches, and mutation-off is not globally zero.

## First differing cell per failing format

All are from M=4699, split 5, except Q2_0 (split 32). The first few differing rows and full row/column ranges are in the raw output.

| Format | First row, column | Suspected cause |
|---|---|---|
| IQ3S | 4, 581 | Production row-count planner selects different GGUF tiles/reduction paths for a short call. |
| Q4K | 3, 397 | Same. |
| Q5K | 1, 53 | Same. |
| Q6K | 0, 581 | Same. |
| Q8_0 | 3, 1008 | Same. |
| IQ4XS | 0, 1668 | Same. |
| IQ4NL | 0, 1725 | Same. |
| IQ2S | 0, 993 | Same. |
| IQ3XXS | 0, 1379 | Same. |
| Q2_0 | 13, 1868 | Same. |
| F16 | 0, 2208 | Same. |
| BF16 | 3, 444 | Same. |

The likely common source is the production plan switch in `runtime/ops/LinearGguf.cpp:344-357`: prefill chunks of up to 32 rows use the staged tile, while larger chunks use GgufPrefill. Their FP32 accumulation paths can round to different BF16 output bytes. `runtime/ops/Linear.cpp:22-25` also limits one Linear call to `SPLASH_PREFILL_TOKEN_BUDGET` (2048), so M=4699 was executed as production-sized chunks (2048, 2048, 603), not as one literal op call.

## Sabotage

`TESTENV=1` flips the low bit of the first output element of each IQ3S call with more than 64 rows. In the on/off comparison, this adds IQ3S mismatches (e.g. M=4699: split 5 1→7 rows, split 32 21→27, split 64 0→6, split 323 0→5); other operators' tables are unchanged. Since production IQ3S already has natural mismatches, this confirms detectability but cannot satisfy the requested clean “on only one failing op / off zero” gate.

## Coverage gaps and run records

Not exercised: embeddings; hyper-connection init/norm/low/mix/combine/capture; GDN prep, convolution, scan/state carry, gate; PagedAttention projection/store/split/reduce and sparse indexer score/select; MoE route/gather/expert tile/combine. No invariance claim is made for those ops.

The 4699-row case is chunked by the production API's 2048-row maximum. The test uses random fixed-seed weights/inputs with the real 2560 hidden width; no GGUF weights were copied.

Final gpujob logs:

- Build: `~/.kaplumba/gpujobs/logs/1794932858347-33737-fb59.log`
- Mutation on: `~/.kaplumba/gpujobs/logs/1794932908203-34207-fb59.log`
- Mutation off: `~/.kaplumba/gpujobs/logs/1794932938973-34413-fb59.log`

An initial direct binary invocation outside `gpujob` failed immediately during planning (`invalid linear prefill workload`) before submitting Metal work. All successful builds and matrix runs used the required `gpujob.py fb59` wrapper.
