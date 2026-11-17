# T4e: partial extension of the split matrix

This run covers the production GDN prefill pipeline (prep/convolution, scan, gate) with carried convolution and recurrent states, plus hyper-connection combine and mix. All three are byte invariant for every valid tested M and split; GDN final carried state bytes also match. The row-count sabotage targets otherwise invariant float GEMM: mutation-on adds mismatches only to `float_gemm`, and mutation-off restores its zero-mismatch baseline. T4e remains incomplete: PagedAttention, sparse indexer score/select, MoE, and embeddings did not run, so this is not a diagnosis of the d=64 model divergence.

## Mismatch rows by M and split

Cells list mismatch counts for split offsets `5/32/64/323`; `skip` means offset >= M. Mutation-off results are the clean baseline. `float_gemm` is included because it is the sabotage target. The full matrix output also retains T4d's GGUF GEMM and RMS norm rows.

| Operator | M=4699 | M=387 | M=64 | M=5 |
|---|---|---|---|---|
| `hyper_combine` | 0/0/0/0 | 0/0/0/0 | 0/0/skip/skip | skip/skip/skip/skip |
| `hyper_mix` | 0/0/0/0 | 0/0/0/0 | 0/0/skip/skip | skip/skip/skip/skip |
| `gdn_prefill` output | 0/0/0/0 | 0/0/0/0 | 0/0/skip/skip | skip/skip/skip/skip |
| `gdn_final_state` conv + recurrent | 0/0/0/0 | 0/0/0/0 | 0/0/skip/skip | skip/skip/skip/skip |
| `float_gemm` mutation off | 0/0/0/0 | 0/0/0/0 | 0/0/skip/skip | skip/skip/skip/skip |
| `float_gemm` mutation on | 2/2/2/1 | 2/2/2/0 | 0/0/skip/skip | skip/skip/skip/skip |
| GDN prep/conv/scan/gate + carried state | NOT RUN | NOT RUN | NOT RUN | NOT RUN |
| PagedAttention | NOT RUN | NOT RUN | NOT RUN | NOT RUN |
| Sparse indexer score/select | NOT RUN | NOT RUN | NOT RUN | NOT RUN |
| MoE route/gather/expert tiles/combine | NOT RUN | NOT RUN | NOT RUN | NOT RUN |
| Embeddings | NOT RUN | NOT RUN | NOT RUN | NOT RUN |

The mutation-on float-GEMM details are only deliberate sabotage mismatches: M=4699 split 5, 32, 64 first differ at (row 0, column 0), with a second mutated piece row at 5, 32, or 64 respectively; split 323 first differs at (323, 0). M=387 splits 5, 32, and 64 first differ at (0, 0), with the second mutated piece row at the split offset. The test flips output byte 0 for each call of more than 64 rows in `dev/tests/engine/prefill_split_invariance_test.mm:182`. This deliberately row-count-dependent mutation is test-only; no product source was changed.

## Dispatch, shapes, chunking, and limitations

- Hyper-connection shape: hidden=2560, streams=4, rank=320, from `runtime/model/Qwen4Exp.hpp:60-100` and `runtime/model/Qwen4ExpTarget.cpp:86`. `hyper_combine` runs `ops::HyperConnection::addCombine`; `hyper_mix` runs `ops::HyperConnection::addMix`.
- GDN shape: 16 key heads, 48 value heads, head dimension 128, convolution dimension 10240, packed width 16512, from `runtime/model/Qwen4Exp.hpp:60-100`. The test calls `ops::GDN::addPrefill`; each split segment starts from the preceding call's convolution and fp32 recurrent outputs. Both token outputs and final carried states match byte-for-byte.
- The 4699-row GGUF Linear reference remains chunked as 2048, 2048, 603 to match the production Linear row budget. Hyper-connection has no such chunking in this test; it dispatches each requested call's rows directly.
- M=64 skips offsets 64 and 323. M=5 skips all four offsets. All requested offsets are valid for M=387 and M=4699.
- The new operators are invariant in this synthetic fixed-seed matrix, but do not isolate the d=64 model difference: its first captured divergence is upstream of layer-4 GDN input and after layer 3 (`evidence/t4a2/t4a2_table.md`). T4e did not measure attention or MoE, which are still candidates for the upstream difference.
- Coverage gaps: no PagedAttention (including split), sparse indexer score/select, MoE routes/gather/expert tiles/combine, or embedding dispatch. Thus the requested T4e op-by-M-by-split matrix remains incomplete.

## Raw output and gpujob records

- Mutation on: [matrix_sabotage_on.txt](matrix_sabotage_on.txt), stdout copy [stdout_sabotage_on.txt](stdout_sabotage_on.txt)
- Mutation off: [matrix_sabotage_off.txt](matrix_sabotage_off.txt), stdout copy [stdout_sabotage_off.txt](stdout_sabotage_off.txt)
- Build: `~/.kaplumba/gpujobs/logs/1794934507759-56260-fb59.log`
- Mutation on: `~/.kaplumba/gpujobs/logs/1794934580954-56855-fb59.log`
- Mutation off: `~/.kaplumba/gpujobs/logs/1794934648726-57314-fb59.log`
