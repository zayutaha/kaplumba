# T4h7: FP32 attention reference and rescale ordering

**Plain-language summary:** The independent CPU reference confirms a correctness failure in both production-shaped calls. With BF16 inputs, exact causal visibility, and scale 1/16, the 2048-row call has max absolute error 0.01332896 (max relative 10.1228); the exact single 5-row call has max absolute error 0.01118654 (max relative 7.65547). A reference using BF16-rounded probabilities plus BF16 output rounding differs from FP32 by at most 0.00004162 absolute. The first element more than 0.01 absolute off is row 0, output column 5 in both production-shaped arms. Stop here; no test fix, gate 1, or runtime change.

## Reference and arm errors

CPU reference uses the fixture's BF16 Q/K/V bytes converted to FP32, all keys `0..64+r` for query row `r`, scale `1/sqrt(256) = 0.0625`, FP32 dot products/softmax/P×V. Metrics cover the available output rows among `{0..7,64,65,100,1000}`; for the exact five-row call only rows 0–4 exist. Max relative error and the count threshold use only elements where `|reference| > 1e-3`; the count is relative error `> 1e-2`.

| Arm | Available rows | Max absolute error | Max relative error | Elements with relative error > 1e-2 | First abs error > 1e-2 | Max-error row,column |
|---|---:|---:|---:|---:|---:|---:|
| Exact single 5-row call | 5 | 0.011186542 | 7.65546733 | 19,608 | 0,5 | 2,993 |
| M=4699, split at 5 (5-row call then 2048-row follow-up calls) | 4699 | 0.014074706 | 7.89408437 | 34,344 | 0,5 | 7,1955 |
| M=4699, split at 323 (323-row call then 2048-row follow-up calls) | 4699 | 0.014486189 | 10.3989589 | 34,476 | 0,5 | 5,4521 |
| M=4699, unsplit 2048-row chunks | 4699 | 0.0133289555 | 10.1227854 | 34,321 | 0,5 | 4,2932 |
| Unsplit repeat | 4699 | 0.0133289555 | 10.1227854 | 34,321 | 0,5 | 4,2932 |

| BF16 sensitivity reference | Max absolute difference from FP32 | Max relative difference (`|ref| > 1e-3`) | Count relative difference > 1e-2 |
|---|---:|---:|---:|
| Global softmax probabilities rounded to BF16 before P×V; final output rounded to BF16 | 0.000041612424 | 0.0319130042 | 1,475 |

The unsplit repeat is byte deterministic, but both production-shaped arms exceed the BF16 sensitivity by over two orders of magnitude in max absolute error. The first output column crossing 0.01 absolute error is column 5 on row 0; the largest unsplit error is row 4, column 2932. The kernel stage responsible is not isolated by this reference run. T4h3's earlier gathered-V discrepancy was identified as a diagnostic capture race, and T4h4 verified cache/gather bytes; those findings do not explain this independent output mismatch.

## Shared rescale flag ordering

| Operation | Location | Ordering |
|---|---|---|
| Set to 1 when online max changes | `runtime/metal/kernels/common/sparse_attention_tile.h:204-205` | Softmax lane atomic store, before the threadgroup barrier at line 372 |
| Clear to 0 at the start of each step | `runtime/metal/kernels/common/sparse_attention_tile.h:311-313` | Thread 0 stores 0 at line 312; all threads cross the threadgroup barrier at line 313 before the step proceeds |
| Softmax completes and publishes possible set | `runtime/metal/kernels/common/sparse_attention_tile.h:367-372` | All softmax lanes finish; barrier at line 372 follows the possible set at line 205 |
| Read | `runtime/metal/kernels/common/sparse_attention_tile.h:382` | Every thread reads after the line-372 barrier, then conditionally rescales its running accumulator |
| End-of-step before the next clear | `runtime/metal/kernels/common/sparse_attention_tile.h:391` | Barrier after PV orders every thread's line-382 read before the next loop's line-312 clear |

**Same-step read order:** the clear at line 312 occurs before the read at line 382, with barriers 313 and 372 in between. **Across steps:** the read at 382 occurs before barrier 391, which precedes the following iteration's clear at 312. The set at 205 is before barrier 372 and the read. **Race: no** for this clear/set/read sequence. No extra-barrier experiment was run because the mandatory production-correctness stop condition was reached.

## Decision and run records

**Decision:** Production-shaped attention is wrong against the FP32 reference. Stop immediately. No test-artefact fix was made; gate 1 was not run. No runtime files were changed for T4h7.

- Build log: `~/.kaplumba/gpujobs/logs/1794949101684-39373-fb59.log`
- Reference/matrix run log: `~/.kaplumba/gpujobs/logs/1794949178599-39830-fb59.log`
- Full matrix output: `baseline.tsv` was held under scratch and removed after extracting the rows above.
- Scratch `/private/tmp/claude-501/t4h7/` was cleaned. No staging, commit, or stash operation.
