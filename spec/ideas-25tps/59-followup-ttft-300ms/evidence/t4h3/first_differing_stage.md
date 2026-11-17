# T4h3 first differing stage

## Finding

The first effective difference is the V tensor gathered from the KV cache before P×V, not the final normalizer or the row-0 softmax statistics. In the same M=4699 fixture, the first sparse step's gathered V stage differs at token 3, dimension 0: `-0.033203125` in the 5-row call versus `-0.103515625` in the 2048-row call. The row-0 query and host source K/V prefix match, as do page-table geometry and the first-tile block IDs. This means the device KV contents presented to attention differ before the reduction; the matrix result cannot be used to justify an attention reduction fix.

## Later differences

The raw Q×K score dump first differs at sparse step 4, row 0/head 0, token slot 5 (`0` vs `-0.007250786`). That slot maps to KV position 69, after row 0's causal end at position 65. The list entry's row-0 bit is clear. Running max, sum, previous scale, and probabilities remain byte-equal, so this raw masked score is not the first effective divergence.

P×V accumulation then differs at step 4, row 0/head 0/dimension 8, and the final normalized row first differs at output column 8. Those are downstream of the gathered V input mismatch.

## Code locations

- V is gathered from `scratch.pages` into the shared stage in `runtime/metal/kernels/common/sparse_attention_tile.h:353-357`.
- The host store dispatch uses the call's row count, stride, and logical position in `runtime/ops/PagedAttention.cpp:459-475`; attention dispatch uses its plan's row/tile grids at `runtime/ops/PagedAttention.cpp:477-517`.
- The test stages the committed prefix and current call through production `addPrefillStore` in `dev/tests/engine/prefill_split_invariance_test.mm:529-541` and `:543-557`.

## Decision

Stop without a product fix, as requested for a mismatch in attention inputs. The remaining question is why the production store/cache path presents different V bytes for the same logical prefix in this fixture. T4h3 did not isolate that path further.
