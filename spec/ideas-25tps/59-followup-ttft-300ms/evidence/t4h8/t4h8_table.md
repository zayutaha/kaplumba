# T4h8: exact layer-3 comparison finds an attention correctness bug

**Summary:** The production S2 split (415-token cached prefix, then 64 + 323 rows) is decisively wrong at layer 3. Against a C++ FP32 reference using the split run's real Q and exact page-backed INT8 K/V bytes and scales, the engine's worst per-row/head normalized error is 6.638 and the median is 3.054. The reference's own BF16 P/output noise is 0.00427 maximum and 0.00191 median. The largest engine error is at prompt row 483, query head 16. This exceeds BF16 noise by orders of magnitude. Per T4h8's stop rule, no fixture repair, gate 1, sabotage, or product fix was attempted.

## Kernel semantics used by the reference

| Semantic | Kernel behavior and evidence | Reference treatment |
|---|---|---|
| Geometry | Layer family is 24 query heads, 2 KV heads, dim 256; gated attention, no sinks: [`PagedAttention.cpp:61-66`](../../../../../../.kaplumba/dev/wt-59-fb/runtime/ops/PagedAttention.cpp). | GQA group 12, dim 256; compare raw attention before the separate gate. |
| KV cache | Qwen test server uses `--kv-format int8`. Store quantizes BF16 per token/head: `scale=maxAbs/127`, `q=rint(x/scale)` clamped to ±127; [`paged_store_row.h:70-108`](../../../../../../.kaplumba/dev/wt-59-fb/runtime/metal/kernels/common/paged_store_row.h). Key/value page layouts and scale indexing: [`KvExtent.h:54-73`](../../../../../../.kaplumba/dev/wt-59-fb/runtime/metal/abi/KvExtent.h). | Exact q8 bytes and scales read from the page table, not re-quantized projection estimates. Dequantized K is `qK*keyScale`; V is represented as q8 plus valueScale and consumed with the kernel's scaled-P path. |
| Score scale | `1/sqrt(HeadDim)`, literal `0.0625f` for dim 256: [`paged_attention_tile.h:153-158`](../../../../../../.kaplumba/dev/wt-59-fb/runtime/metal/kernels/common/paged_attention_tile.h). | 0.0625. |
| Visibility / block list | QSA activates only when complete 4-token blocks exceed `topBlocks`: [`BlockIndexer.hpp:57-66`](../../../../../../.kaplumba/dev/wt-59-fb/runtime/ops/BlockIndexer.hpp); sparse selection is skipped otherwise: [`Qwen4ExpTarget.cpp:532-548`](../../../../../../.kaplumba/dev/wt-59-fb/runtime/model/Qwen4ExpTarget.cpp). At position 415 with 387 follow-up rows there are 200 complete blocks, below 512, so this layer uses dense causal attention. In sparse mode, listed 4-token blocks are intersected with each row's causal end: [`sparse_attention_tile.h:157-168`](../../../../../../.kaplumba/dev/wt-59-fb/runtime/metal/kernels/common/sparse_attention_tile.h). | All keys 0 through the query row, matching layer 3's dense causal path for this prompt. No partial last block is exposed past the causal end. |
| Attention sinks | This geometry has `sinks=false`; host validation rejects a bound sink buffer for it: [`PagedAttention.cpp:61-66,201-207`](../../../../../../.kaplumba/dev/wt-59-fb/runtime/ops/PagedAttention.cpp). The no-sink row sink is negative infinity: [`paged_attention_tile.h:389-395`](../../../../../../.kaplumba/dev/wt-59-fb/runtime/metal/kernels/common/paged_attention_tile.h). | No sink term. |
| P and output rounding | Quantized P is multiplied by per-token value scale, converted to BF16 before P×V: [`sparse_attention_tile.h:250-268`](../../../../../../.kaplumba/dev/wt-59-fb/runtime/metal/kernels/common/sparse_attention_tile.h). Final reduce divides and stores BF16: [`paged_attention_tile.h:445-456`](../../../../../../.kaplumba/dev/wt-59-fb/runtime/metal/kernels/common/paged_attention_tile.h). | BF16 scaled P and BF16 final output for the noise reference; FP32 path for the corrected reference. |
| Output gate | Attention output is captured before `addPrefillGate`, which is a separate following dispatch: [`QwenTarget.cpp:656-667`](../../../../../../.kaplumba/dev/wt-59-fb/runtime/model/QwenTarget.cpp), [`PagedAttention.cpp:362-383`](../../../../../../.kaplumba/dev/wt-59-fb/runtime/ops/PagedAttention.cpp). | Not included; comparison is attention output itself, before the gate. |

## Real production result

Prompt path: real-model layer 3, 802 total prompt tokens, 415-token cached prefix, 387-token follow-up, S2 split at 64 rows (calls 415–478 and 479–801). The capture stores the actual BF16 Q and raw attention output for each split call. A default-off `SPLASH_PREFILL_DUMP` hook snapshots layer-3 page-backed INT8 K/V and scales after completed prefill chunks; hook location is [`Runtime.cpp:3828-3880`](../../../../../../.kaplumba/dev/wt-59-fb/runtime/model/Runtime.cpp). The C++ reference consumes those exact cache files.

Errors are `||engine-reference||/||reference||`, first over each 256-value head, then over each 12×256-value row. Statistics cover all 387 follow-up rows.

| Comparison | Per-row/head max | Per-row/head median | Whole-row max | Whole-row median |
|---|---:|---:|---:|---:|
| Engine vs corrected FP32 reference | **6.63836** at row 483/head 16 | **3.05440** | **3.71242** at row 591 | **3.02006** |
| BF16 P + BF16 output reference noise vs FP32 | 0.00427451 | 0.00190927 | 0.00222992 | 0.00194994 |

At the engine's maximum head-error coordinate (row 483/head 16), paired BF16 noise is 0.00210844. Thus engine error is about 3,147× that paired noise. Whole-row maximum has paired noise 0.00201997. The medians also differ by over three orders of magnitude. **Decision: correctness bug in today's production attention path. Stop here.**

## Synthetic reference work and semantic error movement

The T4h7 BF16-fixture baseline, now recorded with the requested norm denominator, was: 5-row FP32 max/median per head 2.05323/1.85709 and 2048-row unsplit 3.85961/2.17105 (`attention_matrix.tsv`). Adding BF16 P and output rounding moved the unsplit figures only to 3.85530/2.16979; whole-row max moved 3.84521 to 3.84235. BF16 rounding therefore does not explain the mismatch.

The test fixture was then adjusted to exercise INT8 K/V and model-scale Q/K/V, and its local current-row K/V indexing was corrected. The q8/scaled matrix captured in `gate1_fixture_off.tsv` predates that final indexing correction, so it is not presented as a valid corrected-reference result. A final synthetic arm table (5-row exact call, 64/65/100/1000 later rows, 2048-row call, repeat) was not rerun: the exact real-model check fired T4h8's immediate-stop condition. This also means gate 1 and sabotage were not run.

The largest observed movement was replacing the cold full-prompt proxy with the split run's own Q and exact page cache: the cold proxy had per-head max/median 0.004239/0.001816, while the exact split comparison is 6.63836/3.05440. The cold capture's Q/K/V differed from the split feed, so this is a corrected input-data path, not an isolated arithmetic-semantic delta. Among isolated arithmetic semantics, BF16 P/output rounding made only a small change on the T4h7 fixture.

## Evidence and logs

- Exact report: `real_s2_exact_errors.txt`.
- Real prompt/dump harness: `real_layer3_dump.py`; split capture used the existing `bench/t4a2_dump.py` S2_d64 harness.
- Q/output row assembly: `assemble_real_layer3.py`; cache snapshot was copied into the assembled input.
- gpujob logs: successful server build `1794952562365-60391-fb59.log`; exact split capture `1794952647333-61037-fb59.log`; assembly `1794952764475-61730-fb59.log`; C++ reference build `1794952819462-62037-fb59.log`; reference run `1794952852315-62306-fb59.log`. Earlier misplaced-hook compile failure: `1794952478067-59813-fb59.log`.
- Default-off capture code was added only to `runtime/model/Runtime.cpp` and existing layer-3 dump helpers in `runtime/model/QwenTarget.cpp`. No runtime attention behavior was changed.
- Raw dumps and intermediates were removed from `/private/tmp/claude-501/t4h8/` after preserving this table and the exact report.
