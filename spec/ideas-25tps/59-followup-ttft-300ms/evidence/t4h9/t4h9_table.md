# T4h9: validate the real-cache reference before escalation

**Summary:** The 24Q/2KV production prefill geometry passes a hand-computable four-token case to BF16 output precision. The T4h8 real-cache capture had a diagnostic serialization defect: it wrote token-major layer-3 V values through a dimension-major page index. Correcting that default-off dump changed the real comparison substantially (per-head normalized max 6.63836 → 1.72910), but corrected reference, production verify/decode, and production prefill still disagree. The decode result does not validate the reference, so this does **not** confirm a prefill-only bug. Gate 1 still fails.

## 1. Hand case

The requested 1-KV-head/2-query-head geometry is not compiled. The closest supported geometry is Qwen's 24 query heads / 2 KV heads / dim 256 (GQA group 12); heads 0 and 1 are checked and both map to KV head 0. Only dimension 0 is nonzero. Four visible keys are `[0,1,2,3]`; values are `[1,2,4,8]`; query components are `+16` and `-16`; scale is `0.0625`. Thus logits are `[0,1,2,3]` and `[0,-1,-2,-3]`, and the exact outputs are `6.3051925922` and `1.7227259973`.

| Query head | Hand / FP32 reference | Production prefill | Max absolute error |
|---:|---:|---:|---:|
| 0 | 6.30519259 | 6.3125 | 0.00730741 |
| 1 | 1.72272600 | 1.7265625 | 0.00383650 |

The errors are the expected final BF16 rounding scale. The test implementation is in `dev/tests/engine/prefill_split_invariance_test.mm` (`t4h9HandCase`). gpujob output: `1794954787441-73232-fb59.log`.

## 2. Production verify/decode cross-check

`QwenTarget::addVerifyMixer` is the engine's one-token decode attention dispatch: it calls `verifyPlan` and `addVerify` with the per-lane committed history; it uses the separate verify/decode kernels. For position 483, the runner used the S2 capture's exact query row and page-backed INT8 cache through position 482, then staged the current K/V row at position 483. It called `PagedAttention::verifyPlan(lanes=1, history=483)` (32 splits) and `PagedAttention::addVerify`.

Errors are `||A-B|| / ||B||`; per-head norms cover 256 dimensions, whole-row norms cover 24×256 dimensions. This is one row, so the whole-row max and median coincide.

| Position 483 comparison | Per-head max | Per-head median | Whole-row normalized error |
|---|---:|---:|---:|
| Verify/decode vs corrected FP32 reference | 1.48727 | 1.00000 | 1.01554 |
| Prefill vs corrected FP32 reference | 1.44168 | 1.28603 | 1.12523 |
| Verify/decode vs prefill | 2.89318 | 1.18989 | 1.32581 |

The verify/decode and prefill outputs do not agree with each other or with the reference. The row-level comparison cannot confirm a prefill-only defect. Detailed output: `decode_row483_fixed.txt` in this directory.

## 3. Reference audit

| Check | Engine and reference evidence | Finding / effect on error |
|---|---|---|
| GQA mapping | Engine packs head `h` as `kv_head=h/(QHeads/KHeads)`, `local_head=h%(QHeads/KHeads)`: `runtime/metal/kernels/common/attention_qkv_prepare.h:40-46`. For 24/2, group=12. Verify kernel splits by KV head (`runtime/metal/kernels/shared/sparse_attention.metal:121-139`). Reference uses `head/group` and `head%group` for query and KV access (`dev/tests/engine/prefill_split_invariance_test.mm:1370-1371,1393-1400`). | Matches; no error movement. Hand heads 0/1 exercise the same mapping. |
| Absolute positions and causal visibility | Prefill plan passes `chunk.committed_tokens` and `chunk.chunk_tokens` (`runtime/ops/PagedAttention.cpp:503-506`); attention tiles use `committed_tokens+start` (`runtime/metal/kernels/common/paged_attention_tile.h:95-105`). Reference iterates absolute row `415..rows-1` and keys `0..row`, with output indexing by that row (`prefill_split_invariance_test.mm:1362-1377,1400-1405`). | Matches; no error movement. |
| INT8 key/value scales | Store uses per-page-token scales (`paged_store_row.h:94-108`); sparse attention reads key and value scales for each gathered token (`sparse_attention_tile.h:316-330`) and applies key scale to QK / value scale to P (`:151-175,208-212`). Reference uses `[token][KV head]` scales (`prefill_split_invariance_test.mm:1331-1337,1370-1395`). | Math/indexing matches. The cache **dump** was wrong for V: `Runtime.cpp` used `splash_kv_value_element` for token-major layer 3. Corrected the default-off diagnostic to choose `splash_kv_key_element` when `valuesTokenMajor` (`Runtime.cpp:3861-3870`). This moved the real per-head normalized max/median from 6.63836/3.05440 to 1.72910/1.24557; remaining mismatch persists. |
| Score scale | Kernel uses `splash_attention_scale<HeadDim>() = 1/sqrt(HeadDim)` (`paged_attention_tile.h:153-156,187`); reference uses `0.0625` at dim 256 (`prefill_split_invariance_test.mm:1358`). | Matches; no error movement. |
| Sinks and gate | Layer-3 compiled geometry has `sinks=false` (`PagedAttention.cpp:65`); raw attention is captured before `addPrefillGate` (`QwenTarget.cpp:663-667`, gate dispatch `PagedAttention.cpp:362-383`). | Reference compares raw output, no sink or gate term; matches, no error movement. |
| Output layout | Engine staging is `[KV head][row][query head in group][dimension]` (`PagedAttention.hpp:318-321`, `PagedAttention.cpp:488-492`). Reference reads `got` with the same layout (`prefill_split_invariance_test.mm:1400-1401`). | Matches; no error movement. |

## 4. Corrected comparison reruns and decision

The T4h7 synthetic rows were rerun as part of the production attention matrix. The norm denominator is the compared row/head output norm.

| T4h7 synthetic arm | Per-head max | Per-head median | Whole-row max | Whole-row median |
|---|---:|---:|---:|---:|
| Exact single 5-row call, FP32 reference | 1.89660 | 1.57662 | 1.61748 | 1.57332 |
| 5-row then 2048-row follow-up, FP32 reference | 1.89660 | 1.57443 | 1.63889 | 1.58195 |
| 323-row then 2048-row follow-up, FP32 reference | 2.12429 | 1.63808 | 1.84741 | 1.66011 |
| 2048-row unsplit, FP32 reference | 2.06303 | 1.65784 | 1.84320 | 1.67911 |

Corrected real S2 comparison: engine vs FP32 reference is per-head max/median **1.72910/1.24557**, whole-row **1.24631/1.17121**. BF16 P/output noise is per-head **0.00249748/0.00166365**, whole-row **0.00171759/0.00166495**. The reference's BF16 noise is small, but verify/decode also misses it; this remains unresolved after the audit and cannot be called a confirmed prefill-only bug.

Flag-on gate 1 failed: paged attention mismatched every row for M=4699 at splits 5/32/64/323, every row for M=387 at those splits, and every row for M=64 at splits 5/32; M=5 offsets were skipped. `SPLASH_SPLIT_INVARIANT=1` reports one split. The float-GEMM sabotage-on run adds the expected mismatches (M=4699: 2 rows at splits 5/32/64, 1 at 323); sabotage-off has zero float-GEMM mismatches. No source mutation was left enabled.

**Decision:** the T4h8 reference inputs contained a proven token-major V serialization defect, now corrected in the default-off cache diagnostic. The corrected reference agrees with the hand case, but not with verify/decode or prefill. The prefill-only production-bug condition is not met. The matrix remains failing, so gate 1 does not pass; no production attention logic was changed.

## gpujob logs and cleanup

- Test build after the diagnostic correction: `1794958881939-92021-fb59.log`; runtime build: `1794958700953-90967-fb59.log`.
- S2 capture and assembly: `1794958732887-91322-fb59.log`, `1794958995532-92564-fb59.log`.
- Corrected real reference: `1794959018665-92661-fb59.log`.
- Gate 1 baseline and sabotage-on: `1794959130241-93147-fb59.log`, `1794959194048-93420-fb59.log`.
- Hand case: `1794954787441-73232-fb59.log`.
- Verify/decode runs: `1794959520135-94959-fb59.log`, repeat `1794959580960-95209-fb59.log`; numeric output is in `decode_row483_fixed.txt`.
- All raw captures and intermediates under `/private/tmp/claude-501/t4h9/` were removed after writing the evidence. The working tree and stash remain uncommitted/unstaged and otherwise preserved.
