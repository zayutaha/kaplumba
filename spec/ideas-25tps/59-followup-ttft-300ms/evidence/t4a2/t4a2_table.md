# T4a2: locate the d=64 split difference

**Summary.** In execution order, the first differing GDN capture is the layer-4 normalized projection input (`gdn_projection_input_norm`) at row 415, the first row of d=64’s 64-row partial call. The comparator’s lexical `(layer, op, row)` order reports `gdn_alpha_projection` at row 415 first. Both the normalized projection input and packed projection slices differ on rows 415–478; the gate output then differs through the follow-up. At the handoff after row 478 (state handed to position 479), layer 4 recurrent and convolution states both differ. The upstream source of the changed layer-4 normalized input is not isolated by these GDN captures.

## Identity and repeatability

- Flag off, S0 dump, and S0 repeat answer md5: `082f22fad7840a996ef7e9937759e765` (required reference). d=64 answer md5: `127f80269b260cbfcc5b7fc88807ab0b`.
- S0 repeat manifests match record-for-record. Sabotage flipped one byte in layer 0 recurrent state row 478; comparator reported `(0, 478, gdn_recurrent_state)`. The byte was restored and a clean comparison returned equal.

## First differences and changed rows

First mismatch: layer 4 `gdn_alpha_projection`, row 415. The captured layer-4 normalized GDN projection input differs on rows 415–478. The packed projection slices alpha, beta, q, k, v, z also differ on rows 415–478. Normalized q/k, beta, and decay differ through rows 415–481. Gate output differs for all rows 415–801 due recurrent input. Row-level manifests include dtype, element count, and md5 for each captured tensor row.

| Layer | Op | Changed rows |
|---:|---|---|
| 4 | `gdn_alpha_projection` | 415–478 |
| 4 | `gdn_beta` | 415–478 |
| 4 | `gdn_beta_projection` | 415–478 |
| 4 | `gdn_conv_state` | 478–479 |
| 4 | `gdn_decay` | 415–434, 436–471, 473–478 |
| 4 | `gdn_gate_output` | 415–801 |
| 4 | `gdn_k_normalized` | 415–481 |
| 4 | `gdn_k_projection` | 415–478 |
| 4 | `gdn_projection_input_norm` | 415–478 |
| 4 | `gdn_q_normalized` | 415–481 |
| 4 | `gdn_q_projection` | 415–478 |
| 4 | `gdn_recurrent_rows` | 415–801 |
| 4 | `gdn_recurrent_state` | 478–479, 801 |
| 4 | `gdn_v_projection` | 415–478 |
| 4 | `gdn_z_projection` | 415–478 |

## Boundary state handoff

| Layer | State | Tag | S0 md5 | d=64 md5 | Equal |
|---:|---|---:|---|---|---|
| 0 | `gdn_recurrent_state` | 478 | `eb394da3a80024b665c83ce7623ce487` | `eb394da3a80024b665c83ce7623ce487` | yes |
| 0 | `gdn_recurrent_state` | 479 | `f3f09d5d6593d7a3eee13896f8e9164d` | `f3f09d5d6593d7a3eee13896f8e9164d` | yes |
| 0 | `gdn_recurrent_state` | 801 | `d29e2d76092473951806a1d3e88ff602` | `d29e2d76092473951806a1d3e88ff602` | yes |
| 0 | `gdn_conv_state` | 478 | `eae5a7c94f0651f41f8e43a8f1886a7a` | `eae5a7c94f0651f41f8e43a8f1886a7a` | yes |
| 0 | `gdn_conv_state` | 479 | `f8ed6aac340d5f63f3c74f2adc767db5` | `f8ed6aac340d5f63f3c74f2adc767db5` | yes |
| 0 | `gdn_conv_state` | 801 | `49cef1704be1a69119b8f846f07abaf8` | `49cef1704be1a69119b8f846f07abaf8` | yes |
| 1 | `gdn_recurrent_state` | 478 | `e75b708152df15e8b5f76c57a6515a3b` | `e75b708152df15e8b5f76c57a6515a3b` | yes |
| 1 | `gdn_recurrent_state` | 479 | `2d7bc0f879b26855f4843a2ca8914464` | `2d7bc0f879b26855f4843a2ca8914464` | yes |
| 1 | `gdn_recurrent_state` | 801 | `7aaa8e5f376e4396d847e63690d7d393` | `7aaa8e5f376e4396d847e63690d7d393` | yes |
| 1 | `gdn_conv_state` | 478 | `1b27f3cb4bf61d235107d20e9deaeb67` | `1b27f3cb4bf61d235107d20e9deaeb67` | yes |
| 1 | `gdn_conv_state` | 479 | `7e03adadbcf87b7e06c142f9f23d366d` | `7e03adadbcf87b7e06c142f9f23d366d` | yes |
| 1 | `gdn_conv_state` | 801 | `a24b7b6ee07f24aeb7c71d803d22db3a` | `a24b7b6ee07f24aeb7c71d803d22db3a` | yes |
| 2 | `gdn_recurrent_state` | 478 | `18405c493d0d93b81963e6a9add46ea6` | `18405c493d0d93b81963e6a9add46ea6` | yes |
| 2 | `gdn_recurrent_state` | 479 | `6422fe1c2f69d1b8722fddca1c9ef8db` | `6422fe1c2f69d1b8722fddca1c9ef8db` | yes |
| 2 | `gdn_recurrent_state` | 801 | `1409d8b683e46876ae18c3498d03e378` | `1409d8b683e46876ae18c3498d03e378` | yes |
| 2 | `gdn_conv_state` | 478 | `bb699626c7ce2b4b4baef05ff0f46e1e` | `bb699626c7ce2b4b4baef05ff0f46e1e` | yes |
| 2 | `gdn_conv_state` | 479 | `37bcf1e9aa059b4115f5eda1e8822eb1` | `37bcf1e9aa059b4115f5eda1e8822eb1` | yes |
| 2 | `gdn_conv_state` | 801 | `efcee5b53034aeb793bf569cc47a69ee` | `efcee5b53034aeb793bf569cc47a69ee` | yes |
| 4 | `gdn_recurrent_state` | 478 | `b0d3dc0e1fadb7f69d7da5649c9cd930` | `61291ccb0150bad79965f611f8af62fc` | no |
| 4 | `gdn_recurrent_state` | 479 | `c3860ffcd1f2e57def8a648e9b493740` | `9f29207fbdda51d19b65abed0dcf8721` | no |
| 4 | `gdn_recurrent_state` | 801 | `9d56673506c7cca36f44cff8124a85de` | `f624423bc6b65d4d9b0fa8c078bad2cf` | no |
| 4 | `gdn_conv_state` | 478 | `a0c4cce22ce171f0d4b1d3eb34ad6f00` | `89365d560a8b2aefcb5c6f6a95b5d5bf` | no |
| 4 | `gdn_conv_state` | 479 | `4a38a1f0340bec278a9609b8cf5658c9` | `ff94d86ddeffd9139473b2af9e3208b8` | no |
| 4 | `gdn_conv_state` | 801 | `0e515a594ff45c33e1fe432d5cc31750` | `0e515a594ff45c33e1fe432d5cc31750` | yes |

Tag row 478 means state after consuming row 478, handed to the next call at position 479; row 479 means after consuming the first row of that call. Layer 4 differs in recurrent fp32 and convolution bf16 state at both tags. At row 801, layer 4 recurrent state still differs while convolution carry matches. GDN layers are model layers 0, 1, 2, and 4; model layer 3 has no GDN.

## Kernel and dtype findings

- Projection slices, q/k/v, beta, conv carry, recurrent rows, and gate output are bfloat16 (2 bytes); decay and decay weights are float32; time bias is bfloat16; mixer norm weights use their stored bfloat16/float32 type; carried recurrent state is float32. These are stored/read types, not necessarily intermediate arithmetic types.
- Prepare q/k RMS uses a fixed 128-channel reduction for each token/head (`runtime/metal/kernels/prefill/gdn.metal:220-255`). Gate RMS uses four fixed simdgroups across 128 features (`runtime/metal/kernels/common/gdn_primitives.h:90-108`). Prepare, scan, gate dispatches use fixed per-task group shapes (`runtime/ops/GDN.cpp:169-185`). No GDN prepare/gate reduction or threadgroup dimension is chosen from per-call rows.
- Scan processes local blocks of 16 tokens (`runtime/metal/kernels/prefill/gdn.metal:6,115-120`). It widens stored state to fp32 and stores back in the state type (`:8-12,51-55,160-162`). This is a possible follow-on split sensitivity but is not the first difference captured.
- Input projection is called at `runtime/model/QwenTarget.cpp:436-437`. GGUF linear planning changes to staged tiles only for <=32 rows (`runtime/ops/LinearGguf.cpp:353-357`); regular prefill grid row tiles derive from storage row count (`:558-602`). Both 64 and 387 rows use regular prefill, so precise GEMM instruction/scheduling mechanism remains unisolated.
- Candidate: capture layer-3 output row-by-row, then make the first upstream call-row-dependent operation that diverges split-independent. No fix was made.

## Completeness, size, and limits

- All follow-up rows and requested GDN values/states for model layers 0–4 are in manifests. Recurrent-row tensors are scan outputs consumed by gate; decay weights, time bias, and norm weights are static.
- Raw binaries totaled 463,289,984 bytes (about 442 MiB) across S0, d=64, and S0 repeat; temporary binaries are deleted after evidence capture.
- The upstream operation that first changed the layer-4 hidden input is not isolated; therefore the cause is narrowed to before layer-4 GDN but not assigned to a specific kernel. No fix or T4a3 work was done.
