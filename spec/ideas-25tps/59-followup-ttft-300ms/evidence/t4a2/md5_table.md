# T4a2 md5 summary

First by execution order: layer 4 `gdn_projection_input_norm` row 415. Lexical comparator order starts with `gdn_alpha_projection` row 415.

| Layer | Op | S0 records | d=64 records | Mismatching records | First mismatching row | S0 md5 | d=64 md5 |
|---:|---|---:|---:|---:|---:|---|---|
| 4 | `gdn_alpha_projection` | 387 | 387 | 64 | 415 | `e440682233c7a01e116218b7c4691c6d` | `2b67bb4c236b9857fe0530a96d95af7d` |
| 4 | `gdn_beta` | 387 | 387 | 64 | 415 | `af75b4680912af56f69f9692afe5b5d0` | `4197a09164c7ae2cbf0e87769da48fc6` |
| 4 | `gdn_beta_projection` | 387 | 387 | 64 | 415 | `37f6ec4fc73d18cd2c05f1e037150775` | `f6fcc98880e5b0a2725579b57f2acaa2` |
| 4 | `gdn_conv_state` | 3 | 3 | 2 | 478 | `a0c4cce22ce171f0d4b1d3eb34ad6f00` | `89365d560a8b2aefcb5c6f6a95b5d5bf` |
| 4 | `gdn_decay` | 387 | 387 | 62 | 415 | `dcfc24f19685f56c9ac5b7cbadfd448a` | `021b3832e59fda89bb5b3499d12c3d59` |
| 4 | `gdn_gate_output` | 387 | 387 | 387 | 415 | `00b48491ab709696a1b8dbdf6a828154` | `6f072575000de09889025332863eb0fa` |
| 4 | `gdn_k_normalized` | 387 | 387 | 67 | 415 | `0c5afc23eff066bc7615d6ce89cf6381` | `a49475be8407f74870825f6f26e687dc` |
| 4 | `gdn_k_projection` | 387 | 387 | 64 | 415 | `e537160ec366c36964e1e2623e4a49a8` | `a584e70aa91d661be5a1c6b1e6988eec` |
| 4 | `gdn_projection_input_norm` | 387 | 387 | 64 | 415 | `476648935db6b0a085128700c8e05690` | `b5f0b95871da9d7df6028fd4059c8ded` |
| 4 | `gdn_q_normalized` | 387 | 387 | 67 | 415 | `bb2277c604a4fb2bb2f69b79c80ad964` | `d2d68b0cf09ea04a3e2db4871ff67f39` |
| 4 | `gdn_q_projection` | 387 | 387 | 64 | 415 | `c8a73393e10eeedce81c098ec034f14c` | `5105d318253a85ee080052df07e33448` |
| 4 | `gdn_recurrent_rows` | 387 | 387 | 387 | 415 | `4d5a5dc0ff4e4cefb399a2107e0f5d4a` | `3a08f2e9c31ed859b4378fcb936db422` |
| 4 | `gdn_recurrent_state` | 3 | 3 | 3 | 478 | `b0d3dc0e1fadb7f69d7da5649c9cd930` | `61291ccb0150bad79965f611f8af62fc` |
| 4 | `gdn_v_projection` | 387 | 387 | 64 | 415 | `3d6e44946cfa1f116b915890bea45bec` | `3c3cc3f9268d66a048f9ea1def390b5f` |
| 4 | `gdn_z_projection` | 387 | 387 | 64 | 415 | `b1a6443bf2f43e117e15594f40c24ec3` | `657e326865702f8ec78563fbb0890b4b` |

## Boundary states

| Layer | State | Row | S0 md5 | d=64 md5 | Equal |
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
