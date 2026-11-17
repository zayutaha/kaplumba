# T4h6 test versus production Q packing

**The test packs Q the same way production does.** Both place query values in `[KV head][row][query head within group][dimension]` order, with each KV head separated by the call's padded `chunk_stride`.

- Test source generator is token-major `[row][query head][dimension]`; its staging copy groups each query head under `h/group`, then indexes `((kv_head * queryRows + row) * group + h%group) * dim + d` at `dev/tests/engine/prefill_split_invariance_test.mm:566-572`. `queryRows` equals the `stride` passed to `prefillParams` at `:567-568,605`.
- Production pads each sequence's rows to `kv::kPageTokens` at `runtime/model/Runtime.cpp:2259-2261`. `QwenTarget::attention` binds that sequence's query buffer with its `attentionStride` at `runtime/model/QwenTarget.cpp:597-608`.
- The production QKV preparation writes the exact same grouped destination formula, using `params.stride`, at `runtime/metal/kernels/common/attention_qkv_prepare.h:35-46`.
- `PagedAttention::Staging` documents queries as `[KV head][row][query head in group][dimension]` and accounts for the stride at `runtime/ops/PagedAttention.cpp:149-162`.

The fixture's strides (32, 352, 2048) are exactly the production page-rounded stride for its 5-, 323-, and 2048-row calls. There is no Q packing test bug to fix. The captures show identical row-0 bytes across all three arms.
