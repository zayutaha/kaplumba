# T5b5d active-path mutation

On the `qwen38-implementation` worktree, set the encoded GDN sequence geometry
`qk_stride` to the compact `qk_row` width while leaving extent validation
unchanged. Run:

```sh
CARGO_TARGET_DIR=/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target \
  cargo test -p kaplumba-engine --test qwen38_gdn_metal \
  gdn_recurrent_sequence_matches_padded_rows_with_offsets -- --exact --nocapture
```

The actual padded-QKV sequence test fails at the output comparison for
`tokens=2`; expected and mutated row 1 differ (for example expected first value
`0.053955078`, mutated first value `-0.29492188`). Restoring
`qk_stride: u32_len(qk_stride)?` makes the full GDN suite pass 11/11. This
mutation confirms the connected Metal entry point consumes the tested stride;
it is not a production model or throughput result.

A separate test run with `a_log_offset_elements` forced to zero failed the same
actual output comparison at `tokens=1` (`-0.25976563` expected,
`-0.265625` mutated). The checked production offset was restored and the suite
passed again. This distinguishes geometry/offset use from a test that merely
compiles or checks a helper.
