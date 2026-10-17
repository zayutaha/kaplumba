# T106: one-column Gate/Up experiment

## Candidate

Opt-in `KAPLUMBA_MLP_1COL_CONTIG4=1` dispatches
`linear_gemv_ishizuki_k3_colmajor_contig4` independently for Gate and Up, then
uses `linear_finalize_gated_gelu_and_down_input_transform`. The production
default remains `fused2_2col`.

## Exactness and fail-first

- Candidate integration command:
  `KAPLUMBA_MLP_1COL_CONTIG4=1 cargo test -p kaplumba-engine --test fused_mlp_co_gelu -- --nocapture`
- Cases: K/N = 1024/256, 1056/256, 5376/21504. All final transformed fp16
  outputs matched the independent co-GELU path (0 differing elements).
- Sabotage: `y[tn * 16u + lid] = sum + 10.0f` in
  `linear_gemv_ishizuki_k3_colmajor_contig4`.
- Failure: test failed with `K=1024 N=256: 256/256 raw FP16 values differed
  between baseline and fused candidate`, exit 101. Reverted sabotage; candidate
  test passed.
- `cargo test -p kaplumba-engine --test fused_bit_exact`: 4/4 passed.
- `cargo test -p kaplumba-engine --test live_kernel_bit_exact -- --nocapture`:
  passed, 0 fp16 differences across down_proj, gate_proj, and o_proj.
- `cargo build --release --bin kaplumba`: passed.

## Interleaved 64-token benchmark

All runs used:

```sh
scripts/gpuq try -- ./target/release/kaplumba --model "$HOME/.kaplumba/models/Gxma-repacked" --prompt "Tell me a detailed story about an adventurous astronomer." --max-new-tokens 64 --temperature 0 --metrics
```

For candidate samples, prefixed the command with:
`scripts/gpuq try -- env KAPLUMBA_MLP_1COL_CONTIG4=1`.

Sequence and results (tok/s):

| Run | Route | decode_tok_s |
|---:|---|---:|
| 1 | A baseline | 15.622 |
| 2 | B one-column | 15.149 |
| 3 | A baseline | 15.601 |
| 4 | B one-column | 15.143 |
| 5 | A baseline | 15.599 |
| 6 | B one-column | 15.142 |

Baseline median 15.601 tok/s (range 15.599–15.622); candidate median 15.143
tok/s (range 15.142–15.149). The candidate is 0.458 tok/s slower at medians.
All runs loaded 12,046,221,312 eligible bytes; swap remained at 1782 MiB.
Conclusion: the two serial projection dispatches cost more than the occupancy
benefit. Do not make this route the default.
