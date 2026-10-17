# T108 single-dispatch one-column Gate/Up grid

## Candidate

Opt-in `KAPLUMBA_MLP_1COL_SINGLE_DISPATCH=1` selects
`linear_gemv_ishizuki_k3_fused_mlp_1col_grid`. The first `N/16` groups compute
one Gate column each; the following `N/16` groups compute one Up column each.
The kernel uses the shared raw f32 buffers and existing exact finalizer. The
default remains `fused2_2col`.

## Parity and sabotage

```sh
KAPLUMBA_MLP_1COL_SINGLE_DISPATCH=1 cargo test -p kaplumba-engine --test fused_mlp_co_gelu -- --nocapture
cargo test -p kaplumba-engine --test fused_bit_exact
cargo test -p kaplumba-engine --test live_kernel_bit_exact -- --nocapture
cargo build --release --bin kaplumba
```

Final transformed fp16 output matched independent co-GELU at K/N = 1024/256
with `stride_x=0`, 1056/256 with `stride_x=K`, and 5376/21504 with
`stride_x=K`; all were 0-difference. `fused_bit_exact` passed 4/4 and
`live_kernel_bit_exact` passed with 0 fp16 differences across Down/Gate/O.
Release build passed.

Fail-first sabotage added `+10.0f` to the selected projection's output store.
The integration test failed with `K=1024 N=256: 256/256 raw FP16 values
differed`, exit 101. The change was reverted, and the candidate integration
test passed cleanly.

## Interleaved 64-token results

All runs used `scripts/gpuq status` before the load, then:

```sh
scripts/gpuq try -- ./target/release/kaplumba --model "$HOME/.kaplumba/models/Gxma-repacked" --prompt "Tell me a detailed story about an adventurous astronomer." --max-new-tokens 64 --temperature 0 --metrics
```

Candidate runs used `scripts/gpuq try -- env
KAPLUMBA_MLP_1COL_SINGLE_DISPATCH=1`.

| Run | Route | decode_tok_s |
|---:|---|---:|
| 1 | A baseline | 15.560 |
| 2 | B one-column grid | 15.389 |
| 3 | A baseline | 15.574 |
| 4 | B one-column grid | 15.386 |
| 5 | A baseline | 15.571 |
| 6 | B one-column grid | 15.371 |

Baseline median 15.571 tok/s (range 15.560–15.574); candidate median 15.386
(range 15.371–15.389). Candidate lost 0.185 tok/s at medians. Swap remained
1774 MiB and each process locked 12,046,221,312 eligible bytes. Reject as a
production route; retain opt-in for future comparison.
