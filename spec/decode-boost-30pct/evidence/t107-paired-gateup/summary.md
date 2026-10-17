# T107 paired one-column Gate/Up experiment

## Candidate and exactness

Opt-in `KAPLUMBA_MLP_PAIRED_1COL=1` dispatches
`linear_gemv_ishizuki_k3_fused_mlp_1col`: one threadgroup computes one Gate
column and the matching Up column, writes the existing raw f32 scratch buffers,
and invokes the unchanged exact finalizer. Gate and Up use separate inputs
when `stride_x=K`. The default remains `fused2_2col`.

```sh
KAPLUMBA_MLP_PAIRED_1COL=1 cargo test -p kaplumba-engine --test fused_mlp_co_gelu -- --nocapture
cargo test -p kaplumba-engine --test fused_bit_exact
cargo test -p kaplumba-engine --test live_kernel_bit_exact -- --nocapture
cargo build --release --bin kaplumba
```

The paired path matched independent co-GELU outputs at K/N = 1024/256,
1056/256, and 5376/21504 with 0 differing transformed fp16 values. The test
used `stride_x=K` for every case. `fused_bit_exact` passed 4/4; `live_kernel`
passed with 0 fp16 differences for Down/Gate/O projections. Release build
passed.

Fail-first sabotage added `+10.0f` to the stored Gate output. The candidate
integration test failed at K=1024/N=256 with `256/256 raw FP16 values differed`
(exit 101). The sabotage was reverted and the clean candidate test passed.

## Interleaved model benchmark

Every run used the required GPU queue and the same 64-token prompt:

```sh
scripts/gpuq try -- ./target/release/kaplumba --model "$HOME/.kaplumba/models/Gxma-repacked" --prompt "Tell me a detailed story about an adventurous astronomer." --max-new-tokens 64 --temperature 0 --metrics
```

Candidate runs prefixed the command with:
`scripts/gpuq try -- env KAPLUMBA_MLP_PAIRED_1COL=1`.

| Run | Route | decode_tok_s |
|---:|---|---:|
| 1 | A baseline | 15.426 |
| 2 | B paired | 14.963 |
| 3 | A baseline | 15.583 |
| 4 | B paired | 14.891 |
| 5 | A baseline | 15.569 |
| 6 | B paired | 14.897 |

Baseline median 15.569 tok/s (range 15.426–15.583); paired median 14.897
(range 14.891–14.963). Candidate lost 0.672 tok/s at medians. Swap stayed at
1782 MiB, and each run locked 12,046,221,312 eligible model bytes. Keep this
route opt-in; do not promote it.
